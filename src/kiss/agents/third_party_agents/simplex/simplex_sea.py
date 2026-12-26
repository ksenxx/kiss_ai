# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""SimpleX Chat Agent — channel agent for the simplex-chat CLI WebSocket API.

Talks to a locally running ``simplex-chat`` CLI started with a WebSocket
port (e.g. ``simplex-chat -p 5225``, giving ``ws://127.0.0.1:5225``).
The client sends JSON frames ``{"corrId": "<n>", "cmd": "<command>"}``;
the CLI replies with frames carrying the matching ``corrId`` and pushes
unsolicited events (``newChatItems`` for inbound messages).  A contact's
chat is named by its display name, a group's by ``#`` and its display
name, as in the CLI's own commands.  Stores config in
``$KISS_HOME/third_party_agents/simplex/config.json``.

Usage::

    agent = SimpleXAgent()
    agent.run(prompt_template="Send 'Hello!' to contact alice")
"""

from __future__ import annotations

import json
import logging
import socket
import sys
import threading
import time
import weakref
from contextlib import suppress
from operator import methodcaller
from typing import Any

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect as ws_connect

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._account_inbox import (
    InboxBackend,
    account_inbox,
    clear_sign_in_files,
    replace_sign_in,
    sign_in_change,
    sign_in_id,
    trim_inbox,
)
from kiss.agents.third_party_agents._channel_agent_utils import (
    AccountDeletedError,
    BaseChannelAgent,
    ChannelConfig,
    channel_main,
)
from kiss.core.config import kiss_home

logger = logging.getLogger(__name__)

_DEFAULT_WS_URL = "ws://127.0.0.1:5225"
_COMMAND_TIMEOUT = 15.0
# A poll reads the waiting frames until the socket stays idle for
# _PUMP_TIMEOUT seconds, and never more than _PUMP_FRAMES frames or for
# longer than _PUMP_SECONDS: a CLI that keeps sending is read on by the
# next poll instead of holding this one (and the socket's lock) for good.
_PUMP_TIMEOUT = 0.2
_PUMP_SECONDS = 2.0
_PUMP_FRAMES = 200
# Most received messages kept for later polls (:func:`.trim_inbox`).
_MAX_KEPT = 1000

_SIMPLEX_DIR = kiss_home() / "third_party_agents" / "simplex"
_config = ChannelConfig(_SIMPLEX_DIR, ("ws_url",))


class SimplexSea(ChannelSea):
    """The ``/simplex`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/simplex help``."""
        return (
            "Sends and receives SimpleX Chat messages and lists contacts through a locally "
            "running `simplex-chat` CLI's WebSocket API (default ws://127.0.0.1:5225); use "
            'run_agent(agent="simplex", task="...") or the `kiss-simplex` CLI.'
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the SimpleX Chat channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + SimpleXAgent()._get_tools()

    def system_prompt(self, system_prompt: str) -> str:
        """Return the channel guidance appended to the run's system prompt."""
        return system_prompt + "\n\n" + SimpleXAgent.channel_system_prompt


def _resp_of(frame: dict[str, Any]) -> dict[str, Any]:
    """Return the response object of a frame, unwrapping Right/Left envelopes.

    Newer simplex-chat versions wrap the response as ``{"Right": {...}}``
    (or ``{"Left": {...}}`` for errors); older versions send it directly.

    Args:
        frame: Decoded JSON frame from the CLI.

    Returns:
        The inner response dict (possibly empty).
    """
    resp = frame.get("resp")
    if not isinstance(resp, dict):
        return {}
    for envelope in ("Right", "Left"):
        inner = resp.get(envelope)
        if isinstance(inner, dict):
            return inner
    return resp


def _failed(frame: dict[str, Any]) -> bool:
    """Return whether *frame* answers a command with the CLI's command error."""
    return "chatCmdError" in str(_resp_of(frame).get("type", ""))


def _find_address(obj: Any) -> str:
    """Recursively find a SimpleX contact address string in a response.

    Looks for the ``connReqContact`` / ``connLinkContact`` keys that
    address-related responses carry at varying nesting depths.

    Args:
        obj: Response fragment (dict, list, or scalar).

    Returns:
        The first address string found, or ``""``.
    """
    if isinstance(obj, str):
        return ""
    if isinstance(obj, dict):
        for key in ("connReqContact", "connLinkContact"):
            value = obj.get(key)
            if isinstance(value, str) and value:
                return value
        for value in obj.values():
            found = _find_address(value)
            if found:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = _find_address(value)
            if found:
                return found
    return ""


def _keep(messages: list[dict[str, Any]], sign_in: str | None) -> None:
    """Add received messages to the account's inbox file, for a poll to take.

    The CLI pushes a message once, and a gateway tick polls once and
    exits: what that poll does not return waits in the file for the poll
    of a later tick's backend.  Nothing is kept once the configuration
    was cleared or names another CLI than the one that sent them.  At
    the cap the messages of chats no gateway watches go first
    (:func:`.trim_inbox`).

    Args:
        messages: Normalized messages, oldest first (may be empty).
        sign_in: The :func:`.sign_in_id` of the configuration that named
            the CLI that sent them.
    """
    if not messages:
        return
    try:
        with suppress(AccountDeletedError), account_inbox(_config, sign_in) as inbox:
            inbox += messages
            trim_inbox(_config, inbox, _MAX_KEPT, methodcaller("get", "channel_id"))
    except OSError:  # the outcome of the command that read them stands
        logger.warning("Could not keep %d SimpleX message(s)", len(messages), exc_info=True)


def _shut_down(ws: Any) -> None:
    """Shut down the socket of *ws*, which ends a write blocked on it.

    On Windows the socket is closed as well: Winsock's ``shutdown`` ends
    no call blocked on the socket in another thread, closing it does.
    """
    with suppress(OSError):  # the socket was closed already
        ws.socket.shutdown(socket.SHUT_RDWR)
        if sys.platform == "win32":  # pragma: no cover — Windows-only branch
            ws.socket.close()


def _with_group_id(msg: dict[str, Any]) -> dict[str, Any]:
    """Return *msg* with the ``#`` group id, for a group message kept without it."""
    channel = str(msg.get("channel_id", ""))
    if msg.get("direction") != "groupRcv" or channel.startswith("#"):
        return msg
    return {**msg, "channel_id": f"#{channel}"}


def _close_quietly(ws: Any) -> None:
    """Close the WebSocket *ws*, logging a failure instead of raising it."""
    try:
        ws.close()
    except Exception:
        logger.debug("SimpleX close failed", exc_info=True)


class SimpleXChannelBackend(InboxBackend):
    """Channel backend for the simplex-chat CLI WebSocket API.

    Maintains a single synchronous WebSocket connection and a monotonically
    increasing ``corrId`` counter for command/response matching.  The
    normalized inbound messages of unsolicited ``newChatItems`` events are
    kept in the account's inbox file (:func:`_keep`) until a poll takes them.
    """

    _inbox_config = _config
    _inbox_chat_key = "channel_id"
    _inbox_keeps_other_chats = True

    def __init__(self) -> None:
        self._ws_url: str = ""
        self._ws: Any = None
        # Closes ``_ws`` when called, or when the backend is collected.
        self._closer: Any = None
        self._corr_id: int = 0
        # Held to open the socket, for every send and receive on it, to
        # close it and to change the endpoint: one command at a time.
        self._io_lock = threading.Lock()
        self._connection_info: str = ""

    def connect(self) -> bool:
        """Load SimpleX config and open the WebSocket connection."""
        with sign_in_change(_config):  # the id and the config of one sign-in
            sign_in = sign_in_id(_config)
            cfg = _config.load()
        if not cfg:  # pragma: no branch
            self._connection_info = "No SimpleX Chat config found."
            return False
        self._use_endpoint(cfg["ws_url"], sign_in)
        try:
            with self._io_lock:
                self._socket()
            return True
        except Exception as e:
            self._connection_info = f"SimpleX connect failed: {e}"
            logger.warning("Could not connect to simplex-chat: %s", e)
            return False

    def _use_endpoint(self, ws_url: str, sign_in: str) -> None:
        """Make *ws_url* the CLI to talk to, closing a socket open to another one.

        Args:
            ws_url: WebSocket URL of the simplex-chat CLI ("" for none).
            sign_in: The :func:`.sign_in_id` of the configuration that names it.
        """
        with self._io_lock:
            if ws_url != self._ws_url:
                self._close()
                self._ws_url = ws_url
            self._sign_in = sign_in

    def _socket(self) -> Any:
        """Return the WebSocket, opening it first when needed; ``_io_lock`` is held.

        Raises:
            RuntimeError: If no ws_url is configured.
            Exception: If the connection fails.
        """
        if self._ws is None:
            if not self._ws_url:
                raise RuntimeError("SimpleX Chat not configured (no ws_url).")
            self._ws = ws_connect(self._ws_url, open_timeout=10)
            # A toolset is dropped without a disconnect: the socket and its
            # threads go with the backend.
            self._closer = weakref.finalize(self, _close_quietly, self._ws)
            self._connection_info = f"Connected to simplex-chat at {self._ws_url}"
        return self._ws

    def _close(self) -> None:
        """Close the WebSocket if one is open; ``_io_lock`` is held."""
        if self._ws is not None:
            self._closer()
            self._ws = None

    def _received(self, frame: dict[str, Any]) -> list[dict[str, Any]]:
        """Return the normalized inbound messages of an unsolicited event frame.

        Only ``newChatItems`` events with received-direction chat items
        (``directRcv`` / ``groupRcv``) carry any.

        Args:
            frame: Decoded JSON frame without a matching ``corrId``.
        """
        resp = _resp_of(frame)
        if resp.get("type") != "newChatItems":
            return []
        entries = [e for e in resp.get("chatItems", []) if isinstance(e, dict)]
        messages = [self._normalize_chat_item(entry) for entry in entries]
        return [msg for msg in messages if msg is not None]

    def _normalize_chat_item(self, entry: dict[str, Any]) -> dict[str, Any] | None:
        """Normalize one ``newChatItems`` entry into a message dict.

        Args:
            entry: One element of the event's ``chatItems`` list, with
                ``chatInfo`` and ``chatItem`` keys.

        Returns:
            Dict with ``ts``, ``user``, ``text``, ``channel_id``,
            ``thread_ts`` and ``direction`` keys, or ``None`` for
            non-received directions or malformed entries.
        """
        chat_item = entry.get("chatItem") or {}
        chat_dir = chat_item.get("chatDir") or {}
        direction = str(chat_dir.get("type", ""))
        if direction not in ("directRcv", "groupRcv"):
            return None
        chat_info = entry.get("chatInfo") or {}
        if direction == "groupRcv":
            group = str((chat_info.get("groupInfo") or {}).get("localDisplayName", ""))
            channel = f"#{group}"
            user = str((chat_dir.get("groupMember") or {}).get("localDisplayName", ""))
        else:
            channel = str((chat_info.get("contact") or {}).get("localDisplayName", ""))
            user = channel
        meta = chat_item.get("meta") or {}
        content = chat_item.get("content") or {}
        text = str((content.get("msgContent") or {}).get("text", ""))
        return {
            "ts": str(meta.get("itemTs") or time.time()),
            "user": user,
            "username": user,
            "text": text,
            "channel_id": channel,
            "thread_ts": str(meta.get("itemId", "")),
            "direction": direction,
        }

    def _send_cmd(self, cmd: str, timeout: float = _COMMAND_TIMEOUT) -> dict[str, Any]:
        """Send a command frame and wait for its correlated response.

        The socket is opened first when needed, and stays this command's
        for the whole exchange.  The messages of unsolicited event frames
        received while waiting are kept (:func:`_keep`).

        Args:
            cmd: simplex-chat command string (e.g. ``"/contacts"``).
            timeout: Seconds to wait for the matching response.

        Returns:
            The full response frame.

        Raises:
            RuntimeError: If no ws_url is configured, the connection drops
                (a write the CLI does not take within *timeout* drops it),
                or the response does not arrive within *timeout*.
            Exception: If the connection cannot be opened.
        """
        received: list[dict[str, Any]] = []
        with self._io_lock:
            ws = self._socket()
            self._corr_id += 1
            corr_id = str(self._corr_id)
            deadline = time.monotonic() + timeout
            # A write the CLI does not take by the deadline is ended by
            # shutting the socket down: websockets then closes the connection.
            guard = threading.Timer(timeout, _shut_down, args=(ws,))
            guard.start()
            try:
                try:
                    ws.send(json.dumps({"corrId": corr_id, "cmd": cmd}))
                finally:
                    guard.cancel()
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RuntimeError(f"SimpleX response timeout for command: {cmd!r}")
                    frame = self._decode_frame(ws.recv(timeout=remaining))
                    if frame is None:
                        continue
                    if str(frame.get("corrId", "")) == corr_id:
                        return frame
                    received += self._received(frame)
            except TimeoutError:
                raise RuntimeError(f"SimpleX response timeout for command: {cmd!r}") from None
            except ConnectionClosed as e:
                self._close()
                raise RuntimeError(f"SimpleX connection closed: {e}") from e
            finally:
                _keep(received, self._sign_in)

    def _pump_events(self) -> None:
        """Keep the messages of the event frames that wait on the open socket.

        Reading ends at the first read that stays idle for
        ``_PUMP_TIMEOUT`` seconds, and in any case after ``_PUMP_FRAMES``
        frames (whatever they hold) or ``_PUMP_SECONDS`` seconds.
        """
        received: list[dict[str, Any]] = []
        with self._io_lock:
            ws = self._ws
            if ws is None:
                return
            deadline = time.monotonic() + _PUMP_SECONDS
            try:
                for _ in range(_PUMP_FRAMES):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    frame = self._decode_frame(ws.recv(timeout=min(_PUMP_TIMEOUT, remaining)))
                    if frame is not None:
                        received += self._received(frame)
            except TimeoutError:
                pass
            except ConnectionClosed:
                self._close()
            finally:
                _keep(received, self._sign_in)

    @staticmethod
    def _decode_frame(raw: str | bytes) -> dict[str, Any] | None:
        """Decode one WebSocket frame into a dict, or ``None`` if malformed.

        Args:
            raw: Raw frame payload.

        Returns:
            Decoded dict, or ``None`` for non-JSON / non-dict payloads.
        """
        try:
            frame = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
        return frame if isinstance(frame, dict) else None

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Pump pending frames, then take up to ``limit`` kept messages.

        Kept messages of other chats than ``channel_id`` (when given)
        stay in the account's inbox for the gateways of those chats, and
        matching ones beyond ``limit`` for the next poll
        (:meth:`.InboxBackend.poll_messages`).

        Args:
            channel_id: Contact display name or ``#`` and a group's
                display name, the chat filter ("" for all).
            oldest: Opaque cursor, returned unchanged.
            limit: Maximum number of messages to return.

        Returns:
            Tuple of (normalized message dicts, unchanged cursor).
        """
        self._pump_events()
        if channel_id.startswith("#"):  # a group message may be kept without the ``#``
            with account_inbox(_config, self._sign_in) as inbox:
                inbox[:] = [_with_group_id(msg) for msg in inbox]
        return super().poll_messages(channel_id, oldest, limit)

    def find_channel(self, name: str) -> str | None:
        """Return the chat id *name* names, ``#`` and the name for a bare group name.

        A bare name that is no contact of the CLI can only name a group
        (chat ids of groups had no ``#`` before).

        Args:
            name: Contact display name, or a group's display name with or
                without ``#``.

        Returns:
            The chat id, or ``None`` if *name* is empty.

        Raises:
            RuntimeError: If the contacts cannot be listed.
        """
        if not name or name.startswith("#"):
            return name or None
        return name if name in self._contact_names() else f"#{name}"

    def _contact_names(self) -> list[str]:
        """Return the display names of the CLI's contacts.

        Raises:
            RuntimeError: If the CLI cannot be asked or answers with an error.
        """
        frame = self._send_cmd("/contacts")
        if _failed(frame):
            raise RuntimeError(f"SimpleX contacts failed: {json.dumps(_resp_of(frame))[:500]}")
        resp = _resp_of(frame)
        return [
            str(c.get("localDisplayName", ""))
            for c in resp.get("contacts", [])
            if isinstance(c, dict)
        ]

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a text message to a contact or group.

        SimpleX chats have no threading, so ``thread_ts`` is ignored.

        Args:
            channel_id: Contact display name, or ``#`` and a group's
                display name.
            text: Message text.
            thread_ts: Ignored.

        Raises:
            RuntimeError: If the CLI reports a command error.
        """
        if channel_id.startswith("#"):
            frame = self._send_cmd(f"#'{channel_id[1:]}' {text}")
        else:
            frame = self._send_cmd(f"@'{channel_id}' {text}")
            if _failed(frame) and channel_id not in self._contact_names():
                # A group's reply recorded before group ids had the ``#``.
                frame = self._send_cmd(f"#'{channel_id}' {text}")
        if _failed(frame):
            raise RuntimeError(f"SimpleX send failed: {json.dumps(_resp_of(frame))[:500]}")

    def is_from_bot(self, msg: dict[str, Any]) -> bool:
        """Return True for sent-direction chat items (the bot's own messages).

        Args:
            msg: Message dict from :meth:`poll_messages`.

        Returns:
            Whether the message direction is a sent direction
            (``directSnd`` / ``groupSnd``).
        """
        return str(msg.get("direction", "")).endswith("Snd")

    def disconnect(self) -> None:
        """Close the WebSocket connection, once the command under way has ended."""
        with self._io_lock:
            self._close()

    def send_simplex_message(self, contact: str, text: str) -> str:
        """Send a text message to a SimpleX contact or group.

        Args:
            contact: Contact display name (e.g. "alice"), or ``#`` and a
                group's display name (e.g. "#team").
            text: Message text.

        Returns:
            JSON string with ok status.
        """
        try:
            self.send_message(contact, text)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_simplex_contacts(self) -> str:
        """List the SimpleX contacts known to the connected CLI profile.

        Returns:
            JSON string with ok status and a list of contact display names.
        """
        try:
            return json.dumps({"ok": True, "contacts": self._contact_names()})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_simplex_address(self) -> str:
        """Create (or fetch the existing) SimpleX contact address.

        Sends ``/address``; when creation fails because an address
        already exists, falls back to ``/show_address``.

        Returns:
            JSON string with ok status and the contact address.
        """
        try:
            frame = self._send_cmd("/address")
            if _failed(frame):
                frame = self._send_cmd("/show_address")
                if _failed(frame):
                    return json.dumps({"ok": False, "error": json.dumps(_resp_of(frame))[:500]})
            address = _find_address(_resp_of(frame))
            if not address:
                return json.dumps({"ok": False, "error": "No address in response."})
            return json.dumps({"ok": True, "address": address})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


class SimpleXAgent(BaseChannelAgent):
    """Channel agent with simplex-chat CLI WebSocket tools."""

    channel_system_prompt = (
        "You are chatting via SimpleX Chat through a local simplex-chat CLI. "
        "Contacts are addressed by display name (alice), groups by # and "
        "display name (#team). Messages are plain text; there is no "
        "threading, no reactions, and no file upload through these tools."
    )

    def __init__(self) -> None:
        super().__init__("SimpleX Agent")
        self._backend = SimpleXChannelBackend()
        self._backend._sign_in = sign_in_id(_config)
        cfg = _config.load()
        if cfg:  # pragma: no branch
            self._backend._ws_url = cfg["ws_url"]

    def _is_authenticated(self) -> bool:
        """Return True if the backend is configured."""
        return bool(self._backend._ws_url)

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_simplex_auth() -> str:
            """Check if SimpleX Chat is configured.

            Returns:
                Configuration status or instructions.
            """
            if not agent._backend._ws_url:  # pragma: no branch
                return (
                    "Not configured for SimpleX Chat. Use authenticate_simplex() to "
                    "configure. Start the simplex-chat CLI with a WebSocket port "
                    "(e.g. `simplex-chat -p 5225`) and pass its URL "
                    "(default ws://127.0.0.1:5225)."
                )
            return json.dumps({"ok": True, "ws_url": agent._backend._ws_url})

        def authenticate_simplex(ws_url: str = _DEFAULT_WS_URL) -> str:
            """Configure the simplex-chat CLI WebSocket URL.

            Args:
                ws_url: WebSocket URL of the running simplex-chat CLI
                    (default "ws://127.0.0.1:5225", from `simplex-chat -p 5225`).

            Returns:
                Configuration result or error message.
            """
            if not ws_url.strip():  # pragma: no branch
                return "ws_url cannot be empty."
            with sign_in_change(_config):  # saved and published as one step
                replace_sign_in(_config, {"ws_url": ws_url.strip()}, "ws_url")
                agent._backend._use_endpoint(ws_url.strip(), sign_in_id(_config))
            return json.dumps({"ok": True, "message": "SimpleX Chat configured."})

        def clear_simplex_auth() -> str:
            """Clear the stored SimpleX Chat configuration.

            Returns:
                Status message.
            """
            with sign_in_change(_config):
                clear_sign_in_files(_config)
                agent._backend._use_endpoint("", sign_in_id(_config))
            return "SimpleX Chat configuration cleared."

        return [check_simplex_auth, authenticate_simplex, clear_simplex_auth]


def _make_backend() -> SimpleXChannelBackend:
    """Create a configured backend for channel poll mode."""
    backend = SimpleXChannelBackend()
    backend._sign_in = sign_in_id(_config)
    cfg = _config.load()
    if not cfg:  # pragma: no branch
        print("Not configured. Run: kiss-simplex -t 'authenticate'")
        sys.exit(1)
    backend._ws_url = cfg["ws_url"]
    return backend


def main() -> None:
    """Run the SimpleXAgent from the command line with chat persistence."""
    channel_main(
        SimpleXAgent,
        "kiss-simplex",
        channel_name="SimpleX Chat",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

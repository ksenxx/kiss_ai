# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Telegram Agent — channel agent with Telegram Bot API tools.

Provides authenticated access to Telegram via a bot token from @BotFather.
Stores the token securely in ``$KISS_HOME/third_party_agents/telegram/config.json`` and
exposes a focused set of Telegram Bot API tools.

Usage::

    agent = TelegramAgent()
    agent.run(prompt_template="Send 'Hello!' to chat_id 123456789")
"""

from __future__ import annotations

import json
import logging
import os
import stat
import sys
import threading
from operator import itemgetter
from types import SimpleNamespace
from typing import IO, Any

import requests

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._account_inbox import (
    account_inbox,
    clear_sign_in_files,
    drop_account_inbox,
    replace_sign_in,
    sign_in_change,
    sign_in_id,
    trim_inbox,
)
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
    config_file_lock,
    dump_bounded,
    write_private_file,
)
from kiss.core import guest
from kiss.core.brand import HOME_DIR
from kiss.core.browser_handoff import portal_handoff
from kiss.core.config import kiss_home

_TELEGRAM_DIR = kiss_home() / "third_party_agents" / "telegram"
_config = ChannelConfig(_TELEGRAM_DIR, ("bot_token",))


def _open_for_user(path: str, flags: int) -> int:
    """Open a local file the agent names to send: the ``opener`` of an upload's source.

    ``os.open`` for the owner; a guest's file (:mod:`kiss.core.guest`) is
    one the guest may read.  The open does not wait: a FIFO at *path*
    opens at once or not at all, so it never holds the tool's thread.
    """
    return guest.open_file(path, flags | getattr(os, "O_NONBLOCK", 0), "")


def _open_upload(path: str) -> IO[bytes]:
    """Open the regular file *path* for sending (:func:`_open_for_user`).

    Raises:
        OSError: When it cannot be opened, or is no regular file (a FIFO, a device).
    """
    file = open(path, "rb", opener=_open_for_user)
    if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
        file.close()
        raise OSError(f"not a regular file: {path}")
    return file


logger = logging.getLogger(__name__)

_DEFAULT_API_BASE = "https://api.telegram.org"

# Most messages kept for the gateways of other chats (:func:`.trim_inbox`).
_MAX_PARKED = 1000


def _parked_id(message: dict[str, Any]) -> int:
    """Return the update id of a message kept in the account's inbox (-1 when it has none)."""
    update_id = message.get("update_id")
    return update_id if isinstance(update_id, int) else -1


def _parked_chat(message: dict[str, Any]) -> Any:
    """Return the chat of a message kept in the account's inbox."""
    return message.get("chat_id")


def _exchange_parked(
    chat_id: str, offset: int, foreign: list[dict[str, Any]], sign_in: str | None
) -> list[dict[str, Any]]:
    """Keep *foreign* for the gateways of their chats and return what is kept for *chat_id*.

    A bot has one stream of updates, and asking for it with an offset
    drops every earlier update for good.  A gateway that watches one
    chat therefore keeps the messages of the other chats in the
    account's inbox (:func:`.account_inbox`), each once, before its
    cursor moves past them.  A kept message stays until the gateway of
    its chat asks with an offset above it, which is the cursor that
    gateway stores once it has handled the message; at the cap the
    messages of chats no gateway watches go first (:func:`.trim_inbox`).

    Args:
        chat_id: The chat the polling gateway watches.
        offset: The first update id that gateway has not handled.
        foreign: The messages of other chats this poll fetched, each
            with its ``update_id``.
        sign_in: The :func:`.sign_in_id` the polling backend was wired
            under: the inbox of a bot that replaced its bot is neither
            read nor changed (``AccountDeletedError``).

    Returns:
        The kept messages of *chat_id* from *offset* on.
    """
    with account_inbox(_config, sign_in) as inbox:
        inbox[:] = [m for m in inbox if _parked_chat(m) != chat_id or _parked_id(m) >= offset]
        kept = {_parked_id(m) for m in inbox}
        mine = [m for m in inbox if _parked_chat(m) == chat_id]
        inbox += [m for m in foreign if m["update_id"] not in kept]
        trim_inbox(_config, inbox, _MAX_PARKED, _parked_chat)
    return mine


class TelegramSea(ChannelSea):
    """The ``/telegram`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/telegram help``."""
        return (
            "Channel agent for Telegram that uses a @BotFather bot token (stored under "
            f"~/{HOME_DIR}/third_party_agents/telegram) to send, edit, "
            "forward, pin and delete messages, "
            "photos, documents and polls, read updates and inspect or moderate chat members "
            "through the Bot API; use `run_agent(agent=\"telegram\", task=...)` or the "
            "`kiss-telegram` CLI."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Telegram channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + TelegramAgent()._get_tools()


def _raw_config() -> dict[str, Any]:
    """Return the legacy config parsed WITHOUT type coercion.

    ``ChannelConfig.load_metadata`` stringifies every value, which would
    turn a JSON boolean ``true`` into the credential string ``"True"``;
    migration must see the real JSON types so a malformed config is
    rejected, not coerced.

    Returns:
        The parsed config dict, or ``{}`` when missing or not an object.
    """
    try:
        data = json.loads(_config.path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _scrub_config_token(expected: str | None = None) -> None:
    """Remove a vault-migrated ``bot_token`` from config.json.

    Finishes the Muse migration automatically: any non-secret settings
    survive and the file is deleted when nothing but the token was
    stored (the usual case — Telegram's config holds only the token).

    The whole read-compare-replace cycle runs under
    :func:`config_file_lock`, which every config writer shares, so it
    is a true compare-and-swap: a newer token a concurrent writer
    lands either arrives before the read (the comparison sees it and
    the scrub backs off) or after the replacement (it survives), never
    in between.

    Args:
        expected: When given, the exact token that was migrated; the
            key is scrubbed only if the config still holds that value.
            A concurrent writer that replaced it with a NEWER token
            since the migration is left untouched (its value must not
            be deleted — it never made it into the vault).
    """
    with config_file_lock(_config.path):
        try:
            cfg = json.loads(_config.path.read_text())
        except (OSError, ValueError):
            return
        if not isinstance(cfg, dict) or "bot_token" not in cfg:
            return
        if expected is not None and cfg.get("bot_token") != expected:
            return
        kept = {k: str(v) for k, v in cfg.items() if k != "bot_token" and v}
        # Raw primitives: config_file_lock is not reentrant, so the
        # locked save_json_config/clear_json_config must not be used.
        if kept:
            write_private_file(_config.path, json.dumps(kept, indent=2))
        elif _config.path.exists():  # pragma: no branch - read above proved it exists
            _config.path.unlink()


def _ns_message(msg: dict[str, Any] | None) -> Any:
    """Convert a Bot API message dict into an SDK-shaped namespace.

    Args:
        msg: The ``message``/``channel_post`` dict, or None.

    Returns:
        A namespace with ``message_id``/``text``/``chat``/``from_user``
        attributes, or None when *msg* is empty.
    """
    if not msg:
        return None
    sender = msg.get("from")
    return SimpleNamespace(
        message_id=msg.get("message_id"),
        text=msg.get("text"),
        chat=SimpleNamespace(id=(msg.get("chat") or {}).get("id")),
        from_user=SimpleNamespace(id=sender.get("id")) if sender else None,
    )


class _TelegramBot:
    """Synchronous Telegram Bot API adapter speaking raw Bot API JSON.

    Provides the slice of a sync ``Bot`` surface the backend uses
    (``get_me``, ``send_message``, ...) on top of a ``requests``-style
    session, so the agent has no dependency on ``python-telegram-bot``.

    Two transports share this class:

    * Muse mode (no *session* given): the request URL embeds the
      SURROGATE in the token path segment (``/bot<surrogate>/<Method>``)
      and a ``MuseBoundarySession`` carries it to the daemon, which
      splices in the real bot token — a path-kind vault credential —
      just before the send, so this process never holds it.
    * Legacy mode (a plain ``requests.Session``): *token* is the real
      bot token and requests go straight to the Bot API.

    Attributes:
        token: The surrogate (Muse) or real (legacy) bot token;
            ``_bot_token`` reads it for the backend's direct Bot API
            calls (poll/typing), which flow through the same transport.
    """

    def __init__(
        self, backend: TelegramChannelBackend, token: str, session: Any | None = None
    ) -> None:
        self._backend = backend
        self.token = token
        self._muse = session is None
        if session is None:
            from kiss.agents.third_party_agents.muse_auth.client import MuseBoundarySession

            session = MuseBoundarySession("telegram")
        self._session = session

    def _call(
        self,
        api_method: str,
        payload: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> Any:
        """Execute one Bot API method over the configured transport.

        The API base is read from the backend per call, so tests can
        re-point an already-wired backend at an emulator.  The bearer
        header identifying the surrogate is only sent in Muse mode; in
        legacy mode the real token already sits in the URL.

        Args:
            api_method: Bot API method name (e.g. ``"getMe"``).
            payload: JSON payload (or multipart form fields with
                *files*).
            files: Optional ``requests``-style file mapping for uploads.

        Returns:
            The response envelope's ``result`` value.

        Raises:
            RuntimeError: On an error envelope or HTTP error (mirroring
                the SDK, which raises ``TelegramError``); Sentinel
                denials surface here with their grant instructions.
        """
        url = f"{self._backend._api_base}/bot{self.token}/{api_method}"
        headers = {"Authorization": f"Bearer {self.token}"} if self._muse else {}
        if files:
            resp = self._session.request(
                "POST", url, headers=headers, data=payload, files=files, timeout=120
            )
        else:
            resp = self._session.request(
                "POST", url, headers=headers, json=payload or {}, timeout=30
            )
        try:
            data = resp.json() if resp.content else {}
        except ValueError:
            data = {}
        if not (isinstance(data, dict) and data.get("ok")):
            detail = ""
            if isinstance(data, dict):
                error = data.get("error")
                detail = str(
                    data.get("description")
                    or (error.get("message", "") if isinstance(error, dict) else "")
                )
            raise RuntimeError(
                f"Telegram API {api_method} failed: HTTP {resp.status_code} {detail[:300]}"
            )
        return data.get("result")

    def get_me(self) -> Any:
        """Return the bot's own user namespace."""
        user = self._call("getMe") or {}
        return SimpleNamespace(
            id=user.get("id"),
            username=user.get("username"),
            first_name=user.get("first_name"),
        )

    def send_message(
        self, chat_id: Any, text: str, reply_to_message_id: int | None = None
    ) -> Any:
        """Send a text message; returns a namespace with ``message_id``."""
        payload: dict[str, Any] = {"chat_id": chat_id, "text": text}
        if reply_to_message_id is not None:
            payload["reply_to_message_id"] = reply_to_message_id
        result = self._call("sendMessage", payload) or {}
        return SimpleNamespace(message_id=result.get("message_id"))

    def send_photo(self, chat_id: Any, photo: Any, caption: str | None = None) -> Any:
        """Send a photo by URL or open file object."""
        payload: dict[str, Any] = {"chat_id": chat_id}
        if caption:
            payload["caption"] = caption
        if isinstance(photo, str):
            payload["photo"] = photo
            result = self._call("sendPhoto", payload)
        else:
            result = self._call("sendPhoto", payload, files={"photo": photo})
        return SimpleNamespace(message_id=(result or {}).get("message_id"))

    def send_document(self, chat_id: Any, document: Any, caption: str = "") -> Any:
        """Send a document from an open file object."""
        payload: dict[str, Any] = {"chat_id": chat_id}
        if caption:
            payload["caption"] = caption
        result = self._call("sendDocument", payload, files={"document": document})
        return SimpleNamespace(message_id=(result or {}).get("message_id"))

    def edit_message_text(self, chat_id: Any, message_id: int, text: str) -> None:
        """Edit a message's text."""
        self._call(
            "editMessageText", {"chat_id": chat_id, "message_id": message_id, "text": text}
        )

    def delete_message(self, chat_id: Any, message_id: int) -> None:
        """Delete a message."""
        self._call("deleteMessage", {"chat_id": chat_id, "message_id": message_id})

    def pin_chat_message(self, chat_id: Any, message_id: int) -> None:
        """Pin a message."""
        self._call("pinChatMessage", {"chat_id": chat_id, "message_id": message_id})

    def unpin_chat_message(self, chat_id: Any, message_id: int) -> None:
        """Unpin one message."""
        self._call("unpinChatMessage", {"chat_id": chat_id, "message_id": message_id})

    def unpin_all_chat_messages(self, chat_id: Any) -> None:
        """Unpin every message in a chat."""
        self._call("unpinAllChatMessages", {"chat_id": chat_id})

    def get_chat(self, chat_id: Any) -> Any:
        """Return a chat namespace (id, title, type, username, description)."""
        chat = self._call("getChat", {"chat_id": chat_id}) or {}
        return SimpleNamespace(
            id=chat.get("id"),
            title=chat.get("title"),
            type=chat.get("type"),
            username=chat.get("username"),
            description=chat.get("description"),
        )

    def get_chat_member_count(self, chat_id: Any) -> int:
        """Return the number of members in a chat."""
        return int(self._call("getChatMemberCount", {"chat_id": chat_id}) or 0)

    def get_chat_member(self, chat_id: Any, user_id: int) -> Any:
        """Return a chat-member namespace (user, status)."""
        member = self._call("getChatMember", {"chat_id": chat_id, "user_id": user_id}) or {}
        user = member.get("user") or {}
        return SimpleNamespace(
            user=SimpleNamespace(
                id=user.get("id"),
                username=user.get("username"),
                first_name=user.get("first_name"),
            ),
            status=member.get("status"),
        )

    def ban_chat_member(self, chat_id: Any, user_id: int) -> None:
        """Ban a user from a chat."""
        self._call("banChatMember", {"chat_id": chat_id, "user_id": user_id})

    def unban_chat_member(self, chat_id: Any, user_id: int) -> None:
        """Unban a user from a chat."""
        self._call("unbanChatMember", {"chat_id": chat_id, "user_id": user_id})

    def get_updates(
        self, offset: int | None = None, limit: int = 10, timeout: int = 0
    ) -> list[Any]:
        """Return recent updates as SDK-shaped namespaces."""
        payload: dict[str, Any] = {"limit": limit, "timeout": timeout}
        if offset is not None:
            payload["offset"] = offset
        updates = self._call("getUpdates", payload) or []
        return [
            SimpleNamespace(
                update_id=u.get("update_id"),
                message=_ns_message(u.get("message")),
                channel_post=_ns_message(u.get("channel_post")),
            )
            for u in updates
        ]

    def send_poll(
        self, chat_id: Any, question: str, options: list[str], is_anonymous: bool = True
    ) -> Any:
        """Send a poll; returns a namespace with ``message_id``."""
        result = self._call(
            "sendPoll",
            {
                "chat_id": chat_id,
                "question": question,
                "options": options,
                "is_anonymous": is_anonymous,
            },
        ) or {}
        return SimpleNamespace(message_id=result.get("message_id"))

    def forward_message(self, chat_id: Any, from_chat_id: Any, message_id: int) -> Any:
        """Forward a message; returns a namespace with ``message_id``."""
        result = self._call(
            "forwardMessage",
            {"chat_id": chat_id, "from_chat_id": from_chat_id, "message_id": message_id},
        ) or {}
        return SimpleNamespace(message_id=result.get("message_id"))


class TelegramChannelBackend(ToolMethodBackend):
    """Channel backend for Telegram Bot API.

    Uses the sync :class:`_TelegramBot` adapter for most API calls;
    message polling (``poll_messages``) and typing indicators speak the
    Bot API directly over HTTP against ``_api_base`` so they honor
    persisted cursors and remain testable against a local server.
    """

    def __init__(self) -> None:
        self._bot_obj: Any = None
        self._lazy_muse: bool = False
        self._wire_lock = threading.Lock()
        # The highest update id a poll handed on, and the sign-in (:func:`.sign_in_id`) of its bot.
        self._last_update: tuple[str, int] = ("", -1)
        self._connection_info: str = ""
        self._api_base: str = _DEFAULT_API_BASE
        self._http: Any = requests
        self._muse: bool = False
        # The id of the sign-in the bot was wired under (:func:`.sign_in_id`); None: bound to none.
        self._sign_in: str | None = None

    def _wire_deferred(self) -> None:
        """Run the Muse wiring :class:`TelegramAgent` deferred, once, before the first request.

        The agent sets ``_lazy_muse`` instead of wiring at construction,
        so building it for its tool list (``sea lint``, ``sea docs``,
        run start) touches no daemon.  Concurrent first requests wait on
        the lock and share the one surrogate; :meth:`_wire_muse`
        publishes ``_bot`` last, so a request that sees it set sees the
        boundary transport too.  Direct Bot API calls (poll, typing)
        call this before touching ``_http``.

        Raises:
            MuseAuthError: When no Telegram credential can be wired, so
                no request leaves on the direct transport without one.
        """
        if self._bot_obj is not None or not self._lazy_muse:
            return
        with self._wire_lock:
            if self._bot_obj is None and not self._wire_muse():
                from kiss.agents.third_party_agents.muse_auth.client import MuseAuthError

                raise MuseAuthError(self._connection_info)

    @property
    def _bot(self) -> Any:
        """The Bot API adapter (wired on first use when deferred)."""
        self._wire_deferred()
        return self._bot_obj

    @_bot.setter
    def _bot(self, bot: Any) -> None:
        self._bot_obj = bot

    def _request_headers(self) -> dict[str, str]:
        """Return headers for direct Bot API calls (poll/typing).

        In Muse mode the surrogate bearer identifies the request at the
        daemon, which swaps the URL's ``/bot<surrogate>/`` path segment
        for the real token at the boundary; legacy mode needs no
        headers because the real token is already in the URL.

        Returns:
            Header dict for :attr:`_http` requests.
        """
        if self._muse:
            return {"Authorization": f"Bearer {self._bot_token()}"}
        return {}

    def _wire_muse(self) -> bool:
        """Run :meth:`_wire_muse_locked` under :func:`.sign_in_change`.

        A clear holds that lock too, so a legacy token it removes is
        never migrated into the vault after the clear emptied it.

        Returns:
            True when the backend holds a surrogate-backed adapter.
        """
        with sign_in_change(_config):
            return self._wire_muse_locked()

    def _wire_muse_locked(self) -> bool:
        """Acquire a Telegram surrogate and wire the boundary transport; call under the lock.

        On the FIRST migration (the vault holds no ``telegram``
        credential yet) a ``bot_token`` in the legacy config seeds the
        vault as a path-kind credential and is scrubbed from
        ``config.json`` afterwards.  Once the vault holds a credential
        it is authoritative: a bare config token is NOT auto-applied,
        because an unvalidated config value (a typo, a bad rotation
        done while Muse was off) must never clobber a working vault
        credential — rotations go through ``authenticate_telegram``,
        which validates the candidate before replacing anything.  No
        network round trip happens here.

        Returns:
            True when the backend holds a surrogate-backed adapter.
        """
        from kiss.agents.third_party_agents.muse_auth.client import (
            MuseBoundarySession,
            mint_surrogate,
            store_credentials,
        )

        migrated = False
        sign_in = sign_in_id(_config)  # read first: a later replacement makes it stale
        token = _raw_config().get("bot_token")
        if isinstance(token, str) and token:
            # Store-if-absent is ATOMIC in the daemon: a config token
            # seeds the vault only when it holds no credential yet, and
            # a concurrent authoritative writer can never be clobbered
            # by this stale config candidate.  A non-string/malformed
            # token is refused by store_credentials (path-splice
            # validation) before anything is enrolled or scrubbed.
            migrated = store_credentials(
                "telegram", {"kind": "path", "token": token}, [], only_if_absent=True
            )
        handle = mint_surrogate("telegram")
        if handle is None:
            self._connection_info = "No Telegram credential in the Muse vault or config."
            return False
        if migrated and isinstance(token, str):
            # Compare-and-scrub: only remove the token we actually
            # migrated, so a newer token a concurrent writer placed in
            # config between the store and here is not deleted.
            _scrub_config_token(expected=token)
        self._http = MuseBoundarySession("telegram")
        self._muse = True
        self._sign_in = sign_in
        # Published last (see ``_wire_deferred``).
        self._bot = _TelegramBot(self, handle.token)
        return True

    def _bot_token(self) -> str:
        """Return the bot token from the live Bot or the stored config.

        Returns:
            The bot token string, or ``""`` when neither the connected
            ``Bot`` instance nor the persisted config provides one.
        """
        token = str(getattr(self._bot, "token", "") or "")
        if token:
            return token
        cfg = _config.load()
        return cfg["bot_token"] if cfg else ""

    def _wire_legacy(self) -> bool:
        """Build the bot from the stored token and record its sign-in id, as one step.

        A replacement writes the new sign-in id before the new token,
        and ids are never reused, so the id read again after the token
        is the one read before it only when both belong to one sign-in;
        otherwise the pair is read again.  The new bot's token thus never
        goes with the earlier sign-in id, whose cursor :meth:`poll_messages`
        would then send to the new bot.  Nothing is written (no lock file):
        an account deleted meanwhile stays deleted.

        Returns:
            True when a token is stored.
        """
        sign_in = sign_in_id(_config)
        while True:
            cfg = _config.load()
            again = sign_in_id(_config)
            if again == sign_in:
                break
            sign_in = again
        self._sign_in = sign_in
        if cfg:
            self._bot = _TelegramBot(self, cfg["bot_token"], requests.Session())
        return cfg is not None

    def connect(self) -> bool:
        """Authenticate with Telegram using the stored bot token."""
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled
        from kiss.agents.third_party_agents.muse_auth.client import MuseAuthError

        if muse_auth_enabled():
            # Vault-first surrogate wiring; the getMe validation below
            # runs through the daemon boundary (audited).  A malformed
            # legacy-config token makes the daemon refuse enrollment
            # (MuseAuthError); fail closed with a bool like the legacy
            # path rather than letting it escape this documented -> bool
            # method.
            try:
                if not self._wire_muse():
                    return False
            except MuseAuthError as e:
                self._connection_info = f"Telegram auth failed: {e}"
                return False
            try:
                me = self._bot.get_me()
                self._connection_info = f"Authenticated as @{me.username}"
                return True
            except Exception as e:
                self._connection_info = f"Telegram auth failed: {e}"
                return False
        if not self._wire_legacy():  # pragma: no branch
            self._connection_info = "No Telegram token found."
            return False
        try:
            me = self._bot.get_me()
            self._connection_info = f"Authenticated as @{me.username}"
            return True
        except Exception as e:
            self._connection_info = f"Telegram auth failed: {e}"
            return False

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Poll for new Telegram updates via the Bot API ``getUpdates`` method.

        Cursor contract (Telegram offset-confirmation convention):

        - ``oldest`` is the persisted cursor from the previous poll.  When it
          is a digit-string greater than ``0`` it is sent as the
          ``getUpdates`` ``offset``, telling Telegram to confirm (drop) every
          update with ``update_id < offset`` and return only newer ones.
          When ``oldest`` is ``"0"``, empty, or non-numeric, the legacy
          process-local behavior applies: the offset is one more than the
          update id of ``_last_update`` when a previous in-process poll saw
          updates, or omitted entirely on a fresh backend.
        - The process-local ``_last_update`` keeps working for the
          interactive tools path; when both a numeric ``oldest`` and a
          process-local offset are available, the **maximum** of the two is
          used so polling is monotonic and never re-fetches updates either
          source has already confirmed.
        - The returned ``new_cursor`` is ``str(highest update_id processed
          + 1)`` — suitable for persisting verbatim and passing back as
          ``oldest`` on the next poll — or the passed-in ``oldest``
          unchanged when no updates arrived.
        - Update ids count per bot, so an offset is the bot's: once its
          sign-in was replaced (:func:`.sign_in_id` is no longer ``""``)
          the cursor names it, ``"<offset>@<sign-in id>"``.  A cursor or
          a process-local offset of another sign-in is not sent: the
          new bot is asked with no offset, so Telegram serves its
          updates from the first it holds instead of dropping those
          below the earlier bot's offset.
        - With a ``channel_id`` the messages of other chats are kept for
          the gateways of those chats, and the ones other gateways kept
          for this chat are returned with the fetched ones
          (:func:`_exchange_parked`).  While Telegram may hold more
          updates than this poll fetched, kept messages above the
          fetched ones wait, so the cursor never passes an unfetched
          update.

        Never raises: any transport, HTTP, or parse failure returns
        ``([], oldest)`` so a failed poll can never break a channel tick.

        Args:
            channel_id: Chat ID to filter messages to; empty for all chats.
            oldest: Cursor from the previous poll (see contract above).
            limit: Maximum number of updates to fetch (Telegram cap: 100).

        Returns:
            Tuple of (list of normalized message dicts with ``ts``,
            ``date``, ``user``, ``text``, ``message_id``, and ``chat_id``
            keys, new cursor string).
        """
        try:
            self._wire_deferred()
            sign_in = self._sign_in or ""
            last_sign_in, last_id = self._last_update
            if last_sign_in != sign_in:  # seen of another bot
                last_id = -1
            legacy = last_id + 1 if last_id >= 0 else None
            at, _, of_sign_in = oldest.partition("@")
            mine_cursor = of_sign_in == sign_in and at.isdigit() and int(at) > 0
            requested = int(at) if mine_cursor else None
            candidates = [c for c in (legacy, requested) if c is not None]
            payload: dict[str, Any] = {"timeout": 0, "limit": min(limit, 100)}
            offset = max(candidates, default=0)
            if candidates:
                payload["offset"] = offset
            response = self._http.post(
                f"{self._api_base}/bot{self._bot_token()}/getUpdates",
                headers=self._request_headers(),
                json=payload,
                timeout=30,
            )
            data = response.json()
            if not data.get("ok"):
                return [], oldest
            updates = data.get("result", [])
            messages: list[dict[str, Any]] = []
            foreign: list[dict[str, Any]] = []
            highest = -1
            for update in updates:
                update_id = int(update["update_id"])
                highest = max(highest, update_id)
                msg = update.get("message") or update.get("channel_post")
                if msg and msg.get("text"):
                    chat_id = str(msg["chat"]["id"])
                    mine = not channel_id or chat_id == channel_id
                    (messages if mine else foreign).append(
                        {
                            "ts": str(msg["message_id"]),
                            "date": str(float(msg["date"])) if msg.get("date") else "",
                            "user": str(msg["from"]["id"]) if msg.get("from") else "",
                            "text": msg["text"],
                            "message_id": str(msg["message_id"]),
                            "chat_id": chat_id,
                            "update_id": update_id,
                        }
                    )
            if channel_id:
                fetched = {m["update_id"] for m in messages}
                more_pending = len(updates) >= payload["limit"]
                messages += [
                    m
                    for m in _exchange_parked(channel_id, offset, foreign, self._sign_in)
                    if m["update_id"] not in fetched
                    and not (more_pending and m["update_id"] > highest)
                ]
                messages.sort(key=itemgetter("update_id"))
                if 0 < limit < len(messages):
                    # The oldest are handed on and the cursor stops behind them: the
                    # rest stay kept, or are fetched again, for the next poll.
                    del messages[limit:]
                    highest = messages[-1]["update_id"]
            for message in messages:
                highest = max(highest, message.pop("update_id"))
            # Only now, with the whole batch read: a failed poll confirms nothing.
            self._last_update = (sign_in, max(last_id, highest))
            if highest < 0:
                return messages, oldest
            return messages, f"{highest + 1}@{sign_in}" if sign_in else str(highest + 1)
        except Exception:
            return [], oldest

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a Telegram message."""
        assert self._bot is not None
        kwargs: dict[str, Any] = {"chat_id": int(channel_id), "text": text}
        if thread_ts:  # pragma: no branch
            kwargs["reply_to_message_id"] = int(thread_ts)
        self._bot.send_message(**kwargs)

    def send_typing(self, channel_id: str, thread_ts: str = "") -> None:
        """Show a "typing…" indicator in a Telegram chat (best-effort).

        POSTs the Bot API ``sendChatAction`` method with
        ``action="typing"``, which displays "bot is typing…" for a few
        seconds or until the next message is sent.  Any failure — a
        missing token, a non-2xx response, or an unreachable server —
        is swallowed so a failed indicator can never break message
        handling.

        Args:
            channel_id: Chat ID (integer as string) or @username.
            thread_ts: Reply-target message ID, accepted for interface
                parity with :meth:`send_message`.  Ignored here because
                :meth:`send_message` threads via ``reply_to_message_id``
                (a plain reply inside *channel_id*, not a forum topic),
                and ``sendChatAction`` has no reply-target parameter,
                so the indicator belongs to the whole chat.
        """
        del thread_ts
        try:
            self._wire_deferred()
            token = self._bot_token()
            if not token:
                return
            cid: Any = int(channel_id) if channel_id.lstrip("-").isdigit() else channel_id
            self._http.post(
                f"{self._api_base}/bot{token}/sendChatAction",
                headers=self._request_headers(),
                json={"chat_id": cid, "action": "typing"},
                timeout=30,
            )
        except Exception:
            pass

    def send_text(self, chat_id: str, text: str, reply_to_message_id: str = "") -> str:
        """Send a text message to a Telegram chat.

        Args:
            chat_id: Chat ID (integer as string) or @username.
            text: Message text (supports Markdown).
            reply_to_message_id: Optional message ID to reply to.

        Returns:
            JSON string with ok status and message_id.
        """
        assert self._bot is not None
        try:
            cid: Any = int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id
            kwargs: dict[str, Any] = {"chat_id": cid, "text": text}
            if reply_to_message_id:  # pragma: no branch
                kwargs["reply_to_message_id"] = int(reply_to_message_id)
            msg = self._bot.send_message(**kwargs)
            return json.dumps({"ok": True, "message_id": msg.message_id})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def send_photo(self, chat_id: str, photo_url_or_path: str, caption: str = "") -> str:
        """Send a photo to a Telegram chat.

        Args:
            chat_id: Chat ID or @username.
            photo_url_or_path: URL or local file path of the photo (for
                a guest of the machine, the absolute path of a file the
                guest may read).
            caption: Optional caption text.

        Returns:
            JSON string with ok status and message_id.
        """
        assert self._bot is not None
        try:
            kwargs: dict[str, Any] = {
                "chat_id": int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id,
            }
            if photo_url_or_path.startswith("http"):  # pragma: no branch
                kwargs["photo"] = photo_url_or_path
                if caption:  # pragma: no branch
                    kwargs["caption"] = caption
                msg = self._bot.send_photo(**kwargs)
            else:
                with _open_upload(photo_url_or_path) as f:
                    kwargs["photo"] = f
                    if caption:  # pragma: no branch
                        kwargs["caption"] = caption
                    msg = self._bot.send_photo(**kwargs)
            return json.dumps({"ok": True, "message_id": msg.message_id})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def send_document(self, chat_id: str, document_path: str, caption: str = "") -> str:
        """Send a document/file to a Telegram chat.

        Args:
            chat_id: Chat ID or @username.
            document_path: Local file path to send (for a guest of the
                machine, the absolute path of a file the guest may read).
            caption: Optional caption text.

        Returns:
            JSON string with ok status and message_id.
        """
        assert self._bot is not None
        try:
            cid: Any = int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id
            with _open_upload(document_path) as f:
                msg = self._bot.send_document(chat_id=cid, document=f, caption=caption)
            return json.dumps({"ok": True, "message_id": msg.message_id})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def edit_message_text(self, chat_id: str, message_id: str, text: str) -> str:
        """Edit an existing message text.

        Args:
            chat_id: Chat ID where the message is.
            message_id: ID of the message to edit.
            text: New message text.

        Returns:
            JSON string with ok status.
        """
        assert self._bot is not None
        try:
            cid: Any = int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id
            self._bot.edit_message_text(chat_id=cid, message_id=int(message_id), text=text)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def delete_message(self, chat_id: str, message_id: str) -> str:
        """Delete a message.

        Args:
            chat_id: Chat ID where the message is.
            message_id: ID of the message to delete.

        Returns:
            JSON string with ok status.
        """
        assert self._bot is not None
        try:
            cid: Any = int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id
            self._bot.delete_message(chat_id=cid, message_id=int(message_id))
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def pin_message(self, chat_id: str, message_id: str) -> str:
        """Pin a message in a chat.

        Args:
            chat_id: Chat ID.
            message_id: ID of the message to pin.

        Returns:
            JSON string with ok status.
        """
        assert self._bot is not None
        try:
            cid: Any = int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id
            self._bot.pin_chat_message(chat_id=cid, message_id=int(message_id))
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def unpin_message(self, chat_id: str, message_id: str = "") -> str:
        """Unpin a message (or all messages) in a chat.

        Args:
            chat_id: Chat ID.
            message_id: ID of specific message to unpin. If empty, unpins all.

        Returns:
            JSON string with ok status.
        """
        assert self._bot is not None
        try:
            cid: Any = int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id
            if message_id:  # pragma: no branch
                self._bot.unpin_chat_message(chat_id=cid, message_id=int(message_id))
            else:
                self._bot.unpin_all_chat_messages(chat_id=cid)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_chat(self, chat_id: str) -> str:
        """Get information about a chat.

        Args:
            chat_id: Chat ID or @username.

        Returns:
            JSON string with chat info (id, title, type, members_count).
        """
        assert self._bot is not None
        try:
            cid: Any = int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id
            chat = self._bot.get_chat(chat_id=cid)
            return json.dumps(
                {
                    "ok": True,
                    "id": chat.id,
                    "title": chat.title or "",
                    "type": chat.type,
                    "username": chat.username or "",
                    "description": chat.description or "",
                },
                indent=2,
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_chat_members_count(self, chat_id: str) -> str:
        """Get the number of members in a chat.

        Args:
            chat_id: Chat ID or @username.

        Returns:
            JSON string with member count.
        """
        assert self._bot is not None
        try:
            cid: Any = int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id
            count = self._bot.get_chat_member_count(chat_id=cid)
            return json.dumps({"ok": True, "count": count})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_chat_member(self, chat_id: str, user_id: str) -> str:
        """Get information about a chat member.

        Args:
            chat_id: Chat ID.
            user_id: User ID.

        Returns:
            JSON string with member info (user, status).
        """
        assert self._bot is not None
        try:
            cid: Any = int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id
            member = self._bot.get_chat_member(chat_id=cid, user_id=int(user_id))
            user = member.user
            return json.dumps(
                {
                    "ok": True,
                    "user_id": user.id,
                    "username": user.username or "",
                    "first_name": user.first_name or "",
                    "status": member.status,
                }
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def ban_chat_member(self, chat_id: str, user_id: str) -> str:
        """Ban a user from a chat.

        Args:
            chat_id: Chat ID.
            user_id: User ID to ban.

        Returns:
            JSON string with ok status.
        """
        assert self._bot is not None
        try:
            cid: Any = int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id
            self._bot.ban_chat_member(chat_id=cid, user_id=int(user_id))
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def unban_chat_member(self, chat_id: str, user_id: str) -> str:
        """Unban a user from a chat.

        Args:
            chat_id: Chat ID.
            user_id: User ID to unban.

        Returns:
            JSON string with ok status.
        """
        assert self._bot is not None
        try:
            cid: Any = int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id
            self._bot.unban_chat_member(chat_id=cid, user_id=int(user_id))
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_updates(self, offset: str = "", limit: int = 10) -> str:
        """Get recent updates (messages) from the bot.

        Args:
            offset: Update ID offset for pagination.
            limit: Maximum number of updates to return (1-100).

        Returns:
            JSON string with list of update objects.
        """
        assert self._bot is not None
        try:
            kwargs: dict[str, Any] = {"limit": min(limit, 100), "timeout": 0}
            if offset:  # pragma: no branch
                kwargs["offset"] = int(offset)
            updates = self._bot.get_updates(**kwargs)
            results = []
            for u in updates:  # pragma: no branch
                msg = u.message or u.channel_post
                results.append(
                    {
                        "update_id": u.update_id,
                        "chat_id": str(msg.chat.id) if msg else "",
                        "user_id": str(msg.from_user.id) if msg and msg.from_user else "",
                        "text": msg.text or "" if msg else "",
                        "message_id": str(msg.message_id) if msg else "",
                    }
                )
            return dump_bounded({"ok": True, "updates": results})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def send_poll(
        self,
        chat_id: str,
        question: str,
        options_json: str,
        is_anonymous: bool = True,
    ) -> str:
        """Send a poll to a chat.

        Args:
            chat_id: Chat ID.
            question: Poll question.
            options_json: JSON array of option strings (2-10 options).
            is_anonymous: Whether the poll is anonymous. Default: True.

        Returns:
            JSON string with ok status and message_id.
        """
        assert self._bot is not None
        try:
            cid: Any = int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id
            options = json.loads(options_json)
            msg = self._bot.send_poll(
                chat_id=cid, question=question, options=options, is_anonymous=is_anonymous
            )
            return json.dumps({"ok": True, "message_id": msg.message_id})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def forward_message(self, chat_id: str, from_chat_id: str, message_id: str) -> str:
        """Forward a message to another chat.

        Args:
            chat_id: Target chat ID.
            from_chat_id: Source chat ID.
            message_id: ID of the message to forward.

        Returns:
            JSON string with ok status and message_id.
        """
        assert self._bot is not None
        try:
            to_cid: Any = int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id
            from_cid: Any = (
                int(from_chat_id) if from_chat_id.lstrip("-").isdigit() else from_chat_id
            )
            msg = self._bot.forward_message(
                chat_id=to_cid, from_chat_id=from_cid, message_id=int(message_id)
            )
            return json.dumps({"ok": True, "message_id": msg.message_id})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


def _probe_candidate_token(backend: TelegramChannelBackend, bot_token: str) -> tuple[str, Any]:
    """Validate a candidate bot token without touching the live enrollment.

    The candidate is enrolled under the scratch service
    ``telegram-pending`` (which inherits Telegram's host pinning and
    action classification), a ``getMe`` probe runs through the audited
    daemon boundary, and the scratch entry is removed again — so a
    rejected rotation can never destroy an existing working
    ``telegram`` vault credential.

    Args:
        backend: The agent's Telegram backend (supplies the API base).
        bot_token: Candidate bot token (already path-splice-validated).

    Returns:
        ``("", user_dict)`` on success (the ``getMe`` result), or
        ``(error_message, {})`` when the API rejects the token.
    """
    import contextlib
    import secrets

    from kiss.agents.third_party_agents.muse_auth.client import (
        MuseBoundarySession,
        clear_credentials,
        mint_surrogate,
        store_credentials,
    )

    # A per-attempt unique scratch service (``telegram-pending-<hex>``)
    # so two concurrent validations can never probe or clear each
    # other's candidate; it still resolves to ``telegram`` for host and
    # policy inheritance via service_root.
    scratch = f"telegram-pending-{secrets.token_hex(8)}"
    store_credentials(scratch, {"kind": "path", "token": bot_token}, [])
    try:
        handle = mint_surrogate(scratch)
        if handle is None:  # pragma: no cover - defense in depth
            return "could not mint a scratch validation surrogate", {}
        resp = MuseBoundarySession(scratch).request(
            "POST",
            f"{backend._api_base}/bot{handle.token}/getMe",
            headers={"Authorization": f"Bearer {handle.token}"},
            json={},
            timeout=30,
        )
        try:
            data = resp.json() if resp.content else {}
        except ValueError:
            data = {}
        if isinstance(data, dict) and data.get("ok"):
            return "", dict(data.get("result") or {})
        detail = ""
        if isinstance(data, dict):
            error = data.get("error")
            detail = str(
                data.get("description")
                or (error.get("message", "") if isinstance(error, dict) else "")
            )
        return f"Telegram API getMe failed: HTTP {resp.status_code} {detail[:300]}", {}
    finally:
        with contextlib.suppress(Exception):
            clear_credentials(scratch)


def _muse_authenticate(backend: TelegramChannelBackend, bot_token: str) -> str:
    """Enroll a Telegram bot token into the Muse vault and validate it.

    The candidate is validated FIRST, against a scratch ``-pending``
    enrollment, so a rejected token mutates nothing — neither the
    config nor an existing working vault credential.  Only a proven
    token replaces the live enrollment; the plaintext is never written
    to ``config.json`` (any legacy copy there is removed).  If the
    swap itself fails midway, the pre-call config bytes are restored —
    the vault is never cleared, because whichever credential it holds
    at that point (the untouched old one or the just-validated new
    one) is worth keeping.

    Args:
        backend: The agent's Telegram backend to (re)wire.
        bot_token: Bot token from @BotFather.

    Returns:
        JSON string with the validation result.
    """
    import contextlib

    from kiss.agents.third_party_agents.muse_auth._common import valid_credential_path_value
    from kiss.agents.third_party_agents.muse_auth.client import store_credentials

    if not valid_credential_path_value(bot_token):
        # Pre-validate with the vault's own path-splice rule so a
        # doomed enrollment never mutates any stored state.
        return json.dumps(
            {
                "ok": False,
                "error": "bot_token contains characters that are not URL-path-safe; "
                "copy it exactly from @BotFather.",
            }
        )
    try:
        failure, user = _probe_candidate_token(backend, bot_token)
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)})
    if failure:
        return json.dumps({"ok": False, "error": failure})
    with sign_in_change(_config):  # stored, wired and the earlier bot's inbox retired as one step
        try:
            prev_raw: str | None = _config.path.read_text()
        except OSError:
            prev_raw = None
        try:
            # The Telegram config exists only to hold the token, which now
            # lives in the vault; remove any plaintext copy first.
            _config.clear()
            store_credentials("telegram", {"kind": "path", "token": bot_token}, [])
            # The vault does not tell whether this is the bot stored before: what that
            # one received for other chats is not handed on as this one's.  Before the
            # wiring, whose backend is then the first receiver of the new sign-in.
            drop_account_inbox(_config)
            if backend._wire_muse_locked():  # pragma: no branch - credential was just stored
                return json.dumps(
                    {
                        "ok": True,
                        "message": "Telegram token saved and validated (Muse-auth).",
                        "username": user.get("username"),
                        "id": user.get("id"),
                    }
                )
            error = json.dumps(  # pragma: no cover - defense in depth
                {"ok": False, "error": backend._connection_info}
            )
        except Exception as e:
            error = json.dumps({"ok": False, "error": str(e)})
        # Restore the pre-call config bytes; a failed swap must not leave
        # half-migrated state (the restored bytes are exactly what was on
        # disk before, so no new secret lands in the file).
        with contextlib.suppress(Exception):
            if prev_raw is None:
                _config.clear()
            else:
                # Atomic 0600 restore, serialized against every other
                # config writer via the shared config lock.
                with config_file_lock(_config.path):
                    write_private_file(_config.path, prev_raw)
    backend._bot = None
    backend._muse = False
    backend._http = requests
    return error


class TelegramAgent(BaseChannelAgent):
    """Channel agent with Telegram Bot API tools.

    Example::

        agent = TelegramAgent()
        result = agent.run(prompt_template="Send 'Hello!' to chat 123456789")
    """

    def __init__(self) -> None:
        super().__init__("Telegram Agent")
        self._backend = TelegramChannelBackend()
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            # Muse-auth mode: the backend wires its vault surrogate and
            # boundary adapter on first use (see
            # TelegramChannelBackend._bot), so building the tool list
            # (``sea lint``, ``sea docs``, run start) touches no daemon;
            # the real token never enters this process once migrated.
            self._backend._lazy_muse = True
            return
        self._backend._wire_legacy()

    def _is_authenticated(self) -> bool:
        """Return True if a Bot API adapter is built, or a token is in the vault or config."""
        if self._backend._bot_obj is not None:
            return True
        if not self._backend._lazy_muse:
            return False
        from kiss.agents.third_party_agents.muse_auth.client import vault_has_credentials

        token = _raw_config().get("bot_token")
        return vault_has_credentials("telegram") or (isinstance(token, str) and bool(token))

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_telegram_auth() -> str:
            """Check if the Telegram bot token is configured and valid.

            Returns:
                Authentication status or instructions for how to authenticate.
            """
            if not agent._is_authenticated():  # pragma: no branch
                return (
                    "Not authenticated with Telegram. Use authenticate_telegram(bot_token=...) "
                    "to configure. Get a token by messaging @BotFather on Telegram: "
                    "send /newbot, follow the prompts, and copy the HTTP API token."
                    + "\n"
                    + portal_handoff("https://t.me/BotFather")
                )
            try:
                me = agent._backend._bot.get_me()
                return json.dumps(
                    {
                        "ok": True,
                        "username": me.username,
                        "first_name": me.first_name,
                        "id": me.id,
                    }
                )
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def authenticate_telegram(bot_token: str) -> str:
            """Store and validate a Telegram bot token.

            Args:
                bot_token: Bot token from @BotFather (e.g. "123456:ABC-DEF...").

            Returns:
                Validation result with bot info, or error message.
            """
            bot_token = bot_token.strip()
            if not bot_token:  # pragma: no branch
                return "bot_token cannot be empty."
            from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

            if muse_auth_enabled():
                return _muse_authenticate(agent._backend, bot_token)
            try:
                bot = _TelegramBot(agent._backend, bot_token, requests.Session())
                me = bot.get_me()
                with sign_in_change(_config):  # saved and published as one step
                    replace_sign_in(_config, {"bot_token": bot_token}, "bot_token")
                    agent._backend._bot = bot
                    agent._backend._sign_in = sign_in_id(_config)
                return json.dumps(
                    {
                        "ok": True,
                        "message": "Telegram token saved and validated.",
                        "username": me.username,
                        "id": me.id,
                    }
                )
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def clear_telegram_auth() -> str:
            """Clear the stored Telegram bot token.

            Returns:
                Status message.
            """
            from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

            with sign_in_change(_config):  # no setup lands between the files and the vault
                clear_sign_in_files(_config)
                agent._backend._bot = None
                agent._backend._muse = False
                agent._backend._http = requests
                agent._backend._sign_in = sign_in_id(_config)
                if muse_auth_enabled():
                    from kiss.agents.third_party_agents.muse_auth.client import clear_credentials

                    clear_credentials("telegram")
            return "Telegram authentication cleared."

        return [check_telegram_auth, authenticate_telegram, clear_telegram_auth]


def _make_backend() -> TelegramChannelBackend:
    """Create a configured backend for channel poll mode."""
    backend = TelegramChannelBackend()
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled
    from kiss.agents.third_party_agents.muse_auth.client import MuseAuthError

    if muse_auth_enabled():
        try:
            wired = backend._wire_muse()
        except MuseAuthError:
            wired = False
        if wired:
            return backend
        print("Not authenticated. Run: kiss-telegram -t 'authenticate'")
        sys.exit(1)
    if not backend._wire_legacy():  # pragma: no branch
        print("Not authenticated. Run: kiss-telegram -t 'authenticate'")
        sys.exit(1)
    return backend


def main() -> None:
    """Run the TelegramAgent from the command line with chat persistence."""
    channel_main(
        TelegramAgent,
        "kiss-telegram",
        channel_name="Telegram",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

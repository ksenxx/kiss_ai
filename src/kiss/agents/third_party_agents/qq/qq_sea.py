# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""QQ Agent — channel agent for the official QQ bot platform.

Provides access to a QQ bot via the official open-platform HTTP API
(group and C2C messages) and an embedded Ed25519-verified webhook
server for inbound events.  Stores config in
``$KISS_HOME/third_party_agents/qq/config.json``.

Outbound messages use a cached app access token (``Authorization:
QQBot <token>``).  Inbound events arrive on the webhook server, which
verifies the ``X-Signature-Ed25519`` header of every request (including
the op-13 URL-validation challenge, which it answers) with a key pair
derived from the bot secret (the secret repeated to 32 bytes is the
Ed25519 signing seed, per the official QQ bot documentation).

Usage::

    agent = QQAgent()
    agent.run(prompt_template="Send 'Hello!' to group ABCD1234")
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from typing import Any

import requests
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._account_inbox import (
    InboxBackend,
    account_inbox,
    clear_sign_in_files,
    replace_sign_in,
    sign_in_change,
    sign_in_id,
)
from kiss.agents.third_party_agents._backend_utils import (
    DeadlineRequestHandler,
    ThreadedHTTPServer,
    announced_length,
    read_body,
    start_http_server,
    stop_http_server,
)
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    channel_main,
)
from kiss.core.browser_handoff import portal_handoff
from kiss.core.config import kiss_home

logger = logging.getLogger(__name__)

_DEFAULT_WEBHOOK_PORT = "18086"
_DEFAULT_API_BASE = "https://api.sgroup.qq.com"
_DEFAULT_TOKEN_URL = "https://bots.qq.com/app/getAppAccessToken"
_MAX_BODY_BYTES = 1024 * 1024
_MAX_INBOX_EVENTS = 1000
_GROUP_THREAD_PREFIX = "group:"

_OP_DISPATCH = 0
_OP_HTTP_CALLBACK_ACK = 12
_OP_VALIDATION = 13

_QQ_DIR = kiss_home() / "third_party_agents" / "qq"
_config = ChannelConfig(_QQ_DIR, ("appid", "secret"))


class QqSea(ChannelSea):
    """The ``/qq`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/qq help``."""
        return (
            "Channel agent for the official QQ bot platform that sends group and C2C (private) "
            "messages with a bot appid/secret and receives inbound events on an embedded "
            'Ed25519-verified webhook server; use run_agent(agent="qq", task="...") or the '
            "`kiss-qq -t '<task>'` CLI (start with the task `authenticate`)."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the QQ channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + QQAgent()._get_tools()

    def system_prompt(self, system_prompt: str) -> str:
        """Return the channel guidance appended to the run's system prompt."""
        return system_prompt + "\n\n" + QQAgent.channel_system_prompt


def _derive_signing_key(secret: str) -> Ed25519PrivateKey:
    """Derive the webhook Ed25519 signing key from the bot secret.

    Per the official QQ bot documentation, the secret is repeated until
    it reaches 32 bytes and truncated to 32 bytes to form the seed.

    Args:
        secret: The bot's app secret.

    Returns:
        The derived Ed25519 private key.
    """
    seed = secret.encode("utf-8")
    while len(seed) < 32:
        seed += secret.encode("utf-8")
    return Ed25519PrivateKey.from_private_bytes(seed[:32])


def _is_valid_port(port: str) -> bool:
    """Return True if ``port`` is a decimal integer between 1 and 65535."""
    return port.isascii() and port.isdigit() and 1 <= int(port) <= 65535


class QQChannelBackend(InboxBackend):
    """Channel backend for the official QQ bot open platform.

    Sends group and C2C messages via the v2 HTTP API (with an
    in-memory cached app access token) and receives events via an
    embedded Ed25519-verified webhook HTTP server, which keeps them in
    the account's inbox for a gateway's poll
    (:meth:`.InboxBackend.poll_messages`).
    """

    _inbox_config = _config
    _inbox_chat_key = "channel_id"

    def __init__(self) -> None:
        self._appid: str = ""
        self._secret: str = ""
        self._port: str = _DEFAULT_WEBHOOK_PORT
        self._api_base: str = _DEFAULT_API_BASE
        self._token_url: str = _DEFAULT_TOKEN_URL
        self._access_token: str = ""
        self._token_expiry: float = 0.0
        self._token_lock = threading.Lock()
        self._private_key: Ed25519PrivateKey | None = None
        # The id of the bot's sign-in with the key its events are verified with:
        # one value, so an event is kept for the sign-in whose key verified it.
        self._verifier: tuple[str, Ed25519PublicKey] | None = None
        self._group_ids: set[str] = set()
        self._webhook_server: ThreadedHTTPServer | None = None
        self._webhook_thread: threading.Thread | None = None
        self._connection_info: str = ""

    def _apply_config(self, cfg: dict[str, str], sign_in: str) -> None:
        """Copy persisted config values onto the backend.

        The cached access token belongs to the bot it was fetched for,
        so it is dropped; the token lock keeps a fetch that is under way
        for the previous bot from storing its token afterwards.

        Args:
            cfg: The stored config.
            sign_in: The :func:`sign_in_id` of *cfg*: read before it, or
                under the lock it was saved under.
        """
        with self._token_lock:
            self._sign_in = sign_in
            self._appid = cfg["appid"]
            self._secret = cfg["secret"]
            self._port = cfg.get("port", "") or _DEFAULT_WEBHOOK_PORT
            self._api_base = (cfg.get("api_base", "") or _DEFAULT_API_BASE).rstrip("/")
            self._token_url = cfg.get("token_url", "") or _DEFAULT_TOKEN_URL
            self._private_key = _derive_signing_key(self._secret)
            self._verifier = (sign_in, self._private_key.public_key())
            self._access_token = ""
            self._token_expiry = 0.0

    def _forget_config(self) -> None:
        """Drop the bot's identity, keys and cached access token."""
        with self._token_lock:
            self._appid = ""
            self._secret = ""
            self._private_key = None
            self._verifier = None
            self._access_token = ""
            self._token_expiry = 0.0

    def connect(self) -> bool:
        """Load the QQ config and start the inbound webhook server."""
        sign_in = sign_in_id(_config)  # read first: a sign-in that replaces it is found out
        cfg = _config.load()
        if not cfg:
            self._connection_info = "No QQ config found."
            return False
        self._apply_config(cfg, sign_in)
        self._connection_info = f"QQ bot configured for appid {self._appid}"
        if not self._start_webhook_server():
            return False
        return True

    def _start_webhook_server(self) -> bool:
        """Start the QQ webhook HTTP server on the configured port."""
        backend = self

        class Handler(DeadlineRequestHandler):  # a sender that stalls or trickles is dropped
            def do_POST(self) -> None:  # noqa: N802 - http.server naming
                """Validate and dispatch an inbound QQ webhook payload."""
                length = announced_length(self)
                if length is None:
                    self.send_response(400)
                    self.end_headers()
                    return
                if length > _MAX_BODY_BYTES:
                    self.send_response(413)
                    self.end_headers()
                    return
                raw = read_body(self, length)
                if raw is None:  # the sender ended its upload early
                    self.send_response(400)
                    self.end_headers()
                    return
                sign_in = backend._verify_event_signature(
                    self.headers.get("X-Signature-Ed25519", ""),
                    self.headers.get("X-Signature-Timestamp", ""),
                    raw,
                )
                if sign_in is None:
                    self.send_response(401)
                    self.end_headers()
                    return
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    self._respond(400, {"message": "invalid JSON"})
                    return
                if not isinstance(payload, dict):
                    self._respond(400, {"message": "invalid payload"})
                    return
                if payload.get("op") == _OP_VALIDATION:
                    self._respond(200, backend._sign_validation(payload.get("d") or {}))
                    return
                if payload.get("op") == _OP_DISPATCH and not backend._queue_event(payload, sign_in):
                    self._respond(503, {"message": "event not accepted"})
                    return
                self._respond(200, {"op": _OP_HTTP_CALLBACK_ACK})

            def _respond(self, status: int, body: dict[str, Any]) -> None:
                """Send a JSON response."""
                data = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:  # type: ignore[override]
                pass

        self.disconnect()
        self._webhook_server, self._webhook_thread, error = start_http_server(
            ("0.0.0.0", self._port),
            Handler,
            log=logger,
            started_log="QQ webhook server started on port %s",
            error_prefix="QQ webhook bind failed",
            error_log="Could not start QQ webhook server: %s",
            catch=(OSError, ValueError, OverflowError),
        )
        if error is not None:
            self._connection_info = error
            return False
        return True

    def _sign_validation(self, data: dict[str, Any]) -> dict[str, str]:
        """Answer the op-13 URL-validation challenge.

        Args:
            data: The challenge payload (``plain_token``, ``event_ts``).

        Returns:
            Dict with the plain token and the hex Ed25519 signature over
            ``event_ts + plain_token``.
        """
        assert self._private_key is not None
        plain_token = str(data.get("plain_token", ""))
        event_ts = str(data.get("event_ts", ""))
        signature = self._private_key.sign((event_ts + plain_token).encode("utf-8")).hex()
        return {"plain_token": plain_token, "signature": signature}

    def _verify_event_signature(
        self, signature_hex: str, timestamp: str, body: bytes
    ) -> str | None:
        """Verify a webhook event's Ed25519 signature.

        Args:
            signature_hex: The ``X-Signature-Ed25519`` header (hex).
            timestamp: The ``X-Signature-Timestamp`` header.
            body: The raw request body.

        Returns:
            The id of the sign-in whose key the signature over
            ``timestamp + body`` is valid for; ``None`` when it is not valid.
        """
        verifier = self._verifier  # read once: a sign-in may replace it meanwhile
        if verifier is None or not signature_hex or not timestamp:
            return None
        try:
            verifier[1].verify(bytes.fromhex(signature_hex), timestamp.encode("utf-8") + body)
        except Exception:
            return None
        return verifier[0]

    def _queue_event(self, payload: dict[str, Any], sign_in: str) -> bool:
        """Normalize a dispatch (op 0) event and keep it in the account's inbox file.

        The gateway polls once per tick.  Kept only in memory, an event
        that arrives after that poll, or beyond its limit, would be
        acknowledged and then dropped with the backend; the file keeps it
        until a poll takes it.  QQ delivers an event again when its
        answer was lost: one that still waits there is not kept twice.

        ``thread_ts`` is the event's own id, so two events of the same
        second get a chat each, and names a group event as one: a reply
        that a later process retries still goes to the group.

        Args:
            payload: The verified webhook payload.
            sign_in: The sign-in whose key verified it (:meth:`_verify_event_signature`).

        Returns:
            False when the event was not kept and must not be
            acknowledged: the account was signed out, or signed in as
            another bot, since the event was verified (it is not the
            new sign-in's), or the inbox is full or cannot be read.
        """
        event_type = str(payload.get("t", ""))
        data = payload.get("d") or {}
        author = data.get("author") or {}
        msg_id = str(data.get("id", ""))
        ts = str(data.get("timestamp", "")) or msg_id
        if event_type == "GROUP_AT_MESSAGE_CREATE":
            channel_id = str(data.get("group_openid", ""))
            user = str(author.get("member_openid", ""))
            thread_ts = _GROUP_THREAD_PREFIX + (msg_id or ts)
            self._group_ids.add(channel_id)
        elif event_type == "C2C_MESSAGE_CREATE":
            user = str(author.get("user_openid", ""))
            channel_id = user
            thread_ts = msg_id or ts
        else:
            return True
        message = {
            "ts": ts,
            "thread_ts": thread_ts,
            "user": user,
            "text": str(data.get("content", "")).strip(),
            "channel_id": channel_id,
            "msg_id": msg_id,
        }
        try:
            with account_inbox(_config, sign_in) as inbox:
                if not _config.path.exists():  # a clear is under way
                    return False
                if msg_id and any(kept.get("msg_id") == msg_id for kept in inbox):
                    return True  # a redelivery of an event that no poll has taken yet
                if len(inbox) >= _MAX_INBOX_EVENTS:
                    return False
                inbox.append(message)
        except (OSError, RecursionError) as e:  # not readable, or nested too deep to be one
            logger.warning("QQ event not kept: %s", e)
            return False
        return True

    def _get_access_token(self) -> str:
        """Return a cached app access token, refreshing if stale.

        Raises:
            RuntimeError: If the token endpoint returns an error.
        """
        with self._token_lock:
            now = time.time()
            if self._access_token and now < self._token_expiry:
                return self._access_token
            resp = requests.post(
                self._token_url,
                json={"appId": self._appid, "clientSecret": self._secret},
                timeout=30,
            )
            data = resp.json()
            token = data.get("access_token", "")
            if not token:
                raise RuntimeError(f"QQ access token fetch failed: {data}")
            self._access_token = str(token)
            self._token_expiry = now + float(data.get("expires_in", 7200)) - 60.0
            return self._access_token

    def _post_text(self, path: str, text: str) -> dict[str, Any]:
        """POST a plain-text message to a v2 message endpoint.

        Raises:
            RuntimeError: If the API reports an error.
        """
        token = self._get_access_token()
        resp = requests.post(
            f"{self._api_base}{path}",
            json={"content": text, "msg_type": 0},
            headers={"Authorization": f"QQBot {token}"},
            timeout=30,
        )
        try:
            data = resp.json()
        except ValueError:
            data = {}
        if resp.status_code >= 400 or (isinstance(data, dict) and data.get("code")):
            raise RuntimeError(f"QQ send failed: HTTP {resp.status_code} {data}")
        return data if isinstance(data, dict) else {}

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Take the oldest ``limit`` accepted events of the chat out of the account's inbox.

        The events a stopped tick left in the gateway's state come
        first (:meth:`.InboxBackend.poll_messages`); the cursor is not
        used.  Events not matching ``channel_id`` are discarded.
        """
        messages, cursor = super().poll_messages(channel_id, oldest, limit)
        self._group_ids.update(
            channel_id or str(message.get("channel_id", ""))
            for message in messages
            if str(message.get("thread_ts", "")).startswith(_GROUP_THREAD_PREFIX)
        )
        return messages, cursor

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a text message to a group or C2C conversation.

        A reply to a group event (its ``thread_ts`` says so) and a
        ``channel_id`` seen in a group webhook event are routed to the
        group endpoint; anything else is treated as a user openid.  QQ
        bot messages have no threads: ``thread_ts`` is not sent.

        Raises:
            RuntimeError: If the API reports an error.
        """
        if thread_ts.startswith(_GROUP_THREAD_PREFIX) or channel_id in self._group_ids:
            self._post_text(f"/v2/groups/{channel_id}/messages", text)
        else:
            self._post_text(f"/v2/users/{channel_id}/messages", text)

    def disconnect(self) -> None:
        """Stop the embedded webhook server and release backend resources."""
        self._webhook_server, self._webhook_thread = stop_http_server(
            self._webhook_server, self._webhook_thread
        )

    def send_group_message(self, group_openid: str, text: str) -> str:
        """Send a text message to a QQ group.

        Args:
            group_openid: The group's openid.
            text: Message text.

        Returns:
            JSON string with ok status.
        """
        try:
            self._post_text(f"/v2/groups/{group_openid}/messages", text)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def send_c2c_message(self, openid: str, text: str) -> str:
        """Send a text message to a QQ user (C2C).

        Args:
            openid: The user's openid.
            text: Message text.

        Returns:
            JSON string with ok status.
        """
        try:
            self._post_text(f"/v2/users/{openid}/messages", text)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


class QQAgent(BaseChannelAgent):
    """Channel agent with official QQ bot tools."""

    channel_system_prompt = (
        "You are chatting through an official QQ bot. Messages are plain "
        "text sent to group openids or user openids; there are no threads."
    )

    def __init__(self) -> None:
        super().__init__("QQ Agent")
        self._backend = QQChannelBackend()
        sign_in = sign_in_id(_config)  # read first, as in connect()
        cfg = _config.load()
        if cfg:
            self._backend._apply_config(cfg, sign_in)

    def _is_authenticated(self) -> bool:
        """Return True if the backend is authenticated."""
        return bool(self._backend._appid and self._backend._secret)

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_qq_auth() -> str:
            """Check if the QQ bot is configured.

            Returns:
                Configuration status or instructions.
            """
            if not agent._is_authenticated():
                return (
                    "Not configured for QQ. Use authenticate_qq() to configure.\n"
                    "You need the AppID and AppSecret of a QQ bot from "
                    "https://q.qq.com (Developer Settings)."
                    + "\n"
                    + portal_handoff("https://q.qq.com")
                )
            return json.dumps(
                {
                    "ok": True,
                    "appid": agent._backend._appid,
                    "port": agent._backend._port,
                    "api_base": agent._backend._api_base,
                }
            )

        def authenticate_qq(
            appid: str,
            secret: str,
            port: str = "",
            api_base: str = "",
            token_url: str = "",
        ) -> str:
            """Configure the QQ bot credentials.

            Args:
                appid: QQ bot AppID.
                secret: QQ bot AppSecret.
                port: Optional inbound webhook server port (default 18086).
                api_base: Optional API base URL (default https://api.sgroup.qq.com).
                token_url: Optional access-token URL
                    (default https://bots.qq.com/app/getAppAccessToken).

            Returns:
                Configuration result or error message.
            """
            if not appid.strip() or not secret.strip():
                return "appid and secret cannot be empty."
            port_value = port.strip() or _DEFAULT_WEBHOOK_PORT
            if not _is_valid_port(port_value):
                return f"Invalid port {port_value!r}: must be an integer between 1 and 65535."
            cfg = {
                "appid": appid.strip(),
                "secret": secret.strip(),
                "port": port_value,
                "api_base": (api_base.strip() or _DEFAULT_API_BASE).rstrip("/"),
                "token_url": token_url.strip() or _DEFAULT_TOKEN_URL,
            }
            with sign_in_change(_config):  # the files and the backend change as one step
                replace_sign_in(_config, cfg, "appid")  # another bot's inbox does not outlive it
                agent._backend._apply_config(cfg, sign_in_id(_config))
            return json.dumps({"ok": True, "message": "QQ bot configured."})

        def clear_qq_auth() -> str:
            """Clear the stored QQ bot configuration.

            Returns:
                Status message.
            """
            with sign_in_change(_config):  # a clear removes sign-in and inbox as one step
                clear_sign_in_files(_config)
            agent._backend._forget_config()
            return "QQ configuration cleared."

        return [check_qq_auth, authenticate_qq, clear_qq_auth]


def _make_backend() -> QQChannelBackend:
    """Create a configured backend for channel poll mode."""
    backend = QQChannelBackend()
    sign_in = sign_in_id(_config)  # read first, as in connect()
    cfg = _config.load()
    if not cfg:
        print("Not configured. Run: kiss-qq -t 'authenticate'")
        sys.exit(1)
    backend._apply_config(cfg, sign_in)
    return backend


def main() -> None:
    """Run the QQAgent from the command line with chat persistence."""
    channel_main(
        QQAgent,
        "kiss-qq",
        channel_name="QQ",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

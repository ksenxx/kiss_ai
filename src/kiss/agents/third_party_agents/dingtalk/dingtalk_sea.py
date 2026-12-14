# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""DingTalk Agent — channel agent for DingTalk group robots.

Sends messages through a DingTalk custom-robot incoming webhook
(optionally signed with the robot's ``secret``) and receives messages
through an embedded HTTP callback server for DingTalk outgoing robots
(verified with the robot's ``outgoing_token`` HMAC signature).
Stores config in ``$KISS_HOME/third_party_agents/dingtalk/config.json``.

Usage::

    agent = DingTalkAgent()
    agent.run(prompt_template="Send a message to the team")
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import logging
import secrets
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from typing import Any
from urllib.parse import quote_plus

import requests

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._account_inbox import INBOX_FILE, account_inbox
from kiss.agents.third_party_agents._backend_utils import (
    ThreadedHTTPServer,
    announced_length,
    refuse_if_stopped,
    start_http_server,
    stop_http_server,
)
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
    config_file_lock,
)
from kiss.core.config import kiss_home

logger = logging.getLogger(__name__)

_DEFAULT_WEBHOOK_PORT = 18084
_MAX_TIMESTAMP_SKEW_MS = 60 * 60 * 1000
_MAX_CALLBACK_BODY_BYTES = 1024 * 1024
_MAX_INBOX_MESSAGES = 1000

_DINGTALK_DIR = kiss_home() / "third_party_agents" / "dingtalk"
_config = ChannelConfig(_DINGTALK_DIR, ("webhook_url",))


class DingtalkSea(ChannelSea):
    """The ``/dingtalk`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/dingtalk help``."""
        return (
            "Sends messages to a DingTalk group through a custom-robot webhook and receives "
            "messages from an outgoing robot through an embedded HTTP callback server; use it as "
            'run_agent(agent="dingtalk", task="...") or the `kiss-dingtalk` CLI '
            "(`-t <task>` for one task, `--channel <id>` for a poll tick)."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the DingTalk channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + DingTalkAgent()._get_tools()

    def system_prompt(self, system_prompt: str) -> str:
        """Return the channel guidance appended to the run's system prompt."""
        return system_prompt + "\n\n" + DingTalkAgent.channel_system_prompt


def _compute_sign(secret: str, timestamp_ms: str) -> str:
    """Compute the DingTalk HMAC-SHA256 signature.

    Both the custom-robot outbound signature and the outgoing-robot
    inbound signature use ``base64(HMAC-SHA256(key, "{timestamp}\\n{key}"))``.

    Args:
        secret: Robot secret (outbound) or outgoing token (inbound).
        timestamp_ms: Millisecond timestamp string.

    Returns:
        Base64-encoded signature string.
    """
    string_to_sign = f"{timestamp_ms}\n{secret}"
    digest = hmac.new(
        secret.encode("utf-8"), string_to_sign.encode("utf-8"), hashlib.sha256
    ).digest()
    return base64.b64encode(digest).decode("utf-8")


def _port_from_config(cfg: dict[str, Any]) -> int:
    """Return the configured callback port, falling back to the default.

    A persisted ``"0"`` binds an OS-assigned port (the bound port is read
    back from the live server).  Non-numeric and out-of-range values
    persisted in the config file fall back to the default.

    Args:
        cfg: Loaded DingTalk config dictionary.

    Returns:
        A port in 0..65535 (``_DEFAULT_WEBHOOK_PORT`` on invalid input).
    """
    try:
        port = int(cfg.get("port") or _DEFAULT_WEBHOOK_PORT)
    except ValueError:
        return _DEFAULT_WEBHOOK_PORT
    if not 0 <= port <= 65535:
        return _DEFAULT_WEBHOOK_PORT
    return port


def _read_body(connection: socket.socket, rfile: io.BufferedIOBase, length: int) -> bytes:
    """Read the body of a callback within the connection's timeout, taken for the whole body.

    The timeout of the connection bounds each single read, so a sender
    that keeps a trickle going could hold its handler thread for months.

    Args:
        connection: The accepted connection.
        rfile: Its buffered reader.
        length: The declared length of the body.

    Returns:
        The bytes received: fewer than *length* when the sender closed early.

    Raises:
        TimeoutError: When the body is not whole once the timeout has
            passed; ``http.server`` closes the connection without a status.
    """
    allowed = connection.gettimeout() or ThreadedHTTPServer.connection_timeout
    deadline = time.monotonic() + allowed
    body = b""
    try:
        while len(body) < length:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("The callback body took too long")
            connection.settimeout(left)
            chunk = rfile.read1(length - len(body))
            if not chunk:
                break
            body += chunk
    finally:
        connection.settimeout(allowed)
    return body


def _verify_inbound(outgoing_token: str, timestamp_ms: str, sign: str) -> bool:
    """Verify an outgoing-robot callback signature and timestamp skew.

    Accepts everything when no ``outgoing_token`` is configured.
    """
    if not outgoing_token:
        return True
    try:
        ts = int(timestamp_ms)
    except ValueError:
        return False
    if abs(int(time.time() * 1000) - ts) > _MAX_TIMESTAMP_SKEW_MS:
        return False
    expected = _compute_sign(outgoing_token, timestamp_ms)
    return hmac.compare_digest(expected, sign)


def _keep_message(body: bytes, sign_in: str) -> int:
    """Keep the message of a verified callback in the account's inbox file.

    A gateway tick polls once and exits; the message waits in the file
    for the poll of a later tick's backend.  It is kept with the
    ``sign_in`` id it was received for, which a poll takes it by.

    Args:
        body: The request body as it was read.
        sign_in: The ``sign_in`` id of the configuration the listener was
            started with (empty for one stored before the id existed).

    Returns:
        The HTTP status to answer: 200 once the message is in the file;
        400 for a body that is no callback (not a JSON object); 503 when
        the message was not kept, so that DingTalk sends it again (the
        inbox is full, the configuration was cleared or replaced
        meanwhile, or the file cannot be written).
    """
    try:
        payload = json.loads(body)
        message = {
            "ts": str(payload.get("createAt", "")),
            "user": str(payload.get("senderStaffId") or payload.get("senderId") or ""),
            "username": str(payload.get("senderNick", "")),
            "text": str((payload.get("text") or {}).get("content", "")),
            "channel_id": str(payload.get("conversationId", "")),
            "sign_in": sign_in,
        }
    except (ValueError, AttributeError):
        return 400
    try:
        with account_inbox(_config) as inbox:
            # Read under the inbox lock, which a sign-in and a clear hold while
            # they change the configuration: a listener of an earlier sign-in
            # keeps nothing for the one that replaced it.
            stored = _config.load()
            current = stored is not None and stored.get("sign_in", "") == sign_in
            if len(inbox) >= _MAX_INBOX_MESSAGES or not current:
                return 503
            inbox.append(message)
    except OSError:
        return 503
    return 200


class DingTalkChannelBackend(ToolMethodBackend):
    """Channel backend for DingTalk group robots.

    Sends messages via the custom-robot incoming webhook URL, signing
    requests when a ``secret`` is configured.  Receives messages via an
    embedded HTTP server acting as the outgoing-robot callback URL,
    verifying the ``sign`` header when an ``outgoing_token`` is
    configured, and keeps them in the account's inbox file until a poll
    takes them.
    """

    def __init__(self) -> None:
        self._webhook_url: str = ""
        self._secret: str = ""
        self._outgoing_token: str = ""
        self._port: int = _DEFAULT_WEBHOOK_PORT
        self._sign_in: str = ""
        self._webhook_server: ThreadedHTTPServer | None = None
        self._webhook_thread: threading.Thread | None = None
        self._send_lock = threading.Lock()
        self._connection_info: str = ""

    def connect(self) -> bool:
        """Load DingTalk config and start the outgoing-robot callback server."""
        cfg = _config.load()
        if not cfg:
            self._connection_info = "No DingTalk config found."
            return False
        self._webhook_url = cfg["webhook_url"]
        self._secret = cfg.get("secret", "")
        self._outgoing_token = cfg.get("outgoing_token", "")
        self._port = _port_from_config(cfg)
        self._sign_in = cfg.get("sign_in", "")
        self._connection_info = "DingTalk configured"
        return self._start_webhook_server(self._port)

    def _start_webhook_server(self, port: int) -> bool:
        """Start the outgoing-robot callback HTTP server."""
        # The listener's own copies: a request it accepted is verified and kept
        # for the configuration it was started with, whatever a reconnect of
        # this backend loads while the request is still being read.
        outgoing_token, sign_in = self._outgoing_token, self._sign_in

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = announced_length(self)
                if length is None:
                    self.send_response(400)
                    self.end_headers()
                    return
                if length > _MAX_CALLBACK_BODY_BYTES:
                    self.send_response(413)
                    self.end_headers()
                    return
                body = _read_body(self.connection, self.rfile, length)
                refuse_if_stopped(self)
                if len(body) != length:  # the sender closed before the body was whole
                    self.send_response(400)
                    self.end_headers()
                    return
                if not _verify_inbound(
                    outgoing_token,
                    str(self.headers.get("timestamp", "")),
                    str(self.headers.get("sign", "")),
                ):
                    self.send_response(401)
                    self.end_headers()
                    return
                self.send_response(_keep_message(body, sign_in))
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args: Any) -> None:  # type: ignore[override]
                pass

        self.disconnect()
        self._webhook_server, self._webhook_thread, error = start_http_server(
            ("0.0.0.0", port),
            Handler,
            log=logger,
            started_log="DingTalk callback server started on port %d",
            error_prefix="DingTalk callback bind failed",
            error_log="Could not start DingTalk callback server: %s",
        )
        if error is not None:
            self._connection_info = error
            return False
        return True

    def _signed_webhook_url(self) -> str:
        """Return the webhook URL, signed when a secret is configured."""
        if not self._secret:
            return self._webhook_url
        timestamp_ms = str(int(time.time() * 1000))
        sign = quote_plus(_compute_sign(self._secret, timestamp_ms))
        return f"{self._webhook_url}&timestamp={timestamp_ms}&sign={sign}"

    def _post_payload(self, payload: dict[str, Any]) -> None:
        """POST a message payload to the incoming webhook.

        Raises:
            RuntimeError: If the HTTP request fails or DingTalk returns
                a non-zero ``errcode``.
        """
        with self._send_lock:
            resp = requests.post(self._signed_webhook_url(), json=payload, timeout=30)
        if resp.status_code != 200:
            raise RuntimeError(f"DingTalk send failed: HTTP {resp.status_code}")
        try:
            data = resp.json()
        except ValueError:
            data = {}
        if isinstance(data, dict) and data.get("errcode", 0) != 0:
            raise RuntimeError(f"DingTalk send failed: {data}")

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Take up to ``limit`` received messages out of the account's inbox.

        Messages of other conversations than ``channel_id`` (when given)
        are discarded, as are those kept for an earlier sign-in (a sign-in
        or a clear that was stopped before it removed them); matching ones
        beyond ``limit`` stay for the next poll.  A backend whose sign-in
        (the one :meth:`connect` loaded) was cleared or replaced since
        takes nothing and leaves the inbox as it is: the messages in it
        are another sign-in's.
        """
        with account_inbox(_config) as inbox:
            stored = _config.load()  # under the inbox lock, like the keeper's check
            if stored is None or stored.get("sign_in", "") != self._sign_in:
                return [], oldest
            messages = [
                m
                for m in inbox
                if m.get("sign_in", "") == self._sign_in
                and (not channel_id or m.get("channel_id") == channel_id)
            ]
            inbox[:] = messages[limit:]
        taken = [{k: v for k, v in m.items() if k != "sign_in"} for m in messages[:limit]]
        return taken, oldest

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a DingTalk text message via the incoming webhook.

        Custom-robot webhooks are bound to a fixed group chat at
        creation, so ``channel_id`` and ``thread_ts`` are ignored.

        Raises:
            RuntimeError: If the webhook request fails or DingTalk
                returns a non-zero ``errcode``.
        """
        self._post_payload({"msgtype": "text", "text": {"content": text}})

    def disconnect(self) -> None:
        """Stop the embedded callback server and release backend resources."""
        self._webhook_server, self._webhook_thread = stop_http_server(
            self._webhook_server, self._webhook_thread
        )

    def post_message(self, text: str, at_mobiles: str = "", at_all: bool = False) -> str:
        """Send a text message to the DingTalk group via the robot webhook.

        Args:
            text: Message text.
            at_mobiles: Comma-separated mobile numbers to @-mention (optional).
            at_all: Whether to @-mention everyone in the group.

        Returns:
            JSON string with ok status.
        """
        try:
            payload: dict[str, Any] = {
                "msgtype": "text",
                "text": {"content": text},
                "at": {
                    "atMobiles": [m.strip() for m in at_mobiles.split(",") if m.strip()],
                    "isAtAll": at_all,
                },
            }
            self._post_payload(payload)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def post_markdown(self, title: str, text: str) -> str:
        """Send a markdown message to the DingTalk group via the robot webhook.

        Args:
            title: Message title shown in the chat list.
            text: Markdown-formatted message body.

        Returns:
            JSON string with ok status.
        """
        try:
            payload = {"msgtype": "markdown", "markdown": {"title": title, "text": text}}
            self._post_payload(payload)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


class DingTalkAgent(BaseChannelAgent):
    """Channel agent with DingTalk group-robot tools."""

    channel_system_prompt = (
        "You are chatting via a DingTalk group robot. Messages support "
        "plain text and DingTalk-flavored markdown; use post_message for "
        "text (with optional @-mentions by mobile number) and "
        "post_markdown for formatted content."
    )

    def __init__(self) -> None:
        super().__init__("DingTalk Agent")
        self._backend = DingTalkChannelBackend()
        cfg = _config.load()
        if cfg:
            self._backend._webhook_url = cfg["webhook_url"]
            self._backend._secret = cfg.get("secret", "")
            self._backend._outgoing_token = cfg.get("outgoing_token", "")
            self._backend._port = _port_from_config(cfg)

    def _is_authenticated(self) -> bool:
        """Return True if the backend is authenticated."""
        return bool(self._backend._webhook_url)

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_dingtalk_auth() -> str:
            """Check if DingTalk is configured.

            Returns:
                Configuration status or instructions.
            """
            if not agent._backend._webhook_url:
                return (
                    "Not configured for DingTalk. Use authenticate_dingtalk() to configure.\n"
                    "You need the custom robot webhook URL from DingTalk group settings > "
                    "Group Assistant > Add Robot > Custom, plus its signing secret if "
                    "signature security is enabled."
                )
            return json.dumps(
                {
                    "ok": True,
                    "webhook_url": agent._backend._webhook_url[:50] + "...",
                }
            )

        def authenticate_dingtalk(
            webhook_url: str, secret: str = "", outgoing_token: str = "", port: str = ""
        ) -> str:
            """Configure the DingTalk group robot.

            Args:
                webhook_url: DingTalk custom-robot incoming webhook URL.
                secret: Optional robot signing secret for outbound requests.
                outgoing_token: Optional outgoing-robot token for verifying
                    inbound callback signatures.
                port: Optional local port for the inbound callback server
                    (default 18084).

            Returns:
                Configuration result or error message.
            """
            if not webhook_url.strip():
                return "webhook_url cannot be empty."
            try:
                port_num = int(port.strip() or _DEFAULT_WEBHOOK_PORT)
            except ValueError:
                return f"port must be an integer, got {port!r}."
            if not 1 <= port_num <= 65535:
                return f"port must be an integer in 1..65535, got {port!r}."
            agent._backend._webhook_url = webhook_url.strip()
            agent._backend._secret = secret.strip()
            agent._backend._outgoing_token = outgoing_token.strip()
            agent._backend._port = port_num
            inbox = _config.account_path(INBOX_FILE)
            # One step under the inbox lock, where a callback is admitted: the
            # messages kept for the configuration that is replaced go with it,
            # and its listeners keep nothing more (their ``sign_in`` is another).
            with config_file_lock(inbox):
                _config.save(
                    {
                        "webhook_url": webhook_url.strip(),
                        "secret": secret.strip(),
                        "outgoing_token": outgoing_token.strip(),
                        "port": str(agent._backend._port),
                        "sign_in": secrets.token_hex(8),
                    }
                )
                inbox.unlink(missing_ok=True)
            return json.dumps({"ok": True, "message": "DingTalk configured."})

        def clear_dingtalk_auth() -> str:
            """Clear the stored DingTalk configuration.

            Returns:
                Status message.
            """
            inbox = _config.account_path(INBOX_FILE)
            # One step under the inbox lock: a message that is being kept is
            # written first, and one kept for a sign-in that follows stays.
            with config_file_lock(inbox):
                _config.clear()
                inbox.unlink(missing_ok=True)
            agent._backend._webhook_url = ""
            agent._backend._secret = ""
            agent._backend._outgoing_token = ""
            agent._backend._port = _DEFAULT_WEBHOOK_PORT
            return "DingTalk configuration cleared."

        return [check_dingtalk_auth, authenticate_dingtalk, clear_dingtalk_auth]


def _make_backend() -> DingTalkChannelBackend:
    """Create a configured backend for channel poll mode."""
    backend = DingTalkChannelBackend()
    cfg = _config.load()
    if not cfg:
        print("Not configured. Run: kiss-dingtalk -t 'authenticate'")
        sys.exit(1)
    backend._webhook_url = cfg["webhook_url"]
    backend._secret = cfg.get("secret", "")
    backend._outgoing_token = cfg.get("outgoing_token", "")
    backend._port = _port_from_config(cfg)
    return backend


def main() -> None:
    """Run the DingTalkAgent from the command line with chat persistence."""
    channel_main(
        DingTalkAgent,
        "kiss-dingtalk",
        channel_name="DingTalk",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

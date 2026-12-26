# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Weixin Agent — channel agent for WeChat Official Accounts.

Provides access to a WeChat Official Account via the customer-service
message API and a plaintext callback server for inbound messages.
Stores config in ``$KISS_HOME/third_party_agents/weixin/config.json``.

Outbound messages use the cached ``cgi-bin/token`` access token and the
``cgi-bin/message/custom/send`` endpoint.  Inbound messages arrive on an
embedded HTTP callback server: GET requests answer the WeChat URL
verification handshake (SHA-1 over the sorted ``[token, timestamp,
nonce]`` triple), POST requests carry plaintext WeChat XML which is
normalized and queued for :meth:`WeixinChannelBackend.poll_messages`.
When a callback token is configured, POST requests must carry the same
valid query-string signature as the GET handshake or they are rejected
with 401.  XML bodies containing DTDs are dropped without parsing.

Usage::

    agent = WeixinAgent()
    agent.run(prompt_template="Send 'Hello!' to openid oX1234")
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import sys
import threading
import time
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import parse_qs, urlparse

import requests

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._account_inbox import (
    InboxBackend,
    drop_account_inbox,
    keep_message,
    replace_sign_in,
    sign_in_change,
    sign_in_id,
)
from kiss.agents.third_party_agents._backend_utils import (
    DeadlineRequestHandler,
    ThreadedHTTPServer,
    announced_length,
    drain_request_body,
    read_body,
    start_http_server,
    stop_http_server,
)
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    channel_main,
)
from kiss.core.brand import HOME_DIR
from kiss.core.browser_handoff import portal_handoff
from kiss.core.config import kiss_home

logger = logging.getLogger(__name__)

_DEFAULT_CALLBACK_PORT = "18085"
_DEFAULT_API_BASE = "https://api.weixin.qq.com"
_MAX_BODY_BYTES = 1024 * 1024
_MAX_INBOX_MESSAGES = 1000

_WEIXIN_DIR = kiss_home() / "third_party_agents" / "weixin"
_config = ChannelConfig(_WEIXIN_DIR, ("appid", "appsecret"))


class WeixinSea(ChannelSea):
    """The ``/weixin`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/weixin help``."""
        return (
            "Sends customer-service messages from a WeChat Official Account (appid and appsecret "
            f"in ~/{HOME_DIR}/third_party_agents/weixin/config.json) and receives "
            "inbound messages on an "
            'embedded callback server; use it with `run_agent(agent="weixin", task=...)` or the '
            '`kiss-weixin -t "<task>"` CLI (`kiss-weixin --channel <openid>` polls for new '
            "messages and answers them)."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Weixin channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + WeixinAgent()._get_tools()

    def system_prompt(self, system_prompt: str) -> str:
        """Return the channel guidance appended to the run's system prompt."""
        return system_prompt + "\n\n" + WeixinAgent.channel_system_prompt


def _verification_signature(token: str, timestamp: str, nonce: str) -> str:
    """Compute the WeChat callback verification signature.

    Args:
        token: The configured callback token.
        timestamp: The ``timestamp`` query parameter.
        nonce: The ``nonce`` query parameter.

    Returns:
        SHA-1 hex digest over the sorted, concatenated triple.
    """
    return hashlib.sha1("".join(sorted([token, timestamp, nonce])).encode("utf-8")).hexdigest()


def _keep_xml_message(raw: bytes, sign_in: str | None) -> bool:
    """Parse a plaintext WeChat XML payload and keep its message in the account's inbox file.

    A gateway tick polls once and exits; the message waits in the file
    for the poll of a later tick's backend.  DTD-bearing payloads are
    dropped without parsing (entity-expansion defusing); malformed XML
    is ignored.

    Args:
        raw: The request body.
        sign_in: The :func:`sign_in_id` of the sign-in the request was
            checked against.

    Returns:
        False when the payload has a message that was not kept, and so
        must not be acknowledged: the inbox is full, the sign-in was
        cleared or replaced meanwhile, or the file cannot be written
        (the account was deleted).  True when it was kept or dropped.
    """
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        logger.warning("Dropped Weixin callback payload containing a DTD")
        return True
    try:
        root = ET.fromstring(raw.decode("utf-8"))
    except (ET.ParseError, UnicodeDecodeError):
        logger.warning("Dropped malformed Weixin callback XML")
        return True
    if root.tag != "xml":
        return True
    fields = {child.tag: (child.text or "") for child in root}
    from_user = fields.get("FromUserName", "")
    message = {
        "ts": fields.get("CreateTime", ""),
        "user": from_user,
        "text": fields.get("Content", ""),
        "channel_id": from_user,
        "msg_type": fields.get("MsgType", ""),
        "msg_id": fields.get("MsgId", ""),
    }
    return keep_message(_config, message, _MAX_INBOX_MESSAGES, sign_in)


def _is_valid_port(port: str) -> bool:
    """Return True if ``port`` is a decimal integer between 1 and 65535."""
    return port.isascii() and port.isdigit() and 1 <= int(port) <= 65535


class WeixinChannelBackend(InboxBackend):
    """Channel backend for the WeChat Official Account platform.

    Sends messages via the customer-service message API (with an
    in-memory cached access token) and receives messages via an
    embedded plaintext callback HTTP server, which keeps them in the
    account's inbox file until a poll takes them
    (:meth:`.InboxBackend.poll_messages`).
    """

    _inbox_config = _config

    def __init__(self) -> None:
        self._appid: str = ""
        self._appsecret: str = ""
        self._callback_token: str = ""
        self._port: str = _DEFAULT_CALLBACK_PORT
        self._api_base: str = _DEFAULT_API_BASE
        self._access_token: str = ""
        self._token_expiry: float = 0.0
        # ``_token_lock`` makes a token refresh single-flight and is held across
        # its network call; ``_account_lock`` guards the account (appid, secret,
        # API base) together with its cached token, and never across a call.
        self._token_lock = threading.Lock()
        self._account_lock = threading.Lock()
        self._callback_server: ThreadedHTTPServer | None = None
        self._callback_thread: threading.Thread | None = None
        self._connection_info: str = ""

    def _apply_config(self, cfg: dict[str, str], sign_in: str) -> None:
        """Copy config values onto the backend; a config without account clears it.

        The cached access token belongs to the account it was fetched
        for (appid, secret, API base): it is dropped when any of them
        changes, so another account fetches its own.

        Args:
            cfg: The config to apply.
            sign_in: The :func:`sign_in_id` read before *cfg* was: a
                callback is checked against the token of *cfg* and kept
                under this id, so not for a sign-in that replaced it.
        """
        account = (
            cfg["appid"],
            cfg["appsecret"],
            (cfg.get("api_base", "") or _DEFAULT_API_BASE).rstrip("/"),
        )
        with self._account_lock:
            if account != (self._appid, self._appsecret, self._api_base):
                self._access_token = ""
                self._token_expiry = 0.0
            self._appid, self._appsecret, self._api_base = account
            self._callback_token = cfg.get("callback_token", "")
            self._sign_in = sign_in
            self._port = cfg.get("port", "") or _DEFAULT_CALLBACK_PORT

    def _load_config(self) -> bool:
        """Apply the stored config, with the id of its sign-in; False when there is none."""
        sign_in = sign_in_id(_config)  # read first: a later replacement makes it stale
        cfg = _config.load()
        if cfg:
            self._apply_config(cfg, sign_in)
        return bool(cfg)

    def connect(self) -> bool:
        """Load the Weixin config and start the inbound callback server."""
        if not self._load_config():
            self._connection_info = "No Weixin config found."
            return False
        self._connection_info = f"Weixin configured for appid {self._appid}"
        if not self._start_callback_server():
            return False
        return True

    def _start_callback_server(self) -> bool:
        """Start the WeChat callback HTTP server on the configured port."""
        backend = self

        class Handler(DeadlineRequestHandler):  # a sender that stalls or trickles is dropped
            def do_GET(self) -> None:  # noqa: N802 - http.server naming
                """Answer the WeChat URL verification handshake."""
                params = parse_qs(urlparse(self.path).query)
                signature = params.get("signature", [""])[0]
                timestamp = params.get("timestamp", [""])[0]
                nonce = params.get("nonce", [""])[0]
                echostr = params.get("echostr", [""])[0]
                expected = _verification_signature(backend._callback_token, timestamp, nonce)
                if not hmac.compare_digest(expected, signature):
                    self.send_response(401)
                    self.end_headers()
                    return
                body = echostr.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802 - http.server naming
                """Authenticate and keep an inbound plaintext WeChat XML message.

                A rejection path with a parseable ``Content-Length``
                drains the (bounded) unread request body after sending
                the response — see ``drain_request_body`` — so the
                client reads the status code instead of a connection
                reset.  A message is acknowledged only once it is in
                the account's inbox file, else 503: WeChat sends it again.
                A body the sender did not send whole is refused with 400.
                """
                length = announced_length(self)
                with backend._account_lock:  # the token and the sign-in it is of, as one
                    token, sign_in = backend._callback_token, backend._sign_in
                if token:
                    params = parse_qs(urlparse(self.path).query)
                    signature = params.get("signature", [""])[0]
                    timestamp = params.get("timestamp", [""])[0]
                    nonce = params.get("nonce", [""])[0]
                    expected = _verification_signature(token, timestamp, nonce)
                    if not hmac.compare_digest(expected, signature):
                        self.send_response(401)
                        self.end_headers()
                        drain_request_body(self, length)
                        return
                if length is None:
                    self.send_response(400)
                    self.end_headers()
                    return
                if length > _MAX_BODY_BYTES:
                    self.send_response(413)
                    self.end_headers()
                    drain_request_body(self, length)
                    return
                raw = read_body(self, length)
                if raw is None or not _keep_xml_message(raw, sign_in):
                    self.send_response(400 if raw is None else 503)
                    self.end_headers()
                    return
                body = b"success"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:  # type: ignore[override]
                pass

        self.disconnect()
        self._callback_server, self._callback_thread, error = start_http_server(
            ("0.0.0.0", self._port),
            Handler,
            log=logger,
            started_log="Weixin callback server started on port %s",
            error_prefix="Weixin callback bind failed",
            error_log="Could not start Weixin callback server: %s",
            catch=(OSError, ValueError, OverflowError),
        )
        if error is not None:
            self._connection_info = error
            return False
        return True

    def _session(self) -> tuple[str, str]:
        """Return the API base and an access token of one account, refreshing a stale token.

        Both come from one look at the account, so a request is never
        sent to one account's API with another's token.  A token
        fetched for an account that was replaced or cleared meanwhile is
        handed to the request that asked for it but not cached: the
        clear does not wait for the fetch, and the next account fetches
        its own.

        Raises:
            RuntimeError: If the token endpoint returns an error.
        """
        with self._token_lock:
            now = time.time()
            with self._account_lock:
                account = (self._appid, self._appsecret, self._api_base)
                if self._access_token and now < self._token_expiry:
                    return self._api_base, self._access_token
            appid, appsecret, api_base = account
            resp = requests.get(
                f"{api_base}/cgi-bin/token",
                params={"grant_type": "client_credential", "appid": appid, "secret": appsecret},
                timeout=30,
            )
            data = resp.json()
            token = str(data.get("access_token", "") or "")
            if not token:
                raise RuntimeError(f"Weixin access token fetch failed: {data}")
            with self._account_lock:
                if account == (self._appid, self._appsecret, self._api_base):
                    self._access_token = token
                    self._token_expiry = now + float(data.get("expires_in", 7200)) - 60.0
            return api_base, token

    def _send_custom_text(self, openid: str, text: str) -> dict[str, Any]:
        """Send a customer-service text message, raising on API errors.

        Raises:
            RuntimeError: If the HTTP status is not 200 or the API
                reports a non-zero ``errcode``.
        """
        api_base, token = self._session()
        resp = requests.post(
            f"{api_base}/cgi-bin/message/custom/send",
            params={"access_token": token},
            json={"touser": openid, "msgtype": "text", "text": {"content": text}},
            timeout=30,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Weixin send failed: HTTP {resp.status_code}")
        data: dict[str, Any] = resp.json()
        if data.get("errcode", 0) != 0:
            raise RuntimeError(f"Weixin send failed: {data}")
        return data

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a text message to a follower's openid.

        WeChat customer-service messages have no threads, so
        ``thread_ts`` is ignored.

        Raises:
            RuntimeError: If the API reports a non-zero ``errcode``.
        """
        self._send_custom_text(channel_id, text)

    def disconnect(self) -> None:
        """Stop the embedded callback server and release backend resources."""
        self._callback_server, self._callback_thread = stop_http_server(
            self._callback_server, self._callback_thread
        )

    def send_text_message(self, openid: str, text: str) -> str:
        """Send a text message to a WeChat follower.

        Args:
            openid: The follower's openid.
            text: Message text.

        Returns:
            JSON string with ok status.
        """
        try:
            self._send_custom_text(openid, text)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_user_info(self, openid: str) -> str:
        """Fetch a WeChat follower's profile.

        Args:
            openid: The follower's openid.

        Returns:
            JSON string with ok status and the user profile.
        """
        try:
            api_base, token = self._session()
            resp = requests.get(
                f"{api_base}/cgi-bin/user/info",
                params={"access_token": token, "openid": openid, "lang": "en"},
                timeout=30,
            )
            data = resp.json()
            if data.get("errcode", 0) != 0:
                return json.dumps({"ok": False, "error": str(data)})
            return json.dumps({"ok": True, "user": data})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


class WeixinAgent(BaseChannelAgent):
    """Channel agent with WeChat Official Account tools."""

    channel_system_prompt = (
        "You are chatting through a WeChat Official Account. Messages are "
        "plain text sent to follower openids via the customer-service API; "
        "there are no threads or rich formatting."
    )

    def __init__(self) -> None:
        super().__init__("Weixin Agent")
        self._backend = WeixinChannelBackend()
        self._backend._load_config()

    def _is_authenticated(self) -> bool:
        """Return True if the backend is authenticated."""
        return bool(self._backend._appid and self._backend._appsecret)

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_weixin_auth() -> str:
            """Check if the WeChat Official Account is configured.

            Returns:
                Configuration status or instructions.
            """
            if not agent._is_authenticated():
                return (
                    "Not configured for Weixin. Use authenticate_weixin() to configure.\n"
                    "You need the AppID and AppSecret of a WeChat Official Account "
                    "from https://mp.weixin.qq.com (Settings > Basic Configuration)."
                    + "\n"
                    + portal_handoff("https://mp.weixin.qq.com")
                )
            return json.dumps(
                {
                    "ok": True,
                    "appid": agent._backend._appid,
                    "port": agent._backend._port,
                    "api_base": agent._backend._api_base,
                }
            )

        def authenticate_weixin(
            appid: str,
            appsecret: str,
            callback_token: str = "",
            port: str = "",
            api_base: str = "",
        ) -> str:
            """Configure the WeChat Official Account credentials.

            Args:
                appid: Official Account AppID.
                appsecret: Official Account AppSecret.
                callback_token: Optional token for callback URL verification.
                port: Optional inbound callback server port (default 18085).
                api_base: Optional API base URL (default https://api.weixin.qq.com).

            Returns:
                Configuration result or error message.
            """
            if not appid.strip() or not appsecret.strip():
                return "appid and appsecret cannot be empty."
            port_value = port.strip() or _DEFAULT_CALLBACK_PORT
            if not _is_valid_port(port_value):
                return f"Invalid port {port_value!r}: must be an integer between 1 and 65535."
            cfg = {
                "appid": appid.strip(),
                "appsecret": appsecret.strip(),
                "callback_token": callback_token.strip(),
                "port": port_value,
                "api_base": (api_base.strip() or _DEFAULT_API_BASE).rstrip("/"),
            }
            with sign_in_change(_config):
                replace_sign_in(_config, cfg, "appid")  # another account's inbox goes with it
                agent._backend._apply_config(cfg, sign_in_id(_config))
            return json.dumps({"ok": True, "message": "Weixin configured."})

        def clear_weixin_auth() -> str:
            """Clear the stored Weixin configuration.

            Returns:
                Status message.
            """
            with sign_in_change(_config):
                _config.clear()
                drop_account_inbox(_config)
                agent._backend._apply_config({"appid": "", "appsecret": ""}, sign_in_id(_config))
            return "Weixin configuration cleared."

        return [check_weixin_auth, authenticate_weixin, clear_weixin_auth]


def _make_backend() -> WeixinChannelBackend:
    """Create a configured backend for channel poll mode."""
    backend = WeixinChannelBackend()
    if not backend._load_config():
        print("Not configured. Run: kiss-weixin -t 'authenticate'")
        sys.exit(1)
    return backend


def main() -> None:
    """Run the WeixinAgent from the command line with chat persistence."""
    channel_main(
        WeixinAgent,
        "kiss-weixin",
        channel_name="Weixin",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

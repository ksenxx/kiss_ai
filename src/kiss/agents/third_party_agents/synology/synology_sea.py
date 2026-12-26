# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Synology Chat Agent — channel agent with Synology Chat webhook API.

Provides access to Synology Chat via incoming and outgoing webhooks.
Stores config in ``$KISS_HOME/third_party_agents/synology/config.json``.

Usage::

    agent = SynologyChatAgent()
    agent.run(prompt_template="Send a message to the team")
"""

from __future__ import annotations

import json
import logging
import sys
import threading
from typing import Any
from urllib.parse import parse_qs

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
    clear_enrollment,
    config_file_lock,
    enroll_credential,
    write_private_file,
)
from kiss.core.config import kiss_home

logger = logging.getLogger(__name__)

_DEFAULT_WEBHOOK_PORT = 18083
# Most received messages kept for a poll; a webhook call beyond it is answered 503.
_MAX_INBOX_MESSAGES = 1000
# Longest webhook call read: a chat message and its few form fields.
_MAX_BODY_BYTES = 1024 * 1024

_SYNOLOGY_DIR = kiss_home() / "third_party_agents" / "synology"
_config = ChannelConfig(_SYNOLOGY_DIR, ("webhook_url",))


def _webhook_port(cfg: dict[str, Any]) -> int:
    """Return the configured ``webhook_port`` (0 = OS-assigned), or the default.

    A missing, non-numeric or out-of-range value falls back to
    ``_DEFAULT_WEBHOOK_PORT`` so a bad config file still starts the
    server.
    """
    try:
        port = int(cfg.get("webhook_port") or _DEFAULT_WEBHOOK_PORT)
    except ValueError:
        return _DEFAULT_WEBHOOK_PORT
    return port if 0 <= port <= 65535 else _DEFAULT_WEBHOOK_PORT


def _keep_webhook_port(cfg: dict[str, str]) -> dict[str, str]:
    """Return *cfg* plus the stored ``webhook_port``; call under :func:`.sign_in_change`.

    The receiver's port is a setting of this machine, not of a sign-in:
    signing in again, with the same webhook URL or another one, keeps it.

    Args:
        cfg: The config a sign-in is about to save.

    Returns:
        *cfg*, with the stored ``webhook_port`` when there is one.
    """
    port = (_config.load_metadata() or {}).get("webhook_port")
    return {**cfg, "webhook_port": port} if port else cfg


class SynologySea(ChannelSea):
    """The ``/synology`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/synology help``."""
        return (
            "Sends messages to Synology Chat through an incoming webhook and receives messages "
            "from an outgoing webhook through an embedded HTTP server; use it as "
            'run_agent(agent="synology", task="...") or the `kiss-synology` CLI '
            "(`-t <task>` for one task, `--channel <id>` for a poll tick)."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Synology Chat channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + SynologyChatAgent()._get_tools()


def _embedded_token(webhook_url: str) -> str:
    """Return the ``token`` query parameter embedded in a webhook URL.

    Synology Chat incoming-webhook URLs carry their secret as a
    ``token=...`` query parameter; in Muse mode that secret moves into
    the vault and the stored URL keeps only the non-secret parts.

    Args:
        webhook_url: The configured incoming webhook URL.

    Returns:
        The embedded token, or ``""`` when the URL carries none.
    """
    from urllib.parse import parse_qs, urlsplit

    values = parse_qs(urlsplit(webhook_url).query).get("token", [])
    return values[0] if values else ""


def _scrub_config_webhook_token() -> None:
    """Remove the vault-migrated embedded ``token`` from the webhook URL.

    Finishes the Muse migration automatically: ``config.json`` keeps the
    webhook URL minus its secret query parameter (plus the separate,
    inbound-only outgoing-webhook verification ``token``, which never
    leaves this machine).  The caller holds the config's lock from
    before it read the URL whose token it moved to the vault, so the
    file rewritten here is the one that was migrated.
    """
    from kiss.agents.third_party_agents.muse_auth._common import strip_url_query_param

    try:
        cfg = json.loads(_config.path.read_text())
    except (OSError, ValueError):
        return
    if not isinstance(cfg, dict) or not _embedded_token(str(cfg.get("webhook_url", ""))):
        return
    cfg["webhook_url"] = strip_url_query_param(str(cfg["webhook_url"]), "token")
    # Non-secret migration marker: distinguishes a Muse-scrubbed URL
    # (which may reuse its vault credential) from an explicitly
    # tokenless webhook URL (which must never revive a stale one).
    cfg["muse"] = "1"
    # The raw primitive: the lock is held, and it is not reentrant.
    write_private_file(_config.path, json.dumps({k: str(v) for k, v in cfg.items()}, indent=2))


class SynologyChatChannelBackend(InboxBackend):
    """Channel backend for Synology Chat webhooks.

    Sends messages via the incoming webhook URL. Receives messages
    via a webhook server (outgoing webhook from Synology Chat), which
    keeps them in the account's inbox; a poll takes those of its channel
    and leaves the others for the gateways of their channels
    (:meth:`.InboxBackend.poll_messages`).
    """

    _inbox_config = _config
    _inbox_chat_key = "channel_id"
    _inbox_keeps_other_chats = True

    def __init__(self) -> None:
        self._webhook_url: str = ""
        self._token: str = ""
        self._http_obj: Any = requests
        self._muse: bool = False
        self._lazy_muse: bool = False
        self._wire_lock = threading.Lock()
        self._surrogate: str = ""
        self._webhook_server: ThreadedHTTPServer | None = None
        self._webhook_thread: threading.Thread | None = None
        self._send_lock = threading.Lock()
        self._connection_info: str = ""

    def _wire_deferred(self) -> None:
        """Run the wiring :class:`SynologyChatAgent` deferred, once, before the first request.

        The agent sets ``_lazy_muse`` instead of wiring at construction,
        so building it for its tool list (``sea lint``, ``sea docs``,
        run start) touches no daemon.  Concurrent first requests wait on
        the lock and share the one surrogate; :meth:`_wire_muse`
        publishes ``_webhook_url`` last, so a request that sees it set
        sees the whole wired state (boundary or tokenless-direct).

        Raises:
            MuseAuthError: When the webhook cannot be wired, so no
                request leaves on a half-wired transport.
        """
        if not self._lazy_muse or self._webhook_url:
            return
        with self._wire_lock:
            if not self._webhook_url and not self._wire_muse():
                from kiss.agents.third_party_agents.muse_auth.client import MuseAuthError

                raise MuseAuthError(self._connection_info)

    @property
    def _http(self) -> Any:
        """The HTTP session: ``requests`` or the Muse boundary session (wired on first use)."""
        self._wire_deferred()
        return self._http_obj

    @_http.setter
    def _http(self, http: Any) -> None:
        self._http_obj = http

    def _headers(self) -> dict[str, str]:
        """Return per-request headers: the surrogate bearer in Muse mode.

        Returns:
            ``{"Authorization": "Bearer <surrogate>"}`` in Muse mode
            (the daemon validates and strips it, then splices the real
            ``token=`` query parameter into the webhook URL), else
            ``{}``.
        """
        if self._muse:
            return {"Authorization": f"Bearer {self._surrogate}"}
        return {}

    def _wire_direct(self, webhook_url: str) -> None:
        """Wire the legacy direct path, resetting any earlier Muse state.

        A re-wire after a tokenless rotation must not keep sending
        through the boundary with a stale surrogate.

        Args:
            webhook_url: The tokenless incoming webhook URL to use.
        """
        self._muse = False
        self._surrogate = ""
        self._http = requests
        # Published last (see ``_wire_deferred``).
        self._webhook_url = webhook_url

    def _wire_muse(self) -> bool:
        """Wire the Muse boundary for the configured incoming webhook.

        A ``token=`` query parameter still embedded in the configured
        webhook URL is the newest user intent (initial migration, or a
        rotation done while Muse was off): it is enrolled as a
        query-kind credential bound to the webhook's origin (flagged as
        a consent-scoped insecure host when the URL is plain ``http`` to
        a non-loopback host), and the stored URL keeps only the
        non-secret parts plus a ``muse`` migration marker.  A tokenless
        webhook URL without that marker is explicit user intent to run
        without a secret and stays on the legacy direct path — a stale
        vault credential is never revived into it.  No network round
        trip happens here.

        The stored URL is read, its token moved to the vault and the URL
        scrubbed under the config's lock: a configuration that another
        agent saves meanwhile lands whole before all of it or whole
        after it, never between the token's enrollment and the scrub.

        Returns:
            True when the backend is usable (boundary-wired or
            tokenless-legacy); False on a missing/invalid config.
        """
        from kiss.agents.third_party_agents.muse_auth._common import (
            insecure_origin_hosts,
            origin_hosts,
            strip_url_query_param,
            valid_http_url,
        )
        from kiss.agents.third_party_agents.muse_auth.client import (
            MuseBoundarySession,
            mint_surrogate,
            store_credentials,
        )

        if not _config.path.exists():  # no lock file is made for a config that is gone
            self._connection_info = "No Synology Chat config found."
            return False
        self._sign_in = sign_in_id(_config)  # read first: a later replacement makes it stale
        with config_file_lock(_config.path):
            cfg = _config.load_metadata() or {}
            webhook_url = str(cfg.get("webhook_url") or "")
            if not webhook_url:
                self._connection_info = "No Synology Chat config found."
                return False
            # Validate before any credential state changes: a malformed
            # legacy URL must not auto-migrate the token into a host scope
            # Sentinel can never match, nor scrub it from the stored URL.
            if not valid_http_url(webhook_url):
                self._connection_info = (
                    f"Synology webhook URL {webhook_url!r} is not a valid http(s):// URL; "
                    "fix config.json and reconnect."
                )
                return False
            self._token = str(cfg.get("token") or "")
            embedded = _embedded_token(webhook_url)
            if embedded:
                store_credentials(
                    "synology",
                    {"kind": "query", "param": "token", "token": embedded},
                    [],
                    hosts=origin_hosts(webhook_url),
                    insecure_hosts=insecure_origin_hosts(webhook_url),
                )
            elif str(cfg.get("muse") or "") != "1":
                # A tokenless webhook URL without the Muse migration marker
                # is explicit user intent to run without a webhook secret
                # (a scrubbed URL always carries the marker).  Never revive
                # a stale vault credential into it.
                self._wire_direct(webhook_url)
                return True
            handle = mint_surrogate("synology")
            if handle is None:
                # The marker says the webhook token was moved to the vault;
                # with the vault entry gone there is no credential, so no
                # request may leave on the direct path.
                self._connection_info = (
                    "Synology webhook token missing from the Muse vault; "
                    "reauthentication required (authenticate_synology with the "
                    "webhook URL including its token)."
                )
                return False
            _scrub_config_webhook_token()
        self._surrogate = handle.token
        self._http = MuseBoundarySession("synology")
        self._muse = True
        # Published last (see ``_wire_deferred``).
        self._webhook_url = strip_url_query_param(webhook_url, "token")
        return True

    def _prepare_delivery(self) -> bool:
        """Make the backend ready to send: the stored webhook, and no receiver.

        What a delivery (a cron job's result, a forwarded webhook) calls
        instead of :meth:`connect`: posting to the incoming webhook does
        not need the outgoing-webhook receiver, whose port a gateway of
        this account may be listening on.

        Returns:
            False, with the reason in ``_connection_info``, when no
            usable configuration is stored.
        """
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            return self._wire_muse()
        self._sign_in = sign_in_id(_config)  # read first: a later replacement makes it stale
        cfg = _config.load()
        if not cfg:
            self._connection_info = "No Synology Chat config found."
            return False
        self._webhook_url = cfg["webhook_url"]
        self._token = cfg.get("token", "")
        return True

    def connect(self) -> bool:
        """Load Synology config and start webhook server."""
        if not self._prepare_delivery():
            return False
        return self._start_webhook_server(_webhook_port(_config.load_metadata() or {}))

    def _start_webhook_server(self, port: int = _DEFAULT_WEBHOOK_PORT) -> bool:
        """Start the outgoing webhook HTTP server on *port* (0 = OS-assigned).

        On success ``connection_info`` names the port actually bound.
        A call whose length is missing, malformed or absurd is refused
        before any of its body is read (a negative one used to be read
        until the sender closed), and so is a body the sender did not
        send whole.
        """
        backend = self

        class Handler(DeadlineRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - http.server naming
                length = announced_length(self)
                if length is None or length > _MAX_BODY_BYTES:
                    self.send_response(400 if length is None else 413)
                    self.end_headers()
                    drain_request_body(self, length)  # lets the sender read the status
                    return
                body = read_body(self, length)
                if body is None:
                    self.send_response(400)
                    self.end_headers()
                    return
                kept = True
                try:
                    params = parse_qs(body.decode("utf-8"))
                    if "payload" in params:
                        payload: dict[str, Any] = json.loads(params["payload"][0])
                    else:
                        payload = {k: v[0] for k, v in params.items()}
                    token = str(payload.get("token", ""))
                    if not backend._token or token == backend._token:  # pragma: no branch
                        kept = keep_message(
                            _config,
                            {
                                "ts": str(payload.get("timestamp", "")),
                                "user": str(payload.get("user_id", "")),
                                "username": str(payload.get("username", "")),
                                "text": str(payload.get("text", "")),
                                "channel_id": str(payload.get("channel_id", "")),
                            },
                            _MAX_INBOX_MESSAGES,
                            backend._sign_in,
                        )
                except Exception:
                    pass
                # Acknowledged only once the message is in the inbox file.
                self.send_response(200 if kept else 503)
                self.end_headers()

            def log_message(self, *args: Any) -> None:  # type: ignore[override]
                pass

        self.disconnect()
        self._webhook_server, self._webhook_thread, error = start_http_server(
            ("0.0.0.0", port),
            Handler,
            log=logger,
            started_log="Synology Chat webhook server started on port %d",
            error_prefix="Synology webhook bind failed",
            error_log="Could not start Synology webhook server: %s",
        )
        if self._webhook_server is None:
            self._connection_info = str(error)
            return False
        bound = self._webhook_server.server_address[1]
        self._connection_info = f"Synology Chat configured (webhook port {bound})"
        return True

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a Synology Chat message via the incoming webhook.

        Incoming webhooks are bound to a fixed channel at creation, so
        ``channel_id`` is ignored.

        Raises:
            RuntimeError: If the webhook request fails.
        """
        self._post({"text": text})

    def _post(self, payload: dict[str, Any]) -> None:
        """Post *payload* to the incoming webhook.

        Synology answers a removed, expired or mistyped webhook with
        HTTP 200 and ``{"success": false, ...}``: that is a failure too.

        Raises:
            RuntimeError: If the webhook request fails.
        """
        with self._send_lock:
            resp = self._http.post(
                self._webhook_url,
                data={"payload": json.dumps(payload)},
                headers=self._headers(),
                timeout=30,
            )
        if resp.status_code != 200:
            raise RuntimeError(f"Synology Chat send failed: HTTP {resp.status_code}")
        try:
            data = resp.json()
        except ValueError:
            data = {}
        if isinstance(data, dict) and data.get("success") is False:
            raise RuntimeError(f"Synology Chat send failed: {data}")

    def disconnect(self) -> None:
        """Stop the embedded webhook server and release backend resources."""
        self._webhook_server, self._webhook_thread = stop_http_server(
            self._webhook_server, self._webhook_thread
        )

    def post_message(self, text: str, user_ids: str = "") -> str:
        """Send a message to Synology Chat via incoming webhook.

        Args:
            text: Message text.
            user_ids: Comma-separated user IDs to send to (optional).
                If empty, sends to the default channel.

        Returns:
            JSON string with ok status.
        """
        try:
            payload: dict[str, Any] = {"text": text}
            if user_ids:  # pragma: no branch
                payload["user_ids"] = [u.strip() for u in user_ids.split(",") if u.strip()]
            self._post(payload)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def send_file_message(self, text: str, file_url: str) -> str:
        """Send a message with a file attachment.

        Args:
            text: Message text.
            file_url: URL of the file to attach.

        Returns:
            JSON string with ok status.
        """
        try:
            self._post({"text": text, "file_url": file_url})
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


def _muse_authenticate(
    backend: SynologyChatChannelBackend, webhook_url: str, outgoing_token: str
) -> str:
    """Enroll a Synology webhook secret into the Muse vault.

    The ``token=`` query parameter embedded in the incoming webhook URL
    goes straight into the vault as a query-kind credential bound to the
    webhook's origin; ``config.json`` stores the URL without it (written
    first, so a failed enrollment leaves no new secret on disk).  The
    separate *outgoing_token* only verifies inbound webhook posts and
    never leaves this machine, so it stays in the config.  A webhook URL
    with no embedded token has no secret to protect: it is stored as-is
    on the legacy direct path and any stale vault credential is cleared
    so it cannot be revived into the new URL.  Either way the file and
    the vault change as one enrollment under the config's lock
    (:func:`enroll_credential`): a failed one leaves the configuration
    that was stored before it, and one that another agent makes
    meanwhile, or a clear, lands whole before or after it
    (:func:`.sign_in_change`).  What was received for another webhook
    URL does not stay in the inbox.  Like
    the legacy tool, no validation request is sent — an incoming webhook
    has no read endpoint.

    Args:
        backend: The agent's Synology backend to (re)wire.
        webhook_url: Synology Chat incoming webhook URL.
        outgoing_token: Optional outgoing-webhook verification token.

    Returns:
        JSON string with the configuration result.
    """
    from kiss.agents.third_party_agents.muse_auth._common import (
        insecure_origin_hosts,
        origin_hosts,
        strip_url_query_param,
        valid_credential_value,
        valid_http_url,
    )

    if not valid_http_url(webhook_url):
        return json.dumps(
            {"ok": False, "error": f"{webhook_url!r} is not a valid http(s):// webhook URL."}
        )
    embedded = _embedded_token(webhook_url)
    if embedded and not valid_credential_value(embedded):
        # Pre-validate with the vault's own rule so a doomed enrollment
        # never mutates the stored configuration first.
        return json.dumps(
            {
                "ok": False,
                "error": "the token= parameter embedded in the webhook URL contains "
                "control characters or stray whitespace; regenerate the webhook and retry.",
            }
        )
    cfg = {"webhook_url": strip_url_query_param(webhook_url, "token") if embedded else webhook_url}
    if embedded:
        cfg["muse"] = "1"
    if outgoing_token:
        cfg["token"] = outgoing_token
    try:
        with sign_in_change(_config):
            stored = str((_config.load_metadata() or {}).get("webhook_url") or "")
            cfg = _keep_webhook_port(cfg)
            if embedded:
                enroll_credential(
                    _config.path,
                    cfg,
                    "synology",
                    {"kind": "query", "param": "token", "token": embedded},
                    hosts=origin_hosts(webhook_url),
                    insecure_hosts=insecure_origin_hosts(webhook_url),
                )
            else:
                # Explicit tokenless configuration: drop any stale vault
                # credential instead of letting a later wire revive it into
                # the new URL.
                enroll_credential(_config.path, cfg, "synology", None)
            if strip_url_query_param(stored, "token") != cfg["webhook_url"]:
                drop_account_inbox(_config)
            # The wiring takes the config's lock itself, which is not reentrant.
            wired = backend._wire_muse()
        if wired:  # pragma: no branch - config was just saved
            return json.dumps({"ok": True, "message": "Synology Chat configured (Muse-auth)."})
        return json.dumps(  # pragma: no cover - defense in depth
            {"ok": False, "error": backend._connection_info}
        )
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)})


class SynologyChatAgent(BaseChannelAgent):
    """Channel agent with Synology Chat webhook tools."""

    def __init__(self) -> None:
        super().__init__("Synology Chat Agent")
        self._backend = SynologyChatChannelBackend()
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            # Muse-auth mode: the backend wires the webhook on first use
            # (see SynologyChatChannelBackend._http), so building the
            # tool list (``sea lint``, ``sea docs``, run start) touches
            # no daemon; the webhook secret never enters this process
            # once migrated.
            self._backend._lazy_muse = True
            return
        self._backend._sign_in = sign_in_id(_config)
        cfg = _config.load()
        if cfg:  # pragma: no branch
            self._backend._webhook_url = cfg["webhook_url"]
            self._backend._token = cfg.get("token", "")

    def _is_authenticated(self) -> bool:
        """Return True if the backend is wired or a valid webhook URL is configured."""
        if self._backend._webhook_url:
            return True
        if not self._backend._lazy_muse:
            return False
        from kiss.agents.third_party_agents.muse_auth._common import valid_http_url

        return valid_http_url(str((_config.load_metadata() or {}).get("webhook_url") or ""))

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_synology_auth() -> str:
            """Check if Synology Chat is configured.

            Returns:
                Configuration status or instructions.
            """
            if not agent._is_authenticated():  # pragma: no branch
                return (
                    "Not configured for Synology Chat. Use authenticate_synology() to configure.\n"
                    "You need the incoming webhook URL from Synology Chat > "
                    "Integration > Incoming Webhooks > Create."
                )
            # Before the first send the backend is not wired yet: show
            # the configured URL without any embedded token.
            from kiss.agents.third_party_agents.muse_auth._common import strip_url_query_param

            webhook_url = agent._backend._webhook_url or strip_url_query_param(
                str((_config.load_metadata() or {}).get("webhook_url") or ""), "token"
            )
            return json.dumps({"ok": True, "webhook_url": webhook_url[:50] + "..."})

        def authenticate_synology(webhook_url: str, token: str = "") -> str:
            """Configure Synology Chat webhook.

            Args:
                webhook_url: Synology Chat incoming webhook URL.
                token: Optional outgoing webhook token for verification.

            Returns:
                Configuration result or error message.
            """
            if not webhook_url.strip():  # pragma: no branch
                return "webhook_url cannot be empty."
            from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

            if muse_auth_enabled():
                return _muse_authenticate(agent._backend, webhook_url.strip(), token.strip())
            with sign_in_change(_config):  # saved and published as one step
                replace_sign_in(
                    _config,
                    _keep_webhook_port(
                        {"webhook_url": webhook_url.strip(), "token": token.strip()}
                    ),
                    "webhook_url",
                )
                agent._backend._webhook_url = webhook_url.strip()
                agent._backend._token = token.strip()
                agent._backend._sign_in = sign_in_id(_config)
            return json.dumps({"ok": True, "message": "Synology Chat configured."})

        def clear_synology_auth() -> str:
            """Clear the stored Synology Chat configuration.

            Returns:
                Status message.
            """
            with sign_in_change(_config):  # no setup lands between file, vault and inbox
                clear_enrollment(_config.path, "synology")
                drop_account_inbox(_config)
                agent._backend._webhook_url = ""
                agent._backend._token = ""
                agent._backend._surrogate = ""
                agent._backend._http = requests
                agent._backend._muse = False
                agent._backend._sign_in = sign_in_id(_config)
            return "Synology Chat configuration cleared."

        return [check_synology_auth, authenticate_synology, clear_synology_auth]


def _make_backend() -> SynologyChatChannelBackend:
    """Create a configured backend for channel poll mode."""
    backend = SynologyChatChannelBackend()
    if not backend._prepare_delivery():
        print("Not configured. Run: kiss-synology -t 'authenticate'")
        sys.exit(1)
    return backend


def main() -> None:
    """Run the SynologyChatAgent from the command line with chat persistence."""
    channel_main(
        SynologyChatAgent,
        "kiss-synology",
        channel_name="Synology Chat",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Webhook Routes Agent — channel agent for Hermes-style inbound webhooks.

Runs an embedded HTTP server that accepts ``POST /hook/<route-name>``
requests from external systems (GitHub, CI, monitoring, ...), verifies
an HMAC-SHA256 signature per route, and turns each accepted event into
a normalized channel message rendered from the route's prompt template.
Stores config in ``$KISS_HOME/third_party_agents/webhook/config.json``
(``port`` plus a JSON-encoded ``routes`` map).

Two signature schemes are supported per route:

- ``github``: ``X-Hub-Signature-256`` must equal
  ``"sha256=" + HMAC-SHA256(secret, raw_body)`` hex digest.
- ``generic``: ``X-Kiss-Timestamp`` (unix seconds, rejected when skewed
  more than 300 s) and ``X-Kiss-Signature`` equal to
  ``HMAC-SHA256(secret, f"{timestamp}." + raw_body)`` hex digest.

Additional per-route protections: 1 MB body cap (413, with missing /
malformed ``Content-Length`` rejected as 411/400 before reading),
duplicate delivery-id suppression via ``X-GitHub-Delivery`` /
``X-Kiss-Delivery`` scoped per route and recorded only after the event
is kept or delivered (LRU of 256; a retry that arrives while the first
attempt is still being handled waits for its outcome), rate limit of 60
accepted events per route per minute (429), and optional payload
filters (dot-path -> expected string) that silently drop non-matching
events.  Routes with ``deliver_module`` set are deliver-only: the
rendered text is pushed through that channel module's backend instead
of being kept for the agent, and delivery failure returns 502 so the
sender can retry.

An accepted event is answered 200 only once it is in the account's
inbox file (:func:`.account_inbox`), where it stays until a poll takes
it: a gateway tick polls once and exits, and the next tick's backend
finds what the listener accepted after that poll.  An event that cannot
be kept (inbox full, configuration cleared meanwhile) is answered 503.

Usage::

    agent = WebhookAgent()
    agent.run(prompt_template="Add a webhook route for GitHub pushes")
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import importlib
import json
import logging
import math
import re
import sys
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler
from typing import Any
from urllib.parse import urlsplit

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._account_inbox import (
    InboxBackend,
    drop_account_inbox,
    keep_message,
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
    config_file_lock,
    write_private_file,
)
from kiss.core.config import kiss_home

logger = logging.getLogger(__name__)

_DEFAULT_PORT = "18090"
_MAX_BODY_BYTES = 1024 * 1024
_MAX_DEDUP_IDS = 256
_MAX_INBOX_EVENTS = 1000
_DUPLICATE_WAIT_SECONDS = 30.0
_RATE_LIMIT_EVENTS = 60
_RATE_LIMIT_WINDOW_SECONDS = 60.0
_MAX_TIMESTAMP_SKEW_SECONDS = 300.0
_ROUTE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z0-9_][A-Za-z0-9_.\-]*)\}")
_MISSING = object()

_WEBHOOK_DIR = kiss_home() / "third_party_agents" / "webhook"
_config = ChannelConfig(_WEBHOOK_DIR, ("port",))


class WebhookSea(ChannelSea):
    """The ``/webhook`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/webhook help``."""
        return (
            "Runs an embedded HTTP server that accepts HMAC-SHA256-signed `POST /hook/<route>` "
            "webhooks (GitHub or generic scheme) and turns each event into a prompt rendered "
            "from the route's template, with tools to add, remove and list routes; use it as "
            '`run_agent(agent="webhook", task="Add a webhook route for GitHub pushes")` or '
            "through the `kiss-webhook` CLI."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the webhook channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + WebhookAgent()._get_tools()

    def system_prompt(self, system_prompt: str) -> str:
        """Return the channel guidance appended to the run's system prompt."""
        return system_prompt + "\n\n" + WebhookAgent.channel_system_prompt


def _parse_routes(cfg: dict[str, str] | None) -> dict[str, dict[str, Any]]:
    """Decode the JSON-encoded ``routes`` config value.

    Args:
        cfg: Loaded config dict, or ``None`` when unconfigured.

    Returns:
        Route-name -> route-definition map (empty on any problem).
    """
    if not cfg:
        return {}
    try:
        routes = json.loads(cfg.get("routes") or "{}")
    except ValueError:
        return {}
    if not isinstance(routes, dict):
        return {}
    return {str(k): v for k, v in routes.items() if isinstance(v, dict)}


@contextlib.contextmanager
def _stored_config() -> Iterator[dict[str, Any]]:
    """Yield the stored webhook config to change in place, under its file lock.

    The file is read and written back inside one :func:`config_file_lock`,
    so agents that each change one route or the port keep each other's
    changes, and the keys this module does not own (the channel defaults)
    survive.  Nothing is written when the block raises.

    Yields:
        The stored JSON object; empty when there is no readable config.
    """
    with config_file_lock(_config.path):
        try:
            cfg = json.loads(_config.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = {}
        if not isinstance(cfg, dict):
            cfg = {}
        yield cfg
        write_private_file(_config.path, json.dumps(cfg, indent=2))


def _stored_routes(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the routes of the stored config *cfg*.

    Raises:
        RuntimeError: If the webhook listener is not configured yet.
    """
    if not cfg.get("port"):
        raise RuntimeError("Not configured. Use authenticate_webhook() first.")
    return _parse_routes(cfg)


def _keep_event(message: dict[str, Any], sign_in: str | None) -> bool:
    """Append an accepted event to the account's inbox file, for a poll to take.

    Args:
        message: The normalized channel message of the event.
        sign_in: The :func:`sign_in_id` of the configuration whose route
            accepted the event.

    Returns:
        False when the event was not kept and so must not be acknowledged:
        the inbox is full, the configuration was cleared or replaced
        meanwhile, or the file cannot be written (the account was deleted).
    """
    return keep_message(_config, message, _MAX_INBOX_EVENTS, sign_in)


def _lookup(payload: Any, dot_path: str) -> Any:
    """Resolve a dot-path (e.g. ``pull_request.user.login``) in a JSON payload.

    Dict keys and integer list indices are supported.

    Args:
        payload: Decoded JSON payload.
        dot_path: Dot-separated path.

    Returns:
        The value at the path, or the module ``_MISSING`` sentinel.
    """
    current = payload
    for part in dot_path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return _MISSING
    return current


def _render_template(template: str, payload: Any) -> str:
    """Render ``{dot.path}`` placeholders in *template* from *payload*.

    ``{payload}`` expands to the full compact JSON; unknown placeholders
    are left verbatim.

    Args:
        template: Prompt template with ``{...}`` placeholders.
        payload: Decoded JSON payload.

    Returns:
        The rendered text.
    """
    compact = json.dumps(payload, separators=(",", ":"))

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key == "payload":
            return compact
        value = _lookup(payload, key)
        return match.group(0) if value is _MISSING else str(value)

    return _PLACEHOLDER_RE.sub(_replace, template)


class WebhookChannelBackend(InboxBackend):
    """Channel backend embedding an HTTP server for inbound webhooks.

    Each configured route (``POST /hook/<name>``) verifies an HMAC
    signature, applies payload filters, renders a prompt template, and
    keeps the result as a channel message in the account's inbox file
    (or delivers it through another channel module for deliver-only
    routes).  A poll takes the events of a route out of the inbox
    (:meth:`.InboxBackend.poll_messages`; the message's user is its route).
    """

    _inbox_config = _config

    def __init__(self) -> None:
        self._port: str = ""
        self._bound_port: int = 0
        self._routes: dict[str, dict[str, Any]] = {}
        self._server: ThreadedHTTPServer | None = None
        self._server_thread: threading.Thread | None = None
        self._state_lock = threading.Lock()
        self._seen_delivery_ids: OrderedDict[str, None] = OrderedDict()
        self._inflight_deliveries: dict[str, threading.Event] = {}
        self._accept_times: dict[str, deque[float]] = {}
        self._connection_info: str = ""

    def _load_config(self) -> bool:
        """Take over the stored port and routes with the id of their sign-in; False without any.

        An event is accepted by a route of this configuration and kept
        under its id, so not for a configuration that replaced it.
        """
        sign_in = sign_in_id(_config)  # read first: a later replacement makes it stale
        cfg = _config.load()
        if cfg:
            with self._state_lock:
                self._port, self._routes, self._sign_in = cfg["port"], _parse_routes(cfg), sign_in
        return bool(cfg)

    def connect(self) -> bool:
        """Load the webhook config and start the embedded HTTP server."""
        if not self._load_config():
            self._connection_info = "No webhook config found."
            return False
        return self._start_server()

    def _start_server(self) -> bool:
        """Bind and start the webhook HTTP server on the configured port."""
        backend = self

        class Handler(DeadlineRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - http.server naming
                self.unread_body_length: int | None = None
                status = backend._handle_request(self)
                self.send_response(status)
                self.end_headers()
                # A rejected request's body was never read; drain it
                # (bounded) AFTER the response so the client reads the
                # status code instead of a connection reset — see
                # ``drain_request_body``.
                drain_request_body(self, self.unread_body_length)

            def log_message(self, *args: Any) -> None:  # type: ignore[override]
                pass

        self.disconnect()
        self._server, self._server_thread, error = start_http_server(
            ("0.0.0.0", self._port),
            Handler,
            log=logger,
            started_log=None,
            error_prefix="Webhook server bind failed",
            error_log="Could not start webhook server: %s",
            catch=(OSError, ValueError),
        )
        if error is not None or self._server is None:
            self._connection_info = error or ""
            return False
        self._bound_port = self._server.server_address[1]
        self._connection_info = (
            f"Webhook server listening on port {self._bound_port} ({len(self._routes)} route(s))"
        )
        logger.info("%s", self._connection_info)
        return True

    def _handle_request(self, handler: BaseHTTPRequestHandler) -> int:
        """Process one inbound POST request and return the HTTP status code.

        A rejection leaves the request body unread; its parsed length is
        recorded on ``handler.unread_body_length`` so ``do_POST`` can
        drain it after sending the response (see
        :func:`drain_request_body`) and the client reads the status code
        instead of a connection reset.  A body the sender did not send
        whole is refused with 400.
        """
        path = urlsplit(handler.path).path
        length = announced_length(handler)
        handler.unread_body_length = length  # type: ignore[attr-defined]
        if not path.startswith("/hook/"):
            return 404
        name = path[len("/hook/") :]
        with self._state_lock:
            route, sign_in = self._routes.get(name), self._sign_in
        if route is None:
            return 404
        if handler.headers.get("Content-Length") is None:
            return 411
        if length is None:
            return 400
        if length > _MAX_BODY_BYTES:
            return 413
        body = read_body(handler, length)
        handler.unread_body_length = None  # type: ignore[attr-defined]
        if body is None:
            return 400
        return self._handle_event(name, route, handler.headers, body, sign_in)

    def _handle_event(
        self, name: str, route: dict[str, Any], headers: Any, body: bytes, sign_in: str | None
    ) -> int:
        """Verify, dedup, rate-limit, filter, render, and dispatch one event."""
        if not self._verify_signature(route, headers, body):
            logger.warning("Webhook route %r: rejected bad/missing signature", name)
            return 401
        delivery_id = headers.get("X-GitHub-Delivery") or headers.get("X-Kiss-Delivery") or ""
        dedup_key = f"{name}:{delivery_id}" if delivery_id else ""
        now = time.time()
        with self._state_lock:
            if dedup_key in self._seen_delivery_ids:
                logger.info("Webhook route %r: dropped duplicate delivery %s", name, delivery_id)
                return 200
            original = self._inflight_deliveries.get(dedup_key)
            if original is None:
                window = self._accept_times.setdefault(name, deque())
                while window and now - window[0] > _RATE_LIMIT_WINDOW_SECONDS:
                    window.popleft()
                if len(window) >= _RATE_LIMIT_EVENTS:
                    logger.warning("Webhook route %r: rate limit exceeded", name)
                    return 429
                window.append(now)
                if dedup_key:
                    # Reserve the id while this event is in flight so a
                    # concurrent retry cannot trigger a duplicate delivery.
                    self._inflight_deliveries[dedup_key] = threading.Event()
        if original is not None:
            # A retry of a delivery that is still being handled gets that
            # attempt's outcome: success only once it has succeeded.
            logger.info("Webhook route %r: duplicate of in-flight delivery %s", name, delivery_id)
            original.wait(_DUPLICATE_WAIT_SECONDS)
            with self._state_lock:
                handled = dedup_key in self._seen_delivery_ids
            return 200 if handled else 503
        handled = False
        try:
            status = self._dispatch_event(name, route, body, now, sign_in)
            handled = status < 300
            return status
        finally:
            self._finish_delivery(dedup_key, handled)

    def _dispatch_event(
        self, name: str, route: dict[str, Any], body: bytes, now: float, sign_in: str | None
    ) -> int:
        """Filter, render and keep or deliver one verified event; return its HTTP status."""
        try:
            payload = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return 400
        filters = route.get("filters") or {}
        for dot_path, expected in filters.items():
            value = _lookup(payload, dot_path)
            if value is _MISSING or str(value) != str(expected):
                logger.info("Webhook route %r: dropped event (filter %r)", name, dot_path)
                return 200
        text = _render_template(str(route.get("prompt_template") or "{payload}"), payload)
        if route.get("deliver_module"):
            delivered = self._deliver(
                str(route["deliver_module"]), str(route.get("deliver_channel", "")), text
            )
            return 202 if delivered else 502
        message = {"ts": f"{now:.6f}", "user": name, "text": text, "channel_id": name}
        if not _keep_event(message, sign_in):
            logger.warning("Webhook route %r: event could not be kept", name)
            return 503
        logger.info("Webhook route %r: accepted event", name)
        return 200

    def _finish_delivery(self, dedup_key: str, handled: bool) -> None:
        """End an in-flight delivery and wake the retries that wait for its outcome.

        Args:
            dedup_key: The reserved delivery id (``""`` when the event has none).
            handled: True when the event was terminally handled; its id is
                then remembered (LRU-bounded).  False after a retryable
                failure, which leaves the id free for the sender's retry.
        """
        if not dedup_key:
            return
        with self._state_lock:
            if handled:
                self._seen_delivery_ids[dedup_key] = None
                if len(self._seen_delivery_ids) > _MAX_DEDUP_IDS:
                    self._seen_delivery_ids.popitem(last=False)
            self._inflight_deliveries.pop(dedup_key).set()

    def _verify_signature(self, route: dict[str, Any], headers: Any, body: bytes) -> bool:
        """Check the route's HMAC signature scheme against the request."""
        secret = str(route.get("secret", ""))
        if route.get("kind") == "github":
            signature = headers.get("X-Hub-Signature-256", "") or ""
            expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
            return bool(signature) and hmac.compare_digest(signature, expected)
        timestamp = headers.get("X-Kiss-Timestamp", "") or ""
        signature = headers.get("X-Kiss-Signature", "") or ""
        try:
            ts_value = float(timestamp)
        except ValueError:
            return False
        if not math.isfinite(ts_value):
            return False
        if abs(time.time() - ts_value) > _MAX_TIMESTAMP_SKEW_SECONDS:
            return False
        expected = hmac.new(
            secret.encode(), f"{timestamp}.".encode() + body, hashlib.sha256
        ).hexdigest()
        return bool(signature) and hmac.compare_digest(signature, expected)

    def _deliver(self, module_name: str, channel: str, text: str) -> bool:
        """Push *text* through another channel module's backend (audit-logged).

        Returns:
            True when the message was sent, False on any failure (import
            error, ``sys.exit`` from the backend factory, ``connect()``
            not returning True, or a send error).  The delivery backend
            is always disconnected.
        """
        delivery_backend = None
        try:
            module = importlib.import_module(module_name)
            delivery_backend = module._make_backend()
            # A backend whose connect() also starts receiving (LINE's webhook
            # listener) has a way to get ready for sending alone.
            connect = getattr(delivery_backend, "_prepare_delivery", delivery_backend.connect)
            if connect() is not True:
                logger.error(
                    "Webhook delivery via %s to %r failed: connect() failed", module_name, channel
                )
                return False
            delivery_backend.send_message(channel, text)
            logger.info("Webhook delivery via %s to %r succeeded", module_name, channel)
            return True
        except (Exception, SystemExit):
            logger.error(
                "Webhook delivery via %s to %r failed", module_name, channel, exc_info=True
            )
            return False
        finally:
            if delivery_backend is not None:
                try:
                    delivery_backend.disconnect()
                except Exception:
                    logger.warning(
                        "Webhook delivery backend %s disconnect failed", module_name, exc_info=True
                    )

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a reply for a webhook route.

        Webhooks are inbound-only, so replies are pushed through the
        route's ``deliver_module``/``deliver_channel`` when configured,
        and otherwise logged and dropped.

        Raises:
            RuntimeError: If the route's delivery target did not take the reply.
        """
        with self._state_lock:
            route = self._routes.get(channel_id)
        if route and route.get("deliver_module"):
            module = str(route["deliver_module"])
            if not self._deliver(module, str(route.get("deliver_channel", "")), text):
                raise RuntimeError(
                    f"Webhook reply for route {channel_id!r} was not delivered via {module}"
                )
            return
        logger.info(
            "Webhook route %r has no delivery target; reply dropped: %.200s", channel_id, text
        )

    def disconnect(self) -> None:
        """Stop the embedded webhook server and release backend resources."""
        self._server, self._server_thread = stop_http_server(self._server, self._server_thread)
        self._bound_port = 0

    def add_webhook_route(
        self,
        name: str,
        secret: str,
        kind: str = "generic",
        prompt_template: str = "{payload}",
        filters_json: str = "",
        deliver_module: str = "",
        deliver_channel: str = "",
    ) -> str:
        """Add (or replace) an inbound webhook route at ``POST /hook/<name>``.

        Args:
            name: Route name (letters, digits, ``_``, ``-``); also the URL path
                segment and the channel/user id of queued messages.
            secret: Shared HMAC-SHA256 secret used to verify requests.
            kind: Signature scheme — ``"github"`` (``X-Hub-Signature-256``) or
                ``"generic"`` (``X-Kiss-Timestamp`` + ``X-Kiss-Signature``).
            prompt_template: Text template; ``{a.b.c}`` placeholders are
                replaced from the JSON payload, ``{payload}`` by the full
                compact JSON.
            filters_json: Optional JSON object of dot-path -> expected string;
                events where any filter does not match are dropped.
            deliver_module: Optional channel module (e.g.
                ``kiss.agents.third_party_agents.synology.synology_sea``); when
                set the route is deliver-only: rendered text is sent through
                that module instead of being queued for the agent.
            deliver_channel: Channel id passed to the delivery module.

        Returns:
            JSON string with ok status.
        """
        try:
            if not _ROUTE_NAME_RE.match(name):
                return json.dumps({"ok": False, "error": "Route name must match [A-Za-z0-9_-]+."})
            if not secret:
                return json.dumps({"ok": False, "error": "secret cannot be empty."})
            if kind not in ("generic", "github"):
                return json.dumps({"ok": False, "error": "kind must be 'generic' or 'github'."})
            filters: dict[str, str] = {}
            if filters_json:
                parsed = json.loads(filters_json)
                if not isinstance(parsed, dict):
                    return json.dumps({"ok": False, "error": "filters_json must be a JSON object."})
                filters = {str(k): str(v) for k, v in parsed.items()}
            route = {
                "secret": secret,
                "kind": kind,
                "prompt_template": prompt_template,
                "filters": filters,
                "deliver_module": deliver_module,
                "deliver_channel": deliver_channel,
            }
            with self._state_lock:
                sign_in = sign_in_id(_config)  # read first, as in _load_config()
                with _stored_config() as cfg:
                    routes = _stored_routes(cfg)
                    routes[name] = route
                    cfg["routes"] = json.dumps(routes)
                self._routes, self._sign_in = routes, sign_in
            return json.dumps(
                {"ok": True, "message": f"Route {name!r} saved.", "path": f"/hook/{name}"}
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def remove_webhook_route(self, name: str) -> str:
        """Remove an inbound webhook route.

        Args:
            name: Route name to remove.

        Returns:
            JSON string with ok status.
        """
        try:
            with self._state_lock:
                sign_in = sign_in_id(_config)  # read first, as in _load_config()
                with _stored_config() as cfg:
                    routes = _stored_routes(cfg)
                    if name not in routes:
                        raise ValueError(f"No route named {name!r}.")
                    del routes[name]
                    cfg["routes"] = json.dumps(routes)
                self._routes, self._sign_in = routes, sign_in
            return json.dumps({"ok": True, "message": f"Route {name!r} removed."})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_webhook_routes(self) -> str:
        """List the stored inbound webhook routes (secrets redacted).

        The stored config is read, so routes another agent added or
        removed since this one was built are listed as they are now.

        Returns:
            JSON string with ok status and a ``routes`` list.
        """
        try:
            routes = [
                {
                    "name": name,
                    "path": f"/hook/{name}",
                    "kind": route.get("kind", "generic"),
                    "prompt_template": route.get("prompt_template", "{payload}"),
                    "filters": route.get("filters") or {},
                    "deliver_module": route.get("deliver_module", ""),
                    "deliver_channel": route.get("deliver_channel", ""),
                }
                for name, route in sorted(_parse_routes(_config.load()).items())
            ]
            return json.dumps({"ok": True, "routes": routes})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


class WebhookAgent(BaseChannelAgent):
    """Channel agent with inbound webhook route tools."""

    channel_system_prompt = (
        "You are managing inbound webhooks. External systems POST signed "
        "JSON events to /hook/<route-name> on this machine; each accepted "
        "event becomes a message whose text is the route's rendered prompt "
        "template. Use add_webhook_route / list_webhook_routes / "
        "remove_webhook_route to manage routes. Webhooks are inbound-only: "
        "replies are delivered only through a route's configured delivery "
        "channel module."
    )

    def __init__(self) -> None:
        super().__init__("Webhook Agent")
        self._backend = WebhookChannelBackend()
        self._backend._load_config()

    def _is_authenticated(self) -> bool:
        """Return True if the backend is configured."""
        return bool(self._backend._port)

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_webhook_auth() -> str:
            """Check if the webhook listener is configured.

            Returns:
                Configuration status or instructions.
            """
            cfg = _config.load()  # as stored now: other agents change it too
            if not cfg:
                return (
                    "Not configured for webhooks. Use authenticate_webhook() to "
                    f"configure the listener port (default {_DEFAULT_PORT}), then add "
                    "routes with add_webhook_route()."
                )
            return json.dumps(
                {"ok": True, "port": cfg["port"], "routes": sorted(_parse_routes(cfg))}
            )

        def authenticate_webhook(port: str = _DEFAULT_PORT) -> str:
            """Configure the inbound webhook listener.

            Args:
                port: TCP port for the webhook HTTP server (default 18090).

            Returns:
                Configuration result or error message.
            """
            port = port.strip()
            if not port.isdigit() or int(port) > 65535:
                return "port must be a number between 0 and 65535."
            backend = agent._backend
            with backend._state_lock, sign_in_change(_config):
                with _stored_config() as cfg:
                    cfg["port"] = port
                    cfg.setdefault("routes", "{}")
                backend._port = port
                backend._routes, backend._sign_in = _parse_routes(cfg), sign_in_id(_config)
            return json.dumps(
                {"ok": True, "message": f"Webhook listener configured on port {port}."}
            )

        def clear_webhook_auth() -> str:
            """Clear the stored webhook configuration and routes.

            Returns:
                Status message.
            """
            backend = agent._backend
            with backend._state_lock, sign_in_change(_config):
                _config.clear()
                drop_account_inbox(_config)
                backend._port = ""
                backend._routes = {}
            return "Webhook configuration cleared."

        return [check_webhook_auth, authenticate_webhook, clear_webhook_auth]


def _make_backend() -> WebhookChannelBackend:
    """Create a configured backend for channel poll mode."""
    backend = WebhookChannelBackend()
    if not backend._load_config():
        print("Not configured. Run: kiss-webhook -t 'authenticate'")
        sys.exit(1)
    return backend


def main() -> None:
    """Run the WebhookAgent from the command line with chat persistence."""
    channel_main(
        WebhookAgent,
        "kiss-webhook",
        channel_name="Webhook",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

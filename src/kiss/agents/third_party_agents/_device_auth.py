# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Connect-style consent sessions: the sign-in page is approved, the agent polls.

Meta's Muse app connects a third-party service with one click: a browser
page opens, the user signs in with the service and approves, and the app
is connected.  Nothing is copied by hand.  Two poll-based consent
protocols give KISS connectors the same experience even when the agent
runs on a remote or headless machine, because no redirect ever has to
reach the agent's host:

* the OAuth 2.0 Device Authorization Grant (RFC 8628) — GitHub, Twitch
  and Microsoft Entra ID (Teams) support it for public clients, i.e.
  with a client ID only and no client secret;
* Nextcloud's Login Flow v2 — needs no client registration at all.

Both work the same way: ``authenticate_<service>()`` starts a session,
opens the sign-in URL in the user's own browser (their Chrome through
the extension, else the default browser of the machine they sit at, and
only as the last resort the Browser tab streamed to every KISS surface;
see :mod:`kiss.core.browser_handoff`), and hands back that URL (plus a
short code where the provider does not pre-fill it) so the agent can
relay it when no page could be shown; a background thread polls the
provider until the approval lands; and
``finish_<service>_auth()`` collects the result and enrolls the
credential.  In the user's Chrome the agent completes the page itself
(the user is signed in there already, so that is one press on Allow),
and so it does in the Browser tab, in front of the user; in the default
browser, or when nothing could be opened, the user does.  The user's
password or second factor is never requested: where a page asks for
one, the user types it into the page.

Several users share one daemon (:mod:`kiss.core.user_context`), so a
pending sign-in belongs to the user who started it: a guest's is
registered under the guest's store as well as the service, the poll
thread runs in that user's context, and what it stores lands in that
user's files.  A guest's sign-in differs in three ways.  Its page is
opened nowhere on this machine
(:func:`~kiss.core.browser_handoff.open_for_user`), the guest opens the
URL themselves.  Its requests reach public addresses only
(:func:`kiss.core.guard_proxy.guarded_for_guest`), whatever server URL
the guest typed.  And a loopback redirect is not listened for: the port
is one per machine and the guest's browser is elsewhere, so the guest
pastes the address their browser ended on and the agent hands it over
with :func:`sign_in_callback`.

A connector can hold several accounts
(:mod:`~kiss.agents.third_party_agents.channel_accounts`), so a pending
sign-in also belongs to the account it was started for: it is registered
under that account, and its poll thread works on that account.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import secrets
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from urllib.parse import SplitResult, parse_qsl, urlencode, urlsplit

import requests

from kiss.agents.sorcar.channel_workspace import current_workspace, run_in_workspace
from kiss.core import guard_proxy, user_context
from kiss.core.brand import PRODUCT_NAME
from kiss.core.browser_handoff import (
    BROWSER_TAB,
    DEFAULT_BROWSER,
    MY_CHROME,
    WORK_THE_BROWSER_TAB_YOURSELF,
    WORK_THE_PAGE_YOURSELF,
    my_chrome_page,
    open_for_user,
    release_loopback_port,
)
from kiss.core.config import kiss_home
from kiss.core.tool_interrupt import call_without_injection

DEVICE_CODE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
USER_AGENT = PRODUCT_NAME

# Poll-loop bounds.  Providers announce their own ``expires_in`` and
# ``interval``; these caps keep a hostile or buggy answer from creating
# a thread that polls forever or hammers the endpoint.
_MAX_LIFETIME = 30 * 60.0
_MIN_INTERVAL = 1.0
_MAX_INTERVAL = 60.0
_SLOW_DOWN_STEP = 5.0
_TIMEOUT = 30.0
# How long ``ConsentSession.finish`` waits for a still-polling thread
# before answering ``pending`` (read at call time so tests can shorten it).
_FINISH_WAIT_S = 5.0


@dataclass(frozen=True)
class DeviceFlowProvider:
    """Endpoints and dialect of one RFC 8628 authorization server.

    Attributes:
        device_url: Device-authorization endpoint (``POST`` form).
        token_url: Token endpoint polled with the device code.
        scope_param: Name of the scope form field (Twitch spells it
            ``scopes``).
        token_scope_param: When set, the scope is repeated in every
            token poll under this field name (Twitch requires it).
    """

    device_url: str
    token_url: str
    scope_param: str = "scope"
    token_scope_param: str = ""


def _post_form(url: str, form: dict[str, str] | None = None) -> tuple[int, dict[str, Any]]:
    """POST a URL-encoded form and decode the JSON answer.

    Redirects are never followed: the endpoint was fixed by the
    provider spec (or by the user's own server URL), and a 3xx must not
    forward the form to another origin.  Like the Muse boundary, the
    request ignores ambient proxy and netrc configuration (the form
    carries the device code and, on success, the answer carries the
    credential).  A guest's request connects to a public address only.

    Args:
        url: Endpoint URL.
        form: Form fields (``None`` for an empty body).

    Returns:
        ``(status_code, body)`` where *body* is the decoded JSON object,
        or ``{}`` when the answer carries no JSON object.

    Raises:
        requests.RequestException: On a transport failure; for a guest
            also when *url* names a local or private address (the
            message ends with the reason).
    """
    session = requests.Session()
    session.trust_env = False
    with session, guard_proxy.guarded_for_guest():
        resp = session.post(
            url,
            data=form,
            headers={"Accept": "application/json", "User-Agent": USER_AGENT},
            timeout=_TIMEOUT,
            allow_redirects=False,
        )
    try:
        body = resp.json() if resp.content else {}
    except ValueError:
        body = {}
    return resp.status_code, body if isinstance(body, dict) else {}


def _guard_refusal(error: BaseException) -> str:
    """Return why the guard refused the connection of a guest's failed request, else ``""``.

    ``requests`` reports a connection the guard refused
    (:func:`kiss.core.guard_proxy.guarded_for_guest`) as a connection
    error like any other, with the guard's :class:`PermissionError` as
    its cause.  Unlike a network that is down, a refusal does not pass:
    a poll loop that took it for one would retry until its sign-in
    expired and never tell the guest why.

    Args:
        error: What the request raised.

    Returns:
        The guard's sentence (the address and what is wrong with it),
        or ``""`` for the owner's request and for any other failure.
    """
    if user_context.current() is None:
        return ""
    cause: BaseException | None = error
    while cause is not None and not isinstance(cause, PermissionError):
        cause = cause.__cause__ or cause.__context__
    return str(cause or "")


def _bounded(value: Any, default: float, low: float, high: float) -> float:
    """Coerce a provider-announced number of seconds into ``[low, high]``.

    Args:
        value: The raw JSON value (any type).
        default: Used when *value* is not a finite number.
        low: Lower bound.
        high: Upper bound.

    Returns:
        The clamped number of seconds.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    if not math.isfinite(number):
        number = default
    return min(max(number, low), high)


class ConsentSession:
    """One pending user consent, polled by a background thread.

    Subclasses implement :meth:`_poll_once` (one provider round trip
    returning the credential result or ``None`` while pending) and set
    ``verification_uri``/``user_code`` in their constructor.  At most
    one session per user, service and account is active: starting a new
    one cancels the previous one, so abandoned sessions never accumulate
    threads, and no user can collect or cancel another user's sign-in,
    nor one account another account's.
    """

    _active: dict[str | tuple[str, ...], ConsentSession] = {}
    _registry_lock = threading.Lock()

    def __init__(self, service: str, lifetime: float, interval: float) -> None:
        self.service = service
        # Whose sign-in this is: the store of the user who started it,
        # and the account it was started for.
        self.store = str(kiss_home())
        self.account = current_workspace()
        self.verification_uri = ""
        self.user_code = ""
        # True when ``verification_uri`` already carries the code.
        self.code_prefilled = False
        self.expires_in = int(lifetime)
        self.result: dict[str, Any] | None = None
        # Wall-clock time the approval landed; token lifetimes count
        # from here, not from when finish_<service>_auth() is called.
        self.result_at = 0.0
        self.error = ""
        # Non-secret choices made when the session was started (e.g. a
        # read-only flag) that the finish step applies; kept here so an
        # unfinished sign-in never alters the stored configuration.
        self.options: dict[str, Any] = {}
        self._interval = interval
        self._deadline = time.monotonic() + lifetime
        self._cancelled = False
        # The poll thread works for the user and on the account of the
        # code that starts the sign-in.
        self._thread = threading.Thread(
            target=user_context.run_in,
            args=(user_context.current(), run_in_workspace, self.account, self._run_guarded),
            daemon=True,
        )

    @staticmethod
    def _key(service: str) -> str | tuple[str, ...]:
        """Return the registry key of *service*'s sign-in of whoever is current.

        The owner's is the service name.  A guest's adds the guest's
        store, where that guest's connector files live, so two users'
        sign-ins to the same service are two entries.  A sign-in for
        another account than ``default`` adds the account
        (:func:`~kiss.agents.sorcar.channel_workspace.current_workspace`),
        so two accounts' sign-ins are two entries as well.
        """
        ctx = user_context.current()
        account = current_workspace()
        if account != "default":
            return ("" if ctx is None else str(ctx.store), service, account)
        return service if ctx is None else (str(ctx.store), service)

    def _run_guarded(self) -> None:
        """Run the poll loop; a guest's polls connect to public addresses only."""
        with guard_proxy.guarded_for_guest():
            self._run()

    def _poll_once(self) -> dict[str, Any] | None:
        """Ask the provider once whether the user has approved.

        Returns:
            The credential result when approval landed, else ``None``.

        Raises:
            RuntimeError: When the provider reports a terminal failure.
        """
        raise NotImplementedError

    def _run(self) -> None:
        """Poll until approval, terminal failure, expiry, or cancel."""
        try:
            while not self._cancelled and time.monotonic() < self._deadline:
                self._sleep(self._interval)
                if self._cancelled:
                    return
                try:
                    result = self._poll_once()
                except (requests.ConnectionError, requests.Timeout) as error:
                    refusal = _guard_refusal(error)
                    if refusal:
                        # No wait makes the address a public one.
                        self.error = refusal
                        return
                    # RFC 8628 section 3.5: after a connection timeout
                    # keep polling at a reduced frequency.
                    self.slow_down()
                    continue
                if result is not None:
                    self.result_at = time.time()
                    self.result = result
                    return
            if not self._cancelled:
                self.error = "the sign-in request expired before it was approved"
        except Exception as e:
            self.error = str(e) or type(e).__name__

    def _sleep(self, seconds: float) -> None:
        """Sleep *seconds* in short steps so a cancel is honored promptly."""
        end = time.monotonic() + seconds
        while not self._cancelled and time.monotonic() < end:
            time.sleep(min(0.25, max(0.0, end - time.monotonic())))

    def slow_down(self) -> None:
        """Back off after a ``slow_down`` answer (RFC 8628 section 3.5)."""
        self._interval = min(self._interval + _SLOW_DOWN_STEP, _MAX_INTERVAL)

    def cancel(self) -> None:
        """Stop polling; the thread exits at its next wake-up."""
        self._cancelled = True

    def register(self) -> None:
        """Make this the active session of its service and start polling.

        A previously started, still-pending session of the same user
        for the same service is cancelled.  The session enters the
        registry with its poll thread running, in one step under the
        registry's lock, so :meth:`finish` never finds a session whose
        thread it cannot wait for.

        Raises:
            RuntimeError: When the session was cancelled before it got
                here (a sign-in started after it took its redirect
                port, and that one stays the active one), or when its
                poll thread cannot be started.  The session is then
                cancelled, which frees what it holds, and the registry
                is as it was.
        """
        key = self._key(self.service)
        try:
            with ConsentSession._registry_lock:
                if self._cancelled:
                    raise RuntimeError(
                        f"this {self.service} sign-in was replaced by a newer sign-in "
                        "before it started"
                    )
                call_without_injection(self._thread.start)
                previous = ConsentSession._active.pop(key, None)
                ConsentSession._active[key] = self
        except BaseException:
            self.cancel()
            raise
        if previous is not None:
            previous.cancel()

    @classmethod
    def finish(
        cls, service: str, wait_seconds: float | None = None
    ) -> tuple[ConsentSession | None, str]:
        """Collect the current user's active session of *service* once they approved.

        Args:
            service: Connector service name.
            wait_seconds: How long to wait for a still-running poll
                thread before reporting ``pending``; ``None`` means
                ``_FINISH_WAIT_S``.

        Returns:
            ``(session, "ok")`` once the user approved (``session.result``
            holds the provider's answer), ``(None, "pending")`` while
            the approval has not landed yet, or ``(None, error_message)``
            when no session is active or the session failed (the
            session is dropped in that case).
        """
        key = cls._key(service)
        with cls._registry_lock:
            session = cls._active.get(key)
        if session is None:
            return None, f"no sign-in in progress; call authenticate_{service}() first"
        session._thread.join(timeout=_FINISH_WAIT_S if wait_seconds is None else wait_seconds)
        if session._thread.is_alive():
            return None, "pending"
        with cls._registry_lock:
            # Compare-and-pop: a newer session registered meanwhile
            # must stay active, and this stale one must not be handed out.
            if cls._active.get(key) is not session:
                return None, "pending"
            del cls._active[key]
        if session.result is None:
            return None, session.error or "sign-in failed"
        return session, "ok"

    @classmethod
    def cancel_active(cls, service: str) -> None:
        """Cancel and forget the current user's active session of *service*, if any."""
        with cls._registry_lock:
            session = cls._active.pop(cls._key(service), None)
        if session is not None:
            session.cancel()


class DeviceFlowSession(ConsentSession):
    """RFC 8628 device authorization grant for a public OAuth client."""

    def __init__(
        self, service: str, provider: DeviceFlowProvider, client_id: str, scope: str
    ) -> None:
        """Request the device and user codes and start polling.

        Args:
            service: Connector service name.
            provider: The authorization server's endpoints and dialect.
            client_id: Public OAuth client ID (never a secret).
            scope: Space-separated scopes to request.

        Raises:
            RuntimeError: When the device-authorization request is refused.
        """
        form = {"client_id": client_id, provider.scope_param: scope}
        status, data = _post_form(provider.device_url, form)
        if status != 200 or not data.get("device_code") or not data.get("verification_uri"):
            raise RuntimeError(_describe_failure(status, data, "device authorization"))
        super().__init__(
            service,
            _bounded(data.get("expires_in"), 900.0, 30.0, _MAX_LIFETIME),
            _bounded(data.get("interval"), 5.0, _MIN_INTERVAL, _MAX_INTERVAL),
        )
        self.provider = provider
        self.client_id = client_id
        self.scope = scope
        self.device_code = str(data["device_code"])
        # A provider that pre-fills the code (``verification_uri_complete``,
        # RFC 8628 section 3.3.1) spares the user from typing it; the code
        # is still shown so they can confirm it matches (GitHub and
        # Microsoft only offer the plain URI).
        complete = data.get("verification_uri_complete")
        self.verification_uri = str(complete or data["verification_uri"])
        self.user_code = str(data.get("user_code") or "")
        self.code_prefilled = bool(complete)

    def _poll_once(self) -> dict[str, Any] | None:
        """Poll the token endpoint once with the device code."""
        form = {
            "client_id": self.client_id,
            "device_code": self.device_code,
            "grant_type": DEVICE_CODE_GRANT,
        }
        if self.provider.token_scope_param:
            form[self.provider.token_scope_param] = self.scope
        status, data = _post_form(self.provider.token_url, form)
        if data.get("access_token"):
            return data
        # Twitch reports the RFC error code under ``message``.
        code = str(data.get("error") or data.get("message") or "")
        if code == "authorization_pending":
            return None
        if code == "slow_down":
            self.slow_down()
            return None
        raise RuntimeError(_describe_failure(status, data, "sign-in"))


def _describe_failure(status: int, data: dict[str, Any], what: str) -> str:
    """Turn a token-endpoint refusal into a short, credential-free message."""
    code = str(data.get("error") or data.get("message") or "").strip()
    description = str(data.get("error_description") or "").strip()
    detail = code or f"HTTP {status}"
    if description and description.lower() != code.lower():
        detail = f"{detail}: {description[:200]}"
    return f"{what} refused ({detail})"


class NextcloudLoginSession(ConsentSession):
    """Nextcloud Login Flow v2: sign in and grant access in the browser."""

    def __init__(self, service: str, base_url: str) -> None:
        """Open a login-flow session on the Nextcloud server.

        Args:
            service: Connector service name (``"nextcloud"``).
            base_url: The server's base URL (no trailing slash).

        Raises:
            RuntimeError: When the server does not offer Login Flow v2
                or points the poll endpoint at a different origin.
        """
        status_code, data = _post_form(f"{base_url}/index.php/login/v2")
        poll = data.get("poll")
        login = data.get("login")
        if (
            status_code != 200
            or not isinstance(poll, dict)
            or not poll.get("token")
            or not poll.get("endpoint")
            or not login
        ):
            raise RuntimeError(
                f"{base_url} did not offer Nextcloud Login Flow v2 (HTTP {status_code})"
            )
        endpoint = str(poll["endpoint"])
        if _origin(endpoint) != _origin(base_url):
            # The poll answer carries the new app password; it must go
            # to the server the user configured, nowhere else.
            raise RuntimeError(
                f"{base_url} returned a login poll endpoint on another origin ({endpoint})"
            )
        # Nextcloud keeps the poll token for 20 minutes.
        super().__init__(service, 20 * 60.0, 1.0)
        self.base_url = base_url
        self.verification_uri = str(login)
        self._poll_endpoint = endpoint
        self._poll_token = str(poll["token"])

    def _poll_once(self) -> dict[str, Any] | None:
        """Poll once; 404 means the user has not granted access yet."""
        status, data = _post_form(self._poll_endpoint, {"token": self._poll_token})
        if status == 404:
            return None
        if status == 200 and data.get("appPassword") and data.get("loginName"):
            return data
        raise RuntimeError(f"Nextcloud login poll failed (HTTP {status})")

    def server_url(self) -> str:
        """Return the server base URL the granted app password belongs to.

        Login Flow v2 answers with the server's canonical ``server``
        URL, which clients are meant to use from then on (it may differ
        from what the user typed by scheme, trailing path or host
        canonicalization).  It is honored when it is an http(s) URL;
        otherwise the configured base URL is kept.
        """
        server = str((self.result or {}).get("server") or "").strip().rstrip("/")
        parts = urlsplit(server)
        if parts.scheme.lower() in ("http", "https") and parts.hostname:
            return server
        return self.base_url


@dataclass(frozen=True)
class PkceProvider:
    """Endpoints of an OAuth 2.0 authorization server used with PKCE.

    Attributes:
        authorize_url: Authorization endpoint the user's browser opens.
        token_url: Token endpoint the code is exchanged at.
    """

    authorize_url: str
    token_url: str


class _CallbackHandler(BaseHTTPRequestHandler):
    """Records the OAuth redirect on the loopback server's session."""

    server: _LoopbackServer  # type: ignore[assignment]
    # Socket timeout of an accepted connection: a half-open browser
    # request must not pin the serving thread (and the port) forever.
    timeout = 5

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        """Record the redirect query and show a completion page."""
        parts = urlsplit(self.path)
        if parts.path != self.server.callback_path:
            self.send_error(404)
            return
        # Every sign-in of an app redirects to this one port, a guest's
        # too when the guest's browser runs on this machine: a redirect
        # goes to the sign-in in progress whose state it carries, and
        # only one that none claims is this listener's own to refuse.
        if not any(session.deliver(self.path) for session in _pending_loopback()):
            self.server.session._callback = dict(parse_qsl(parts.query))
        body = b"Sign-in received. You can close this tab and return to the chat."
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: Any) -> None:  # type: ignore[override]
        """Silence per-request logging."""


class _LoopbackServer(HTTPServer):
    """Loopback redirect server held by one :class:`LoopbackPkceSession` at a time."""

    allow_reuse_address = True

    def __init__(self, port: int, callback_path: str, session: LoopbackPkceSession) -> None:
        self.callback_path = callback_path
        # The sign-in that holds the server: a redirect none claims is its to refuse.
        self.session = session
        # Set by the last sign-in that held the server: the serving loop ends.
        self.closing = False
        # The daemon's listener for a sign-in of another machine gives way.
        release_loopback_port(port)
        super().__init__(("127.0.0.1", port), _CallbackHandler)

    def serve(self) -> None:
        """Answer redirect requests until told to close, then close the socket.

        The socket is closed here, on the serving thread: closing it from
        another thread while ``handle_request`` is blocked in ``select``
        keeps the kernel socket (and the port) alive until that call
        returns, so a replacing session would fail to bind.
        """
        try:
            while not self.closing:
                self.handle_request()
        finally:
            self.server_close()


class LoopbackPkceSession(ConsentSession):
    """OAuth 2.0 authorization-code grant with PKCE for a public client.

    Slack and Discord offer no device flow, but both accept a public
    client that proves possession with PKCE (RFC 7636) instead of a
    client secret.  The session binds a loopback redirect server, hands
    back the authorization URL for the user's browser, and exchanges the
    returned code for tokens once the redirect lands.  When the user
    approves on another device, their browser stops at an unreachable
    ``http://localhost:PORT/callback?...`` page; the agent replays that
    pasted URL here with ``curl`` and the exchange completes locally.
    Google's "Desktop app" clients work the same way, except that
    Google's token endpoint also demands their (non-confidential)
    client secret, which *client_secret* sends with the code.

    At most one loopback session listens at a time because every KISS
    app registers the same fixed redirect port.  That port is the
    owner's: a guest's session binds nothing (its user's browser is on
    another machine, and one guest's sign-in must not end another's),
    and the pasted callback URL reaches it through :meth:`deliver`.  So
    does the redirect of a guest whose browser runs on this machine
    when it lands on the owner's listener, which keeps its own sign-in.
    And so does the redirect of a sign-in for another account of the
    listening one's service: the two wait side by side, and the one
    without the port gets the listener as it is, its socket open, when
    the one that holds it ends (:meth:`_close_server`).
    """

    loopback = True
    _port_lock = threading.RLock()
    _port_owner: LoopbackPkceSession | None = None
    # The sign-ins that wait on the owner's listener (:meth:`_listen`), oldest first.
    _port_heirs: list[LoopbackPkceSession] = []

    def __init__(
        self,
        service: str,
        provider: PkceProvider,
        client_id: str,
        redirect_uri: str,
        params: dict[str, str],
        lifetime: float = 600.0,
        client_secret: str = "",
    ) -> None:
        """Bind the redirect server and build the authorization URL.

        Args:
            service: Connector service name.
            provider: The authorization server's endpoints.
            client_id: Public OAuth client ID (never a secret).
            redirect_uri: Registered ``http://localhost:PORT/path`` URI.
            params: Extra authorization parameters (scopes and any
                provider-specific fields).
            lifetime: Seconds the user has to approve.
            client_secret: The installed-app secret a provider demands
                with the code besides the PKCE verifier (Google), or
                ``""`` for a client without one.

        Raises:
            OSError: When the redirect port cannot be bound (the owner's
                session only: a guest's binds none).
        """
        super().__init__(service, lifetime, 0.5)
        self.provider = provider
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri
        self._callback: dict[str, str] | None = None
        self._verifier = secrets.token_urlsafe(64)
        challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(self._verifier.encode()).digest())
            .rstrip(b"=")
            .decode()
        )
        self._state = secrets.token_urlsafe(24)
        self._server: _LoopbackServer | None = None
        if user_context.current() is None:
            self._listen(urlsplit(redirect_uri))
        query = {
            **params,
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "state": self._state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        self.verification_uri = f"{provider.authorize_url}?{urlencode(query)}"

    def _listen(self, redirect: SplitResult) -> None:
        """Take the redirect port from its previous owner and serve it.

        The pending sign-in of another account of this service, on this
        redirect address, keeps the port instead: one account's sign-in
        does not end another's.  Its listener hands this session the
        redirect that carries this session's state
        (:class:`_CallbackHandler`), and this session gets the listener
        when the one that holds it ends (:meth:`_close_server`).

        An earlier sign-in of this session's own account ends here,
        whether it holds the port or waits on it: one that has not
        registered yet is refused when it does (:meth:`register`), so
        it never replaces this one.
        """
        with LoopbackPkceSession._port_lock:
            # Ending an owner may pass its listener on to a sign-in that
            # waited on it, which is then the owner to look at.
            while (owner := LoopbackPkceSession._port_owner) is not None:
                # Only a sign-in still under way is waited on: the listener
                # of one that ended closes, and is not passed on any more.
                if (
                    owner._pending()
                    and owner.service == self.service
                    and owner.account != self.account
                    and owner.redirect_uri == self.redirect_uri
                ):
                    heirs = LoopbackPkceSession._port_heirs
                    for earlier in [heir for heir in heirs if heir.account == self.account]:
                        earlier.cancel()
                    heirs.append(self)
                    return
                owner.cancel()
            server = _LoopbackServer(redirect.port or 80, redirect.path or "/", self)
            server.timeout = 0.25
            thread = threading.Thread(target=server.serve, daemon=True)
            try:
                # The owner is named before its thread runs, so nothing that
                # ends the start leaves a listener no sign-in can close.
                self._server, self._server_thread = server, thread
                LoopbackPkceSession._port_owner = self
                call_without_injection(thread.start)
            except BaseException:
                # No thread to be had, or a Stop: a thread that runs all the
                # same ends at its first look at ``closing``.
                server.closing = True
                server.server_close()
                LoopbackPkceSession._port_owner = None
                raise

    def _pending(self) -> bool:
        """Return whether the sign-in still waits for its redirect or its code's exchange."""
        return not self._cancelled and self.result is None and not self.error

    def deliver(self, callback_url: str) -> bool:
        """Take the redirect the user's browser could not deliver itself.

        Args:
            callback_url: The address the browser ended on after the
                approval (``http://localhost:PORT/callback?code=...``),
                as the user pasted it.

        Returns:
            ``True`` when the address carries this session's ``state``
            (the redirect is then recorded exactly as the loopback
            server records one), ``False`` when it belongs to another
            sign-in or is no such address.
        """
        try:
            query = dict(parse_qsl(urlsplit(callback_url.strip()).query))
        except ValueError:
            return False
        if not secrets.compare_digest(query.get("state", "").encode(), self._state.encode()):
            return False
        self._callback = query
        return True

    def cancel(self) -> None:
        """Stop polling and give up the redirect server."""
        super().cancel()
        self._close_server()

    def _close_server(self) -> None:
        """Pass the redirect server on to a waiting sign-in, or wait for it to close.

        Every caller has already set a stop condition (cancel, result or
        error).  A pending sign-in that waited on this listener
        (:meth:`_listen`) gets it as it is, its socket open and its
        thread serving, so no redirect is refused between the two.  With
        none waiting the serving loop exits within one ``handle_request``
        timeout and the port is free.  A session that holds no server (a
        guest's, one that waits, one that passed its server on) has none
        to close.

        The session stays the port's owner until the listener is closed
        or in its heir's hands: a call that is interrupted in its wait
        (a Stop, a ``KeyboardInterrupt``) leaves the listener to the
        next call, the poll thread's own or the next sign-in's, which
        ends what this one began.
        """
        with LoopbackPkceSession._port_lock:
            if LoopbackPkceSession._port_owner is not self:
                return
            server = self._server
            assert server is not None  # set before the session was named the owner
            heirs = LoopbackPkceSession._port_heirs
            heirs[:] = [session for session in heirs if session._pending()]
            heir = heirs[0] if heirs else None
            if heir is None:
                server.closing = True
                self._server_thread.join()
            else:
                heir._server, heir._server_thread = server, self._server_thread
                server.session = heir
            LoopbackPkceSession._port_owner = heir
            del heirs[:1]
            self._server = None

    def _run(self) -> None:
        """Poll for the redirect, then give up the redirect server."""
        try:
            super()._run()
        finally:
            self._close_server()

    def _poll_once(self) -> dict[str, Any] | None:
        """Exchange the code once the redirect has arrived."""
        callback = self._callback
        if callback is None:
            return None
        if not secrets.compare_digest(callback.get("state", ""), self._state):
            raise RuntimeError("sign-in refused (state mismatch)")
        if callback.get("error"):
            raise RuntimeError(_describe_failure(400, callback, "sign-in"))
        form = {
            "grant_type": "authorization_code",
            "code": callback.get("code", ""),
            "redirect_uri": self.redirect_uri,
            "client_id": self.client_id,
            "code_verifier": self._verifier,
        }
        if self.client_secret:
            form["client_secret"] = self.client_secret
        status, data = _post_form(self.provider.token_url, form)
        # Slack answers HTTP 200 with ``ok: false`` on failure.
        if status == 200 and not data.get("error") and data.get("ok", True) is not False:
            return data
        raise RuntimeError(_describe_failure(status, data, "code exchange"))


def _pending_loopback(store: str = "") -> list[LoopbackPkceSession]:
    """Return the loopback sign-ins in progress.

    Args:
        store: The store of the user whose sign-ins are wanted
            (``ConsentSession.store``); ``""`` for every user's.
    """
    with ConsentSession._registry_lock:
        return [
            session
            for session in ConsentSession._active.values()
            if isinstance(session, LoopbackPkceSession) and (not store or session.store == store)
        ]


def _origin(url: str) -> tuple[str, str, int | None]:
    """Return ``(scheme, host, port)`` of *url* for same-origin checks.

    The scheme's default port is made explicit so ``https://h`` and
    ``https://h:443`` compare equal.
    """
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    port = parts.port
    if port is None:
        port = {"http": 80, "https": 443}.get(scheme)
    return scheme, (parts.hostname or "").lower(), port


#: What the ``check_<service>_auth()`` answer of a connector that is not
#: signed in says about its start tool: only the ``instructions`` that
#: tool returns know where the page was opened (:func:`consent_instructions`).
FOLLOW_ITS_INSTRUCTIONS = (
    "follow its 'instructions', which say who completes the page: you, when it "
    "opened in the user's own Chrome or in the Browser tab, else the user "
    "(ask_user_question)"
)


def consent_instructions(
    service: str, label: str, session: ConsentSession, opened_in: str = ""
) -> str:
    """Build the agent-facing hand-off text for a started session.

    Args:
        service: Connector service name (used in the finish tool name).
        label: Human-readable service label.
        session: The session whose URL and code the user needs.
        opened_in: Where :func:`~kiss.core.browser_handoff.open_for_user`
            put the sign-in page: ``MY_CHROME`` (a tab of the user's own
            Chrome, which the agent drives), ``DEFAULT_BROWSER`` (the
            default browser of the user's machine), ``BROWSER_TAB`` (the
            streamed Browser tab every KISS surface switched to, which
            the agent takes over and drives) or ``""`` (nowhere).

    Returns:
        Step-by-step instructions.  In the user's Chrome and in the
        Browser tab the agent completes the page itself and asks the
        user only for a secret.  Elsewhere the USER signs in and
        approves, and the agent shows the URL and code.  Then it calls
        the finish tool.  A guest's loopback sign-in has one more step
        (:func:`_pasted_callback_instructions`).
    """
    if getattr(session, "loopback", False) and user_context.current() is not None:
        return _pasted_callback_instructions(service, label, session)
    if opened_in in (MY_CHROME, BROWSER_TAB):
        return _agent_instructions(service, label, session, opened_in)
    code_step = ""
    if session.user_code and session.code_prefilled:
        code_step = f" and confirm the code shown is {session.user_code}"
    elif session.user_code:
        code_step = f" and enter the code {session.user_code} when the page asks for it"
    minutes = max(session.expires_in // 60, 1)
    if opened_in == DEFAULT_BROWSER:
        opened = (
            "The sign-in page has just been opened in the user's default browser, "
            "which you cannot operate; "
        )
    else:
        opened = "No browser could be opened from this machine (headless or remote); "
    return (
        f"Connect {label} the way the Muse app does: the USER signs in and "
        f"approves; you only relay the link and code. {opened}do NOT open this "
        f"URL or any {label} sign-in page in your built-in browser, and never "
        "ask for or type the user's password or 2FA code. Steps: 1) Call "
        "ask_user_question() giving the user this exact URL to open in their "
        f"OWN browser if no window appeared: {session.verification_uri} — tell "
        f"them to sign in to {label}{code_step}, approve the access request, and "
        f"reply here when done (the link is valid for about {minutes} minutes). "
        f"2) Call finish_{service}_auth(); if it returns 'pending', wait a few "
        "seconds and call it again. Nothing has to be pasted back."
        + _loopback_step(session)
    )


def _agent_instructions(
    service: str, label: str, session: ConsentSession, opened_in: str
) -> str:
    """Build the hand-off text for a sign-in page the agent completes itself.

    Args:
        service: Connector service name (used in the finish tool name).
        label: Human-readable service label.
        session: The session whose page is open.
        opened_in: ``MY_CHROME`` (a tab of the user's own Chrome) or
            ``BROWSER_TAB`` (the streamed Browser tab, which the agent's
            ``go_to_url`` of the page's URL takes over).

    Returns:
        Step-by-step instructions: the agent completes the page itself
        (a code the provider did not pre-fill is KISS's own, so the agent
        enters it, and the text says whose code it is: the rule beside it
        forbids typing a secret of the user), the user is asked only for
        a secret, then the agent calls the finish tool.
    """
    url = session.verification_uri
    code_step = ""
    if session.user_code and session.code_prefilled:
        code_step = f" (the code the page shows must be {session.user_code})"
    elif session.user_code:
        code_step = (
            f" (when the page asks for a code, enter {session.user_code} yourself: "
            f"{label} issued it to this program for this sign-in, it is no secret "
            "of the user)"
        )
    minutes = max(session.expires_in // 60, 1)
    if opened_in == MY_CHROME:
        where = (
            f"{my_chrome_page(url)}, where the user is normally signed in to "
            f"{label} already. {WORK_THE_PAGE_YOURSELF}"
        )
    else:
        where = (
            "the Browser tab that every KISS surface has just switched to, so "
            f"the user sees it. {WORK_THE_BROWSER_TAB_YOURSELF}"
        )
    return (
        f"Connect {label} yourself; the user is needed only for a secret. The "
        f"sign-in page {url} is open in {where} Steps: "
        f"1) Work the page until {label} confirms the access{code_step}; the page "
        f"is valid for about {minutes} minutes. 2) Call finish_{service}_auth(); "
        "if it returns 'pending', wait a few seconds and call it again. Nothing "
        "has to be pasted back."
        + _loopback_step(session, opened_in)
    )


def _pasted_callback_instructions(service: str, label: str, session: ConsentSession) -> str:
    """Build the hand-off text of a loopback sign-in started for a guest.

    No redirect port is bound for a guest (:class:`LoopbackPkceSession`),
    so the approval always ends on a ``localhost`` page that does not
    load: the user pastes its address back and the agent hands it over
    with :func:`sign_in_callback`.

    Args:
        service: Connector service name (used in the finish tool name).
        label: Human-readable service label.
        session: The started loopback session.

    Returns:
        Step-by-step instructions for the agent.
    """
    minutes = max(session.expires_in // 60, 1)
    return (
        f"Connect {label}: the USER signs in and approves in their own browser; you "
        "relay the link and hand back the address their browser ends on. Do NOT open "
        f"this URL or any {label} sign-in page in your built-in browser, and never ask "
        "for or type the user's password or 2FA code. Steps: 1) Call "
        "ask_user_question() giving the user this exact URL to open in their OWN "
        f"browser: {session.verification_uri} — tell them to sign in to {label} and "
        "approve the access request; their browser then ends on a page that does not "
        "load, whose address starts with http://localhost (that is expected), and "
        "they copy that complete address from the address bar and paste it as their "
        f"reply (the link is valid for about {minutes} minutes). 2) Call "
        "sign_in_callback() with the pasted address. 3) Call "
        f"finish_{service}_auth(); if it returns 'pending', wait a few seconds and "
        "call it again."
    )


def _loopback_step(session: ConsentSession, opened_in: str = "") -> str:
    """Return the hand-off for a loopback redirect that did not reach this machine.

    Args:
        session: The started session.
        opened_in: Where the sign-in page is (see
            :func:`consent_instructions`).

    Returns:
        Extra instructions for a :class:`LoopbackPkceSession` (whose
        redirect only reaches this machine), else ``""``: in the user's
        Chrome the agent reads the callback URL off the tab itself,
        elsewhere the user pastes it back.
    """
    if not getattr(session, "loopback", False):
        return ""
    if opened_in == MY_CHROME:
        return (
            " Exception: when that Chrome runs on another machine than this one, "
            "its tab may end on a http://localhost:PORT/callback?... page that "
            "does not load; read the tab's complete URL with "
            "use_my_chrome('list_tabs') and deliver it to this machine with Bash: "
            "curl -s '<that URL>' (quote it), then call the finish tool."
        )
    return (
        " Exception: if the user approved on ANOTHER device, their browser ends "
        "on an unreachable http://localhost:PORT/callback?... page; ask them to "
        "paste that complete URL back and deliver it to this machine with Bash: "
        "curl -s '<pasted URL>' (quote it), then call the finish tool."
    )


def consent_required(service: str, label: str, session: ConsentSession) -> dict[str, Any]:
    """Build the ``authenticate_<service>()`` answer for a started session.

    The verification page is opened by
    :func:`~kiss.core.browser_handoff.open_for_user`: in the user's own
    Chrome where the extension is connected, else in the default browser
    of the machine the user sits at, else in the streamed Browser tab.
    The URL and code are returned in every case so the agent can relay
    them when the user cannot see the page.

    Args:
        service: Connector service name.
        label: Human-readable service label.
        session: The freshly started session.

    Returns:
        A JSON-ready dict with ``status: consent_required``, the URL, the
        code (empty when pre-filled), the expiry, where the page was
        opened (``opened_in``: ``my_chrome``, ``default_browser``,
        ``browser_tab`` or ``""``), ``browser_opened`` (whether it was
        opened anywhere), and the instructions.
    """
    opened_in = open_for_user(session.verification_uri)
    return {
        "ok": True,
        "status": "consent_required",
        "verification_uri": session.verification_uri,
        "user_code": session.user_code,
        "expires_in": session.expires_in,
        "opened_in": opened_in,
        "browser_opened": bool(opened_in),
        "instructions": consent_instructions(service, label, session, opened_in),
    }


def consent_pending() -> dict[str, Any]:
    """Build a ``finish_<service>_auth()`` answer while the approval has not landed.

    Returns:
        A JSON-ready dict with ``status: pending`` and what to do: whoever
        completes the sign-in page (the agent in the user's Chrome or in
        the Browser tab, else the user) finishes it, then the finish tool
        is called again.
    """
    return {
        "ok": False,
        "status": "pending",
        "error": "The sign-in has not been approved yet; finish the page as the "
        "'instructions' said (yourself in the user's Chrome or in the Browser "
        "tab, else ask the user to finish it), then call this tool again.",
    }


def sign_in_callback(callback_url: str) -> str:
    """Hand over the address the user's browser ended on after approving a sign-in.

    Some services end their sign-in by sending the browser to an address on
    localhost, which does not load in the user's browser. When the instructions
    of an authenticate_<service>() tool say so, ask the user to paste that
    complete address and pass it here, then call the service's finish tool.

    Args:
        callback_url: The complete address the user pasted (it starts with
            http://localhost and carries code= and state=).

    Returns:
        JSON: ok and the finish tool to call next, or ok false and why the
        address was not taken.
    """
    for session in _pending_loopback(str(kiss_home())):
        if session.deliver(callback_url):
            return json.dumps(
                {"ok": True, "next": f"call finish_{session.service}_auth() now"}
            )
    return json.dumps(
        {
            "ok": False,
            "error": "That address belongs to no sign-in of yours that is waiting: it "
            "must be the complete address the browser ended on after the approval "
            "(http://localhost..., with code= and state=), of a sign-in started with "
            "an authenticate tool in the last minutes. Start the sign-in again if it "
            "has expired.",
        }
    )


@dataclass
class TokenGrant:
    """A token response mapped onto a Muse vault credential.

    Attributes:
        access_token: The bearer access token.
        refresh_token: The refresh token, or ``""`` when the provider
            issued a non-expiring token.
        expires_in: Access-token lifetime in seconds (0 when unknown).
        scope: Granted scope as reported by the provider (string form).
        raw: The full token response.
    """

    access_token: str
    refresh_token: str = ""
    expires_in: float = 0.0
    scope: str = ""
    acquired_at: float = field(default_factory=time.time)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_session(cls, session: ConsentSession) -> TokenGrant:
        """Normalize the token response a finished device-flow session holds.

        Args:
            session: A session whose ``result`` is set.

        Returns:
            The grant, with ``acquired_at`` set to the moment the poll
            thread received the token so the lifetime is not extended by
            a late ``finish_<service>_auth()`` call.
        """
        return cls.from_response(session.result or {}, acquired_at=session.result_at)

    @classmethod
    def from_response(cls, data: dict[str, Any], acquired_at: float = 0.0) -> TokenGrant:
        """Normalize a token-endpoint success body.

        Args:
            data: The decoded token response.
            acquired_at: Wall-clock time the response was received
                (0 means now).

        Returns:
            The grant; ``scope`` joins list-valued scopes (Twitch) with
            spaces.
        """
        scope = data.get("scope") or ""
        if isinstance(scope, list):
            scope = " ".join(str(s) for s in scope)
        return cls(
            access_token=str(data.get("access_token") or ""),
            refresh_token=str(data.get("refresh_token") or ""),
            expires_in=_bounded(data.get("expires_in"), 0.0, 0.0, 30 * 86400.0),
            scope=str(scope),
            acquired_at=acquired_at or time.time(),
            raw=data,
        )

    def vault_credential(
        self, token_url: str, client_id: str, refresh_scope: str = ""
    ) -> dict[str, Any]:
        """Return the vault payload for this grant.

        A grant with a refresh token becomes an ``oauth2_refresh_token``
        credential that the Muse daemon refreshes itself (public client:
        no secret involved); a non-expiring token is a plain ``bearer``.

        Args:
            token_url: Token endpoint the daemon refreshes against.
            client_id: Public client ID sent with the refresh grant.
            refresh_scope: Scope to repeat on refresh (Microsoft), or
                ``""`` to omit the field.

        Returns:
            The ``authorized_user_info`` dict for ``store_credentials``.
        """
        if not self.refresh_token:
            return {"kind": "bearer", "token": self.access_token}
        lifetime = self.expires_in if self.expires_in > 0 else 3600.0
        info: dict[str, Any] = {
            "kind": "oauth2_refresh_token",
            "token_url": token_url,
            "client_id": client_id,
            "access_token": self.access_token,
            "refresh_token": self.refresh_token,
            "expires_at": self.acquired_at + lifetime,
        }
        if refresh_scope:
            info["token_scope"] = refresh_scope
        return info


def connect_prompt(service: str, label: str, start_call: str, prerequisite: str) -> str:
    """Build the "## <label> Authentication" channel-prompt section.

    Args:
        service: Connector service name (used in tool names).
        label: Human-readable service label.
        start_call: The ``authenticate_<service>(...)`` call that starts
            the browser sign-in, as shown to the agent.
        prerequisite: One sentence on what the user must have (e.g. a
            public client ID) before the sign-in can start.

    Returns:
        The prompt section describing the Connect-style hand-off.
    """
    return (
        f"\n\n## {label} Authentication\n"
        f"1. Call check_{service}_auth() first; if it reports ok, use the tools and "
        "never re-run authentication over a valid credential.\n"
        f"2. To connect, call {start_call}. {prerequisite} It returns "
        "status 'consent_required' with a verification URL (and a short code when "
        "the provider does not pre-fill it) and opens that page by itself: "
        "'opened_in' is 'my_chrome' when it is a tab of the user's own Chrome, "
        "which you drive with use_my_chrome, 'default_browser' when it opened in "
        "the default browser of the user's machine, 'browser_tab' when it is "
        "showing in the Browser tab on every KISS surface, which you drive with "
        "your browser tools, or empty when nothing could be opened.\n"
        "3. Follow the tool's 'instructions'. In the user's Chrome and in the "
        "Browser tab YOU complete the sign-in. In the user's Chrome the user is "
        "signed in already, so snapshot the tab; in the Browser tab the user "
        "watches, so call go_to_url with the exact verification URL, which puts "
        "you on that tab without loading the page again, and read it with "
        "get_page_content. Then pick "
        "the account or workspace, enter the short code when the page asks for one "
        "(it is this program's, not a secret of the user), press Allow / Authorize, "
        "and involve the user only when the page asks for a password, a passkey or "
        "a one-time code of theirs, "
        "which they enter in that tab themselves. On the other surfaces "
        "('default_browser' or empty) the USER "
        "completes the sign-in, exactly like clicking Connect in the Muse app: "
        "call ask_user_question() "
        "with the URL (and code) so they can open it in their OWN browser. Do NOT "
        "open the URL or any sign-in page in your built-in browser on those two "
        "surfaces, and do not retry "
        "or relaunch the browser. On every surface, never ask for or type the "
        "user's password or 2FA code. Nothing is pasted back.\n"
        f"4. Then call finish_{service}_auth(); if it returns 'pending', wait a few "
        "seconds and call it again. Confirm the result with "
        f"check_{service}_auth()."
    )

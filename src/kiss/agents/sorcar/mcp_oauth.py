# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Interactive OAuth sign-in for remote MCP servers.

Remote MCP servers such as Notion, Linear and Asana follow the MCP
authorization spec: the server names its authorization server, the
client registers itself (Client ID Metadata Document or Dynamic Client
Registration), and the user signs in and clicks Allow.  No KISS-owned
app and no broker sit in between.

:class:`MCPLoginSession` runs that flow in the background with the MCP
SDK's ``OAuthClientProvider``: it opens the server's transport, hands
the authorization URL to the user, receives the redirect on a fixed
loopback port, and leaves the tokens (and the registered client) in
:class:`~kiss.agents.sorcar.mcp_servers.FileTokenStorage`, where later
agent runs reuse and refresh them non-interactively.

Servers whose authorization server allows neither CIMD nor DCR (Zoom)
need a pre-registered app: set ``KISS_MCP_<NAME>_CLIENT_ID`` (and
``KISS_MCP_<NAME>_CLIENT_SECRET`` for a confidential app) and register
:data:`MCP_REDIRECT_URI` with it.  ``KISS_MCP_CLIENT_METADATA_URL`` sets
the HTTPS URL of a hosted Client ID Metadata Document to prefer CIMD.

A guest of the machine (:mod:`kiss.core.user_context`) has sign-ins of
their own: one pending sign-in per user, which no other user can
replace, finish, see or cancel; the server, its tokens and the settings
above in the guest's own store (the settings in their ``api_keys.env``,
never the daemon's environment); only servers at public addresses
(:func:`~kiss.agents.sorcar.mcp_servers._guard_guest`).  A guest's
browser runs on another computer, where the redirect to ``localhost``
reaches nothing, so for a guest nothing listens: the browser ends on an
address that does not load, the guest pastes that address, and
``finish_mcp_server_connect(name, callback_url)`` hands it to the
sign-in (:meth:`MCPLoginSession.deliver`).

Command line: ``python -m kiss.agents.sorcar.mcp_oauth <name> [url]``.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import os
import socket
import sys
import threading
import time
from collections.abc import AsyncGenerator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import parse_qsl, urlsplit

from kiss.agents.sorcar.mcp_servers import (
    CONNECT_TIMEOUT,
    FileTokenStorage,
    MCPServerConfig,
    _enter_transport,
    _guest_store,
    add_mcp_server,
    describe_exception,
    load_mcp_servers,
    mcp_refusals,
)
from kiss.core import tool_interrupt, user_context
from kiss.core.brand import PRODUCT_NAME
from kiss.core.browser_handoff import (
    BROWSER_TAB,
    MY_CHROME,
    WORK_THE_BROWSER_TAB_YOURSELF,
    WORK_THE_PAGE_YOURSELF,
    my_chrome_page,
    open_for_user,
    release_loopback_port,
)
from kiss.core.locked import locked_call
from kiss.core.user_config import stored_api_keys

#: Well-known remote MCP servers: name -> (transport, URL).
KNOWN_MCP_SERVERS: dict[str, tuple[str, str]] = {
    "notion": ("http", "https://mcp.notion.com/mcp"),
    "linear": ("http", "https://mcp.linear.app/mcp"),
    "asana": ("sse", "https://mcp.asana.com/sse"),
    "zoom": ("http", "https://mcp.zoom.us/mcp/zoom/streamable"),
}

#: Fixed loopback redirect: a dynamically registered client keeps
#: working across sign-ins only if its redirect URI never changes.
MCP_REDIRECT_PORT = 53683
MCP_REDIRECT_URI = f"http://localhost:{MCP_REDIRECT_PORT}/callback"

_LOGIN_TIMEOUT = 600.0


def client_metadata() -> Any:
    """Return the OAuth client metadata KISS registers with MCP servers.

    KISS is a public client: it proves possession with PKCE and has no
    secret, so ``token_endpoint_auth_method`` is ``none``.

    Returns:
        An ``mcp.shared.auth.OAuthClientMetadata``.
    """
    from mcp.shared.auth import OAuthClientMetadata

    return OAuthClientMetadata.model_validate({
        "client_name": PRODUCT_NAME,
        "redirect_uris": [MCP_REDIRECT_URI],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
    })


def _env_name(server: str) -> str:
    """Return the environment-variable form of a server name."""
    return "".join(c if c.isalnum() else "_" for c in server).upper()


def _setting(name: str) -> str:
    """Return the sign-in setting *name* of whoever is current, stripped; ``''`` when unset.

    The owner's is a variable of the daemon's environment.  A guest's
    is an assignment of their own ``api_keys.env``: the daemon's
    variables are the owner's (a pre-registered client's secret would
    be sent to a server the guest named).
    """
    if user_context.current() is None:
        return os.environ.get(name, "").strip()
    return stored_api_keys().get(name, "").strip()


def _registered(storage: FileTokenStorage, data: dict[str, Any]) -> str | None:
    """Return the id of the client registered in *data*, the payload of *storage*, if any."""
    from mcp.shared.auth import OAuthClientInformationFull

    info = storage._load(data, "client_info", OAuthClientInformationFull)
    return getattr(info, "client_id", None)


def seed_preregistered_client(storage: FileTokenStorage, server: str) -> bool:
    """Store a pre-registered client for *server* from the user's settings (:func:`_setting`).

    The grant stored for another client is forgotten in the write that
    replaces the registration: it is not this client's to present, and
    its refresh, sent as this client, is refused.  Forgotten in a write
    of its own, it was stored again in between by the sign-in it came
    from, which was still running (one that ends after this write
    stores nothing, see :class:`_GrantStorage`).  The same client again
    (a new secret) keeps its grant.

    Args:
        storage: The server's token storage.
        server: Server name.

    Returns:
        True when ``KISS_MCP_<NAME>_CLIENT_ID`` was set and stored.
    """
    from mcp.shared.auth import OAuthClientInformationFull

    prefix = f"KISS_MCP_{_env_name(server)}_CLIENT"
    client_id = _setting(f"{prefix}_ID")
    if not client_id:
        return False
    secret = _setting(f"{prefix}_SECRET")
    info = OAuthClientInformationFull.model_validate({
        **client_metadata().model_dump(mode="json", exclude_none=True),
        "client_id": client_id,
        "client_secret": secret or None,
        "token_endpoint_auth_method": "client_secret_basic" if secret else "none",
    })
    with storage._write_lock():
        data = storage._read()
        if _registered(storage, data) not in (None, client_id):
            data["tokens"] = data["expires_at"] = None
        data["client_info"] = info.model_dump(mode="json", exclude_none=True)
        storage._write(data)
    return True


class _GrantStorage(FileTokenStorage):
    """The token storage of an OAuth provider.

    A refreshed grant is stored whole (:meth:`set_tokens`).  A
    registration, and the grant a sign-in ends with, are stored only
    while the stored registration is still the client the provider acts
    as (:meth:`put`).
    """

    #: The client the provider acts as: the registration as last read or stored here.
    _client_id: str | None = None

    async def get_client_info(self, data: dict[str, Any] | None = None) -> Any:
        """Return the stored OAuth client registration, if any: the client the provider acts as."""
        info = self.client_info(data)
        self._client_id = getattr(info, "client_id", None)
        return info

    def put(self, key: str, value: Any, refreshed: bool = False) -> None:
        """Replace *key* as :meth:`FileTokenStorage.put` does, unless the provider is superseded.

        A registration and the grant of a sign-in are the provider's
        client's.  The stored registration may have been replaced since
        the provider read it (:func:`seed_preregistered_client`, the
        client another sign-in registered), and the grant stored with
        it forgotten: the grant of a sign-in started before that is not
        the new client's, and the client such a sign-in registers is
        not the one to sign in as now.  So the read-modify-write that
        stores either first checks the stored registration, and stores
        nothing over another one.  A refresh's answer is told by the
        tokens it replaces instead, and the server's metadata is no
        client's.

        Args:
            key: ``"tokens"``, ``"client_info"`` or ``"oauth_metadata"``.
            value: Its already-serialized JSON value, or ``None`` to forget it.
            refreshed: Whether *value* is the tokens a refresh was answered with.

        Raises:
            RuntimeError: When the stored registration is another client's by now.
        """
        if key == "oauth_metadata" or refreshed:
            super().put(key, value, refreshed)
            return
        with self._write_lock():
            data = self._read()
            if _registered(self, data) != self._client_id:
                raise RuntimeError("the stored OAuth client was replaced meanwhile; sign in again")
            self._set(data, key, value)
            if key != "tokens":
                self._client_id = _registered(self, data)
            self._write(data)

    async def set_tokens(self, tokens: Any) -> None:
        """Persist *tokens*; a refresh's answer without a refresh token keeps the one in use.

        An authorization server that does not rotate its refresh tokens
        leaves it out of the refresh response: the one in use stays good
        (RFC 6749 section 6).  The SDK stores the response whole, and the
        next expiry would find nothing to refresh with and ask for a new
        sign-in.  The token is put back here, before the one write of
        the grant (a second write is one that a provider cancelled at
        the first never gets to), from the grant that write replaces:
        the stored tokens as read under the refresh lock.

        Args:
            tokens: An :class:`~mcp.shared.auth.OAuthToken`, completed in place.
        """
        if self._refreshing and not tokens.refresh_token:
            tokens.refresh_token = (self._seen_tokens or {}).get("refresh_token")
        await super().set_tokens(tokens)


@functools.cache
def _provider_class() -> Any:
    """Return the SDK's OAuth provider, made to share its stored grant.

    Defined on first use: the SDK is imported only once a remote server is used.
    """
    from mcp.client.auth import OAuthClientProvider

    class SharedGrantProvider(OAuthClientProvider):
        """An ``OAuthClientProvider`` over a grant that other providers refresh too.

        The SDK loads the stored grant once and refreshes its own copy.
        Each request here first re-reads the store under the store's
        refresh lock, and the SDK's refresh, if still due, runs under
        that lock.  The tokens, the client, the refresh deadline and
        the authorization server metadata come from one read of the
        file: a sign-in stores its grant without the refresh lock, and
        the tokens of one grant are not to be taken with the expiry or
        the client of the grant stored next.  A refresh answered without a refresh
        token keeps the one it used (:class:`_GrantStorage`).  The
        authorization server metadata a sign-in discovers is stored
        ahead of the grant it leads to (:meth:`_keep_metadata`).
        """

        def __init__(self, storage: FileTokenStorage, **kwargs: Any) -> None:
            super().__init__(storage=storage, **kwargs)
            self._store = storage
            # One request at a time, as under the SDK's own lock, but
            # taken before the refresh lock: a request queued behind a
            # slow one must not hold up the grant's other providers.
            self._flow_lock = asyncio.Lock()
            # The stored metadata: a refresh goes to its token endpoint.
            self._metadata = self.context.oauth_metadata = storage.get_oauth_metadata()

        async def async_auth_flow(self, request: Any) -> AsyncGenerator[Any, Any]:
            """Run the SDK's flow for *request*, refreshing under the store's lock.

            A 401 for an access token the store held as good (its expiry
            was not recorded, or the server ended it early) is answered
            once like a recorded expiry: by a refresh and the request
            again.  Only a 401 after that is the SDK's to answer, with a
            new sign-in.  The request it answered was refused, not run.
            """
            context, store = self.context, self._store
            async with self._flow_lock:
                rejected = None  # the access token a 401 answered
                while True:
                    flow = super().async_auth_flow(request)
                    try:
                        async with store.refreshing():
                            data = store._read()
                            context.current_tokens = stored = await store.get_tokens(data)
                            context.client_info = await store.get_client_info(data)
                            context.token_expiry_time = store.refresh_deadline(data)
                            # As stored now: another provider's sign-in since may
                            # have recorded the token endpoint the grant goes to.
                            self._metadata = context.oauth_metadata = store.get_oauth_metadata(data)
                            if stored and stored.access_token == rejected:
                                # As good as expired: the SDK refreshes it first.
                                context.token_expiry_time = time.time() - 1
                            outgoing = await flow.__anext__()
                            refreshed = outgoing is not request
                            while outgoing is not request:  # the refresh round trip
                                outgoing = await flow.asend((yield outgoing))
                        response = yield outgoing
                        sent = context.current_tokens
                        if (
                            response.status_code == 401 and rejected is None
                            and not refreshed and sent and context.can_refresh_token()
                        ):
                            rejected = sent.access_token
                            continue
                        outgoing = await flow.asend(response)
                        while True:
                            await self._keep_metadata()
                            outgoing = await flow.asend((yield outgoing))
                    except StopAsyncIteration:
                        return
                    finally:
                        await flow.aclose()

        async def _initialize(self) -> None:
            """Keep the grant as :meth:`async_auth_flow` has just read it.

            The SDK loads the tokens and the client here for a
            provider's first request, and again after a refresh that
            failed, with a read of the store each: what a sign-in
            stored since, taken with the expiry of the grant before it.
            """
            self._initialized = True

        async def _keep_metadata(self) -> None:
            """Store the authorization server metadata once the flow has discovered it.

            Discovery comes before the token request, so no grant is
            stored without the token endpoint its refresh goes to,
            however the connection the sign-in runs on ends afterwards
            (a refresh without it is sent to ``/token`` of the server).
            On a worker thread, as :meth:`FileTokenStorage.set_tokens`.
            """
            metadata = self.context.oauth_metadata
            if metadata is not None and metadata != self._metadata:
                self._metadata = metadata
                await asyncio.to_thread(self._store.set_oauth_metadata, metadata)

    return SharedGrantProvider


def build_provider(cfg: MCPServerConfig, redirect_handler: Any, callback_handler: Any) -> Any:
    """Build the MCP SDK OAuth provider for *cfg*.

    Args:
        cfg: Remote server configuration.
        redirect_handler: ``async (url) -> None`` shown the authorization URL.
        callback_handler: ``async () -> (code, state)`` awaiting the redirect.

    Returns:
        An ``OAuthClientProvider`` (an ``httpx.Auth``).
    """
    # Bound to the URL: a same-named configuration of another server
    # must not be handed this one's credentials (see FileTokenStorage).
    return _provider_class()(
        server_url=cfg.url,
        client_metadata=client_metadata(),
        storage=_GrantStorage(cfg.name, cfg.url),
        redirect_handler=redirect_handler,
        callback_handler=callback_handler,
        client_metadata_url=_setting("KISS_MCP_CLIENT_METADATA_URL") or None,
    )


def drop_stale_registration(storage: FileTokenStorage) -> bool:
    """Forget a stored client registration that lacks the current redirect URI.

    The SDK skips registration whenever client information is stored and
    then authorizes with the *current* redirect URI, which the server
    rejects when the registration named another one (older KISS versions
    registered ``http://localhost:0/callback``).

    The registration is looked at once more under the storage's write
    lock, where it is removed: another sign-in may have dropped it and
    registered anew since the first look, and that registration and
    its grant stay.

    Args:
        storage: The server's token storage.

    Returns:
        True when a stale registration (and its tokens) was removed.

    Raises:
        FileNotFoundError: When a stale registration is stored for a
            guest whose store is closed (:meth:`FileTokenStorage.clear`).
    """
    if not _stale_registration(storage):
        return False
    with storage._write_lock():
        stale = _stale_registration(storage)
        if stale:
            storage.path.unlink(missing_ok=True)
    return stale


def _stale_registration(storage: FileTokenStorage) -> bool:
    """Whether *storage* holds a client registration that lacks the current redirect URI."""
    info = storage.client_info()
    return info is not None and MCP_REDIRECT_URI not in [
        str(uri) for uri in (info.redirect_uris or [])
    ]


def _record_redirect(receiver: _RedirectServer | _PastedRedirect, target: str) -> int:
    """Record the redirect *target* in *receiver* when it is the one its sign-in waits for.

    The one check of a redirect, however it arrives: received by the
    listener or pasted by the user.

    Args:
        receiver: What the sign-in waits on; its ``state`` is that of
            the authorization URL the session opened.
        target: The redirect: a URL, or the path and query of one.

    Returns:
        200 when it was recorded in ``receiver.query``; 404 for another
        path than ``/callback``; 400 for another ``state``: an earlier
        sign-in's page (the port is fixed), or no OAuth redirect at
        all, and the session keeps waiting for its own.
    """
    parts = urlsplit(target)
    if parts.path != "/callback":
        return 404
    query = dict(parse_qsl(parts.query))
    if query.get("state") != receiver.state:
        return 400
    receiver.query = query
    return 200


class _RedirectHandler(BaseHTTPRequestHandler):
    """Records the OAuth redirect for the login session."""

    server: _RedirectServer  # type: ignore[assignment]
    # Socket timeout of an accepted connection: a half-open browser
    # request must not pin the serving thread (and the fixed port) forever.
    timeout = 5

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        """Record the redirect query and show a completion page."""
        status = _record_redirect(self.server, self.path)
        if status != 200:
            self.send_error(status, "This sign-in page is out of date" if status == 400 else None)
            return
        body = b"Sign-in received. You can close this tab and return to the chat."
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: Any) -> None:  # type: ignore[override]
        """Silence per-request logging."""


_REDIRECT_POLL_SECONDS = 0.25
"""How long one wait for the redirect lasts: how quickly the login thread notices a cancel."""


class _RedirectServer(HTTPServer):
    """Loopback server receiving the authorization redirect."""

    # Poll interval of ``handle_request``.
    timeout = _REDIRECT_POLL_SECONDS

    def __init__(self) -> None:
        self.query: dict[str, str] | None = None
        # The ``state`` of the authorization URL the session opened; only
        # a redirect that carries it is recorded in ``query``.
        self.state = ""
        # The browser connection being served, so :meth:`server_close`
        # can end it: the handler's socket timeout is an inactivity
        # timeout, which a connection that keeps sending header bytes
        # never trips, and the flow cannot finish while it is served.
        self.accepted: socket.socket | None = None
        # The daemon's listener for a sign-in of another machine gives way.
        release_loopback_port(MCP_REDIRECT_PORT)
        super().__init__(("127.0.0.1", MCP_REDIRECT_PORT), _RedirectHandler)

    def process_request(self, request: Any, client_address: Any) -> None:
        """Serve *request* (one accepted connection), remembering it meanwhile.

        Recorded before the listener is checked, and :meth:`server_close`
        closes the listener before it reads the record: a close that
        lands between the accept and here is seen by one side or the other.
        """
        self.accepted = request
        try:
            if self.socket.fileno() < 0:  # closed since the accept
                self.shutdown_request(request)
            else:
                super().process_request(request, client_address)
        finally:
            self.accepted = None

    def server_close(self) -> None:
        """Close the listener and end the connection being served, if any."""
        super().server_close()
        accepted = self.accepted
        if accepted is not None:
            with contextlib.suppress(OSError):
                accepted.shutdown(socket.SHUT_RDWR)


class _PastedRedirect:
    """What a guest's sign-in waits on in place of the redirect listener.

    A guest's browser runs on another computer: its redirect to
    ``localhost`` reaches nothing there, and no program of the guest
    reaches this machine's loopback ports.  So nothing listens and no
    port is bound (guests and the owner never compete for one).  The
    browser ends on an address that does not load, the guest pastes it,
    and :meth:`MCPLoginSession.deliver` records it here.
    """

    def __init__(self) -> None:
        self.query: dict[str, str] | None = None
        self.state = ""

    def handle_request(self) -> None:
        """Wait as long as the listener waits for a connection: one poll of the sign-in."""
        time.sleep(_REDIRECT_POLL_SECONDS)

    def server_close(self) -> None:
        """Nothing to close."""


class MCPLoginSession:
    """One background OAuth sign-in to a remote MCP server.

    At most one session per user runs at a time; starting a new one
    cancels that user's previous one.  The owner's receives its
    redirect on the fixed port, a guest's has it pasted
    (:class:`_PastedRedirect`).  A session works for the user who
    started it, on its own thread too.

    Args:
        cfg: The remote server configuration.
    """

    # Written under ``_start_lock`` only, which serialises whole
    # ``start()`` calls (cancel the previous session, bind the port);
    # read without a lock, so ``active()`` answers at once.  The lock is
    # taken through :func:`locked_call` (hence an RLock): the
    # ``connect_mcp_server`` tools run on the task thread, where the
    # runner's Stop injection would leak a plain ``with`` (CPython
    # gh-74174) and refuse every later sign-in.
    _active: MCPLoginSession | None = None
    #: The sessions of the guests, each by the guest's store; written
    #: and read as ``_active``, the owner's, is.
    _guest_active: ClassVar[dict[Path, MCPLoginSession]] = {}
    _start_lock = threading.RLock()

    def __init__(self, cfg: MCPServerConfig) -> None:
        self.cfg = cfg
        self._user = user_context.current()
        self.auth_url = ""
        self.opened_in = ""  # where open_for_user() put the sign-in page
        self.url_shown = False
        self.done = False
        self.error = ""
        self._cancelled = False
        self._url_ready = threading.Event()
        self._finished = threading.Event()
        self._server: _RedirectServer | _PastedRedirect | None = None
        # The flow's loop and task, set by ``_login`` so ``cancel`` can
        # cancel the flow from another thread.
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task[Any] | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    @classmethod
    def start(cls, cfg: MCPServerConfig, wait_seconds: float = 30.0) -> MCPLoginSession:
        """Start signing in to *cfg* and wait for the authorization URL.

        Args:
            cfg: The remote server configuration.
            wait_seconds: How long to wait for the URL (or for success
                when stored tokens already work).

        Returns:
            The session; check ``auth_url``, ``done`` and ``error``.  A
            sign-in whose token store cannot be prepared is returned
            ended, with that error, and replaces no running session.

        Raises:
            OSError: When the redirect port cannot be bound.
            ToolCallInterrupted: When the calling tool call was stopped
                while waiting (checked between slices, as in :meth:`wait`).
        """
        storage = FileTokenStorage(cfg.name, cfg.url)
        try:
            if not seed_preregistered_client(storage, cfg.name):
                drop_stale_registration(storage)
        except OSError as e:
            failed = cls(cfg)
            failed.error = describe_exception(e)
            failed._finished.set()
            return failed
        session = locked_call(cls._start_lock, cls._replace_active, cfg)
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline and not session._finished.is_set():
            # The Stop is raised between two slices: raised as one takes the
            # event's lock, it left the session's thread blocked setting it.
            if tool_interrupt.call_without_injection(session._url_ready.wait, 0.1):
                break
            tool_interrupt.raise_if_interrupted()
        return session

    @classmethod
    def _mine(cls) -> MCPLoginSession | None:
        """Return the session of whoever is current, if they have one."""
        store = _guest_store()
        return cls._active if store is None else cls._guest_active.get(store)

    @classmethod
    def _publish(cls, session: MCPLoginSession | None) -> None:
        """Make *session* the session of whoever is current; ``None`` leaves them without one."""
        store = _guest_store()
        if store is None:
            cls._active = session
        elif session is None:
            cls._guest_active.pop(store, None)
        else:
            cls._guest_active[store] = session

    @classmethod
    def _replace_active(cls, cfg: MCPServerConfig) -> MCPLoginSession:
        """Cancel the current user's session, if any, and start one for *cfg*.

        The caller holds ``_start_lock``.
        """
        previous = cls._mine()
        if previous is not None:
            previous.cancel()
            previous.wait(5.0)
        session = cls(cfg)
        try:
            session._server = _RedirectServer() if session._user is None else _PastedRedirect()
        except BaseException:
            # The previous session stays published until the new one
            # replaces it, so ``active()`` never answers ``None`` in the
            # middle of a replacement; should the bind fail, no caller
            # must find the cancelled session still active.
            cls._publish(None)
            raise
        try:
            cls._publish(session)
            tool_interrupt.call_without_injection(session._thread.start)
        except BaseException:
            # A Stop landing here (the tool runs on the task thread), or
            # a thread that cannot start: nothing would ever finish the
            # session, and no later sign-in could bind its port.
            session.cancel()
            session.error = "sign-in cancelled"
            session._finished.set()
            cls._publish(None)
            raise
        return session

    @classmethod
    def active(cls, name: str) -> MCPLoginSession | None:
        """Return the current user's running session for server *name*, if any."""
        session = cls._mine()
        return session if session is not None and session.cfg.name == name else None

    def deliver(self, address: str) -> str:
        """Hand the session the address the user's browser ended on after the approval.

        For a user whose browser cannot reach the redirect listener; a
        guest's never can, nothing listens for it.  The address is
        checked as the listener checks a redirect it receives
        (:func:`_record_redirect`), and the flow goes on with it.

        Args:
            address: The complete address, as the user pasted it
                (``http://localhost:<port>/callback?code=...&state=...``).

        Returns:
            ``''`` when the address was taken, else a sentence that
            says why not.
        """
        server = self._server
        if server is None or self._finished.is_set():
            return "that sign-in is over; start it again with connect_mcp_server()"
        if _record_redirect(server, address.strip()) != 200:
            return (
                "that is not the address this sign-in ends on: it must be the complete "
                "address the browser showed after the approval "
                f"({MCP_REDIRECT_URI}?code=...&state=...), of the sign-in page opened last"
            )
        return ""

    def cancel(self) -> None:
        """Stop the session and free the redirect port at once.

        The flow's task is cancelled on its own loop, so a login sitting
        in a network call to the MCP server (a first request the server
        never answers) unwinds at once instead of holding the thread
        until the transport's read timeout; closing the listener here
        lets a replacement session bind the port without waiting even
        for that.
        """
        self._cancelled = True
        loop, task = self._loop, self._task
        if loop is not None and task is not None:
            # A finished flow has closed its loop: nothing left to cancel.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)
        if self._server is not None:
            self._server.server_close()

    def wait(self, seconds: float) -> bool:
        """Wait up to *seconds* for the session to end; return True if it did.

        Waits in short slices
        (:func:`~kiss.core.tool_interrupt.wait_interruptible`): the
        sign-in tools call this on the task thread, where an injected
        Stop lands only between C-level waits and the tool-panel Stop is
        honoured through
        :func:`~kiss.core.tool_interrupt.raise_if_interrupted` (a no-op
        outside a tool call, as from the command line).

        Raises:
            ToolCallInterrupted: When the calling tool call was stopped.
        """
        return tool_interrupt.wait_interruptible(self._finished, seconds)

    def _run(self) -> None:
        """Run the async sign-in on this thread's own event loop, for the user who started it."""
        try:
            user_context.run_in(self._user, asyncio.run, self._login())
            self.done = not self._cancelled
            if self._cancelled:
                self.error = "sign-in cancelled"
        except BaseException as exc:
            # A cancel closes the listener under the running flow, so
            # whatever the flow raised, the cause is the cancel.
            self.error = "sign-in cancelled" if self._cancelled else describe_exception(exc)
        finally:
            if self._server is not None:
                self._server.server_close()
            self._finished.set()

    async def _login(self) -> None:
        """Open the transport with the OAuth provider and initialize.

        The whole flow is bounded by :data:`_LOGIN_TIMEOUT` (the user's
        consent allowance, enforced again by :meth:`_await_callback`)
        plus :data:`~kiss.agents.sorcar.mcp_servers.CONNECT_TIMEOUT`
        for the handshake itself: the SDK's session has no read
        timeout, so a server that accepts the transport and never
        answers ``initialize`` would otherwise hold the thread for ever.
        """
        from contextlib import AsyncExitStack

        from mcp import ClientSession

        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()
        # A cancel that landed before the task was published above
        # could not cancel it; it is honoured here instead.
        if self._cancelled:
            raise RuntimeError("sign-in cancelled")
        auth = build_provider(self.cfg, self._on_redirect, self._await_callback)
        async with asyncio.timeout(_LOGIN_TIMEOUT + CONNECT_TIMEOUT), AsyncExitStack() as stack:
            read, write = await _enter_transport(stack, self.cfg, auth)
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()

    @property
    def ready(self) -> bool:
        """Whether the authorization URL is known AND its hand-off is settled.

        ``auth_url`` alone is not enough for a tool answer: where the
        page went (Browser tab, default browser, nowhere) decides how
        the agent must word the hand-off, so answers wait for this.
        """
        return self._url_ready.is_set()

    async def _on_redirect(self, url: str) -> None:
        """Publish the authorization URL and open it for the user.

        The opening runs on its own daemon thread: the loopback callback
        is only served once this returns, and a provider that approves
        at once redirects there before the page finishes loading (which
        the Browser tab waits for), so opening inline would deadlock.
        A plain thread rather than ``asyncio.to_thread``, because
        ``asyncio.run`` joins its default executor on exit: the flow
        would otherwise not count as finished until the opener returned
        (up to its page-load wait), even though the sign-in had already
        succeeded.  ``ready`` turns true when the opening outcome is
        known, so the first tool answer is worded right; ``done`` and
        ``error`` take precedence over it in the answer, so an opener
        that outlives the flow changes nothing.

        A session cancelled while its first request to the server was
        still in flight (a replacement session took over after the 5 s
        wait of ``_replace_active``) ends here instead: its redirect
        listener is already closed, so the page would be a dead sign-in
        next to the replacement's.  ``_run`` reports the cancel.
        """
        if self._cancelled:
            raise RuntimeError("sign-in cancelled")
        server = self._server
        assert server is not None
        server.state = dict(parse_qsl(urlsplit(url).query)).get("state", "")
        self.auth_url = url
        if self._user is not None:
            # A guest's page is theirs to open, on their own computer:
            # the browsers this machine reaches are the owner's.
            self._url_ready.set()
            return
        threading.Thread(target=self._open_for_user, args=(url,), daemon=True).start()

    def _open_for_user(self, url: str) -> None:
        """Open the sign-in page *url*, unless the session was cancelled before this thread ran.

        A replacement session may have its own page open by then, which
        this one would take every surface away from.
        """
        if self._cancelled:
            return
        self.opened_in = open_for_user(url)
        self._url_ready.set()

    async def _await_callback(self) -> tuple[str, str | None]:
        """Serve the loopback port until the redirect arrives.

        A flow that fails here closes the server itself (``_run`` closes
        it again, harmlessly): the deadline of :meth:`_login` cancels
        this task while ``handle_request`` may be serving a connection
        that keeps sending header bytes (its inactivity timeout never
        fires), ``to_thread`` cannot stop that worker, and ``asyncio.run``
        waits for it (five minutes at most) before ``_run`` gets to close
        the server.  Closing it here ends the connection, and the worker
        with it, before that wait.
        """
        server = self._server
        assert server is not None
        deadline = time.monotonic() + _LOGIN_TIMEOUT
        try:
            while server.query is None:
                if self._cancelled or time.monotonic() > deadline:
                    raise RuntimeError("sign-in was not completed")
                await asyncio.to_thread(server.handle_request)
        except BaseException:
            server.server_close()
            raise
        query = server.query
        if query.get("error"):
            raise RuntimeError(f"sign-in refused ({query['error']})")
        return query.get("code", ""), query.get("state")


def resolve_server(name: str, url: str, transport: str, work_dir: str) -> MCPServerConfig:
    """Find or configure the remote MCP server to sign in to.

    Args:
        name: Configured server name, or a known one (notion, linear,
            asana, zoom).
        url: Server URL for a new server (empty for known/configured).
        transport: ``http`` or ``sse`` for a new server (default http).
        work_dir: Project directory (for project-scope configs).

    Returns:
        The server configuration (saved to ``$KISS_HOME/mcp.json`` when
        new).  Of two callers that configure a name at the same time,
        the later one finds the other's server configured: its save
        leaves that server as it is.

    Raises:
        ValueError: When the server is unknown and no URL was given
            (the text then names the project files of *work_dir* whose
            servers were refused,
            :func:`~kiss.agents.sorcar.mcp_servers.mcp_refusals`), the
            configured server is not a remote one, a different URL is
            given for a configured name, a new server has no name or a
            transport that is no remote one, or it cannot be saved
            because ``$KISS_HOME/mcp.json`` does not parse (see
            :func:`~kiss.agents.sorcar.mcp_servers.add_mcp_server`).
    """
    configured = load_mcp_servers(work_dir).get(name)
    if configured is None:
        new_url = url
        if not url:
            if name not in KNOWN_MCP_SERVERS:
                # A project file that was refused may name it: the answer says so.
                raise ValueError(". ".join([
                    f"Unknown MCP server {name!r}: pass its url (known servers: "
                    f"{', '.join(sorted(KNOWN_MCP_SERVERS))})",
                    *mcp_refusals(work_dir),
                ]))
            transport, new_url = KNOWN_MCP_SERVERS[name]
        elif not name or transport not in ("", "http", "sse"):
            # Saved as given, a "stdio" entry would drop the URL and launch no command.
            raise ValueError(
                "A new MCP server needs a name and transport http or sse "
                f"(got name {name!r}, transport {transport!r})"
            )
        new = MCPServerConfig(name=name, transport=transport or "http", url=new_url)
        configured = add_mcp_server(new, work_dir)
    if url and url != configured.url:
        raise ValueError(
            f"MCP server {name!r} is already configured with {configured.url}; edit its "
            "config or choose another name"
        )
    if configured.transport not in ("http", "sse"):
        raise ValueError(f"MCP server {name!r} is a local stdio server; it needs no sign-in")
    return configured


def _session_answer(session: MCPLoginSession) -> dict[str, Any]:
    """Build the tool answer describing a login session's state."""
    name = session.cfg.name
    if session.done:
        return {
            "ok": True,
            "message": f"MCP server {name!r} is connected; its tools load in the next task.",
        }
    if session.error:
        return {"ok": False, "error": f"MCP sign-in to {name!r} failed: {session.error}"}
    if not session.ready:
        return {
            "ok": False,
            "status": "pending",
            "error": "still contacting the server or opening the sign-in page; retry",
        }
    session.url_shown = True
    finish = (
        f"2) Call finish_mcp_server_connect({name!r}); if it returns 'pending', "
        "wait a few seconds and call it again."
    )
    yourself = (
        f"Sign in to MCP server {name!r} yourself; the user is needed only "
        f"for a secret. The sign-in page {session.auth_url} is open in"
    )
    work = f"Steps: 1) Work the page until the server confirms the access. {finish}"
    another_device = (
        "If the user approved on ANOTHER device, "
        f"their browser ends on an unreachable {MCP_REDIRECT_URI}?... "
        "page: ask them to paste that URL and deliver it here with Bash: "
        "curl -s '<pasted URL>' (quoted)."
    )
    if session._user is not None:
        # A guest's browser is on another computer: nothing was opened and
        # nothing listens for the redirect (:class:`_PastedRedirect`).
        instructions = (
            f"The USER signs in and clicks Allow for MCP server {name!r} in the browser of "
            "their own computer; you only tell them what to do. Do NOT open the page in your "
            "built-in browser and never ask for passwords or 2FA codes. 1) Call "
            f"ask_user_question() with this URL for the user to open: {session.auth_url} and "
            "with this explanation: after they click Allow, their browser goes to an address "
            f"that starts with {MCP_REDIRECT_URI} and reports that the page cannot be loaded, "
            "which is expected; they copy the complete address from the address bar and paste "
            f"it as their answer. 2) Call finish_mcp_server_connect({name!r}, "
            "callback_url=<the pasted address>); if it returns 'pending', wait a few seconds "
            f"and call finish_mcp_server_connect({name!r}) again."
        )
    elif session.opened_in == MY_CHROME:
        instructions = (
            f"{yourself} {my_chrome_page(session.auth_url)}, where the user is "
            f"normally signed in already. {WORK_THE_PAGE_YOURSELF} {work} If that "
            "Chrome runs on another machine than this one, its tab may end on "
            f"a {MCP_REDIRECT_URI}?... page that does not load: read the tab's "
            "complete URL with use_my_chrome('list_tabs') and deliver it here "
            "with Bash: curl -s '<that URL>' (quoted)."
        )
    elif session.opened_in == BROWSER_TAB:
        instructions = (
            f"{yourself} the Browser tab that every KISS surface has just switched "
            f"to, so the user sees it. {WORK_THE_BROWSER_TAB_YOURSELF} {work} "
            f"{another_device}"
        )
    else:
        instructions = (
            f"The USER signs in and clicks Allow for MCP server {name!r}; you only "
            "tell them what to do. Do NOT open the page in your built-in browser and "
            "never ask for passwords or 2FA codes. 1) Call ask_user_question() with "
            "this URL for the user to open in their OWN browser if no window "
            f"appeared: {session.auth_url} {finish} {another_device}"
        )
    return {
        "ok": True,
        "status": "consent_required",
        "verification_uri": session.auth_url,
        "opened_in": session.opened_in,
        "instructions": instructions,
    }


def make_mcp_auth_tools(work_dir: str) -> list[Any]:
    """Return the agent tools that sign in to remote MCP servers.

    Args:
        work_dir: Project directory used to resolve configured servers.

    Returns:
        ``[connect_mcp_server, finish_mcp_server_connect]``.
    """

    def connect_mcp_server(name: str, url: str = "", transport: str = "") -> str:
        """Sign in to a remote MCP server (Notion, Linear, Asana, Zoom, or any URL).

        Configures the server in $KISS_HOME/mcp.json when it is new, then
        starts the OAuth sign-in and opens its page in the user's own
        browser (their Chrome through the extension, else their default
        browser, else the Browser tab on every KISS surface; see
        'opened_in').  Follow the returned 'instructions': in the user's
        Chrome (with use_my_chrome) and in the Browser tab (go_to_url of
        the returned URL puts you on that tab) you complete the page
        yourself and ask the user only for a password or code; elsewhere
        the user signs in and clicks Allow.  Finish with
        finish_mcp_server_connect().

        Args:
            name: Server name: a configured one, or notion, linear,
                asana, zoom.
            url: MCP endpoint URL for a server that is neither
                configured nor known.
            transport: "http" (default) or "sse" for a new URL.

        Returns:
            JSON: consent_required with the URL, success when stored
            tokens already work, or an error.
        """
        try:
            cfg = resolve_server(name.strip(), url.strip(), transport.strip(), work_dir)
        except ValueError as e:
            return json.dumps({"ok": False, "error": str(e)})
        try:
            session = MCPLoginSession.start(cfg)
        except OSError as e:
            return json.dumps({"ok": False, "error": f"cannot bind the redirect port: {e}"})
        return json.dumps(_session_answer(session))

    def finish_mcp_server_connect(name: str, callback_url: str = "") -> str:
        """Complete a sign-in started by connect_mcp_server().

        Args:
            name: The server name passed to connect_mcp_server().
            callback_url: Only when the instructions of
                connect_mcp_server() ask for it: the complete address
                the user pasted, on which their browser ended after the
                approval (it starts with http://localhost and carries
                code= and state=).

        Returns:
            JSON: success, a pending status while the user has not
            approved yet, or an error.
        """
        name = name.strip()
        session = MCPLoginSession.active(name)
        # A server is its name at its URL (as its stored grant is): the
        # same name in another project may be another server, whose
        # sign-in is not this project's to finish.
        mine = load_mcp_servers(work_dir).get(name)
        if session is None or mine is None or mine.url != session.cfg.url:
            return json.dumps({
                "ok": False,
                "error": f"no sign-in in progress for {name!r}; call connect_mcp_server() first",
            })
        pasted = callback_url.strip()
        if pasted:
            refusal = session.deliver(pasted)
            # A session that has ended answers for itself below.
            if refusal and not session.wait(0.0):
                return json.dumps({"ok": False, "error": f"MCP sign-in to {name!r}: {refusal}"})
        if not session.wait(5.0):
            if session.ready and not session.url_shown:
                # Discovery outlasted connect's wait: hand the URL over now.
                return json.dumps(_session_answer(session))
            waiting = (
                "The address was taken and the sign-in is being completed" if pasted
                else "The user has not approved yet"
            )
            return json.dumps({
                "ok": False,
                "status": "pending",
                "error": f"{waiting}; call this tool again shortly.",
            })
        return json.dumps(_session_answer(session))

    return [connect_mcp_server, finish_mcp_server_connect]


def main(argv: list[str] | None = None) -> int:
    """Sign in to a remote MCP server from the command line.

    Usage: ``python -m kiss.agents.sorcar.mcp_oauth <name> [url] [transport]``.

    Args:
        argv: Command-line arguments (default ``sys.argv[1:]``).

    Returns:
        Process exit status.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(__doc__)
        return 2
    name, url, transport = (args + ["", ""])[:3]
    try:
        cfg = resolve_server(name, url, transport, os.getcwd())
        session = MCPLoginSession.start(cfg)
    except (ValueError, OSError) as e:
        print(f"error: {e}")
        return 1
    finished = False
    while not finished:
        finished = session.wait(1.0)
        if session.ready and not session.url_shown:
            session.url_shown = True
            if session.opened_in == BROWSER_TAB:
                print("Sign in and click Allow in the Browser tab that just opened.")
            elif session.opened_in:
                print(
                    "The sign-in page has opened in your browser: sign in and click "
                    f"Allow there. If no browser window appeared, open:\n{session.auth_url}"
                )
            else:
                print(f"Open this URL, sign in, and click Allow:\n{session.auth_url}")
    answer = _session_answer(session)
    print(answer.get("message") or answer.get("error"))
    return 0 if session.done else 1


if __name__ == "__main__":
    sys.exit(main())

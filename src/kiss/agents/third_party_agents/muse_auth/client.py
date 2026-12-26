# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Agent-side client for the Muse-auth daemon.

Everything the connector agents touch lives here: surrogate-bearing
credential handles, a ``requests``-compatible session that routes API
traffic through the daemon's network boundary, and thin wrappers over the daemon ops.
This module never reads the vault and never holds a real token
(enrollment via :func:`store_credentials` hands the token straight to
the daemon and keeps no copy).

A connector names its service with the connector's own name
(``"telegram"``); every function here that takes a service works on the
vault entry of the account the calling code is bound to
(:func:`kiss.agents.third_party_agents.channel_accounts.service`):
``telegram`` for the account ``default``, ``telegram-work`` inside
``use_workspace("work")``.  A :class:`MuseBoundarySession` keeps the
account it was created for.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import requests
from requests.structures import CaseInsensitiveDict
from requests.utils import get_encoding_from_headers

from kiss.agents.third_party_agents import channel_accounts
from kiss.agents.third_party_agents.muse_auth._common import (
    PROTOCOL_VERSION,
    listener_alive,
    muse_auth_dir,
    muse_auth_enabled,
    platform_supports_muse_daemon,
    recv_frame,
    send_frame,
    socket_path,
    time_left,
)
from kiss.core import user_context
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.processes import child_environ, popen_process_group

__all__ = [
    "MuseAuthError",
    "MuseBoundarySession",
    "SurrogateCredentials",
    "approving",
    "clear_credentials",
    "enrolled_services",
    "grant",
    "mint_surrogate",
    "muse_auth_enabled",
    "platform_supports_muse_daemon",
    "revoke",
    "stop_daemon",
    "store_credentials",
    "vault_has_credentials",
]

_DEFAULT_TIMEOUT = 120.0

# The ID and action of the pinned grant the boundary requests of this
# context carry (:func:`approving`).
_APPROVAL: ContextVar[tuple[str, str]] = ContextVar("muse_auth_approval", default=("", ""))


class MuseAuthError(RuntimeError):
    """Raised when the Muse-auth daemon cannot serve a request."""


class SurrogateCredentials:
    """Credential handle carrying only a surrogate token.

    Quacks enough like :class:`google.oauth2.credentials.Credentials`
    for the connector backends (``valid``, ``expired``,
    ``refresh_token``, ``token``): the surrogate never expires on the
    agent side because the daemon refreshes the real credential at the
    boundary.

    Attributes:
        service: Connector service the surrogate is bound to.
        token: The opaque surrogate token.
    """

    valid = True
    expired = False
    refresh_token = None

    def __init__(self, service: str, token: str) -> None:
        self.service = service
        self.token = token


def _daemon_running() -> bool:
    """Return whether a daemon listens on the daemon socket.

    Returns:
        True when a listener is there (:func:`listener_alive`: the probe
        never waits, and a listener with a full accept backlog counts);
        always False where the platform has no Unix-domain sockets
        (Windows), so callers such as :func:`stop_daemon` stay clean
        no-ops there.
    """
    return listener_alive(socket_path())


def _connect_daemon(sock: socket.socket, deadline: float) -> None:
    """Connect *sock* to the daemon socket, waiting out a momentarily full accept backlog.

    A socket with a timeout is non-blocking underneath, and Linux answers
    a non-blocking connect to a Unix listener whose backlog is full with
    ``EAGAIN`` instead of queueing it.  A burst of concurrent clients (the
    first requests of many agent threads) hits that while the daemon's
    accept loop is still handing earlier connections to worker threads,
    so retry until *deadline*.

    Args:
        sock: An unconnected Unix-domain socket with a timeout set.
        deadline: ``time.monotonic()`` value at which the wait ends.

    Raises:
        OSError: When the daemon does not accept by *deadline*.
    """
    while True:
        try:
            sock.connect(str(socket_path()))
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.005)


# The default listener of an exchange: whichever daemon has the socket path.
_ANY_LISTENER = (-1, -1, -1)


def _exchange(
    payload: dict[str, Any],
    timeout: float,
    listener: tuple[int, int, int] | None = _ANY_LISTENER,
) -> dict[str, Any]:
    """Send one frame to the listening daemon and return its reply.

    *timeout* is one budget for the connect, the send and the whole
    reply.  As the timeout of the socket it bounded each of them apart:
    a connect that waited out a full backlog and a reply that came in
    pieces got the whole time again, piece by piece.

    Args:
        payload: Request frame (must include ``op``).
        timeout: Seconds the exchange may take.
        listener: The socket file (:func:`_socket_id`) of the daemon the
            frame is for; any daemon by default.

    Returns:
        The response frame.

    Raises:
        OSError: When no daemon listens, the time is up
            (``TimeoutError``), or the socket path is no longer
            *listener*'s (``ConnectionError``): nothing was sent then.
        ValueError: When the reply is too large, or *timeout* negative.
    """
    deadline = time.monotonic() + timeout
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        _connect_daemon(sock, deadline)
        # The path was the listener's before this connect and is still:
        # the connection is to it.  (A successor binds a new socket file,
        # and the path never names the old one again.)
        if listener != _ANY_LISTENER and _socket_id() != listener:
            raise ConnectionError("another muse-auth daemon has taken the socket path")
        sock.settimeout(time_left(deadline))
        send_frame(sock, payload)
        return recv_frame(sock, deadline)


def _raw_op(
    payload: dict[str, Any],
    timeout: float = 10.0,
    listener: tuple[int, int, int] | None = _ANY_LISTENER,
) -> dict[str, Any] | None:
    """Send one frame to an already-running daemon without auto-spawn.

    Args:
        payload: Request frame (must include ``op``).
        timeout: Seconds the exchange may take (:func:`_exchange`).
        listener: The socket file of the daemon the frame is for; any
            daemon by default.

    Returns:
        The response frame, or None when no daemon answers in time, when
        the socket path is no longer *listener*'s (nothing was sent), or
        when the platform has no Unix-domain sockets at all.
    """
    if not hasattr(socket, "AF_UNIX"):
        return None
    try:
        return _exchange(payload, timeout, listener)
    except (OSError, ValueError):
        return None


def _daemon_protocol(timeout: float = 10.0) -> int | None:
    """Return the running daemon's protocol version.

    Args:
        timeout: Seconds the ``status`` exchange may take.

    Returns:
        The version from its ``status`` reply (pre-versioning daemons
        report none and count as 1), 0 for a listener that answers
        garbage, or None when no daemon is running.
    """
    reply = _raw_op({"op": "status"}, timeout)
    if reply is None:
        return None
    if not reply.get("ok"):
        return 0
    try:
        return int(reply.get("protocol", 1))
    except (TypeError, ValueError):
        return 0


# Identity of the socket file whose daemon this process verified as
# protocol-compatible.  A daemon binds a fresh socket file, so any
# listener replacement changes the identity (the ctime guards against
# inode-number reuse after unlink) and forces a new handshake; the
# per-op fast path stays a cheap stat + connect probe.
_verified_socket_id: tuple[int, int, int] | None = None


def _socket_id() -> tuple[int, int, int] | None:
    """Return the daemon socket file's identity.

    Returns:
        ``(st_dev, st_ino, st_ctime_ns)``, or None when the socket path
        is absent.
    """
    try:
        stat = os.stat(socket_path())
    except OSError:
        return None
    return (stat.st_dev, stat.st_ino, stat.st_ctime_ns)


def _handshake(deadline: float) -> tuple[int | None, tuple[int, int, int] | None]:
    """Return the listening daemon's protocol version and socket file, remembering a compatible one.

    The socket file's identity is read on both sides of the ``status``
    exchange and the answer counts only when it did not change: a
    listener that replaced the one that answered has made no handshake
    of its own, so the exchange is repeated with it until *deadline*.

    Args:
        deadline: ``time.monotonic()`` value that bounds the exchanges.

    Returns:
        The version (as :func:`_daemon_protocol`; ``PROTOCOL_VERSION``
        only for the daemon whose socket is now remembered) and the
        identity of the socket file of the daemon that reported it;
        ``(None, None)`` when no daemon answers, or the listener kept
        changing until *deadline*.
    """
    global _verified_socket_id
    while True:
        socket_id = _socket_id()
        protocol = _daemon_protocol(max(0.05, deadline - time.monotonic()))
        if protocol is None:
            return None, None
        if socket_id is not None and socket_id == _socket_id():
            if protocol == PROTOCOL_VERSION:
                _verified_socket_id = socket_id
            return protocol, socket_id
        if time.monotonic() >= deadline:
            return None, None


def ensure_daemon() -> None:
    """Start a protocol-compatible Muse-auth daemon if none is running.

    A running daemon whose ``status`` reports an older protocol (a
    detached pre-upgrade survivor that would mishandle header-kind
    credentials or enrollment hosts) is stopped first.  Spawns
    ``python -m kiss.agents.third_party_agents.muse_auth.daemon`` fully
    detached (its log goes to ``$KISS_HOME/muse_auth/daemon.log``) and
    waits for a compatible daemon to accept connections.

    Raises:
        MuseAuthError: When the platform has no Unix-domain sockets
            (the daemon's only transport), when a compatible daemon
            does not come up in time (:func:`_spawn_daemon_locked`),
            or when the caller runs for a
            guest (:func:`muse_auth_enabled`: no daemon is run for a
            guest, so every vault operation of a guest fails here).
    """
    if user_context.current() is not None:
        raise MuseAuthError(
            "the muse-auth daemon is the owner's: a guest's connectors keep their "
            "credentials in the guest's own files"
        )
    if not hasattr(socket, "AF_UNIX"):
        raise MuseAuthError(
            "the muse-auth daemon needs Unix-domain sockets, which this platform lacks; "
            "set KISS_MUSE_AUTH=0 to keep connector credentials in the agent process"
        )
    # The state directory is (re)created BEFORE any daemon is reused:
    # a running daemon exits as soon as that directory is gone
    # (``MuseAuthDaemon.run``), so a caller whose ``KISS_HOME`` was
    # just deleted and recreated must restore the directory first —
    # otherwise the still-listening daemon would be accepted here and
    # then exit under the caller's request.  Once it exists again the
    # daemon's next check sees it and keeps serving.
    directory = muse_auth_dir()
    directory.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        directory.chmod(0o700)
    socket_id = _socket_id()
    if socket_id is not None and socket_id == _verified_socket_id and _daemon_running():
        return
    if _handshake(time.monotonic() + 10.0)[0] == PROTOCOL_VERSION:
        return
    # Serialize the check-stop-spawn-wait sequence across processes so
    # concurrent callers start only one daemon: a waiter re-checks under
    # the lock and finds the winner's daemon.  This is a different lock
    # file from the daemon's own ``daemon.lock`` (taken inside
    # ``MuseAuthDaemon.run`` around bind), because the holder waits here
    # for the daemon to bind.
    with exclusive_file_lock(directory / "spawn.lock"):
        _spawn_daemon_locked(directory)


# Seconds :func:`_spawn_daemon_locked` gives a current daemon to be up:
# ten for an incompatible one to leave and fifteen for its successor
# to start.
_STARTUP_SECONDS = 25.0


def _spawn_daemon_locked(directory: Path) -> None:
    """Stop an incompatible daemon, spawn a current one and wait for it.

    Must run under ``spawn.lock`` (see :func:`ensure_daemon`).  Every
    step follows a handshake of its own, so it acts on the listener
    that is there: an incompatible daemon is asked to stop by the
    socket file that answered (a successor that took the socket path
    since is asked for its version instead of waited on), and a daemon
    is spawned only when nobody listens.

    Args:
        directory: The Muse-auth state directory (holds ``daemon.log``).

    Raises:
        MuseAuthError: When a compatible daemon is not up within
            ``_STARTUP_SECONDS``.
    """
    deadline = time.monotonic() + _STARTUP_SECONDS
    spawned = False
    while True:
        # Each exchange gets what is left of the startup budget.
        protocol, socket_id = _handshake(deadline)
        if protocol == PROTOCOL_VERSION:
            return
        if time.monotonic() >= deadline:
            raise MuseAuthError(f"muse-auth daemon did not start; see {directory / 'daemon.log'}")
        if protocol is not None:
            # Incompatible daemon: ask it to stop and wait until it has
            # left the socket path.  A current daemon spawned while it
            # listened has exited on finding it, so the next round
            # spawns again.
            _raw_op({"op": "stop"}, max(0.05, deadline - time.monotonic()), listener=socket_id)
            while time.monotonic() < deadline and _socket_id() == socket_id and _daemon_running():
                time.sleep(0.05)
            spawned = False
        elif spawned:
            time.sleep(0.05)
        else:
            with open(directory / "daemon.log", "ab") as log:
                # -P: ``python -m`` looks for ``kiss`` in the working directory first,
                # and this process may run in a folder that somebody else writes to
                # (a work folder the owner shares with a user of the machine): the
                # daemon that holds the credentials must not take its code from there.
                popen_process_group(
                    [sys.executable, "-P", "-m", "kiss.agents.third_party_agents.muse_auth.daemon"],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    env=child_environ(),
                )
            spawned = True


def _op(payload: dict[str, Any], timeout: float = _DEFAULT_TIMEOUT) -> dict[str, Any]:
    """Send one op frame to the daemon and return its response frame.

    Args:
        payload: Request frame (must include ``op``).
        timeout: Socket timeout in seconds.

    Returns:
        The daemon's response frame.

    Raises:
        MuseAuthError: On transport failure.
    """
    ensure_daemon()
    try:
        return _exchange(payload, timeout + 30.0)
    except (OSError, ValueError) as e:
        raise MuseAuthError(f"muse-auth daemon transport failure: {e}") from e


def _checked(payload: dict[str, Any], timeout: float = _DEFAULT_TIMEOUT) -> dict[str, Any]:
    """Run :func:`_op` and raise on a non-ok response.

    Args:
        payload: Request frame.
        timeout: Socket timeout in seconds.

    Returns:
        The ok response frame.

    Raises:
        MuseAuthError: When the daemon reports an error.
    """
    reply = _op(payload, timeout)
    if not reply.get("ok"):
        raise MuseAuthError(str(reply.get("error", "muse-auth daemon error")))
    return reply


def store_credentials(
    service: str,
    creds: Any,
    scopes: list[str],
    hosts: tuple[str, ...] = (),
    insecure_hosts: tuple[str, ...] = (),
    only_if_absent: bool = False,
) -> bool:
    """Enroll a freshly obtained OAuth credential into the daemon vault.

    The real token crosses into the daemon once, right after the OAuth
    consent flow, and no plaintext copy is kept on the agent side.

    Args:
        service: Connector service name (e.g. ``"gmail"``).
        creds: ``google.oauth2.credentials.Credentials`` or an
            authorized-user info dict.
        scopes: OAuth scopes the credential carries.
        hosts: Extra hostnames the credential may be spent against
            (consent-time allowlist extension for self-hosted bases).
        insecure_hosts: Hostnames the credential may reach over plain
            HTTP (consent-time exception when the user configured an
            ``http://`` base URL, e.g. a LAN Home Assistant instance).
        only_if_absent: When True, the daemon stores ATOMICALLY only if
            the service has no credential yet (auto-migration's
            store-if-absent), so a concurrent authoritative writer
            cannot be clobbered by a stale config candidate.

    Returns:
        True when the daemon wrote the credential; False only when
        *only_if_absent* was set and a credential already existed.
    """
    info = creds if isinstance(creds, dict) else json.loads(creds.to_json())
    service = channel_accounts.service(service)
    frame = {"op": "store_credentials", "service": service,
             "authorized_user_info": info, "scopes": scopes}
    if hosts:
        frame["hosts"] = list(hosts)
    if insecure_hosts:
        frame["insecure_hosts"] = list(insecure_hosts)
    if only_if_absent:
        frame["only_if_absent"] = True
    return bool(_checked(frame).get("created", True))


def vault_has_credentials(service: str) -> bool:
    """Return whether the daemon vault holds a credential for *service*.

    A plain check of the vault file on disk (``<muse_auth>/vault/<service>.json``,
    see :meth:`~kiss.agents.third_party_agents.muse_auth.vault.CredentialVault._entry_path`),
    so it starts no daemon: channel agents call it to decide whether to
    expose their backend tools before anything has connected.

    Args:
        service: Connector service name.

    Returns:
        True when the service is enrolled.
    """
    return (muse_auth_dir() / "vault" / f"{channel_accounts.service(service)}.json").is_file()


def credential_generation(service: str) -> str:
    """Return the generation nonce of *service*'s vault credential.

    Every store starts a new generation and token refreshes keep it, so
    two readings that differ prove a store landed in between, even one
    whose reply the caller never saw.  The secret stays in the daemon.

    Args:
        service: Connector service name.

    Returns:
        The nonce, a fixed marker for a credential stored before
        generations existed, or ``""`` when the service is not enrolled.

    Raises:
        MuseAuthError: When the daemon cannot be reached.
    """
    service = channel_accounts.service(service)
    return str(_checked({"op": "generation", "service": service})["generation"])


def token_status(service: str) -> str:
    """Ask the daemon whether *service*'s vault credential still yields a token.

    The daemon refreshes an expired access token to find out; the token
    itself never leaves it.

    Args:
        service: Connector service name.

    Returns:
        ``"ACTIVE"``, ``"EXPIRED"`` when the token endpoint refused the
        stored grant (only a new sign-in helps), or ``"UNKNOWN"`` when
        the endpoint could not be asked.

    Raises:
        MuseAuthError: When the service is not enrolled or the daemon
            cannot be reached.
    """
    service = channel_accounts.service(service)
    return str(_checked({"op": "token_status", "service": service})["status"])


def enrolled_services() -> list[str]:
    """Return every service enrolled in the daemon vault.

    Includes workspace-keyed names such as ``slack-<slug>-<hash>``.  The
    answer is the same disk listing the daemon's ``status`` op returns
    (``<muse_auth>/vault/*.json`` stems), read here directly so that a
    status probe (sidebar channel status, ``auth_status.vault_services``)
    never spawns a daemon as a side effect.

    Returns:
        Sorted service names.
    """
    vault_dir = muse_auth_dir() / "vault"
    if not vault_dir.is_dir():
        return []
    return sorted(p.stem for p in vault_dir.glob("*.json"))


def mint_surrogate(service: str) -> SurrogateCredentials | None:
    """Mint a surrogate credential handle for *service*.

    Args:
        service: Connector service name.

    Returns:
        A :class:`SurrogateCredentials`, or ``None`` when the service
        is not enrolled in the vault.
    """
    service = channel_accounts.service(service)
    reply = _op({"op": "mint_surrogate", "service": service})
    if not reply.get("ok"):
        return None
    return SurrogateCredentials(service, str(reply["surrogate"]))


def clear_credentials(service: str, generation: str | None = None) -> None:
    """Remove a service's credential (and surrogates) from the vault.

    Args:
        service: Connector service name.
        generation: When given, the credential is removed only while it
            is still of that generation (:func:`credential_generation`):
            one stored since is another sign-in, and stays.
    """
    service = channel_accounts.service(service)
    _checked({"op": "clear_credentials", "service": service, "generation": generation})


def grant(
    service: str, action: str, scope: str, ttl: float = 0.0, pinned: bool = False,
) -> str:
    """Record a user approval for asked actions (Muse grant semantics).

    Args:
        service: Connector service name.
        action: ``"read"`` or ``"write"``.
        scope: ``"once"``, ``"session"``, ``"perpetual"``, or ``"ttl"``.
        ttl: Lifetime in seconds for the ``ttl`` scope; for ``once``, the
            most the grant waits for its request when positive.
        pinned: Only the requests made under :func:`approving` with the
            returned ID may use the grant.

    Returns:
        The new grant's ID.
    """
    service = channel_accounts.service(service)
    reply = _checked({"op": "grant", "service": service, "action": action,
                      "scope": scope, "ttl": ttl, "pinned": pinned})
    return str(reply["grant_id"])


@contextmanager
def approving(grant_id: str, action: str) -> Iterator[None]:
    """Have the boundary requests made in this context carry the pinned grant *grant_id*.

    The Sentinel approves an asked *action* (the grant's: ``"read"`` or
    ``"write"``) of such a request with that grant alone (see
    :func:`grant`); a request of the other action is decided as one
    without the grant.  The context is this thread's (a
    :class:`~contextvars.ContextVar`): a request made by another thread
    carries no grant and is asked about as any other.
    """
    token = _APPROVAL.set((grant_id, action))
    try:
        yield
    finally:
        _APPROVAL.reset(token)


def revoke(service: str, action: str = "", grant_id: str = "") -> int:
    """Revoke grants for a service (optionally one action class, or one grant).

    Args:
        service: Connector service name.
        action: Action class filter; empty revokes all.
        grant_id: The ID :func:`grant` returned; empty revokes every
            grant the other filters match.

    Returns:
        Number of grants removed.
    """
    service = channel_accounts.service(service)
    payload = {"op": "revoke", "service": service, "action": action, "grant_id": grant_id}
    return int(_checked(payload)["removed"])


def stop_daemon(timeout: float = 10.0) -> bool:
    """Ask a running daemon to shut down and wait until its socket is gone.

    Never starts a daemon: the request goes to the listener that is
    there (:func:`_raw_op`), so a daemon that left on its own in the
    meantime is not re-spawned just to be stopped.  A guest's call is a
    no-op (the daemon is the owner's).

    Args:
        timeout: Seconds to wait for the reply and for the socket.

    Returns:
        True when no daemon listens on the socket that was there (none
        was running, or it stopped); False when it is still there after
        *timeout*, or the caller is a guest.
    """
    if user_context.current() is not None:
        return False
    socket_id = _socket_id()
    if socket_id is None or not _daemon_running():
        return True
    deadline = time.monotonic() + timeout
    _raw_op({"op": "stop"}, timeout, listener=socket_id)
    # The daemon unlinks its socket as its serve loop ends; a different
    # identity is a successor, which this call did not ask to stop.
    while _socket_id() == socket_id:
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
    return True


def _denial_body(message: str) -> bytes:
    """Build a Google-API-shaped JSON error body for a Sentinel denial.

    Args:
        message: Sentinel's reason (includes grant instructions).

    Returns:
        UTF-8 JSON bytes.
    """
    return json.dumps(
        {"error": {"code": 403, "message": message, "status": "MUSE_AUTH_DENIED"}}
    ).encode()


def _boundary_call(
    service: str, method: str, url: str, headers: dict[str, str], body: bytes, timeout: float
) -> dict[str, Any]:
    """Ship one prepared request through the daemon's network boundary.

    Args:
        service: Connector service name.
        method: HTTP method.
        url: Absolute request URL.
        headers: Request headers (surrogate Authorization included).
        body: Request body bytes (may be empty).
        timeout: Request timeout in seconds.

    Returns:
        The daemon's response frame (ok, denied, or error).
    """
    return _op(
        {
            "op": "http_request",
            "service": service,
            "method": method,
            "url": url,
            "headers": headers,
            "body_b64": base64.b64encode(body).decode(),
            "timeout": timeout,
            # When the caller's time is up, on the clock the daemon reads
            # too: a request that waited for a worker has that much less.
            "deadline": time.monotonic() + timeout,
            "grant_id": _APPROVAL.get()[0],
            "grant_action": _APPROVAL.get()[1],
        },
        timeout=timeout,
    )


class MuseBoundarySession:
    """``requests``-compatible session that executes at the daemon boundary.

    Drop-in for the ``requests`` module in the connector backends:
    supports ``request/get/post/put/patch/delete`` and returns real
    :class:`requests.Response` objects.  Sentinel denials come back as
    HTTP 403 responses carrying the grant instructions; daemon
    transport problems raise :class:`MuseAuthError`.
    """

    def __init__(self, service: str) -> None:
        self.service = channel_accounts.service(service)

    def request(
        self,
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        params: Any = None,
        json: Any = None,
        data: Any = None,
        files: Any = None,
        timeout: float = _DEFAULT_TIMEOUT,
        **_ignored: Any,
    ) -> requests.Response:
        """Prepare and execute one API request through the boundary.

        Args:
            method: HTTP method.
            url: Absolute request URL.
            headers: Request headers (should carry the surrogate bearer).
            params: Optional query parameters.
            json: Optional JSON body.
            data: Optional raw/form body.
            files: Optional ``requests``-style multipart file mapping;
                encoded here so the daemon ships the finished multipart
                body (with its boundary Content-Type) verbatim.
            timeout: Request timeout in seconds.

        Returns:
            A reconstructed :class:`requests.Response`.

        Raises:
            MuseAuthError: When the daemon cannot execute the request.
        """
        prep = requests.Request(
            method=method.upper(), url=url, headers=headers or {}, params=params,
            json=json, data=data, files=files,
        ).prepare()
        body = prep.body or b""
        if isinstance(body, str):
            body = body.encode()
        reply = _boundary_call(
            self.service, method.upper(), str(prep.url),
            {str(k): str(v) for k, v in prep.headers.items()}, body, timeout,
        )
        if not reply.get("ok"):
            if reply.get("denied"):
                return _build_response(
                    403, "Forbidden",
                    {"Content-Type": "application/json"},
                    _denial_body(str(reply.get("error", ""))), str(prep.url),
                )
            raise MuseAuthError(str(reply.get("error", "muse-auth boundary error")))
        return _build_response(
            int(reply["status"]), str(reply.get("reason", "")),
            dict(reply.get("headers", {})),
            base64.b64decode(reply.get("body_b64", "")), str(prep.url),
        )

    def get(self, url: str, **kwargs: Any) -> requests.Response:
        """Issue a GET through the boundary; see :meth:`request`."""
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> requests.Response:
        """Issue a POST through the boundary; see :meth:`request`."""
        return self.request("POST", url, **kwargs)

    def put(self, url: str, **kwargs: Any) -> requests.Response:
        """Issue a PUT through the boundary; see :meth:`request`."""
        return self.request("PUT", url, **kwargs)

    def patch(self, url: str, **kwargs: Any) -> requests.Response:
        """Issue a PATCH through the boundary; see :meth:`request`."""
        return self.request("PATCH", url, **kwargs)

    def delete(self, url: str, **kwargs: Any) -> requests.Response:
        """Issue a DELETE through the boundary; see :meth:`request`."""
        return self.request("DELETE", url, **kwargs)


def _build_response(
    status: int, reason: str, headers: dict[str, str], content: bytes, url: str
) -> requests.Response:
    """Reconstruct a :class:`requests.Response` from boundary frame data.

    Args:
        status: HTTP status code.
        reason: HTTP reason phrase.
        headers: Response headers (already decoded form).
        content: Response body bytes.
        url: The request URL.

    Returns:
        A fully usable Response (``.json()``, ``.text``, ``.content``).
    """
    resp = requests.Response()
    resp.status_code = status
    resp.reason = reason
    resp.headers = CaseInsensitiveDict(headers)
    resp.url = url
    resp._content = content
    # Mark the body as fully consumed so iter_content() serves the
    # embedded bytes instead of reaching for a raw stream.
    resp._content_consumed = True  # type: ignore[attr-defined]
    resp.encoding = get_encoding_from_headers(resp.headers)
    return resp


def bearer_surrogate(
    service: str,
    legacy_token: str,
    header: str = "",
    hosts: tuple[str, ...] = (),
    insecure_hosts: tuple[str, ...] = (),
) -> str:
    """Return a surrogate for a plain token-authenticated service.

    Prefers an existing vault enrollment; otherwise enrolls
    *legacy_token* (read once from the service's legacy config) into
    the vault so future connects never need the plaintext again
    (delete the legacy file with the ``import`` CLI to finish the
    migration).

    Args:
        service: Connector service name (e.g. ``"notion"``).
        legacy_token: Real token from legacy storage; may be empty.
        header: Header the real token is sent in when it is not an
            ``Authorization: Bearer`` credential (e.g. Brave Search's
            ``X-Subscription-Token``); empty means bearer.
        hosts: Extra hostnames to enroll with the credential (e.g. a
            self-hosted Firecrawl base URL's host).
        insecure_hosts: Hostnames the credential may reach over plain
            HTTP (consent-time exception for ``http://`` base URLs).

    Returns:
        The surrogate token, or ``""`` when the service is not
        enrolled and no legacy token was supplied.
    """
    if not vault_has_credentials(service):
        if not legacy_token:
            return ""
        if header:
            info = {"kind": "header", "header": header, "token": legacy_token}
        else:
            info = {"kind": "bearer", "token": legacy_token}
        # Store-if-absent, decided by the daemon: the look above is no
        # lock, and an enrollment that landed since is the user's newer
        # intent, which this legacy copy must not replace.
        store_credentials(
            service, info, [], hosts=hosts, insecure_hosts=insecure_hosts, only_if_absent=True
        )
    handle = mint_surrogate(service)
    return handle.token if handle else ""

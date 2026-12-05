# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Visitor sign-in: a browser gets in with a Google or Okta account.

A visitor is a browser that reached the web app through the tunnel or the LAN
and is not authenticated yet.  Instead of typing the remote password it can
sign in with an account: the one this machine is signed in with, its owner's
(:func:`kiss.server.tunnel_backends.account`), or one the owner allowed
(:mod:`kiss.server.users`).  The daemon asks the KISS tunnel server for a
device authorization of any account (``POST /v1/visit/start``), the visitor
approves it at the provider, and the tunnel server then names the approving
account and says whether it is the owner's (``POST /v1/visit/poll``).  The
web server hands the owner's browser the stored remote password, which it
then authenticates with as if it had been typed, and an allowed user's
browser a session token of that user; any other account is turned away.
How the password is checked does not change.

The web server serves this as two routes that it answers before any
authentication, ``GET /api/sign-in/start`` and ``GET /api/sign-in/poll``
(``RemoteAccessServer._visitor_sign_in``); :class:`VisitorLogins` is their
state.  Neither a ticket, a code, the tunnel server's token nor the password
is ever logged.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import secrets
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from kiss.server import http_deadline, tunnel_backends, users

logger = logging.getLogger(__name__)

START_PATH = "/api/sign-in/start"
POLL_PATH = "/api/sign-in/poll"
HEADER = "X-Kiss-Sign-In"
"""The request header both routes require: ``start`` to start, the ticket to poll.

A page of another site cannot send it: a request with a header of its own
needs a CORS preflight, which the web server never grants.
"""
START_WINDOW_SECONDS = 600.0
STARTS_PER_IP = 3
"""How many sign-ins one client address may start per :data:`START_WINDOW_SECONDS`."""
MAX_PENDING = 32
"""How many sign-ins may wait for their visitors at once, from all addresses."""
RELAY_CALLS = 4
"""How many requests to the tunnel server may be in flight at once.

Each holds a thread of the daemon's shared executor for up to
:data:`RELAY_TIMEOUT_SECONDS`; visitors who are not authenticated must not
be able to take them all.
"""
RELAY_TIMEOUT_SECONDS = 15.0
ANSWER_MAX_BYTES = 64 * 1024
DEFAULT_INTERVAL_SECONDS = 5.0
BUSY_RETRY_SECONDS = 60
"""The ``retryAfter`` of a start refused because too many sign-ins wait already."""

_USE_PASSWORD = "enter the remote password."
_REFUSED = "The tunnel server refused the sign-in (HTTP {status})"
_UNREADABLE = f"The tunnel server's answer was not understood; {_USE_PASSWORD}"
_TOO_MANY = "Too many sign-ins were started for this machine; try again later."
_ENDED = "This sign-in has ended; start again."
_DENIED = "That account is not the one this machine is signed in with."


@dataclass
class _Visit:
    """One sign-in that waits for its visitor.

    Attributes:
        relay: The tunnel server that was asked.
        login_id: Its name for the sign-in.
        interval: The least seconds between two questions about it.
        expires: When it ends unanswered (``time.monotonic``).
        next_ask: When the tunnel server may be asked again.
        asking: Whether a question is in flight.
    """

    relay: str
    login_id: str
    interval: float
    expires: float
    next_ask: float
    asking: bool = False


class VisitorLogins:
    """The visitor sign-ins of one daemon.

    A sign-in is known to its visitor by a ticket of 256 random bits, of
    which only the SHA-256 is kept.  A ticket is good for one outcome: it is
    forgotten when the sign-in ends, whichever way, and when it expires.
    All methods block (they ask the tunnel server) and are thread-safe.
    """

    def __init__(self) -> None:
        """Create the store; it holds no sign-in."""
        self._lock = threading.Lock()
        self._visits: dict[str, _Visit] = {}  # by the ticket's digest
        self._starting = 0  # the starts in flight, which count as pending
        self._starts: dict[str, list[float]] = {}  # when each address started one
        self._calls = threading.BoundedSemaphore(RELAY_CALLS)

    def start(self, ip: str, provider: str = "") -> tuple[int, dict[str, Any]]:
        """Start a sign-in for the visitor at address *ip*.

        Args:
            ip: The visitor's address, the key of the per-address limit.
            provider: Who the visitor wants to sign in with, one of
                :func:`users.sign_in_providers
                <kiss.server.users.sign_in_providers>`; anything else
                means the owner's provider.

        Returns:
            The HTTP status and the JSON answer.  200 with the ``ticket``
            to poll with, the page (``url``) and the one-time ``code`` the
            visitor approves the sign-in with (``completeUrl`` has the
            code filled in, empty when the provider has no such page),
            the ``provider``, and the seconds between two polls
            (``interval``) and until the sign-in ends (``expiresIn``).
            Otherwise an ``error`` for the visitor: 403 when nobody is
            signed in on this machine, 429 (with ``retryAfter`` seconds)
            past :data:`STARTS_PER_IP` or :data:`MAX_PENDING` or when the
            tunnel server says this machine started too many, 502 when
            the tunnel server could not be asked or refused.
        """
        providers = users.sign_in_providers()
        relay, token = tunnel_backends.relay_token()
        if not (token and providers):
            return 403, {"error": f"Nobody is signed in on this machine; {_USE_PASSWORD}"}
        chosen = provider if provider in providers else providers[0]
        asked = {"any_account": True, "provider": chosen}
        now = time.monotonic()
        with self._lock:
            self._forget_expired(now)
            starts = self._starts.get(ip, [])
            if len(starts) >= STARTS_PER_IP:
                wait = START_WINDOW_SECONDS - (now - starts[0])
                error = "Too many sign-ins were started from this address; try again later."
                return 429, {"error": error, "retryAfter": int(wait) + 1}
            if len(self._visits) + self._starting >= MAX_PENDING:
                error = "Too many sign-ins are waiting; try again in a minute."
                return 429, {"error": error, "retryAfter": BUSY_RETRY_SECONDS}
            self._starts[ip] = [*starts, now]
            self._starting += 1
        ticket = secrets.token_urlsafe(32)
        visit = None
        try:
            status, answer = self._ask(relay, token, "/v1/visit/start", asked)
            if status == 429:  # the tunnel server's limit for this machine's visitors
                return 429, {"error": _TOO_MANY, "retryAfter": BUSY_RETRY_SECONDS}
            visit, reply = _started(relay, status, answer)
            return (200, {"ticket": ticket, **reply}) if visit is not None else (502, reply)
        finally:
            with self._lock:
                self._starting -= 1
                if visit is not None:
                    self._visits[_digest(ticket)] = visit

    def poll(self, ticket: str) -> dict[str, Any]:
        """Return how the sign-in of *ticket* stands.

        The tunnel server is asked at most once per ``interval`` of the
        sign-in and by one poll at a time; a poll in between is answered
        ``pending`` without asking.

        Returns:
            ``status`` ``pending`` while the visitor has not approved it
            (or the tunnel server cannot be asked right now); ``ok`` once
            the tunnel server confirmed an account, with its address as
            ``user`` (lower-cased) and whether it is the owner's as
            ``owner`` (the caller decides whether that account gets in);
            else, with an ``error`` for the visitor, ``denied`` (the
            provider or the tunnel server refused), ``expired`` (ended,
            unknown or used ticket, or the owner signed out while the
            tunnel server was asked) or ``error``.  Every answer but
            ``pending`` ends the sign-in.
        """
        key = _digest(ticket)
        now = time.monotonic()
        with self._lock:
            self._forget_expired(now)
            visit = self._visits.get(key)
            if visit is None:
                return {"status": "expired", "error": _ENDED}
            if visit.asking or now < visit.next_ask:
                return {"status": "pending"}
            visit.asking = True
        outcome: dict[str, Any] = {"status": "pending"}
        try:
            outcome = self._outcome(visit)
        finally:
            with self._lock:
                visit.asking = False
                visit.next_ask = time.monotonic() + visit.interval
                if outcome["status"] != "pending":
                    self._visits.pop(key, None)
        return outcome

    def _outcome(self, visit: _Visit) -> dict[str, Any]:
        """Ask the tunnel server about *visit* and return the answer of :meth:`poll`.

        A tunnel server that confirms only the owner's account (an older
        one) names no ``owner`` in its answer: the account it confirmed is
        the owner's.
        """
        relay, token = tunnel_backends.relay_token()
        if relay != visit.relay:  # signed out, or in to another tunnel server, meanwhile
            return {"status": "expired", "error": _ENDED}
        status, answer = self._ask(relay, token, "/v1/visit/poll", {"login_id": visit.login_id})
        if status == 200:
            email = answer.get("email")
            if not (isinstance(email, str) and email):  # not the tunnel server's answer
                return {"status": "error", "error": _UNREADABLE}
            # The answer took its time: the owner may have signed out, or
            # the sign-in ended, while it was awaited.
            if tunnel_backends.relay_token() != (relay, token) or time.monotonic() >= visit.expires:
                return {"status": "expired", "error": _ENDED}
            owner = answer.get("owner", True) is True
            return {"status": "ok", "user": email.strip().lower(), "owner": owner}
        if status in (0, 428, 429) or status >= 500:
            return {"status": "pending"}
        if status == 403:
            reason = answer.get("error")
            if isinstance(reason, str) and reason:
                safe_reason = reason.replace(token, "[redacted]") if token else reason
                return {"status": "denied", "error": safe_reason[:200]}
            return {"status": "denied", "error": _DENIED}
        if status == 410:
            return {"status": "expired", "error": _ENDED}
        return {"status": "error", "error": _REFUSED.format(status=status) + "."}

    def _ask(
        self, relay: str, token: str, path: str, body: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        """POST *body* to *path* of *relay*; return the HTTP status and the JSON answer.

        The status is 0 when there is no answer to use: the request could
        not be made, the tunnel server is out of reach, or its answer
        could not be read or did not come whole in time (logged, by the
        kind of the error only); or :data:`RELAY_CALLS` requests are in
        flight already.  The tunnel server may have received the request
        all the same.
        """
        if not self._calls.acquire(blocking=False):
            return 0, {}
        try:
            return _post(relay, token, path, body)
        except (OSError, RuntimeError, ValueError, http.client.HTTPException) as exc:
            # Parser errors can quote the relay's malformed status line, which may
            # itself reflect the Authorization header, and the error for a token
            # that no header can carry can quote the token.  Keep the useful error
            # kind, never the text.
            logger.warning(
                "Visitor sign-in: %s%s cannot be asked: %s", relay, path, type(exc).__name__
            )
            return 0, {}
        finally:
            self._calls.release()

    def _forget_expired(self, now: float) -> None:
        """Drop the sign-ins that ended unanswered and the starts that left the window."""
        for key in [key for key, visit in self._visits.items() if now >= visit.expires]:
            del self._visits[key]
        for ip in list(self._starts):
            recent = [at for at in self._starts[ip] if now - at < START_WINDOW_SECONDS]
            if recent:
                self._starts[ip] = recent
            else:
                del self._starts[ip]


def _digest(ticket: str) -> str:
    """Return the SHA-256 of *ticket*, the key its sign-in is kept under."""
    return hashlib.sha256(ticket.encode("utf-8", "surrogatepass")).hexdigest()


def _started(
    relay: str, status: int, answer: dict[str, Any]
) -> tuple[_Visit | None, dict[str, Any]]:
    """Read the tunnel server's answer to ``/v1/visit/start``.

    Returns:
        The sign-in and what its visitor is told of it (the answer of
        :meth:`VisitorLogins.start` without the ticket), or ``None`` and
        the ``error``.  An approval page that is not ``https://`` is no
        answer: the visitor's page links to it.
    """
    if status in (404, 405):
        return None, {"error": f"This tunnel server cannot sign visitors in yet; {_USE_PASSWORD}"}
    if status == 0:
        return None, {"error": f"The tunnel server cannot be reached; {_USE_PASSWORD}"}
    login_id, url, code = (answer.get(key) for key in ("login_id", "verification_uri", "user_code"))
    if (
        status != 200
        or not all(isinstance(value, str) and value for value in (login_id, url, code))
        or not str(url).startswith("https://")
    ):
        return None, {"error": f"{_REFUSED.format(status=status)}; {_USE_PASSWORD}"}
    complete = answer.get("verification_uri_complete")
    provider = answer.get("provider")
    expires_in = _seconds(
        answer.get("expires_in"), tunnel_backends.LOGIN_SECONDS, tunnel_backends.LOGIN_SECONDS
    )
    # Never asked more often than the tunnel server said, however long that is.
    interval = _seconds(answer.get("interval"), DEFAULT_INTERVAL_SECONDS, expires_in)
    now = time.monotonic()
    visit = _Visit(relay, str(login_id), interval, now + expires_in, now)
    return visit, {
        "url": url,
        "code": code,
        "completeUrl": complete
        if isinstance(complete, str) and complete.startswith("https://")
        else "",
        "provider": provider
        if provider in tunnel_backends.LOGIN_PROVIDERS
        else tunnel_backends.account_provider(),
        "interval": int(interval),
        "expiresIn": int(expires_in),
    }


def _seconds(value: object, default: float, most: float) -> float:
    """Return *value* as whole seconds from 1 to *most*; *default* when it is no number."""
    number = default if (
        isinstance(value, bool) or not isinstance(value, (int, float)) or value != value
    ) else value
    if number <= 1:
        return 1.0
    if number >= most:
        return float(int(most))
    return float(int(number))


def _post(relay: str, token: str, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """POST *body* as JSON to *path* of *relay*, an ``http(s)`` URL, with the bearer *token*.

    The request has :data:`RELAY_TIMEOUT_SECONDS` in all, however slowly
    the answer comes: at their end, or as soon after it as its thread
    gets to run, a timer (:class:`kiss.server.http_deadline.Deadline`)
    shuts the request's connection down, so that nothing more is sent on
    it, and an answer is returned only if the timer had not run when it
    had been read.  No redirect is followed: the token goes to the tunnel
    server signed in to, nowhere else.  The steps before a connection
    exists are not cut short: the lookup of the name ends when the
    system's resolver gives up, and each address is tried with that
    number of seconds as its timeout.  A connection made after the
    deadline's time is closed unused.

    Returns:
        The HTTP status and the JSON object answered; an answer that is
        none, or longer than :data:`ANSWER_MAX_BYTES`, reads as empty.

    Raises:
        OSError: The tunnel server did not answer, or not in time
            (``URLError``, a timeout).
        http.client.HTTPException: Its answer was no HTTP, or the URL
            holds a character that no request line can (``InvalidURL``,
            raised before any connection is made).
        ValueError: *token* or *relay* cannot go into an HTTP request,
            or the answer redirects to what is no URL.  A request that
            the deadline cuts short raises one of these three: what the
            step it was at fails with, else ``TimeoutError``.
        RuntimeError: The deadline could not be started; nothing was sent.
    """
    request = urllib.request.Request(
        f"{relay}{path}",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    deadline = http_deadline.Deadline(RELAY_TIMEOUT_SECONDS)
    try:
        opener = http_deadline.opener(deadline)
        try:
            with opener.open(request, timeout=RELAY_TIMEOUT_SECONDS) as response:
                status, raw = int(response.status), response.read(ANSWER_MAX_BYTES + 1)
        except urllib.error.HTTPError as refused:
            with refused:
                status, raw = refused.code, refused.read(ANSWER_MAX_BYTES + 1)
    finally:
        deadline.close()
    if deadline.expired:  # the bytes that came before the cut may even parse
        raise TimeoutError("the tunnel server did not finish its answer in time")
    try:
        answer = json.loads(raw) if len(raw) <= ANSWER_MAX_BYTES else {}
    except (ValueError, RecursionError):
        answer = {}
    return status, answer if isinstance(answer, dict) else {}

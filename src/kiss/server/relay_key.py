# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The KISS tunnel server's signing key, pinned at first use, and the check of what it signs.

The tunnel server (the relay) says who signed in: to the daemon, which
account approved a visitor's sign-in (``POST /v1/visit/poll``), and to its
own client, which account owns this machine's name (``POST
/v1/login/poll``, kept in ``credentials.json``).  It signs both answers
with an ML-DSA-87 key of its own, whose public half it gives out at ``GET
/v1/relay-key``.  The transport's certificates are classical; this
signature is what still holds when they no longer do.

The daemon asks a relay for its key the first time it uses it
(:func:`learn`) and keeps it in ``$KISS_HOME/relay/relay-keys.json``
(:func:`pins_path`, mode 0600), one entry per relay URL::

    {"https://relay.example": {"alg": "ML-DSA-87", "key": "<base64>", "login": "<hex>"}}

From then on an answer of that relay counts only with a signature of that
key (:func:`signed`, :func:`vouched`), whatever the relay serves later: a
relay that lost its key, or anything that answers in its place, is
refused until the entry is deleted by hand.  A relay that has no such
route (an older one, which signs nothing) is used unsigned for as long as
no key is pinned for its URL.

``login`` stands for the unsigned login that was in force when the key was
pinned: the SHA-384 of its token, e-mail and provider.  That login was
made before the daemon knew the key, by a client that may be older than
signed answers, so it stays trusted as it was, for that account only;
every login after it needs the signature.

What a signature covers, and what the daemon has to check besides it, is
in :func:`answer_message` and :func:`signed`.  A pin file that cannot be
read or is not a JSON object (an empty one is not: only a missing file
means that nothing is pinned), or whose entry for a relay is not a key,
is a pin that no signature matches: nothing of that relay is accepted
until the file is repaired or deleted.
"""

from __future__ import annotations

import base64
import functools
import http.client
import json
import logging
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import http_deadline
from kiss.core import pqc
from kiss.core.config import machine_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.utils import atomic_write_text

logger = logging.getLogger(__name__)

ALGORITHM = "ML-DSA-87"
"""The ``alg`` of the key a relay gives out, and of every signature it makes."""
CONTEXT = b"kiss-relay-answer"
"""The context every answer is signed under (:func:`kiss.core.pqc.verify`)."""
KEY_ROUTE = "/v1/relay-key"
VISIT_ROUTE = "/v1/visit/poll"
PASS_ROUTE = "/v1/visit/pass"
"""Where a machine redeems the pass of an account signed in at the relay's page."""
LOGIN_ROUTE = "/v1/login/poll"
TIMEOUT_SECONDS = 15.0
"""How long the question for a relay's key may take in all."""
ANSWER_MAX_BYTES = 64 * 1024
CLOCK_ALLOWANCE_SECONDS = 300
"""How far the relay's clock and this machine's may differ when an answer's age is judged."""

_KEY_BYTES = 2592
_NO_ROUTE = (404, 405, 501)
"""The HTTP statuses of a relay that has no route for its key: an older one."""


@dataclass(frozen=True)
class Pin:
    """What is pinned for one relay.

    Attributes:
        key: Its ML-DSA-87 public key, 2592 bytes; empty when the pin
            cannot be read, and then no signature matches it.
        login: The SHA-384 (hex) that stands for the unsigned login that
            was in force when the key was pinned (its token, e-mail and
            provider); empty when there was none.
    """

    key: bytes
    login: str


_UNREADABLE = Pin(b"", "")


def pins_path() -> Path:
    """Return where the relays' keys are pinned: ``$KISS_HOME/relay/relay-keys.json``."""
    return machine_home() / "relay" / "relay-keys.json"


def pinned(relay: str) -> Pin | None:
    """Return what is pinned for *relay*; ``None`` when nothing is.

    Reads the file every time, so a pin that was deleted or replaced is
    gone or replaced for the daemon at once.

    Args:
        relay: The relay's URL, without a trailing slash.
    """
    pins = _pins(_text())
    return _UNREADABLE if pins is None else pins.get(relay)


def _text() -> str | None:
    """Return the content of the pin file: ``{}`` without one, ``None`` when it cannot be read."""
    try:
        return pins_path().read_text("utf-8")
    except FileNotFoundError:
        return "{}"
    except (OSError, ValueError):
        logger.warning("The pinned relay keys in %s cannot be read", pins_path(), exc_info=True)
        return None


@functools.lru_cache(maxsize=4)
def _pins(text: str | None) -> dict[str, Pin] | None:
    """Return the pins the file content *text* holds, by relay; ``None`` when it is not pins.

    Only a missing file is no pin (:func:`_text`): one without content is
    not pins.  An entry that is not a key of :data:`ALGORITHM` reads as a
    pin that nothing matches.  Parsed once per content: the file is read
    at every look at the saved login.
    """
    if text is None:
        return None
    try:
        stored = json.loads(text)
    except (ValueError, RecursionError):
        stored = None
    if not isinstance(stored, dict):
        logger.warning("%s does not hold pinned relay keys; delete it to pin again", pins_path())
        return None
    pins: dict[str, Pin] = {}
    for relay, entry in stored.items():
        key = _key(entry) if isinstance(entry, dict) else b""
        login = entry.get("login") if key else ""
        pins[relay] = Pin(key, login if isinstance(login, str) else "")
        if not key:
            logger.warning("The key pinned for %s in %s is not a key", relay, pins_path())
    return pins


def _key(entry: Mapping[str, Any]) -> bytes:
    """Return the public key in *entry*, a relay's answer or a pin; empty when it holds none."""
    encoded = entry.get("key")
    if entry.get("alg") != ALGORITHM or not isinstance(encoded, str):
        return b""
    try:
        key = base64.b64decode(encoded, validate=True)
    except ValueError:
        return b""
    return key if len(key) == _KEY_BYTES else b""


def learn(relay: str, login: Mapping[str, Any] | None = None) -> Pin | None:
    """Return the key *relay* signs with, asking the relay for it when none is pinned.

    This is the first use of a relay: its key (``GET /v1/relay-key``) is
    pinned, with *login* as the login that stays trusted without a
    signature.  A relay that is pinned already is not asked.  No secret
    goes with the question and no redirect is followed.

    Args:
        relay: The relay's URL, without a trailing slash.
        login: The JSON object of the unsigned login in force at *relay*
            (``credentials.json``); ``None`` for none.

    Returns:
        The pin; ``None`` when *relay* has no key to give, as an older
        relay: its answers are unsigned.

    Raises:
        OSError: *relay* could not be asked, or what it answered tells
            neither.  Nothing is known yet: ask again later.
    """
    pin = pinned(relay)
    if pin is not None:
        return pin
    request = urllib.request.Request(f"{relay}{KEY_ROUTE}", method="GET")
    try:
        status, raw = http_deadline.fetch(request, TIMEOUT_SECONDS, ANSWER_MAX_BYTES)
    except (http.client.HTTPException, ValueError, RuntimeError) as exc:
        raise OSError(f"{relay} cannot be asked for its key: {type(exc).__name__}") from exc
    if status in _NO_ROUTE:
        return None
    try:
        answer = json.loads(raw) if status == 200 and len(raw) <= ANSWER_MAX_BYTES else None
    except (ValueError, RecursionError):
        answer = None
    key = _key(answer) if isinstance(answer, dict) else b""
    if not key:
        raise OSError(f"{relay} did not give its key (HTTP {status})")
    return _pin(relay, key, _mark(login) if login else "")


def _mark(login: Mapping[str, Any]) -> str:
    """Return the SHA-384 (hex) that stands for the saved *login*; empty when it holds no token.

    Of its token, e-mail and provider: what a signature would say of it.
    """
    token = login.get("token")
    if not (isinstance(token, str) and token):
        return ""
    account = [token, login.get("email"), login.get("provider")]
    return pqc.digest(json.dumps(account, default=str).encode("ascii"))


def _pin(relay: str, key: bytes, login: str) -> Pin:
    """Pin *key* for *relay* unless something is pinned for it by now; return what is pinned.

    Args:
        relay: The relay's URL, without a trailing slash.
        key: Its public key.
        login: What stands for the login that stays trusted (:func:`_mark`); empty for none.

    Raises:
        OSError: The pin could not be written.
    """
    path = pins_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with exclusive_file_lock(path.with_name(".relay-keys.lock"), timeout=TIMEOUT_SECONDS):
        text = _text()
        pins = _pins(text)
        if text is None or pins is None:
            return _UNREADABLE
        if relay in pins:  # another thread or daemon was first
            return pins[relay]
        stored = json.loads(text)
        stored[relay] = {
            "alg": ALGORITHM, "key": base64.b64encode(key).decode("ascii"), "login": login,
        }
        atomic_write_text(path, json.dumps(stored, indent=2) + "\n", mode=0o600)
    logger.info("Pinned the signing key of %s (SHA-384 %s) in %s", relay, pqc.digest(key), path)
    return Pin(key, login)


def answer_message(
    route: str, login_id: str, email: str, provider: str, owner: bool, token: str, issued_at: int,
) -> bytes:
    """Return the bytes a relay signs for one answer (layout ``v1``).

    Eight values, each as its length in 8 bytes big-endian and its UTF-8
    text: the label ``v1``, the *route* asked, the *login_id* asked about,
    the *email* and the *provider* of the account as the answer spells
    them, ``true`` or ``false`` for *owner*, the SHA-384 of the *token*
    the question carried (of the token the answer hands out, for a login)
    and *issued_at*, the relay's clock in seconds, in decimal.

    Raises:
        UnicodeEncodeError: A text holds what UTF-8 cannot encode; the
            relay signed no such answer.
    """
    fields = (
        "v1", route, login_id, email, provider, "true" if owner else "false",
        pqc.digest(token.encode()), str(issued_at),
    )
    return b"".join(len(raw).to_bytes(8, "big") + raw for raw in (f.encode() for f in fields))


def signed(pin: Pin, route: str, login_id: str, token: str, answer: Mapping[str, Any]) -> bool:
    """Return whether *answer* carries the signature of the key pinned as *pin*.

    The signature is checked over the caller's own *route*, *login_id*
    and *token*, never over values of the answer, and over the answer's
    ``email``, ``provider`` and ``issued_at``.  An answer to
    :data:`VISIT_ROUTE` or :data:`PASS_ROUTE` must say whether the account
    is the ``owner``, as a boolean; the account of a login answer
    (:data:`LOGIN_ROUTE`) is the owner by definition.  An answer that
    lacks one of these, or has one of another type, has no signature to
    check.

    The caller still has to judge the age of ``issued_at`` and to make
    sure that *login_id* is one it asked about once.

    Args:
        pin: The relay's pin.
        route: The route the answer came from.
        login_id: The login the caller asked about.
        token: The token the caller sent (the one a login answer hands out).
        answer: The JSON object answered.
    """
    owner = answer.get("owner") if route in (VISIT_ROUTE, PASS_ROUTE) else True
    email, provider, issued_at, encoded = (
        answer.get(name) for name in ("email", "provider", "issued_at", "sig")
    )
    if not (
        isinstance(email, str) and isinstance(provider, str) and isinstance(owner, bool)
        and isinstance(issued_at, int) and not isinstance(issued_at, bool)
        and isinstance(encoded, str)
    ):
        return False
    try:
        signature = base64.b64decode(encoded, validate=True)
        message = answer_message(route, login_id, email, provider, owner, token, issued_at)
    except ValueError:  # no base64, or a text no relay signs
        return False
    return _verified(pin.key, message, signature)


@functools.lru_cache(maxsize=16)
def _verified(key: bytes, message: bytes, signature: bytes) -> bool:
    """Return whether *signature* is *key*'s over *message*.

    Remembered: the signature of the saved login is looked at often.
    """
    try:
        return pqc.verify(key, message, signature, CONTEXT)
    except pqc.Unavailable:  # pragma: no cover - not with the cryptography this project pins
        logger.warning("This build cannot check ML-DSA-87 signatures: the answer is refused")
        return False


def vouched(pin: Pin, login: Mapping[str, Any]) -> bool:
    """Return whether the relay pinned as *pin* stands behind the saved *login*.

    It does when it signed the login's answer (:func:`signed` over the
    ``login_id``, ``token``, ``email``, ``provider`` and ``issued_at`` its
    client saved), or when the login is the unsigned one that was in
    force when the key was pinned, with its account unchanged.

    Args:
        pin: The pin of the login's relay.
        login: The JSON object of ``credentials.json``.
    """
    token, login_id = login.get("token"), login.get("login_id")
    if not isinstance(token, str):
        return False
    if pin.login and pqc.tokens_equal(pin.login, _mark(login)):
        return True
    return isinstance(login_id, str) and signed(pin, LOGIN_ROUTE, login_id, token, login)

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""The one thing KISS Sorcar knows about KISS Office: how a user of this machine gets in.

KISS Office (``singularity/office``) is the docs and storage suite that the KISS relay this machine
is signed in to serves under ``<relay>/office``.  It has no accounts of its own: this machine
vouches for its owner with its relay token and gets a one-time ticket back
(:func:`office_ticket`); for any other user it shows the pass that the user's own browser got
at the tunnel server.  The page that :func:`office_link` names with such a ticket is shown in
an iframe; everything after that is between that page and the office.

The office also serves KISS Connect, where a user signs the connectors in, under
``<office>/connect``.  A user gets in there the same way (:func:`connect_session`).
"""

from __future__ import annotations

import base64
import http.client
import ipaddress
import json
import os
import urllib.request
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlsplit

from kiss.agents.sorcar import http_deadline
from kiss.core import pqc
from kiss.core.config import machine_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.utils import atomic_write_text
from kiss.server import tunnel_backends

TIMEOUT_SECONDS = 15.0
ANSWER_MAX_BYTES = 64 * 1024
PASS_MAX_BYTES = 512
"""The most bytes of a pass of the tunnel server, which is printable ASCII without a space."""
_DEFAULT_PORTS = {"http": 80, "https": 443}
_REFUSALS = {
    401: "the tunnel server no longer accepts this machine's sign-in; sign in again in Settings",
    403: (
        "it opens for the owner of this machine, and for a user whose pass of the tunnel "
        "server this machine shows"
    ),
    429: "it has too many sign-ins waiting; try again in a minute",
}
_UNPROVEN = (
    "KISS Office opens on this machine for its owner, and for a user whom the tunnel server "
    "vouches for.  Sign in at {relay} as {user} and open this machine from the list there."
)
_SIGNED_OUT = (
    "KISS Office needs this machine to be signed in to a KISS tunnel server: "
    "sign in under Settings, then open it again."
)
_CONNECT_REFUSALS = {
    **_REFUSALS,
    403: (
        "it opens KISS Connect for the owner of this machine, and for a user whose pass of "
        "the tunnel server this machine shows"
    ),
    404: "it has no KISS Connect",
    502: "its KISS Connect refused the sign-in",
    503: "its KISS Connect is not running; try again in a minute",
}


# The kinds of file that have an app of their own in KISS Office (KISS Documents, KISS
# Spreadsheets, KISS Presentations): what the ``home`` of :func:`office_link` may be.
HOMES = ("doc", "sheet", "slides")


class OfficeError(RuntimeError):
    """Why KISS Office cannot be opened, in words for the user; no secret is in them.

    Attributes:
        status: The HTTP status with which the office refused; 0 for any other failure.
    """

    status = 0


class Unproven(OfficeError):  # noqa: N818 - the name the design gives it
    """The office does not take this machine's word for the user (HTTP 403).

    It opens a session, its own or that of KISS Connect, on a machine's word for the
    machine's owner alone.  For anyone else it wants the pass that the user's own browser
    got at the tunnel server, and the one that was shown, if any, was not that user's or not
    good any more.  What a page brought and no pass can be is not shown to the office at
    all: it is the same answer, without the question.
    """


class Ticket(NamedTuple):
    """What lets one user into KISS Office once: the answer of :func:`office_ticket`.

    Attributes:
        office: The address of the office, in its one form and without a trailing slash.
        ticket: The one-time ticket; the office takes it for two minutes.
        key: The office's sealing key, which its signing key signed: what a connection seals
            its first message to.
        digest: The digest of the office's signing key, the one saved for *office*.
    """

    office: str
    ticket: str
    key: bytes
    digest: str

    def __repr__(self) -> str:
        """Name the office and the digest alone: a ticket that is printed lets nobody in."""
        return f"Ticket(office={self.office!r}, digest={self.digest!r})"


def pins_path() -> Path:
    """Return the file that keeps the signing key of every office this machine has opened."""
    return machine_home() / "office-keys.json"


def _one_form(office: str) -> str:
    """Return *office* in the one form under which its key is saved and its page is linked.

    The scheme and the host in lower case, an IP address as :mod:`ipaddress` writes it
    (``[0:0:0:0:0:0:0:1]`` is ``[::1]``) and the default port of the scheme dropped: these
    spellings of one origin have the same pin.  A host name is taken as it is written.  An
    address that does not parse comes back as it is; :func:`_private` refuses it.
    """
    try:
        address = urlsplit(office)
        host, port = address.hostname or "", address.port
    except ValueError:
        return office
    try:
        host = ipaddress.ip_address(host).compressed
    except ValueError:
        pass  # a name
    userinfo, at, _ = address.netloc.rpartition("@")
    host = f"[{host}]" if ":" in host else host
    if port not in (None, _DEFAULT_PORTS.get(address.scheme)):
        host = f"{host}:{port}"
    return address._replace(netloc=f"{userinfo}{at}{host}").geturl()


def _private(office: str) -> bool:
    """Whether nobody on the way to *office* can read or replace what travels there and back.

    True for an ``https`` address, and for an ``http`` one of this machine itself:
    ``localhost`` or a loopback address (127.0.0.0/8, ::1).
    """
    try:
        address = urlsplit(office)
        if address.scheme == "http":
            host = address.hostname or ""
            return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
    return address.scheme == "https"


def _ask(
    office: str, route: str, body: bytes | None = None, refusals: dict[int, str] = _REFUSALS
) -> bytes:
    """Return the office's answer to ``GET`` *route*, or to ``POST`` *route* with *body*.

    *refusals* are the words for the statuses with which the office refuses.
    """
    headers = {"Content-Type": "application/octet-stream"}
    request = urllib.request.Request(office + route, data=body, headers=headers)
    try:
        status, answer = http_deadline.fetch(request, TIMEOUT_SECONDS, ANSWER_MAX_BYTES)
    except (OSError, http.client.HTTPException, ValueError, RuntimeError) as exc:
        raise OfficeError(f"KISS Office at {office} cannot be reached: {exc}") from exc
    if status != 200:
        why = refusals.get(status, f"it answered HTTP {status}")
        failure = (Unproven if status == 403 else OfficeError)(
            f"KISS Office at {office} is not available: {why}."
        )
        failure.status = status
        raise failure
    return answer


def _pin(office: str, digest: str) -> None:
    """Save *digest* as the signing key of *office* at its first use; refuse another one later.

    *office* is in its one form.  The keys saved for it are those of every entry whose address
    has that form, so an entry that an earlier version saved under another spelling counts.
    The file is read, compared and saved under a lock of every KISS thread and process of this
    machine: of two first uses at the same moment, the second sees what the first saved.
    A file that cannot be read is not replaced, one nested deeper than JSON is decoded
    (``RecursionError``) included.
    """
    path = pins_path()
    try:
        # Read and saved as one step: another worker or daemon may be saving another office's key.
        with exclusive_file_lock(path.with_name(".office-keys.lock"), timeout=TIMEOUT_SECONDS):
            pins = dict(json.loads(path.read_text("utf-8"))) if path.exists() else {}
            known = {key for address, key in pins.items() if _one_form(address) == office}
            if not known:
                saved = json.dumps({**pins, office: digest}, indent=2) + "\n"
                atomic_write_text(path, saved, mode=0o600)
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise OfficeError(
            f"The office keys in {path} cannot be read or saved; repair or delete that file."
        ) from exc
    if known - {digest}:
        raise OfficeError(
            f"KISS Office at {office} shows another signing key than the one saved for it in "
            f"{path}, so nothing was sent to it.  If its key was replaced on purpose, delete "
            "its entry in that file and open the office again."
        )


def _relay() -> tuple[str, str]:
    """Return the relay this machine is signed in to and the token that vouches for it there.

    Raises:
        OfficeError: This machine is not signed in to a relay.
    """
    relay, token = tunnel_backends.relay_token()
    if not token:
        raise OfficeError(_SIGNED_OUT)
    return relay, token


def _office(relay: str) -> str:
    """Return the address of the office of *relay*, the relay this machine is signed in to.

    ``<relay>/office`` (``KISS_OFFICE_URL`` names another one, for tests and self-hosting), in
    its one form and without a trailing slash.

    Raises:
        OfficeError: The office's address is plain ``http`` to another machine.
    """
    office = _one_form(os.environ.get("KISS_OFFICE_URL") or f"{relay}/office").rstrip("/")
    if not _private(office):
        raise OfficeError(
            f"KISS Office at {office} must have an https address: over plain http anybody on "
            "the way could replace its key and its page.  Only an office on this machine may "
            "use http.  Nothing was sent to it."
        )
    return office


def _signed_in(
    user: str, name: str, app: str = "", proof: str = ""
) -> tuple[str, dict[str, Any], bytes, str]:
    """Sign *user* in at this machine's office and return what the office answers.

    The checks and the sealing are those :func:`office_ticket` tells of.

    Args:
        user: The e-mail address of the user the daemon signed in.
        name: The name shown for that user.
        app: Empty for the office itself; ``connect`` for the KISS Connect it serves, which
            then answers in the office's place.
        proof: The pass of the tunnel server that the user's page got (:func:`office_ticket`),
            empty without one; it travels sealed, as the token does.

    Returns:
        The office's address, its answer (a JSON object whose ``ticket`` is a string), the
        office's sealing key and the digest of its signing key.

    Raises:
        OfficeError: As :func:`office_ticket` raises it.
    """
    # In this order: who is unproven is told at which tunnel server to sign in, and what no
    # pass can be is none wherever the office is.
    relay, token = _relay()
    if len(proof) > PASS_MAX_BYTES or not all("!" <= char <= "~" for char in proof):
        # A page chose this text, and the office refuses the whole request for it (HTTP 400).
        raise Unproven("What the page brought for a pass of the tunnel server is none.")
    office = _office(relay)
    try:
        key = json.loads(_ask(office, "/key"))
        kem, dsa, sig = (base64.b64decode(key[part]) for part in ("kem", "dsa", "sig"))
    except (ValueError, KeyError, TypeError):
        kem = dsa = sig = b""
    if not pqc.verify(dsa, kem, sig, b"kiss-office|kem"):
        raise OfficeError(f"KISS Office at {office} did not prove its key; nothing was sent to it.")
    digest = pqc.digest(dsa)
    _pin(office, digest)
    reply_key = os.urandom(32)
    reply = base64.b64encode(reply_key).decode()
    asked = {"token": token, "user": user, "name": name, "reply_key": reply}
    asked |= {"app": app} if app else {}
    asked |= {"pass": proof} if proof else {}
    ask = json.dumps(asked)
    refusals = _CONNECT_REFUSALS if app else _REFUSALS
    sealed = _ask(office, "/session", pqc.seal(kem, ask.encode(), b"kiss-office|session"), refusals)
    try:
        answer = json.loads(pqc.decrypt(reply_key, sealed, b"kiss-office|ticket"))
        answer["ticket"] = str(answer["ticket"])
    except (ValueError, KeyError, TypeError) as exc:
        raise OfficeError(f"KISS Office at {office} answered with no ticket.") from exc
    return office, answer, kem, digest


def office_ticket(user: str, name: str, proof: str = "") -> Ticket:
    """Return a one-time ticket that lets *user* into KISS Office, and the office's proved key.

    Asks the office of this machine's relay (``<relay>/office``; ``KISS_OFFICE_URL`` names
    another one, for tests and self-hosting) for its keys, checks that its signing key signed
    its sealing key and is the one saved at the first use (:func:`pins_path`), and asks for a
    one-time ticket for *user*, vouched for with this machine's relay token.  The token travels
    sealed to the office's key and the ticket comes back encrypted under a fresh key.  The key
    and the office's page are only as good as the way they come: an office that is not on this
    machine must have an ``https`` address, and nothing is asked of another one.  The office's
    address is used in one form (:func:`_one_form`, without a trailing slash): however it is
    spelled, the key saved for it is the same.

    The ticket is for the user the caller names: a caller names the user it acts for (the one
    the daemon signed in and stamped the command with), never one that a page names.

    A ticket opens a user's Drive home, documents and shares, so the office does not take
    this machine's word for who the user is, except for the machine's owner (the account the
    tunnel server registered the machine to).  Anyone else is there when the tunnel server
    says so: the user's page asks it for a pass (``POST <relay>/v1/portal/pass``, with the
    browser's sign-in at the tunnel server's page; good for a minute and for one use), this
    machine hands the pass on as *proof*, and the office redeems it and opens the session of
    the account the tunnel server names, when that is *user*.

    Args:
        user: The e-mail address of the user the daemon signed in.
        name: The name the office shows for that user.
        proof: The pass of the tunnel server that the user's page got; empty without one.

    Returns:
        The office's address, the ticket, the office's sealing key and the digest of its
        signing key.

    Raises:
        Unproven: No *proof* is shown and *user* is not the machine's owner; or the one that
            is shown, for the owner as for anyone else, is used, too old, another machine's
            or another account's, or a text that no pass can be.
        OfficeError: This machine is not signed in to a relay, the office's address is plain
            ``http`` to another machine, the office cannot be reached or refuses, or its
            signing key is not the saved one.
    """
    office, answer, key, digest = _signed_in(user, name, proof=proof)
    return Ticket(office, answer["ticket"], key, digest)


def connect_session(user: str, name: str, proof: str = "") -> tuple[str, dict[str, Any]]:
    """Return the KISS Connect of this machine's office and its session for *user*.

    The office is asked as for :func:`office_ticket`, with the same checks before anything is
    sent to it, and hands the question to the KISS Connect it serves, whose answer comes back
    encrypted under the same fresh key.

    KISS Connect keeps a user's sign-ins to other services, so the office does not take this
    machine's word for who the user is, except for the machine's owner: as for
    :func:`office_ticket`, anyone else is there on the pass that the user's own page got at
    the tunnel server, which this machine hands on as *proof*.

    Args:
        user: The e-mail address of the user the daemon signed in.
        name: The name KISS Connect shows for that user.
        proof: The pass of the tunnel server that the user's page got; empty without one.

    Returns:
        The address of KISS Connect (``<office>/connect``) and what it answered: the ``ticket``
        its page signs in with (one use, two minutes), the ``machine_token`` this machine asks
        for the user's accounts with, when each runs out (``expires``,
        ``machine_token_expires``), the ``user`` and the ``name``.

    Raises:
        Unproven: As :func:`office_ticket` raises it.
        OfficeError: As :func:`office_ticket` raises it; the office serves no KISS Connect, or
            its KISS Connect does not answer or answers with no session.
    """
    office, answer, _, _ = _signed_in(user, name, "connect", proof)
    if not (isinstance(answer.get("machine_token"), str) and answer["machine_token"]):
        raise OfficeError(f"KISS Office at {office} answered with no KISS Connect session.")
    return f"{office}/connect", answer


def is_connect_token_endpoint(url: str) -> bool:
    """Whether *url* is where the KISS Connect of this machine's office renews access tokens.

    ``<office>/connect/oauth/token``, however the office's address is spelled.  False where
    this machine has no office (:func:`_relay`, :func:`_office`).
    """
    try:
        office = _office(_relay()[0])
    except OfficeError:
        return False
    return _one_form(url) == f"{office}/connect/oauth/token"


def office_link(user: str, name: str, theme: str, proof: str = "", home: str = "") -> str:
    """Return the address that shows KISS Office to *user* in an iframe, good for one use.

    The office's page with a ticket of :func:`office_ticket`, which says what is checked
    before anything is sent to the office.

    Args:
        user: The e-mail address of the user the daemon signed in.
        name: The name the office shows for that user.
        theme: ``light``; anything else is ``dark``.
        proof: The pass of the tunnel server that the user's page got; empty without one.
        home: The kind of file whose app the page opens as (one of :data:`HOMES`: KISS
            Documents, KISS Spreadsheets, KISS Presentations); anything else opens the Drive.

    Returns:
        ``<office>/#t=<ticket>&k=<digest of the signing key>&theme=<theme>``, and after it
        ``&home=<home>`` for a *home* of :data:`HOMES`.

    Raises:
        OfficeError: As :func:`office_ticket` raises it.
    """
    office, ticket, _, digest = office_ticket(user, name, proof)
    link = f"{office}/#t={ticket}&k={digest}&theme={'light' if theme == 'light' else 'dark'}"
    return f"{link}&home={home}" if home in HOMES else link


def unproven(user: str) -> dict[str, str]:
    """Return where the page of *user* asks for a pass, and what to tell a user without one.

    Returns:
        ``{"passAt": "<relay>", "error": "..."}``: the tunnel server this machine is signed in
        to, at which a page asks with the browser's own sign-in (:func:`office_ticket`), and
        the words that say how *user* gets in.  A machine that is signed in to none has
        nowhere to ask: ``passAt`` is empty then, and the words say that.
    """
    relay, token = tunnel_backends.relay_token()
    if not token:
        return {"passAt": "", "error": _SIGNED_OUT}
    return {"passAt": relay, "error": _UNPROVEN.format(relay=relay, user=user)}


def office_reply(
    user: str, theme: str, proof: str | None = None, home: str = "",
) -> dict[str, str]:
    """Return the fields of the daemon's ``officeLink`` event for *user*: ``url``, or ``error``.

    The ``url`` is the link of :func:`office_link` that opens the office as the app of *home*.
    The office shows the part of the address before the ``@`` as the user's name.  A machine
    whose ``cryptography`` has no post-quantum algorithms (``pqc.Unavailable``) is told so.

    The office takes this machine's word for its owner alone (:func:`office_ticket`).  Anyone
    else is answered, at a first call without a *proof*, with ``passAt`` beside the ``error``
    (:func:`unproven`): a page that knows how asks the tunnel server for a pass and calls
    again with it, and any other page shows the error.  A call that brings a *proof*, also an
    empty one, is answered with ``url`` or ``error`` alone.

    Args:
        user: The e-mail address of the user the daemon signed in.
        theme: ``light``; anything else is ``dark``.
        proof: The pass that the user's page got at the tunnel server, empty when it got
            none; ``None`` while the page was not asked for one.
        home: The kind of file whose app the office opens as (:func:`office_link`).
    """
    try:
        return {"url": office_link(user, user.partition("@")[0], theme, proof or "", home)}
    except Unproven:
        told = unproven(user)
        return told if proof is None else {"error": told["error"]}
    except (OfficeError, pqc.Unavailable) as exc:
        return {"error": str(exc)}

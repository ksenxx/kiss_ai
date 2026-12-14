# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""The one thing KISS Sorcar knows about KISS Office: the link that shows it in an editor tab.

KISS Office (``singularity/office``) is the docs and storage suite that the KISS relay this machine
is signed in to serves under ``<relay>/office``.  It has no accounts of its own: this machine
vouches for its user with its relay token and gets a one-time ticket back.  The page that
:func:`office_link` names is shown in an iframe; everything after that is between that page and
the office.
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import urllib.request
from pathlib import Path

from kiss.agents.sorcar import http_deadline
from kiss.core import pqc
from kiss.core.config import machine_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.utils import atomic_write_text
from kiss.server import tunnel_backends

TIMEOUT_SECONDS = 15.0
ANSWER_MAX_BYTES = 64 * 1024
_REFUSALS = {
    401: "the tunnel server no longer accepts this machine's sign-in; sign in again in Settings",
    429: "it has too many sign-ins waiting; try again in a minute",
}


class OfficeError(RuntimeError):
    """Why KISS Office cannot be opened, in words for the user; no secret is in them."""


def pins_path() -> Path:
    """Return the file that keeps the signing key of every office this machine has opened."""
    return machine_home() / "office-keys.json"


def _ask(office: str, route: str, body: bytes | None = None) -> bytes:
    """Return the office's answer to ``GET`` *route*, or to ``POST`` *route* with *body*."""
    headers = {"Content-Type": "application/octet-stream"}
    request = urllib.request.Request(office + route, data=body, headers=headers)
    try:
        status, answer = http_deadline.fetch(request, TIMEOUT_SECONDS, ANSWER_MAX_BYTES)
    except (OSError, http.client.HTTPException, ValueError, RuntimeError) as exc:
        raise OfficeError(f"KISS Office at {office} cannot be reached: {exc}") from exc
    if status != 200:
        why = _REFUSALS.get(status, f"it answered HTTP {status}")
        raise OfficeError(f"KISS Office at {office} is not available: {why}.")
    return answer


def _pin(office: str, digest: str) -> None:
    """Save *digest* as the signing key of *office* at its first use; refuse another one later."""
    path = pins_path()
    try:
        # Read and saved as one step: another worker or daemon may be saving another office's key.
        with exclusive_file_lock(path.with_name(".office-keys.lock"), timeout=TIMEOUT_SECONDS):
            pins = dict(json.loads(path.read_text("utf-8"))) if path.exists() else {}
            if office not in pins:
                saved = json.dumps({**pins, office: digest}, indent=2) + "\n"
                atomic_write_text(path, saved, mode=0o600)
        known = pins.get(office, digest)
    except (OSError, ValueError, TypeError) as exc:
        raise OfficeError(
            f"The office keys in {path} cannot be read or saved; repair or delete that file."
        ) from exc
    if known != digest:
        raise OfficeError(
            f"KISS Office at {office} shows another signing key than the one saved for it in "
            f"{path}, so nothing was sent to it.  If its key was replaced on purpose, delete "
            "its entry in that file and open the office again."
        )


def office_link(user: str, name: str, theme: str) -> str:
    """Return the address that shows KISS Office to *user* in an iframe, good for one use.

    Asks the office of this machine's relay (``<relay>/office``; ``KISS_OFFICE_URL`` names
    another one, for tests and self-hosting) for its keys, checks that its signing key signed
    its sealing key and is the one saved at the first use (:func:`pins_path`), and asks for a
    one-time ticket for *user*, vouched for with this machine's relay token.  The token travels
    sealed to the office's key and the ticket comes back encrypted under a fresh key.

    Args:
        user: The e-mail address of the user the daemon signed in.
        name: The name the office shows for that user.
        theme: ``light``; anything else is ``dark``.

    Returns:
        ``<office>/#t=<ticket>&k=<digest of the signing key>&theme=<theme>``.

    Raises:
        OfficeError: This machine is not signed in to a relay, the office cannot be reached or
            refuses, or its signing key is not the saved one.
    """
    relay, token = tunnel_backends.relay_token()
    if not token:
        raise OfficeError(
            "KISS Office needs this machine to be signed in to a KISS tunnel server: "
            "sign in under Settings, then open it again."
        )
    office = (os.environ.get("KISS_OFFICE_URL") or f"{relay}/office").rstrip("/")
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
    ask = json.dumps({"token": token, "user": user, "name": name, "reply_key": reply})
    answer = _ask(office, "/session", pqc.seal(kem, ask.encode(), b"kiss-office|session"))
    try:
        ticket = str(json.loads(pqc.decrypt(reply_key, answer, b"kiss-office|ticket"))["ticket"])
    except (ValueError, KeyError, TypeError) as exc:
        raise OfficeError(f"KISS Office at {office} answered with no ticket.") from exc
    return f"{office}/#t={ticket}&k={digest}&theme={'light' if theme == 'light' else 'dark'}"


def office_reply(user: str, theme: str) -> dict[str, str]:
    """Return the fields of the daemon's ``officeLink`` event for *user*: ``url``, or ``error``.

    The office shows the part of the address before the ``@`` as the user's name.  A machine
    whose ``cryptography`` has no post-quantum algorithms (``pqc.Unavailable``) is told so.
    """
    try:
        return {"url": office_link(user, user.partition("@")[0], theme)}
    except (OfficeError, pqc.Unavailable) as exc:
        return {"error": str(exc)}

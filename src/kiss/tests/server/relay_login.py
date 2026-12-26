# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The login a test leaves in a KISS home, importable without the test configuration.

A scenario that runs in a child process (outside pytest) imports this
module; importing ``kiss.tests.server.conftest`` there would import
``kiss.tests.conftest`` too, which replaces ``KISS_HOME``.
"""

from __future__ import annotations

import json
from pathlib import Path

from kiss.core.utils import atomic_write_text
from kiss.server import tunnel_backends


def sign_in(
    home: str | Path,
    relay: str = tunnel_backends.DEFAULT_RELAY_URL,
    name: str = "box",
    email: str = "owner@example.com",
    token: str = "tenant-token",
) -> None:
    """Sign the KISS home *home* in to *relay*, as the tunnel server's client leaves it.

    A daemon runs a tunnel only while somebody is signed in: this writes
    the ``relay/credentials.json`` that a login of *email* under *name*
    saves, with the token *token*.  At once: a running daemon that reads
    the file meanwhile never sees it empty, which would be a sign-out.
    """
    saved = {"relay": relay, "name": name, "email": email, "token": token}
    credentials = Path(home) / "relay" / "credentials.json"
    credentials.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(credentials, json.dumps(saved))

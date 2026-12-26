# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The brand installed on this machine, as its daemon tells other daemons' pages.

A page shows chats whose tasks run on a registered machine, and the
welcome screen of such a chat greets with the brand installed on that
machine rather than with the one of the daemon that serves the page.
A daemon therefore names its brand in every ``pong``
(:func:`brand_info`; the ``machines`` report of the daemon that pinged
passes it on in the machine's row) and serves the two welcome pictures
on request (:func:`brand_logos`, the ``getBrandLogos`` command).  The
pictures are about a megabyte, so the ``pong`` carries only their
version: a page that holds the same pictures does not fetch them.
"""

from __future__ import annotations

import base64
import hashlib

from kiss.core.brand import BRAND, PRODUCT_NAME
from kiss.server.helpers import MEDIA_DIR

LOGO_FILES: dict[str, str] = {"logo": "welcome-logo.png", "logoDark": "welcome-logo-dark.png"}
"""The welcome screen's pictures (light theme, dark theme), by their key in ``brandLogos``."""

_LOGO_PATHS = [MEDIA_DIR / name for name in LOGO_FILES.values()]
"""Where the two pictures are: made once, :func:`brand_info` looks at them for every ``pong``."""

_logos_version: tuple[list[tuple[int, int]], str] | None = None
"""The stat of the two pictures when they were last hashed, and their digest."""


def brand_info() -> dict[str, str]:
    """Return the brand installed on this machine.

    Returns:
        ``productName`` (the welcome logos' text), ``tagline`` and
        ``logos``, a digest of the two welcome pictures as
        they are on disk now: an installer replaces them under a
        running daemon, so they are hashed again whenever a file's
        time or size changed.
    """
    global _logos_version
    stamp = [(st.st_mtime_ns, st.st_size) for st in (path.stat() for path in _LOGO_PATHS)]
    if _logos_version is None or _logos_version[0] != stamp:
        _logos_version = (stamp, _digest([path.read_bytes() for path in _LOGO_PATHS]))
    return {"productName": PRODUCT_NAME, "tagline": BRAND["tagline"], "logos": _logos_version[1]}


def _digest(pictures: list[bytes]) -> str:
    """Return the ``logos`` digest of the two welcome pictures' bytes, in ``LOGO_FILES`` order."""
    return hashlib.sha256(b"".join(pictures)).hexdigest()[:16]


def brand_logos() -> dict[str, str]:
    """Return this machine's welcome pictures as ``data:`` URLs, by their ``brandLogos`` key.

    ``digest`` is the :func:`brand_info` ``logos`` of these very bytes:
    the pictures may be replaced while the answer is on its way, and
    a page keeps them only for the brand version they are of.
    """
    pictures = {key: (MEDIA_DIR / name).read_bytes() for key, name in LOGO_FILES.items()}
    reply = {
        key: "data:image/png;base64," + base64.b64encode(data).decode("ascii")
        for key, data in pictures.items()
    }
    reply["digest"] = _digest(list(pictures.values()))
    return reply

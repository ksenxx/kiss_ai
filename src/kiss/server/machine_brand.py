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

_logos_version: tuple[list[tuple[int, int]], str] | None = None
"""The stat of the two pictures when they were last hashed, and their digest."""


def brand_info() -> dict[str, str]:
    """Return the brand installed on this machine.

    Returns:
        ``productName`` and ``tagline`` (the welcome screen's two
        lines) and ``logos``, a digest of the two welcome pictures as
        they are on disk now: an installer replaces them under a
        running daemon, so they are hashed again whenever a file's
        time or size changed.
    """
    global _logos_version
    paths = [MEDIA_DIR / name for name in LOGO_FILES.values()]
    stamp = [(st.st_mtime_ns, st.st_size) for st in (path.stat() for path in paths)]
    if _logos_version is None or _logos_version[0] != stamp:
        digest = hashlib.sha256(b"".join(path.read_bytes() for path in paths))
        _logos_version = (stamp, digest.hexdigest()[:16])
    return {"productName": PRODUCT_NAME, "tagline": BRAND["tagline"], "logos": _logos_version[1]}


def brand_logos() -> dict[str, str]:
    """Return this machine's welcome pictures as ``data:`` URLs, by their ``brandLogos`` key."""
    return {
        key: "data:image/png;base64,"
        + base64.b64encode((MEDIA_DIR / name).read_bytes()).decode("ascii")
        for key, name in LOGO_FILES.items()
    }

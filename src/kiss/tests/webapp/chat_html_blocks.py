# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Blocks of the shipped ``chat.html`` for the layout suites that mount
part of the real page in a synthesised document."""

from __future__ import annotations

import re
from pathlib import Path

CHAT_HTML = Path(__file__).resolve().parents[2] / "webapp" / "media" / "chat.html"

_DIV_OPEN = re.compile(r"<div\b", re.IGNORECASE)
_DIV_CLOSE = re.compile(r"</div>", re.IGNORECASE)


def extract_div_block(src: str, div_id: str) -> str:
    """Return the literal ``<div id="{div_id}" …>…</div>`` block of *src*.

    Balances ``<div>`` / ``</div>`` pairs from the opening tag to its
    matching close tag, so a test lays out the exact DOM the user sees.
    The opening tag may carry attributes after the ``id`` (e.g.
    ``#output`` ships with ``role="tabpanel" aria-label="Chat"``).

    Args:
        src: The HTML text, usually ``CHAT_HTML``'s.
        div_id: The ``id`` of the ``<div>`` to return.

    Returns:
        The block, from its opening tag through its closing tag.
    """
    m = re.search(rf'<div id="{re.escape(div_id)}"[^>]*>', src)
    assert m, f"{div_id} div not found in chat.html"
    i = m.end()
    depth = 1
    while depth > 0:
        nxt_open = _DIV_OPEN.search(src, i)
        nxt_close = _DIV_CLOSE.search(src, i)
        assert nxt_close, f"unbalanced <div> for {div_id}"
        if nxt_open and nxt_open.start() < nxt_close.start():
            depth += 1
            i = nxt_open.end()
        else:
            depth -= 1
            i = nxt_close.end()
    return src[m.start() : i]


def settings_panel_markup() -> str:
    """Return ``chat.html``'s ``#settings-panel`` block with its
    ``{{VERSION_SUFFIX}}`` placeholder rendered empty."""
    src = CHAT_HTML.read_text(encoding="utf-8")
    return extract_div_block(src, "settings-panel").replace("{{VERSION_SUFFIX}}", "")

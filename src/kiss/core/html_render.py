# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Render HTML summaries as styled terminal text.

The ``finish`` tool guarantees the result summary is HTML
(:func:`kiss.core.utils.ensure_html`), so console output needs an
HTML renderer.  This module converts an HTML fragment to a
:class:`rich.text.Text` using the stdlib :class:`html.parser.HTMLParser`:
headings/bold render bold, emphasis renders italic, code renders in a
highlighted style, list items get bullets, and links show their targets.
"""

from __future__ import annotations

import re

from rich.control import strip_control_codes
from rich.text import Text

from kiss.core.html_to_markdown import SkippingHTMLParser, list_start

_BLOCK_TAGS = {
    "p",
    "div",
    "section",
    "article",
    "blockquote",
    "ul",
    "ol",
    "li",
    "table",
    "tr",
    "pre",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "details",
    "summary",
}

_STYLE_TAGS = {
    "b": "bold",
    "strong": "bold",
    "i": "italic",
    "em": "italic",
    "u": "underline",
    "h1": "bold underline",
    "h2": "bold underline",
    "h3": "bold",
    "h4": "bold",
    "h5": "bold",
    "h6": "bold",
    "code": "bold cyan",
    "pre": "cyan",
    "a": "underline blue",
    "th": "bold",
    "summary": "bold",
}


class _HtmlToRichParser(SkippingHTMLParser):
    """Stream HTML into styled pieces of text, assembled by :meth:`rendered`.

    The pieces are kept apart, not in a :class:`rich.text.Text`, whose
    ``plain`` and ``right_crop`` join all the text so far: the checks of
    the text's end look at its last pieces only, so rendering is linear.
    """

    def __init__(self) -> None:
        super().__init__()
        self._pieces: list[tuple[str, str | None]] = []
        """The text as ``(text, style)`` pieces, in order."""
        self._length = 0
        """The length of the text, all pieces together."""
        self._style_stack: list[tuple[str, str]] = []
        """The open styled elements, innermost last, as ``(tag, style)``
        with *style* composed with the enclosing styles."""
        self._list_stack: list[int | None] = []
        self._marker_end = 0
        """The text offset just after the last list marker."""
        self._in_pre = 0
        self._pre_end = 0
        self._cells: list[tuple[int, str] | None] = [None]
        """Per open table (the first entry: cells outside any), the
        ``(start offset, tag)`` of its open cell, ``None`` when none is."""

    def _append(self, text: str, style: str | None = None) -> None:
        """Append *text* in *style*, without the control codes rich drops."""
        text = strip_control_codes(text)
        if text:
            self._pieces.append((text, style))
            self._length += len(text)

    def _trailing(self, chars: str, limit: int) -> int:
        """Return how many of the text's last characters are in *chars*, at most *limit*."""
        count = 0
        for piece, _ in reversed(self._pieces):
            if count >= limit:
                break
            run = len(piece) - len(piece.rstrip(chars))
            count += run
            if run < len(piece):
                break
        return min(count, limit)

    def _crop(self, chars: str, floor: int) -> None:
        """Remove the text's trailing characters in *chars* after text offset *floor*."""
        excess = self._trailing(chars, max(self._length - floor, 0))
        self._length -= excess
        while excess:
            piece, style = self._pieces.pop()
            if len(piece) > excess:
                self._pieces.append((piece[:-excess], style))
                break
            excess -= len(piece)

    def _crop_spaces(self, floor: int) -> None:
        """Remove the trailing spaces that were appended after text offset *floor*.

        Spaces of ``<pre>`` text are content: nothing up to the end of
        the last preformatted text (``_pre_end``) is removed.
        """
        self._crop(" ", max(floor, self._pre_end))

    def _newline(self, count: int = 1) -> None:
        """End the line without its trailing spaces and append newlines,
        collapsing runs beyond *count* blank lines."""
        self._crop_spaces(0)
        if self._length:
            self._append("\n" * (count - self._trailing("\n", count)))

    def _end_cell(self) -> None:
        """Close the innermost table's open cell, if any: its trailing spaces
        go, a two-space gap follows it, and a header cell's bold ends.

        Cell and row end tags are optional, so a new cell, a new row and
        the end of the row or table close the open cell too.
        """
        cell = self._cells[-1]
        if cell is None:
            return
        self._cells[-1] = None
        start, tag = cell
        self._crop_spaces(start)
        self._append("  ")
        if tag == "th":
            self._end_style(tag)

    def rendered(self) -> Text:
        """Return the text so far as a :class:`rich.text.Text`, without its
        trailing whitespace but for the spaces of ``<pre>`` text.

        Outside ``<pre>`` whitespace is only spaces and newlines.
        """
        self._crop(" \n", self._pre_end)
        self._crop("\n", 0)
        text = Text()
        for piece, style in self._pieces:
            text.append(piece, style=style)
        return text

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Open styles (composed with enclosing styles), start blocks, and
        emit list bullets / numbering."""
        if self.skipped(tag, False):
            return
        if tag == "img":
            self.handle_data(dict(attrs).get("alt") or "")  # its text, like any other
            return
        if tag == "br":
            self._crop_spaces(0)
            self._append("\n")
            return
        if tag == "hr":
            self._newline()
            self._append("─" * 40, style="dim")
            self._append("\n")
            return
        if tag in ("td", "th", "tr"):
            self._end_cell()
        # A block that opens a list item (``<li><p>``) continues the marker's line (a
        # marker whose line has ended lost its space).  A nested item starts its own.
        at_marker = self._length == self._marker_end and self._trailing(" ", 1) == 1
        if tag in _BLOCK_TAGS and (tag == "li" or not at_marker):
            self._newline(2 if tag == "p" or tag.startswith("h") else 1)
        if tag == "pre":
            self._in_pre += 1
        if tag in ("td", "th"):
            self._cells[-1] = (self._length, tag)
        elif tag == "table":
            self._cells.append(None)
        if tag == "ul":
            self._list_stack.append(None)
        elif tag == "ol":
            self._list_stack.append(list_start(attrs))
        elif tag == "li":
            indent = "  " * max(len(self._list_stack) - 1, 0)
            marker = self._list_stack[-1] if self._list_stack else None
            if marker is None:
                self._append(f"{indent}• ")
            else:
                self._append(f"{indent}{marker}. ")
                self._list_stack[-1] = marker + 1
            self._marker_end = self._length
        style = _STYLE_TAGS.get(tag)
        if style is not None:
            parent = self._style_stack[-1][1] if self._style_stack else ""
            merged = f"{parent} {style}".split()
            self._style_stack.append((tag, " ".join(dict.fromkeys(merged))))
        if tag == "a":
            for name, value in attrs:
                if name == "href" and value:
                    self._append(f"[{value}] ", style="dim")
                    break

    def handle_endtag(self, tag: str) -> None:
        """Close styles and terminate blocks with newlines."""
        if self.skipped(tag, True):
            return
        if tag in ("td", "th", "tr", "table"):
            self._end_cell()
        if tag == "table" and len(self._cells) > 1:
            self._cells.pop()
        if tag in _STYLE_TAGS and tag != "th":  # a header cell's bold ends with the cell
            self._end_style(tag)
        if tag == "pre":
            self._in_pre = max(self._in_pre - 1, 0)
        if tag in ("ul", "ol") and self._list_stack:
            self._list_stack.pop()
        if tag in _BLOCK_TAGS:
            self._newline(2 if tag == "p" or tag.startswith("h") else 1)

    def _end_style(self, tag: str) -> None:
        """Close the innermost open *tag*, dropping the unclosed elements
        inside it; an end tag with no open element is ignored, so a stray
        or mis-nested one does not end the element around it."""
        for index in range(len(self._style_stack) - 1, -1, -1):
            if self._style_stack[index][0] == tag:
                del self._style_stack[index:]
                return

    def handle_data(self, data: str) -> None:
        """Append text content, collapsing whitespace outside ``<pre>``.

        Outside ``<pre>`` each whitespace run becomes one space, dropped at
        the start of a line or after a space, so text next to an inline tag
        keeps exactly the spacing the HTML gives it.
        """
        if self.skipping:
            return
        if not self._in_pre:
            data = re.sub(r"\s+", " ", data)
            if not self._length or self._trailing("\n ", 1):
                data = data.lstrip(" ")
        style = self._style_stack[-1][1] if self._style_stack else None
        self._append(data, style=style)
        if self._in_pre:
            self._pre_end = self._length


def html_to_rich(html: str) -> Text:
    """Convert an HTML fragment to a styled :class:`rich.text.Text`.

    Args:
        html: The HTML string to render.  Text without markup is HTML too:
            its whitespace runs collapse and a ``<word>`` in it is a tag.

    Returns:
        A :class:`rich.text.Text` with the rendered, styled content.
    """
    parser = _HtmlToRichParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # pragma: no cover — stdlib parser is very tolerant
        return Text(html)
    return parser.rendered()

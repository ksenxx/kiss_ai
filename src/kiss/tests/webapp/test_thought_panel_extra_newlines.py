# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression test: thought panels must not show extra newlines after Markdown→HTML conversion.

Bug: The ``.txt`` element has ``white-space: pre-wrap`` for plain text
(a page without ``marked``, text ``marked`` cannot parse).  A message is
drawn as Markdown from its first piece on (``addStreamedText``), so the
element is opened with the ``md-body`` class and filled with ``marked``'s
HTML, frame by frame and at ``text_end`` (``endStreamedText``).
Because ``marked`` produces HTML with literal ``\\n`` characters
between tags (e.g. ``<p>line1</p>\\n<p>line2</p>``), a still-active
``pre-wrap`` renders those ``\\n`` as visible line breaks **on top of**
the ``<p>`` margins, doubling the spacing after every line.

The page is the one a real daemon serves, compact mode off, and the
task typed into it runs on a stand-in model server
(``streaming_task`` of ``test_thinking_panel_stays_expanded``).  Its
answer streams a text of two paragraphs and stops there, so the
daemon has sent the ``text_delta`` and not yet the ``text_end``: the
page has drawn the text with the ``marked.min.js`` it ships, in a
``.txt.md-body`` whose computed ``white-space`` must be ``normal``.
Let go, the answer ends with the call of ``finish``, with which the
daemon sends ``text_end``: the message is the same two paragraphs,
its ``white-space`` still ``normal``.  A ``.txt`` that is no Markdown
body, put beside the message, computes ``pre-wrap``: the rule the
Markdown body has to undo.

Each read waits for the daemon first and then for the page.  The
daemon has ``DAEMON_S`` to send the ``text_delta``, and then the
``text_end``, as its start delays the task's first model call
(``await_frame`` returns once the browser has the frame); from then on
the page has ``PAGE_MS`` to show what the frame says.
"""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser

from kiss.tests.webapp.test_history_failed_red_cross import (
    PAGE_MS,
    await_frame,
    daemon_browser,  # noqa: F401  (module fixture used by param name)
    received_so_far,
)
from kiss.tests.webapp.test_thinking_panel_stays_expanded import streaming_task

_TEXT = "line1\n\nline2"

_TXT_PROBE = """() => {
  const el = document.querySelector('#output .txt');
  return {
    classes: Array.from(el.classList),
    whiteSpace: getComputedStyle(el).whiteSpace,
    paragraphs: Array.from(el.querySelectorAll(':scope > p')).map(p => p.textContent),
    text: el.textContent,
  };
}"""

# Whether the page has drawn the two paragraphs of the message as Markdown.
_DRAWN_AS_MARKDOWN_JS = (
    "() => document.querySelectorAll('#output .txt.md-body > p').length === 2"
)

# Keep what the reader sees of the message once the page has dealt with
# the ``text_end`` of the tab handed in.  ``transport.js`` hands
# ``main.js`` every frame as a ``message`` event of the window, and this
# listener stands behind the page's own: the look is taken after the
# page's work on ``text_end``.
_NOTE_AT_TEXT_END_JS = f"""tabId => {{
  window.__atTextEnd = null;
  window.addEventListener('message', event => {{
    const data = event.data;
    if (data && data.type === 'text_end' && data.tabId === tabId)
      window.__atTextEnd = ({_TXT_PROBE})();
  }});
}}"""

# The ``white-space`` of a ``.txt`` that is no Markdown body, where the
# message stands: plain text (a page without ``marked``, text ``marked``
# cannot parse).
_PLAIN_TXT_WHITE_SPACE_JS = """() => {
  const plain = document.createElement('div');
  plain.className = 'txt';
  document.querySelector('#output .txt').after(plain);
  const whiteSpace = getComputedStyle(plain).whiteSpace;
  plain.remove();
  return whiteSpace;
}"""


def test_rendered_answer_drops_pre_wrap(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A streamed answer is a Markdown body from its first piece on: its
    two paragraphs are laid out with ``white-space: normal`` while the
    text streams and once ``text_end`` has ended it, and plain text
    keeps ``pre-wrap``."""
    deltas = [{"content": _TEXT}]
    with streaming_task(daemon_browser, tmp_path / "daemon", deltas) as (
        page, received, tab_id, events,
    ):
        # The daemon's part: it starts the task, whose first model call
        # streams the two paragraphs.
        await_frame(page, received, "text_delta", tabId=tab_id, text=_TEXT)
        page.wait_for_function(_DRAWN_AS_MARKDOWN_JS, timeout=PAGE_MS)
        streaming = page.evaluate(_TXT_PROBE)
        assert "md-body" in streaming["classes"], streaming
        assert streaming["paragraphs"] == ["line1", "line2"], streaming
        assert streaming["whiteSpace"] == "normal", streaming

        page.evaluate(_NOTE_AT_TEXT_END_JS, tab_id)
        seen = received_so_far(page, received)
        events[0].set()
        # The daemon's part: the stream goes on to the call of ``finish``,
        # ahead of which the daemon ends the text.
        await_frame(page, received, "text_end", seen, tabId=tab_id)
        # The page's part: what it shows once it has dealt with ``text_end``
        # (the look is the listener's, see above).
        page.wait_for_function("() => window.__atTextEnd", timeout=PAGE_MS)
        rendered = page.evaluate("() => window.__atTextEnd")
        assert "md-body" in rendered["classes"], rendered
        assert rendered["paragraphs"] == ["line1", "line2"], rendered
        assert rendered["whiteSpace"] == "normal", rendered

        # Plain text keeps its line ends: the rule the Markdown body undoes.
        assert page.evaluate(_PLAIN_TXT_WHITE_SPACE_JS) == "pre-wrap"

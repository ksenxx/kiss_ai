# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end check, in Chromium, that streamed thinking stays on screen.

The bug (as reported by the user): with a ``cc/*`` model the chat page
collapsed the thinking panel on ``thinking_end`` and showed a
``Thinking (click to expand)`` bar instead of the streamed thinking
tokens.

The page is the one a real daemon serves (``daemon_window`` of
``test_history_failed_red_cross``), and the task typed into it runs on
a stand-in model server of this module (:class:`HeldStreamServer`).
Its answer streams reasoning tokens, then a sentence of text, then the
call of ``finish``, and stops after each of the first two until the
test lets it go on.  The daemon's model adapter turns the reasoning
tokens into ``thinking_start`` and ``thinking_delta`` and, when the
text begins, closes the block with ``thinking_end`` ahead of the
``text_delta`` (``_consume_chat_stream`` of
``openai_compatible_model.py``).  So the page is read while the
thinking streams, and again once the sentence that follows
``thinking_end`` is on screen and the task still runs: the thinking
text must be visible, with no collapse label.  Compact mode (on by
default, it folds every panel into a one-line summary) is turned off
first, by its line of the "..." menu, as the bug is of the full
transcript.

Each read waits for the daemon first and then for the page.  The
daemon has ``DAEMON_S`` to send the frame that carries the text, as
its start delays the task's first model call (``await_frame`` returns
once the browser has the frame); from then on the page has ``PAGE_MS``
to show the text.

The Python-side order of the ``thinking_*`` events is covered by
``src/kiss/tests/core/models/test_cc_thinking_ui_integration.py``.
"""

from __future__ import annotations

import contextlib
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, Page

from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    StandInModelServer,
    finish_response,
)
from kiss.tests.webapp.test_history_failed_red_cross import (
    DAEMON_S,
    PAGE_MS,
    await_frame,
    daemon_browser,  # noqa: F401  (module fixture used by param name)
    daemon_window,
    received_so_far,
    start_task,
)

_TOKEN = "weighing the ledger migration options"
_SENTENCE = "The ledger moves in two steps."

# How long a held stream waits for the test to let it go on.  While it
# is held the test waits once for the daemon (``DAEMON_S``, for the
# frame of the held delta) and once for the page (``PAGE_MS``): twice
# ``DAEMON_S`` covers both.
_HELD_S = 2 * DAEMON_S

# The streamed thinking text as the reader sees it.
_THINK_PROBE = """() => {
  const el = document.querySelector('#output .think');
  if (!el) return null;
  const style = getComputedStyle(el);
  return {
    text: el.textContent,
    visible: el.checkVisibility({visibilityProperty: true}),
    height: el.getBoundingClientRect().height,
    display: style.display,
    output: document.getElementById('output').textContent,
  };
}"""

# Keep what the reader sees of the thinking text once the page has dealt with the
# ``thinking_end`` of the tab handed in.  ``transport.js`` hands ``main.js`` every frame
# as a ``message`` event of the window, and this listener stands behind the page's own:
# the look is taken after the page's work on ``thinking_end`` and before the page is
# handed the frame that follows it.
_NOTE_AT_THINKING_END_JS = f"""tabId => {{
  window.__atThinkingEnd = null;
  window.addEventListener('message', event => {{
    const data = event.data;
    if (data && data.type === 'thinking_end' && data.tabId === tabId)
      window.__atThinkingEnd = ({_THINK_PROBE})();
  }});
}}"""


def _chunk(choices: list[dict[str, Any]], usage: dict[str, int] | None = None) -> bytes:
    """One event of a Chat Completions stream that carries *choices* and *usage*."""
    body = {
        "id": "chatcmpl-kiss-test", "object": "chat.completion.chunk", "created": 0,
        "model": STANDIN_MODEL, "choices": choices, "usage": usage,
    }
    return b"data: " + json.dumps(body).encode() + b"\n\n"


def _delta(delta: dict[str, Any], finish_reason: str | None = None) -> bytes:
    """The stream event that moves the answer's only choice on by *delta*."""
    return _chunk([{"index": 0, "delta": delta, "finish_reason": finish_reason}])


def _finish(_request: dict[str, Any]) -> dict[str, Any]:
    """The tool call that ends every answer of a :class:`HeldStreamServer`: ``finish``."""
    return finish_response("done")


class _HeldStreamHandler(BaseHTTPRequestHandler):
    """Streams the answer of a :class:`HeldStreamServer` to every request."""

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        """Stream each held delta, wait for its event, then stream the responder's tool call.

        A wait lasts ``_HELD_S`` at most, so a test that never sets an
        event keeps no request open for longer.
        """
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        completion = self.server.responder(request)  # type: ignore[attr-defined]
        choice = completion["choices"][0]
        call = choice["message"]["tool_calls"][0]
        # A daemon that is stopped while its stream is held has closed the socket.
        with contextlib.suppress(OSError):
            for delta, released in self.server.held:  # type: ignore[attr-defined]
                self.wfile.write(_delta(delta))
                released.wait(_HELD_S)
            self.wfile.write(_delta({"tool_calls": [{"index": 0, **call}]}))
            self.wfile.write(_delta({}, choice["finish_reason"]))
            self.wfile.write(_chunk([], completion["usage"]))
            self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Silence the default stderr access log."""


class HeldStreamServer(StandInModelServer):
    """A stand-in model server whose answer is a stream that the test holds open.

    Every request is answered with the same stream: the held deltas in
    turn, then the call of ``finish``.  After each delta the stream
    stops until the event paired with it is set, so a test reads the
    page while the answer is half sent.
    """

    handler_class = _HeldStreamHandler

    def __init__(self, held: list[tuple[dict[str, Any], threading.Event]]) -> None:
        """Start the server on a free loopback port.

        Args:
            held: The deltas of the answer's only choice, in order, each
                with the event that lets the stream go on after it.
        """
        super().__init__(_finish)
        self._server.held = held  # type: ignore[attr-defined]


@contextlib.contextmanager
def streaming_task(
    browser: Browser, home: Path, deltas: list[dict[str, Any]],
) -> Iterator[tuple[Page, list[str], str, list[threading.Event]]]:
    """Start a task whose answer streams *deltas*, in the full transcript of a daemon's page.

    The page is the one a daemon with the home *home* serves, 1280 x 900,
    with compact mode turned off by its line of the "..." menu.  The
    task typed into it runs on a :class:`HeldStreamServer`: its answer
    stops after each of *deltas* until the test sets that delta's event,
    and ends with the call of ``finish``.

    The daemon sends the page the task's events with the id of the tab
    the task runs in, the tab on screen.  For the task's update it also
    asks a sub-agent what the task has done so far; the sub-agent runs
    on the same model server and gets the same answer, so the daemon
    sends the same events once more, with the id of the sub-agent's own
    tab (``<tab id>__sub_<task id>``), which is not on screen.

    Yields:
        The page, once the task is sent; the frames its daemon has sent
        it (the list grows; ``await_frame`` reads it); the id of the
        task's tab, by which ``await_frame`` tells the task's events
        from the sub-agent's; and the events, one for each of *deltas*
        in order.  When the block ends every event is set and the page,
        the daemon and the server are stopped.
    """
    events = [threading.Event() for _ in deltas]
    server = HeldStreamServer(list(zip(deltas, events, strict=True)))
    try:
        with daemon_window(
            browser, home, [], model_url=server.url, width=1280, height=900,
        ) as (page, _sent, received):
            page.click("#more-btn", timeout=PAGE_MS)
            page.click("#compact-btn", timeout=PAGE_MS)
            assert page.evaluate(
                "() => document.body.classList.contains('compact-mode-on')") is False
            tab_id = page.evaluate("() => window._testApi.getActiveTabId()")
            start_task(page, "plan the ledger migration")
            yield page, received, tab_id, events
    finally:
        for event in events:
            event.set()
        server.stop()


def test_thinking_text_stays_visible_after_thinking_end(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """The streamed thinking tokens are visible while they stream and
    stay visible, uncollapsed, once ``thinking_end`` arrives."""
    deltas = [{"reasoning_content": _TOKEN}, {"content": _SENTENCE}]
    with streaming_task(daemon_browser, tmp_path / "daemon", deltas) as (
        page, received, tab_id, events,
    ):
        # The daemon's part: it starts the task, whose first model call
        # streams the reasoning.
        await_frame(page, received, "thinking_delta", tabId=tab_id, text=_TOKEN)
        page.wait_for_function(
            "(t) => (document.querySelector('#output .think') || {}).textContent === t",
            arg=_TOKEN, timeout=PAGE_MS)
        streaming = page.evaluate(_THINK_PROBE)
        assert streaming["visible"] and streaming["height"] > 0, streaming

        page.evaluate(_NOTE_AT_THINKING_END_JS, tab_id)
        seen = received_so_far(page, received)
        events[0].set()
        # The daemon's part: the stream goes on, the daemon closes the
        # thinking block and sends the sentence behind it.
        await_frame(page, received, "thinking_end", seen, tabId=tab_id)
        # The page's part: what it shows once it has dealt with ``thinking_end``,
        # with no answer text yet (the look is the listener's, see above).
        page.wait_for_function("() => window.__atThinkingEnd", timeout=PAGE_MS)
        ended = page.evaluate("() => window.__atThinkingEnd")
        assert ended["text"] == _TOKEN, ended
        assert ended["visible"] and ended["height"] > 0, ended
        assert ended["display"] != "none", ended
        assert "click to expand" not in ended["output"], ended
        assert _SENTENCE not in ended["output"], ended

        # The sentence behind it leaves the thinking text as it is.  The
        # page draws the sentence as Markdown while it streams: one
        # paragraph, whose text ends with the line break of its block.
        await_frame(page, received, "text_delta", seen, tabId=tab_id, text=_SENTENCE)
        page.wait_for_function(
            "(t) => ((document.querySelector('#output .txt') || {}).textContent || '')"
            ".trim() === t",
            arg=_SENTENCE, timeout=PAGE_MS)
        ended = page.evaluate(_THINK_PROBE)
        assert ended["text"] == _TOKEN, ended
        assert ended["visible"] and ended["height"] > 0, ended
        assert ended["display"] != "none", ended
        assert "click to expand" not in ended["output"], ended

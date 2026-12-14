# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: the task history panel renders a red cross next to
every failed task.

This is the **frontend** half of the "red marker for failed tasks in
the task history sidebar" feature.  The backend half — that
``getHistory`` event sets ``session.failed = True`` for every failed
task category — is covered by ``test_history_failed_flag.py``.  This
test exercises the rest of the pipeline by booting a real headless
Chromium via Playwright and driving the real ``renderHistory``
function shipped in ``media/main.js`` against the real
``media/main.css``:

* it injects a minimal stand-in for the chrome ``main.js`` touches at
  IIFE setup time (so the IIFE runs to completion and registers the
  ``message`` listener that ``renderHistory`` is dispatched from),
* it posts the exact ``{type: 'history', sessions: [...]}`` event the
  page receives from the daemon with a mix of failed,
  running and completed sessions, and
* it asserts that the failed row gets a ``.sidebar-item-failed``
  element that is actually painted, has the right geometry (8 × 8 px,
  rounded), the right colour (the theme's failure red, ``--status-fail``
  -> ``--theme-charts-red``, ``#f44747`` ≡ ``rgb(244, 71, 71)`` in the
  harness), and the right accessibility metadata
  (``aria-label='Task failed'``), while non-failed rows do not receive
  it.

Two visibility regressions are also covered:

* unchecking the "Errored" filter checkbox hides the failed row, and
  re-checking it brings it back (guards against a regression where the
  dot exists but the row is hidden so the user never sees it), and
* a failed task whose row is also flagged ``is_running`` (the live
  task is still alive) must NOT carry a red dot — running tasks own
  the row marker.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

from kiss.agents.sorcar import persistence as th
from kiss.server.server import AgentServer
from kiss.tests.persistence_helpers import close_db

_MEDIA_DIR = (
    Path(__file__).resolve().parents[3]
    / "kiss"
    / "webapp"
    / "media"
)


def _released_text(name: str) -> str:
    """Return the text of the released media file *name*."""
    return (_MEDIA_DIR / name).read_text(encoding="utf-8")


def _build_test_page(read: Callable[[str], str] = _released_text) -> str:
    """Return a self-contained HTML page that loads the real CSS+JS.

    The page mirrors the production ``media/chat.html`` body so the
    ``main.js`` IIFE finds every ``getElementById`` it issues during
    ``setupEventListeners`` and ``init``.  ``acquireTransport``,
    ``hljs``, ``marked`` and ``__TRICKS__`` are stubbed
    because they are provided by sibling scripts that are not loaded
    here.  Once the IIFE finishes, ``window.__post(ev)`` dispatches a
    ``message`` event identical to what the page receives from the
    daemon.

    Args:
        read: Returns the text of a media file by its name: the released
            file, or the file as a daemon serves it
            (``kiss.server.helpers.media_text``).
    """
    css = read("main.css")
    panel_copy_js = read("panelCopy.js")
    api_js = read("api.js")
    js = read("main.js")
    html = read("chat.html")
    body_start = html.find("<body")
    body_open_end = html.find(">", body_start) + 1
    body_end = html.find("</body>")
    body = html[body_open_end:body_end]
    body = "\n".join(
        line for line in body.splitlines()
        if "<script" not in line and "</script>" not in line
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <style>
    :root {{
      --theme-font-size: 13px;
      --theme-font-family: -apple-system, BlinkMacSystemFont,
        'Segoe UI', Roboto, sans-serif;
      --theme-editor-background: #1e1e1e;
      --theme-editor-foreground: #cccccc;
      --theme-input-background: #3c3c3c;
      --theme-input-foreground: #cccccc;
      --theme-input-border: #3c3c3c;
      --theme-sideBar-background: #252526;
      --theme-panel-border: #80808059;
      --theme-descriptionForeground: #8b8b8b;
      --theme-textLink-foreground: #3794ff;
      --theme-charts-red: #f44747;
      --theme-charts-green: #6a9955;
      --theme-charts-yellow: #d7ba7d;
      --theme-charts-purple: #c586c0;
      --theme-terminal-ansiCyan: #4ec9b0;
    }}
    html, body {{ height: 100%; margin: 0; padding: 0; }}
  </style>
  <style>{css}</style>
  <title>history failed red cross test</title>
</head>
<body class="remote-chat">
{body}
  <script>
    // Stub the globals main.js depends on at IIFE setup time.
    // None of these are exercised by the history-rendering pipeline,
    // they only need to exist so the IIFE runs to completion and
    // registers the ``message`` listener.
    window.__postedMessages = [];
    window.acquireTransport = function () {{
      return {{
        postMessage: function (msg) {{ window.__postedMessages.push(msg); }},
        setState: function () {{}},
        getState: function () {{ return null; }},
      }};
    }};
    window.hljs = {{
      highlightElement: function () {{}},
      highlightAll: function () {{}},
    }};
    window.marked = {{ parse: function (s) {{ return s; }} }};
    window.__TRICKS__ = [];
    // Dispatch a ``message`` event identical to what the page
    // receives from the daemon.
    window.__post = function (ev) {{
      window.dispatchEvent(new MessageEvent('message', {{ data: ev }}));
    }};
    // Capture any IIFE-time error so a future regression that breaks
    // setup is reported with a precise message rather than as a
    // silent "rows never appear" timeout.
    window.__iifeError = null;
    window.addEventListener('error', function (ev) {{
      if (!window.__iifeError) window.__iifeError = String(ev.error || ev.message);
    }});
  </script>
  <script>{panel_copy_js}</script>
  <script>{api_js}</script>
  <script>{js}</script>
</body>
</html>
"""


@pytest.fixture(scope="module")
def _browser():
    """Launch one headless Chromium for every test in the module."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            yield browser
        finally:
            browser.close()


def _open_history_page(_browser, width: int = 480, height: int = 900):
    """Open the test harness and return ``(context, page)``.

    The viewport defaults to a tall layout where all sample rows fit
    without overflow, so per-row visibility checks reflect the feature
    under test and not viewport clipping.  Individual tests may pass a
    narrower viewport to exercise responsive/wrapping behaviour.
    """
    context = _browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()
    page.set_content(_build_test_page(), wait_until="load")
    page.wait_for_function(
        "document.getElementById('history-list') !== null",
        timeout=5000,
    )
    page.evaluate(
        "() => {"
        " document.getElementById('app').style.display = '';"
        " const ov = document.getElementById('kiss-server-loading');"
        " if (ov) ov.style.display = 'none';"
        " document.getElementById('sidebar').classList.add('open');"
        " }"
    )
    iife_err = page.evaluate("() => window.__iifeError")
    if iife_err:
        pytest.fail(f"main.js IIFE setup raised: {iife_err}")
    return context, page


def _open_remote_page(browser: Browser, width: int, height: int) -> tuple[BrowserContext, Page]:
    """Open the page as the daemon serves it, laid out in a *width* x *height* window.

    The shipped body with ``main.css``, ``remote-codex.css`` and
    ``main.js``, revealed as it is once its daemon has answered (there
    is none here).  At a desktop width the page docks its CHATS panel
    and asks for its first rows.  Returns ``(context, page)``.
    """
    remote_css = (_MEDIA_DIR / "remote-codex.css").read_text(encoding="utf-8")
    context = browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()
    page.set_content(
        _build_test_page().replace("</head>", f"<style>{remote_css}</style></head>", 1),
        wait_until="load",
    )
    page.evaluate(
        "() => { document.getElementById('app').style.display = '';"
        " document.getElementById('kiss-server-loading').style.display = 'none'; }"
    )
    assert page.evaluate("() => window.__iifeError") is None
    return context, page


def _sample_sessions() -> list[dict]:
    """Return a mixed batch of one failed, one running and one
    completed session as the server would emit them."""
    return [
        {
            "id": "chat-fail",
            "task_id": 1001,
            "title": "failing task",
            "preview": "failing task",
            "timestamp": 1700000000,
            "has_events": True,
            "failed": True,
            "is_running": False,
            "tokens": 0, "cost": 0.0, "steps": 0,
            "is_favorite": False, "work_dir": "",
            "model": "", "is_worktree": False,
            "is_parallel": False, "auto_commit_mode": False,
            "startTs": 1700000000000, "endTs": 1700000001000,
        },
        {
            "id": "chat-run",
            "task_id": 1002,
            "title": "running task",
            "preview": "running task",
            "timestamp": 1700000100,
            "has_events": True,
            "failed": False,
            "is_running": True,
            "tokens": 0, "cost": 0.0, "steps": 0,
            "is_favorite": False, "work_dir": "",
            "model": "", "is_worktree": False,
            "is_parallel": False, "auto_commit_mode": False,
            "startTs": 1700000100000, "endTs": 0,
        },
        {
            "id": "chat-ok",
            "task_id": 1003,
            "title": "successful task",
            "preview": "successful task",
            "timestamp": 1700000200,
            "has_events": True,
            "failed": False,
            "is_running": False,
            "tokens": 0, "cost": 0.0, "steps": 0,
            "is_favorite": False, "work_dir": "",
            "model": "", "is_worktree": False,
            "is_parallel": False, "auto_commit_mode": False,
            "startTs": 1700000200000, "endTs": 1700000201000,
        },
    ]


def _post_history(
    page,
    sessions: list[dict],
    offset: int = 0,
    generation: int = 0,
    expected_total: int | None = None,
) -> None:
    """Dispatch a ``message`` event with a ``history`` payload and wait
    for ``renderHistory`` to materialise the rows in the DOM."""
    ev = {
        "type": "history",
        "sessions": sessions,
        "offset": offset,
        "generation": generation,
    }
    _post_history_event(page, ev, offset=offset, expected_total=expected_total)


def _post_history_event(
    page,
    ev: dict[str, Any],
    offset: int = 0,
    expected_total: int | None = None,
) -> None:
    """Dispatch a real daemon ``history`` event and wait for rendered rows."""
    sessions = ev.get("sessions", [])
    if expected_total is None:
        expected_total = len(sessions) if offset == 0 else None
    if expected_total is None:
        before = page.evaluate(
            "() => document.querySelectorAll('#history-list .sidebar-item').length"
        )
        expected_total = int(before) + len(sessions)
    page.evaluate("event => window.__post(event)", ev)
    page.wait_for_function(
        "expected => document.querySelectorAll("
        "'#history-list .sidebar-item'"
        ").length === expected",
        arg=expected_total,
        timeout=5000,
    )
    # Chat panels are collapsed by default (no chat here is running):
    # open them all through their "Show details" chevrons, as a user
    # inspecting the rows would, so the rows and their status icons lay
    # out. The explicit expands are remembered per chat across the
    # later re-renders.
    page.evaluate(
        "() => document.querySelectorAll('#history-list "
        ".history-chat-group.collapsed .history-chat-collapse')"
        ".forEach(h => h.click())"
    )


def _history_event_for_persisted_result(result: str) -> dict[str, Any]:
    """Persist one task result and return the real ``getHistory`` event.

    This exercises the backend half of the end-to-end pipeline instead
    of fabricating ``session.failed`` in the browser test.  A cancelled
    task previously persisted as ``"Task stopped by user"`` but the
    server emitted ``failed: false``, so the real frontend had no red
    cross to render.
    """
    tmp = tempfile.mkdtemp(prefix="kiss-history-cancel-test-")
    orig_db_path = th._DB_PATH  # type: ignore[attr-defined]
    close_db()
    th._DB_PATH = Path(tmp) / "history.db"  # type: ignore[attr-defined]
    try:
        server = AgentServer()
        server.work_dir = tmp
        events: list[dict[str, Any]] = []
        lock = threading.Lock()
        orig_broadcast = server.printer.broadcast

        def capture(event: dict[str, Any]) -> None:
            with lock:
                events.append(dict(event))
            orig_broadcast(event)

        server.printer.broadcast = capture  # type: ignore[assignment]

        task_id, _ = th._add_task("cancelled task from real backend")
        th._save_task_result(result=result, task_id=task_id)
        server._handle_command({"type": "getHistory"})

        with lock:
            for event in reversed(events):
                if event.get("type") == "history":
                    return dict(event)
        raise AssertionError("getHistory did not broadcast a history event")
    finally:
        close_db()
        th._DB_PATH = orig_db_path  # type: ignore[attr-defined]
        shutil.rmtree(tmp, ignore_errors=True)


def test_user_cancelled_task_from_backend_history_renders_red_cross(
    _browser,
) -> None:
    """A user-cancelled task must get a red cross in real history.

    This is the regression the user reported: clicking Stop persists
    ``"Task stopped by user"``.  Before the fix, ``getHistory`` emitted
    that row with ``failed: false`` and the task history panel rendered
    it as a completed row with no red cross.
    """
    event = _history_event_for_persisted_result("Task stopped by user")
    session = event["sessions"][0]
    assert session["title"] == "cancelled task from real backend"
    assert session["failed"] is True

    context, page = _open_history_page(_browser)
    try:
        _post_history_event(page, event, expected_total=1)
        state = page.evaluate(
            """
            () => {
              const row = document.querySelector('#history-list .sidebar-item');
              const dot = row && row.querySelector('.sidebar-item-failed');
              const dotStyle = dot ? getComputedStyle(dot) : null;
              return {
                text: row && row.querySelector('.sidebar-item-text').textContent,
                category: row && row.dataset.category,
                rowVisible: !!row && row.offsetParent !== null,
                hasFailedDot: !!dot,
                dotVisible: !!dot && dot.offsetParent !== null,
                dotIsCross: !!dot && dot.classList.contains('status-cross'),
                dotBackground: dotStyle && dotStyle.backgroundColor,
                dotWidth: dotStyle && dotStyle.width,
                dotHeight: dotStyle && dotStyle.height,
              };
            }
            """
        )
        assert state == {
            "text": "cancelled task from real backend",
            "category": "errors",
            "rowVisible": True,
            "hasFailedDot": True,
            "dotVisible": True,
            "dotIsCross": True,
            "dotBackground": "rgb(244, 71, 71)",
            "dotWidth": "12px",
            "dotHeight": "12px",
        }
    finally:
        context.close()


def test_failed_session_renders_red_cross(_browser) -> None:
    """Every ``s.failed`` session must render exactly one visible red
    circle (``.sidebar-item-failed``) inside its row.

    Asserts the element exists, is painted, and matches the intended
    geometry / colour from ``main.css``.
    """
    context, page = _open_history_page(_browser)
    try:
        _post_history(page, _sample_sessions())
        info = page.evaluate(
            """
            () => {
              const rows = Array.from(
                document.querySelectorAll('#history-list .sidebar-item'),
              );
              return rows.map(r => {
                const dot = r.querySelector('.sidebar-item-failed');
                const txt = r.querySelector('.sidebar-item-text');
                const out = {
                  text: txt ? txt.textContent : null,
                  category: r.dataset.category || null,
                  hasFailedDot: !!dot,
                  hasRunningDot: !!r.querySelector('.sidebar-item-running'),
                };
                if (dot) {
                  const cs = getComputedStyle(dot);
                  out.dot = {
                    width: cs.width,
                    height: cs.height,
                    isCross: dot.classList.contains('status-cross'),
                    maskImage: cs.maskImage || cs.webkitMaskImage,
                    background: cs.backgroundColor,
                    visibility: cs.visibility,
                    display: cs.display,
                    opacity: cs.opacity,
                    offsetWidth: dot.offsetWidth,
                    offsetHeight: dot.offsetHeight,
                    tooltip: dot.dataset.tooltip,
                    ariaLabel: dot.getAttribute('aria-label'),
                  };
                }
                return out;
              });
            }
            """,
        )
        by_text = {r["text"]: r for r in info}

        fail = by_text["failing task"]
        assert fail["category"] == "errors", (
            f"failed row miscategorised: {fail['category']!r}"
        )
        assert fail["hasFailedDot"], (
            "failed task did not render a .sidebar-item-failed element; "
            f"row info: {json.dumps(fail, indent=2)}"
        )
        dot = fail["dot"]
        assert dot["width"] == "12px" and dot["height"] == "12px", (
            f"failed cross is not 12x12: {dot['width']} x {dot['height']}"
        )
        assert dot["isCross"], "failed indicator must be the .status-cross icon"
        assert "svg" in (dot["maskImage"] or ""), (
            f"failed cross must be drawn by the SVG mask: mask-image={dot['maskImage']!r}"
        )
        assert dot["background"] == "rgb(244, 71, 71)", (
            f"failed cross is not the failure-red colour: "
            f"background-color={dot['background']!r}; expected rgb(244, 71, 71)"
        )
        assert dot["visibility"] == "visible", (
            f"failed dot is hidden: visibility={dot['visibility']!r}"
        )
        assert dot["display"] != "none", (
            f"failed dot is display:none: display={dot['display']!r}"
        )
        assert float(dot["opacity"]) > 0.0, (
            f"failed dot is fully transparent: opacity={dot['opacity']!r}"
        )
        assert dot["offsetWidth"] > 0 and dot["offsetHeight"] > 0, (
            f"failed dot has zero box: "
            f"offset={dot['offsetWidth']}x{dot['offsetHeight']}"
        )
        assert dot["tooltip"] == "Task failed", (
            f"failed dot has wrong tooltip: {dot['tooltip']!r}"
        )
        assert dot["ariaLabel"] == "Task failed", (
            f"failed dot has wrong aria-label: {dot['ariaLabel']!r}"
        )

        run = by_text["running task"]
        assert run["category"] == "running", (
            f"running row miscategorised: {run['category']!r}"
        )
        assert not run["hasFailedDot"], (
            "running task should not render a .sidebar-item-failed element"
        )
        assert run["hasRunningDot"], (
            "running task should render a .sidebar-item-running element"
        )

        ok = by_text["successful task"]
        assert ok["category"] == "completed", (
            f"completed row miscategorised: {ok['category']!r}"
        )
        assert not ok["hasFailedDot"], (
            "completed task should not render a .sidebar-item-failed element"
        )
        assert not ok["hasRunningDot"], (
            "completed task should not render a .sidebar-item-running element"
        )
    finally:
        context.close()


def test_errored_filter_toggle_hides_and_shows_failed_row(_browser) -> None:
    """Unchecking the "Errored" filter must hide the failed row;
    re-checking it must restore it.  This guards against a regression
    where the failed dot exists but the row itself is hidden by the
    filter bar so the user never sees the red cross.
    """
    context, page = _open_history_page(_browser)
    try:
        _post_history(page, _sample_sessions())
        visible0 = page.evaluate(
            "() => document.querySelector("
            "'#history-list .sidebar-item[data-category=\"errors\"]'"
            ").offsetParent !== null"
        )
        assert visible0, "failed row should be visible before any filter change"

        page.evaluate(
            "() => { const c = document.getElementById('hf-errors');"
            " c.checked = false; c.dispatchEvent(new Event('change')); }"
        )
        hidden = page.evaluate(
            "() => document.querySelector("
            "'#history-list .sidebar-item[data-category=\"errors\"]'"
            ").offsetParent === null"
        )
        assert hidden, "failed row should hide when Errored filter is unchecked"

        page.evaluate(
            "() => { const c = document.getElementById('hf-errors');"
            " c.checked = true; c.dispatchEvent(new Event('change')); }"
        )
        visible1 = page.evaluate(
            "() => document.querySelector("
            "'#history-list .sidebar-item[data-category=\"errors\"]'"
            ").offsetParent !== null"
        )
        assert visible1, "failed row should reappear when Errored filter is re-checked"
    finally:
        context.close()


def test_errored_filter_is_checked_by_default(_browser) -> None:
    """The default History filter must include errored tasks.

    A failed row can only show its red cross on first open if the
    production ``#hf-errors`` checkbox starts checked.  This reproduces
    the review concern that a default-unchecked Errored filter would
    make the feature appear broken even though the dot DOM exists.
    """
    context, page = _open_history_page(_browser)
    try:
        defaults = page.evaluate(
            """
            () => ({
              running: document.getElementById('hf-running').checked,
              errors: document.getElementById('hf-errors').checked,
              completed: document.getElementById('hf-completed').checked,
            })
            """
        )
        assert defaults == {"running": True, "errors": True, "completed": True}

        _post_history(page, _sample_sessions())
        visible_failed_dot = page.evaluate(
            """
            () => {
              const row = document.querySelector(
                '#history-list .sidebar-item[data-category="errors"]',
              );
              const dot = row && row.querySelector('.sidebar-item-failed');
              return !!row && row.offsetParent !== null &&
                !!dot && dot.offsetParent !== null;
            }
            """
        )
        assert visible_failed_dot, (
            "failed task red cross should be visible with the default filters"
        )
    finally:
        context.close()


def test_filter_that_hides_all_failed_rows_shows_empty_placeholder(_browser) -> None:
    """If filters hide every failed row, the list must show a useful
    empty-state placeholder rather than a blank History panel."""
    context, page = _open_history_page(_browser)
    try:
        _post_history(page, [_sample_sessions()[0]])
        page.evaluate(
            "() => { const c = document.getElementById('hf-errors');"
            " c.checked = false; c.dispatchEvent(new Event('change')); }"
        )
        state = page.evaluate(
            """
            () => {
              const row = document.querySelector('#history-list .sidebar-item');
              const empty = document.querySelector(
                '#history-list .sidebar-empty-filter',
              );
              return {
                rowHidden: row && row.offsetParent === null,
                emptyVisible: empty && empty.offsetParent !== null,
                emptyText: empty ? empty.textContent : null,
              };
            }
            """
        )
        assert state == {
            "rowHidden": True,
            "emptyVisible": True,
            "emptyText": "No tasks match the filter",
        }
    finally:
        context.close()


def test_search_results_can_render_failed_red_cross(_browser) -> None:
    """Search-triggered history results must use the same failed-dot
    rendering path as normal history loads.

    The test enters a query in the real search box, verifies the
    frontend asks the daemon for ``getHistory`` with that query, then
    delivers the daemon's filtered ``history`` response and checks that
    the failed search result is visible with its red cross.
    """
    context, page = _open_history_page(_browser)
    try:
        page.fill('#history-search', 'failing')
        page.wait_for_function(
            "() => window.__postedMessages.some("
            "m => m && m.type === 'getHistory' && m.query === 'failing'"
            ")",
            timeout=5000,
        )
        search_generation = page.evaluate(
            "() => {"
            " const m = window.__postedMessages.slice().reverse().find("
            " x => x && x.type === 'getHistory' && x.query === 'failing'"
            " );"
            " return m ? m.generation : 0;"
            " }"
        )
        _post_history(
            page, [_sample_sessions()[0]], generation=int(search_generation)
        )
        dot_visible = page.evaluate(
            """
            () => {
              const row = document.querySelector('#history-list .sidebar-item');
              const dot = row && row.querySelector('.sidebar-item-failed');
              return !!row && row.offsetParent !== null &&
                row.querySelector('.sidebar-item-text').textContent ===
                  'failing task' &&
                !!dot && dot.offsetParent !== null &&
                getComputedStyle(dot).backgroundColor === 'rgb(244, 71, 71)';
            }
            """
        )
        assert dot_visible, "failed search result did not show a visible red dot"
    finally:
        context.close()


def test_paginated_history_batch_can_append_failed_red_cross(_browser) -> None:
    """A failed task arriving in an ``offset > 0`` pagination batch must
    still get a visible red cross when appended to existing rows."""
    context, page = _open_history_page(_browser)
    try:
        completed = _sample_sessions()[2]
        failed = _sample_sessions()[0]
        _post_history(page, [completed], offset=0, expected_total=1)
        _post_history(page, [failed], offset=1, expected_total=2)
        state = page.evaluate(
            """
            () => Array.from(
              document.querySelectorAll('#history-list .sidebar-item'),
            ).map(row => ({
              text: row.querySelector('.sidebar-item-text').textContent,
              category: row.dataset.category,
              hasFailedDot: !!row.querySelector('.sidebar-item-failed'),
              visible: row.offsetParent !== null,
            }))
            """
        )
        assert state == [
            {
                "text": "successful task",
                "category": "completed",
                "hasFailedDot": False,
                "visible": True,
            },
            {
                "text": "failing task",
                "category": "errors",
                "hasFailedDot": True,
                "visible": True,
            },
        ]
    finally:
        context.close()


def test_failed_cross_is_centered_middle_left_in_history_task_panel(
    _browser,
) -> None:
    """At a narrow viewport the failed marker must remain at the
    middle-left of the task panel's line of text.

    The History sidebar renders each task as one line: its status
    marker, then its title, cut with an ellipsis.  The red failed
    marker should stay on the left edge, vertically centered on that
    line.
    """
    context, page = _open_history_page(_browser, width=180, height=900)
    try:
        session = dict(_sample_sessions()[0])
        session["title"] = "a deliberately long failing history task title"
        session["preview"] = session["title"]
        _post_history(page, [session])
        geometry = page.evaluate(
            """
            () => {
              const row = document.querySelector('#history-list .sidebar-item');
              const dot = row.querySelector('.sidebar-item-failed');
              const text = row.querySelector('.sidebar-item-text');
              const rowRect = row.getBoundingClientRect();
              const dotRect = dot.getBoundingClientRect();
              const textRect = text.getBoundingClientRect();
              return {
                rowWidth: rowRect.width,
                firstLineMiddle: (() => {
                  const probe = document.createElement('span');
                  probe.textContent = 'x';
                  text.appendChild(probe);
                  const lineHeight = probe.getBoundingClientRect().height;
                  probe.remove();
                  return textRect.top + lineHeight / 2;
                })(),
                dotMiddle: dotRect.top + dotRect.height / 2,
                textLeft: textRect.left,
                dotLeft: dotRect.left,
              };
            }
            """
        )
        assert geometry["rowWidth"] < 170, geometry
        assert abs(geometry["dotMiddle"] - geometry["firstLineMiddle"]) <= 2, (
            geometry
        )
        assert geometry["dotLeft"] < geometry["textLeft"], geometry
    finally:
        context.close()


def test_live_running_failed_task_does_not_render_red_cross(_browser) -> None:
    """A session that is both ``is_running=True`` and ``failed=True``
    must render the **green** running dot, not the red failed dot.

    The backend already guards this by setting
    ``failed = _is_failed_result(result) and not is_running`` so this
    is the frontend belt-and-braces check: even if a future backend
    change accidentally surfaces ``failed=True`` for a running row,
    ``renderHistory`` must still pick the running marker because the
    task is alive.
    """
    context, page = _open_history_page(_browser)
    try:
        _post_history(page, [
            {
                "id": "chat-live-fail",
                "task_id": 2001,
                "title": "still running task",
                "preview": "still running task",
                "timestamp": 1700000300,
                "has_events": True,
                "failed": True,
                "is_running": True,
                "tokens": 0, "cost": 0.0, "steps": 0,
                "is_favorite": False, "work_dir": "",
                "model": "", "is_worktree": False,
                "is_parallel": False, "auto_commit_mode": False,
                "startTs": 1700000300000, "endTs": 0,
            },
        ])
        flags = page.evaluate(
            """
            () => {
              const row = document.querySelector('#history-list .sidebar-item');
              return {
                category: row.dataset.category,
                hasFailedDot: !!row.querySelector('.sidebar-item-failed'),
                hasRunningDot: !!row.querySelector('.sidebar-item-running'),
              };
            }
            """,
        )
        assert flags["category"] == "running", (
            f"running+failed row miscategorised: {flags['category']!r}"
        )
        assert not flags["hasFailedDot"], (
            "running task must not render the .sidebar-item-failed red dot"
        )
        assert flags["hasRunningDot"], (
            "running task must render the .sidebar-item-running green dot"
        )
    finally:
        context.close()

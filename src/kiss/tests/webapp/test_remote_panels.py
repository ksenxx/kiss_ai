# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: the webapp's event panels and task panel render intact.

The chat page's EVENT PANELS (thinking, assistant text, tool calls,
tool results, bash output, nested-agent panels, system/prompt panels,
result cards, timing badges) and the TASK PANEL that
opens every task of the thread (``.ev.task-panel``) are styled by
``main.css``; ``remote-codex.css`` (scoped under ``body.remote-chat``)
must restyle only the page CHROME (tab bar, composer, sidebar, history
rows, settings, modals), never the panels.

* Live test: a real daemon (``start_remote_daemon``) replays a
  persisted transcript with one instance of every panel type to its
  real page in headless Chromium, on a desktop and a phone-sized
  viewport, and the reader's clicks unfold it; a scroll past its top
  edge has the daemon bring the chat's task before, which recorded
  no output; every probed panel
  must be present and compute the same fonts, borders and padding
  with ``remote-codex.css`` switched off (that sheet restyles only the
  chrome), the task panel must stay the user's bubble against the
  chat column's right edge (as wide as its text, at most 85% of the
  column) and the event panels must run the column's full width.  The
  bubble and its copy held at the chat's top edge (``.sticky-task``)
  draw one hairline, 1px of the glass border colour.  An
  open panel's card starts under its header, also under one that wraps
  (a long tool name, the question of an /ask answer), and is a fill of
  the panel tint framed by that hairline.  The
  phone page is a touch screen: a panel's Copy button, hidden until
  hover with a mouse, shows there in full.
  Screenshots are saved for visual validation.
"""

from __future__ import annotations

import contextlib
import http.server
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import (
    Error,
    Page,
    Request,
    ViewportSize,
    expect,
    sync_playwright,
)

from kiss.agents.sorcar import db_files
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.remote_daemon import start_remote_daemon

_CHAT = "panels"
_TASK = "Fix the flux capacitor so the DeLorean can time travel again."
# The chat's task before _TASK: it has no event rows, so it recorded no output.
_TASK_BEFORE = "Order a spare flux capacitor."
_RESULT = "result card body text"
# A tool name long enough to wrap its panel's header on a phone.
_LONG_TOOL = "mcp__github-enterprise-server__create-or-update-file-contents-in-repository"
_TIMEOUT = 30000


def _call(name: str, **fields: Any) -> dict[str, Any]:
    """A ``tool_call`` event of tool *name*."""
    return {"type": "tool_call", "name": name, **fields}


def _done(name: str, content: str = "ok", is_error: bool = False) -> dict[str, Any]:
    """The ``tool_result`` event of tool *name*."""
    return {"type": "tool_result", "content": content, "is_error": is_error, "tool_name": name}


def _transcript(work_dir: str) -> list[dict[str, Any]]:
    """The events of a finished task that shows one instance of every panel.

    The ``summary`` call folds the two panels before it (the system
    prompt and the prompt); everything after it stands in the
    Trajectory panel: a thought and markdown text in one "Thinking"
    panel, a ``Read`` call that failed (a tool call that stays folded,
    with its error result), a ``Bash`` call with its output, a system
    line, a warning, an error, both autocommit lines, a tool call whose
    long name wraps its header on a phone and a finished /ask answer
    (its header holds the question).  The result card ends the task.
    """
    return [
        {"type": "task_settings", "settings": {"model": "m", "work_dir": work_dir}},
        {"type": "system_prompt", "text": "system prompt body"},
        {"type": "prompt", "text": "prompt body"},
        _call("summary", description="Recap of the last few steps."),
        _done("summary"),
        {"type": "thinking_start"},
        {"type": "thinking_delta", "text": "Reasoning about panel typography."},
        {"type": "thinking_end"},
        {"type": "text_delta",
         "text": "Plain assistant text with `inline code` and a table.\n\n"
                 '```python\nprint("x")\n```\n\n| h |\n|---|\n| cell |\n'},
        {"type": "text_end"},
        _call("Read", path="media/main.css"),
        _done("Read", "No such file: media/main.css", is_error=True),
        _call("Bash", command="ls -la", description="List the media files."),
        {"type": "system_output", "text": "main.css\n"},
        _done("Bash", ""),
        {"type": "system_output", "text": "system output line"},
        {"type": "warning", "message": "low disk"},
        {"type": "error", "text": "boom"},
        {"type": "autocommit_done", "success": True, "message": "Committed 2 files."},
        {"type": "autocommit_done", "success": False, "message": "Commit failed."},
        _call(_LONG_TOOL, description="Write the release notes."),
        _done(_LONG_TOOL),
        {"type": "ask_answer",
         "question": "Could you explain the difference between the new scheduling "
                     "options and the old scheduling options, including the behavior of "
                     "each on a remote machine?",
         "text": "The scheduling options differ in scope.", "success": True},
        {"type": "result", "success": False, "is_continue": True, "summary": _RESULT,
         "total_tokens": 1200, "cost": "$0.01"},
        {"type": "task_done", "success": False},
    ]


def _persist_transcript(home: Path, task_id: str) -> None:
    """Store the transcript as the event rows of task *task_id* in the daemon's database."""
    started = time.time() - 600
    with contextlib.closing(db_files.connect(home / "history.db")) as db, db:
        db.executemany(
            "INSERT INTO events (task_id, seq, event_json, timestamp) VALUES (?, ?, ?, ?)",
            [(task_id, seq, json.dumps(event), started + 2 * seq)
             for seq, event in enumerate(_transcript(str(home)))],
        )
        db.execute("UPDATE task_history SET has_events = 1 WHERE id = ?", (task_id,))


def _open_transcript(page: Page, phone: bool) -> None:
    """Open the persisted task from the CHATS list and unfold it, as its reader does.

    The daemon answers every step.  The task opens as its text, a
    folded Trajectory line and its result; the line's header loads the
    panels no summary folded, the summary's header the two it folded.
    The panels whose open cards the probes measure are opened by their
    headers, and the wheel takes the chat to its end, past the task
    panel: the panel's copy stands at the chat's top edge.
    """
    if phone:
        # The phone layout keeps the chats in a drawer.
        page.locator("#menu-btn").click()
    group = page.locator(f'#history-list .history-chat-group[data-chat-id="{_CHAT}"]')
    group.locator(".history-chat-header > .history-chat-collapse").click(timeout=_TIMEOUT)
    group.locator(".sidebar-item").filter(has_text=_TASK).click()
    output = page.locator("#output")
    expect(output.locator("> .rc")).to_be_attached(timeout=_TIMEOUT)
    trajectory = output.locator("> .trajectory")
    trajectory.locator("> .collapse-header").click()
    trajectory.locator(".tc-summary > .collapse-header").click(timeout=_TIMEOUT)
    for panel in (".system-prompt", ".prompt", ".tc-bash"):
        trajectory.locator(f"{panel} > .collapse-header").click(timeout=_TIMEOUT)
    trajectory.locator(".tc").filter(has_text=_LONG_TOOL).locator("> .collapse-header").click()
    output.hover()
    page.mouse.wheel(0, 10000)
    expect(page.locator(".sticky-task")).to_be_visible()


def _read_the_task_before(page: Page) -> None:
    """Scroll past the transcript's top edge and back to its end, as its reader does.

    At the top edge the page asks the daemon for the chat's task before
    (a row says so while the answer is on its way: ``_WATCH_LOADER_JS``)
    and splices the answer in above, the reader's place kept: a task
    that recorded no output, which a line says.  The wheel then takes
    the reader up to that line, and back to the chat's end.
    """
    line = page.locator("#output > .adjacent-task > .adjacent-task-placeholder")
    page.mouse.wheel(0, -100000)
    expect(line).to_be_attached(timeout=_TIMEOUT)
    page.mouse.wheel(0, -100000)
    expect(line).to_be_in_viewport()
    page.mouse.wheel(0, 100000)
    expect(line).not_to_be_in_viewport()
    expect(page.locator(".sticky-task")).to_be_visible()


# Event-panel probes: selector -> probe key.  The assistant's text is
# the ``.txt`` of its "Thinking" panel.
PANEL_PROBES = {
    "think": ".think",
    "txt": ".txt.md-body",
    "txtCode": ".txt code",
    "txtPre": ".txt pre",
    "txtPreCode": ".txt pre code",
    "txtTh": ".txt th",
    "txtTd": ".txt td",
    "tc": ".ev.tc",
    "tcH": ".tc-h.tc-h-bash",
    "tcB": ".tc-b",
    "tcArg": ".tc-arg",
    "tp": ".tp",
    "tcPre": ".tc-b pre",
    "bashPanel": ".tc > .bash-panel",
    "bashContent": ".bash-panel-content",
    "tr": ".tc > .tr",
    "trRl": ".tr .rl",
    "trContent": ".tr .tr-content",
    "panelTime": ".panel-time",
    "collapsePreview": ".collapse-preview",
    "sys": ".ev.sys",
    "llmPanel": ".llm-panel",
    "llmPanelHdr": ".llm-panel-hdr",
    "llmTxt": ".llm-panel .txt",
    "systemPrompt": ".ev.system-prompt",
    "systemPromptH": ".system-prompt-h",
    "systemPromptBody": ".system-prompt-body",
    "promptH": ".prompt-h",
    "promptBody": ".prompt-body",
    "wtResultOk": ".ev.wt-result-ok",
    "wtResultErr": ".ev.wt-result-err",
    "trWarn": ".ev.tr.warn",
    "trWarnStrong": ".ev.tr.warn strong",
    "trErr": ".ev.tr.err",
    "summary": ".tc.tc-summary",
    "summaryDesc": ".tc-summary-desc",
    "summaryHint": ".tc-summary-hint",
    "collapsedTc": ".ev.tc.collapsed",
    "collapsedPreview": ".ev.tc.collapsed .collapse-preview",
    "adjacentLoader": ".adjacent-loader",
    "adjacentPlaceholder": ".adjacent-task-placeholder",
    "rc": ".rc",
    "rcH3": ".rc-h h3",
    "rcBody": ".rc-body",
    "rcStatus": ".rc-status",
    # The tab's own task panel: the task before brings one of its own, first in #output.
    "taskPanel": "#output > .task-panel",
    "taskPanelH": "#output > .task-panel .task-panel-h",
    "taskPanelText": "#output > .task-panel .task-panel-text",
    "taskPanelCopy": "#output > .task-panel .panel-copy-btn",
}

# Style/font/format properties probed on every panel (colors are
# theme-dependent and intentionally excluded).
COMPARED_PROPS = [
    "fontFamily",
    "fontSize",
    "fontStyle",
    "fontWeight",
    "textTransform",
    "letterSpacing",
    "borderTopLeftRadius",
    "borderTopWidth",
    "borderTopStyle",
    "paddingTop",
    "paddingLeft",
]

# What is compared of a panel: its computed COMPARED_PROPS, as "prop=value | prop=value".
_STYLES_OF_JS = (
    "el => { const cs = getComputedStyle(el); return "
    + json.dumps(COMPARED_PROPS)
    + ".map(p => p + '=' + cs[p]).join(' | '); }"
)

_REMOTE_SHEET_JS = "document.querySelector('link[href*=\"remote-codex.css\"]')"

# The row shown while a neighbouring task loads ("Loading previous
# task...") leaves the page with the daemon's answer, so its styles are
# read when the page inserts it: an observer of the document runs
# before the page handles anything else, the answer included.  Both
# readings of the probes are taken there, with remote-codex.css and
# without.  The observer is an init script, in place before the page's
# own scripts run: the phone page opens on the tab the desktop page
# left, and a transcript that starts near its top edge asks for the
# task before as soon as the page has replayed it.
_WATCH_LOADER_JS = (
    "(() => { const stylesOf = "
    + _STYLES_OF_JS
    + r""";
  new MutationObserver((records, observer) => {
    const loader = document.getElementById('adjacent-loader');
    if (!loader) return;
    observer.disconnect();
    const sheet = """
    + _REMOTE_SHEET_JS
    + r""";
    const shown = {on: stylesOf(loader)};
    sheet.disabled = true;
    shown.off = stylesOf(loader);
    sheet.disabled = false;
    window.__adjacentLoader = shown;
  }).observe(document, {childList: true, subtree: true});
})()"""
)

_PROBE_STYLES_JS = (
    "(() => { const probes = "
    + json.dumps(PANEL_PROBES)
    + "; const stylesOf = "
    + _STYLES_OF_JS
    + "; const sheet = "
    + _REMOTE_SHEET_JS
    + r""";
  // The loading row as the page showed it (_WATCH_LOADER_JS), read as this probe is.
  const loaderShown = (window.__adjacentLoader || {})[sheet.disabled ? 'off' : 'on'];
  const styles = {};
  for (const key of Object.keys(probes)) {
    const el = document.querySelector(probes[key]);
    if (el) styles[key] = stylesOf(el);
    else styles[key] = (key === 'adjacentLoader' && loaderShown) || 'MISSING';
  }
  const out = document.getElementById('output');
  const tp = out.querySelector(':scope > .task-panel');
  // The chat column's first event after the bubble: the Trajectory panel.
  const tc = out.querySelector(':scope > .ev:not(.task-panel)');
  const outRect = out.getBoundingClientRect();
  const tpRect = tp.getBoundingClientRect();
  const tcRect = tc.getBoundingClientRect();
  const tpTextEl = tp.querySelector('.task-panel-text');
  const tpText = getComputedStyle(tpTextEl);
  const padLeft = parseFloat(getComputedStyle(out).paddingLeft);
  const padRight = parseFloat(getComputedStyle(out).paddingRight);
  const contentWidth = outRect.width - padLeft - padRight;
  // The width the task's text takes on one line, with its own padding
  // and the bubble's hairline border on both sides.
  const textRange = document.createRange();
  textRange.selectNodeContents(tpTextEl);
  tpTextEl.style.whiteSpace = 'pre';
  const tpStyle = getComputedStyle(tp);
  const textWidth = textRange.getBoundingClientRect().width +
    parseFloat(tpText.paddingLeft) + parseFloat(tpText.paddingRight) +
    parseFloat(tpStyle.borderLeftWidth) + parseFloat(tpStyle.borderRightWidth);
  tpTextEl.style.whiteSpace = '';
  // Folded state: toggle, measure, restore (probes run after the
  // screenshot, so the toggle never shows up in it).
  tp.classList.add('collapsed');
  const collapsedTextDisplay =
    getComputedStyle(tp.querySelector('.task-panel-text')).display;
  tp.classList.remove('collapsed');
  // Every open panel that shows a card (main.css: the panel's ::before):
  // where the card starts and where the header ends with its margin,
  // both from the panel's top, whether the header's text wraps (its
  // lines, without the padding that makes the row a touch target), its
  // fill and the line on each of its four sides.
  const cards = Array.from(out.querySelectorAll(
    ':is(.tc, .system-prompt, .prompt, .ask-answer):not(.collapsed)'
  )).map(panel => {
    const header = panel.firstElementChild;
    const headerStyle = getComputedStyle(header);
    const headerRect = header.getBoundingClientRect();
    const card = getComputedStyle(panel, '::before');
    return {
      panel: panel.className,
      cardTop: parseFloat(card.top),
      fill: card.backgroundColor,
      frame: ['top', 'right', 'bottom', 'left'].map(side => [
        card.getPropertyValue('border-' + side + '-width'),
        card.getPropertyValue('border-' + side + '-style'),
        card.getPropertyValue('border-' + side + '-color'),
      ]),
      headerEnd: headerRect.bottom - panel.getBoundingClientRect().top +
        parseFloat(headerStyle.marginBottom),
      wrapped: headerRect.height - parseFloat(headerStyle.paddingTop) -
        parseFloat(headerStyle.paddingBottom) > 1.5 * parseFloat(headerStyle.lineHeight),
    };
  });
  // The hairline round the user's bubble and round its copy held at
  // the chat's top edge (.sticky-task, on screen: the transcript is
  // scrolled past the panel), beside a box with a line of the glass
  // border colour on its four sides.
  const border = el => {
    const cs = getComputedStyle(el);
    return [cs.borderWidth, cs.borderStyle, cs.borderColor, cs.outlineStyle];
  };
  const line = document.createElement('div');
  line.style.border = '1px solid var(--glass-border)';
  document.body.appendChild(line);
  const hairline = border(line);
  const lineTop = getComputedStyle(line);
  const topHairline = [lineTop.borderTopWidth, lineTop.borderTopStyle, lineTop.borderTopColor];
  line.style.border = '';
  line.style.background = 'var(--panel-tint)';
  const panelTint = getComputedStyle(line).backgroundColor;
  line.remove();
  return {
    styles,
    cards,
    hairline,
    panelTint,
    topHairline,
    resultTopBorder: (cs => [cs.borderTopWidth, cs.borderTopStyle, cs.borderTopColor])(
      getComputedStyle(document.querySelector('#output .ev.rc'))),
    taskPanelBorder: border(tp),
    stickyTaskBorder: border(document.querySelector('.sticky-task')),
    taskPanelCollapsedTextDisplay: collapsedTextDisplay,
    taskPanelTextMaxHeight: tpText.maxHeight,
    taskPanelCopyOpacity: getComputedStyle(tp.querySelector('.panel-copy-btn')).opacity,
    // The user's task panel is a bubble against the right edge of the
    // chat column (#output less its padding), as wide as its text
    // between 120px and 85% of the column, and every other event runs
    // the column's full width from its left edge (main.css).  The gaps
    // are measured from the column's edges.
    taskPanelGapRight: outRect.right - padRight - tpRect.right,
    taskPanelWidth: tpRect.width,
    taskPanelTextWidth: textWidth,
    contentWidth,
    eventGapLeft: tcRect.left - outRect.left - padLeft,
    eventWidthShare: tcRect.width / contentWidth,
  };
})()"""
)


class _PageDiagnostics:
    """Collects the failed requests and script errors of one page load."""

    def __init__(self) -> None:
        self.failed_requests: list[str] = []
        self.page_errors: list[str] = []

    def on_request_failed(self, request: Request) -> None:
        """Record a request Chromium gave up on (``requestfailed``)."""
        self.failed_requests.append(f"{request.url}: {request.failure}")

    def on_page_error(self, error: Error) -> None:
        """Record an uncaught exception thrown by the page's scripts."""
        self.page_errors.append(str(error))

    def clear(self) -> None:
        """Forget everything recorded for the previous load attempt."""
        self.failed_requests.clear()
        self.page_errors.clear()


_PAGE_LOAD_ATTEMPTS = 3
_TEST_API_READY_JS = (
    "typeof (window._testApi && window._testApi.processEvent) === 'function'"
)


def _load_page(page: Page, url: str) -> None:
    """Load *url* until ``main.js`` has installed its test hooks.

    ``main.js`` is a classic ``<script src>`` at the end of the body, so
    after ``domcontentloaded`` its ``window._testApi`` can only be
    missing when the script failed to load or threw.  The load is
    retried only when Chromium reported an aborted request: on this
    host other jobs' Docker containers add and remove veth links, and
    each one is a network change that aborts in-flight requests
    (``net::ERR_NETWORK_CHANGED``), the document and ``main.js``
    included.  An aborted document request surfaces as ``page.goto``
    raising; it is recorded as a failed request and retried the same
    way.  Any other cause (a startup exception, a missing hook) fails
    immediately with the recorded diagnostics.
    """
    diag = _PageDiagnostics()
    page.on("requestfailed", diag.on_request_failed)
    page.on("pageerror", diag.on_page_error)
    try:
        for attempt in range(1, _PAGE_LOAD_ATTEMPTS + 1):
            diag.clear()
            try:
                goto_retrying_network_change(
                    page, url, wait_until="domcontentloaded"
                )
            except Error as exc:
                diag.failed_requests.append(f"{url}: {exc.message}")
                # ``goto`` raises as soon as the request fails, tens of
                # milliseconds before Chromium commits its error page;
                # a retry started in that window is interrupted by that
                # commit, so wait for the error page first.
                page.wait_for_url("chrome-error://**", wait_until="commit")
            else:
                page.wait_for_selector("#output", state="attached")
                if page.evaluate(_TEST_API_READY_JS):
                    return
            if not diag.failed_requests or attempt == _PAGE_LOAD_ATTEMPTS:
                raise AssertionError(
                    f"main.js did not initialise at {url} "
                    f"(attempt {attempt}): failed requests "
                    f"{diag.failed_requests}, page errors {diag.page_errors}"
                )
    finally:
        page.remove_listener("requestfailed", diag.on_request_failed)
        page.remove_listener("pageerror", diag.on_page_error)


def _capture_page(
    page: Page, url: str, screenshot: Path, phone: bool
) -> dict[str, Any]:
    """Load *url*, open the persisted transcript, screenshot, return probes."""
    diag = _PageDiagnostics()
    page.on("pageerror", diag.on_page_error)
    page.add_init_script(_WATCH_LOADER_JS)
    _load_page(page, url)
    _open_transcript(page, phone)
    _read_the_task_before(page)
    assert not diag.page_errors, f"the page's scripts threw: {diag.page_errors}"
    page.screenshot(path=str(screenshot), full_page=False)
    probes: dict[str, Any] = page.evaluate(_PROBE_STYLES_JS)
    # The same probes with remote-codex.css switched off: main.css's own look.
    page.evaluate(_REMOTE_SHEET_JS + ".disabled = true")
    probes["mainCssStyles"] = page.evaluate(_PROBE_STYLES_JS)["styles"]
    return probes


# Viewports the panels must render at: a desktop width AND a
# phone-sized viewport (remote-codex.css historically had <=600px
# event-panel overrides; the panels must survive both sides of that
# media query).
VIEWPORTS: dict[str, ViewportSize] = {
    "desktop": ViewportSize(width=1400, height=900),
    "mobile": ViewportSize(width=480, height=900),
}


def _assert_probes(probes: dict[str, Any], label: str) -> None:
    """Assert every probed panel is present with its expected format."""
    styles = probes["styles"]
    missing = sorted(k for k in PANEL_PROBES if styles[k] == "MISSING")
    assert not missing, f"[{label}] probe elements missing from the page: {missing}"
    # Each probe is "prop=value | prop=value ..." over COMPARED_PROPS;
    # every property must have computed to a non-empty value.
    for key in COMPARED_PROPS:
        blank = sorted(
            k
            for k in PANEL_PROBES
            if not re.search(rf"(?:^|\| ){re.escape(key)}=[^|]+", styles[k])
        )
        assert not blank, f"[{label}] {key} not computed for: {blank}"
    # remote-codex.css restyles the page chrome only: every panel computes
    # the same fonts, borders and padding without it.
    restyled = {
        k: (styles[k], probes["mainCssStyles"][k])
        for k in PANEL_PROBES
        if styles[k] != probes["mainCssStyles"][k]
    }
    assert not restyled, f"[{label}] remote-codex.css restyles panels: {restyled}"
    # The result's status line is a quiet medium-weight line, set by its
    # class (an inline style would beat every stylesheet).
    assert re.search(r"(?:^|\| )fontWeight=500(?: |$)", styles["rcStatus"]), (
        f"[{label}] the status line is not medium weight: {styles['rcStatus']}"
    )
    # main.css: folding the task panel hides its text; unfolded, the text
    # scrolls inside a 60vh cap (540px of the 900px-high viewports here).
    assert probes["taskPanelCollapsedTextDisplay"] == "none", (
        f"[{label}] the folded task panel must hide its text"
    )
    assert probes["taskPanelTextMaxHeight"] == "540px", (
        f"[{label}] the task panel text must be capped at 60vh"
    )
    # main.css: the task panel is the user's bubble (width: fit-content;
    # min-width: 120px; max-width: 85%) against the column's right edge.
    column = float(probes["contentWidth"])
    bubble = max(120.0, min(float(probes["taskPanelTextWidth"]), 0.85 * column))
    assert abs(float(probes["taskPanelWidth"]) - bubble) <= 1, (
        f"[{label}] the task panel is as wide as its text, between 120px and "
        f"85% of the chat column ({probes['taskPanelWidth']:.1f}px, expected "
        f"{bubble:.1f}px of {column:.1f}px)"
    )
    assert abs(float(probes["taskPanelGapRight"])) <= 1, (
        f"[{label}] the task panel sits against the chat column's right edge "
        f"({probes['taskPanelGapRight']:.1f}px off)"
    )
    # main.css: the bubble and its copy at the chat's top edge draw one
    # hairline, 1px of the glass border colour, and no outline.
    assert probes["taskPanelBorder"] == probes["stickyTaskBorder"] == probes["hairline"], (
        f"[{label}] the task panel and its sticky copy draw the 1px hairline: "
        f"{probes['taskPanelBorder']}, {probes['stickyTaskBorder']}, {probes['hairline']}"
    )
    # main.css: the result is a card framed by the same hairline; its
    # top edge sets it off from the tool lines above it.
    assert probes["resultTopBorder"] == probes["topHairline"], (
        f"[{label}] the result's top border is the 1px hairline: "
        f"{probes['resultTopBorder']}, expected {probes['topHairline']}"
    )
    # Every other event runs the column's full width from its left edge.
    assert abs(float(probes["eventWidthShare"]) - 1) <= 0.01, (
        f"[{label}] an event panel is as wide as the chat column "
        f"({probes['eventWidthShare']:.3f})"
    )
    assert abs(float(probes["eventGapLeft"])) <= 1, (
        f"[{label}] an event panel starts at the chat column's left edge "
        f"({probes['eventGapLeft']:.1f}px off)"
    )
    # main.css: an open panel's card starts right under its header,
    # however many lines the header takes.
    overlapped = [
        card for card in probes["cards"] if abs(card["cardTop"] - card["headerEnd"]) > 0.5
    ]
    assert not overlapped, f"[{label}] cards that do not start under their header: {overlapped}"
    # main.css: the card is a fill of the shared panel tint, framed by
    # the same hairline on its four sides.
    unlike = [
        card
        for card in probes["cards"]
        if card["fill"] != probes["panelTint"] or card["frame"] != [probes["topHairline"]] * 4
    ]
    assert probes["cards"] and not unlike, (
        f"[{label}] cards not a fill of {probes['panelTint']} framed by "
        f"{probes['topHairline']}: {unlike}"
    )


@pytest.mark.timeout(240)
def test_live_remote_panels_render(tmp_path: Path) -> None:
    """The production page renders every event panel and the task panel
    with their style, fonts and format intact on both a desktop and a
    phone-sized viewport.
    """
    shot_dir = Path(os.environ.get("KISS_PANEL_SHOT_DIR", str(tmp_path)))
    shot_dir.mkdir(parents=True, exist_ok=True)

    home = tmp_path / "daemon"
    daemon = start_remote_daemon(
        home, scheduler=False, env={"HOME": str(home), "KISS_SINGULARITY": "0"},
        seed=[
            {"chat_id": _CHAT, "task": _TASK_BEFORE, "timestamp": time.time() - 3600},
            {"chat_id": _CHAT, "task": _TASK, "result": _RESULT},
        ],
    )
    probes: dict[str, dict[str, Any]] = {}
    try:
        _persist_transcript(home, daemon.task_ids[f"{_CHAT}/{_TASK}"])
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--ignore-certificate-errors"])
            try:
                for label, viewport in VIEWPORTS.items():
                    page = browser.new_page(
                        ignore_https_errors=True,
                        viewport=viewport,
                        has_touch=label == "mobile",
                    )
                    probes[label] = _capture_page(
                        page,
                        daemon.url,
                        shot_dir / f"remote-panels-{label}.png",
                        phone=label == "mobile",
                    )
                    page.close()
            finally:
                browser.close()
    finally:
        daemon.stop()

    for label in VIEWPORTS:
        _assert_probes(probes[label], label)
    # The two viewports cover both sides of the bubble's width rule: the
    # desktop column leaves the one-line task its natural width, the
    # phone column caps it at 85%.
    desktop, mobile = probes["desktop"], probes["mobile"]
    assert desktop["taskPanelWidth"] < 0.84 * desktop["contentWidth"], desktop
    assert mobile["taskPanelWidth"] == pytest.approx(
        0.85 * mobile["contentWidth"], abs=1
    ), mobile
    # A touch screen has no hover to reveal a panel's Copy button, so it
    # shows in full there; with a mouse it waits for the hover.
    assert mobile["taskPanelCopyOpacity"] == "1", mobile
    assert desktop["taskPanelCopyOpacity"] == "0", desktop
    # The phone covers the card under a wrapped header: the long tool
    # name and the /ask question both take more than one line there.
    # The panel's own classes, without the ones every unfolded panel has.
    wrapped = {
        re.sub(r" (?:collapsible|copyable|user-pinned)\b", "", card["panel"])
        for card in mobile["cards"]
        if card["wrapped"]
    }
    assert wrapped == {"ev tc", "ev ask-answer"}, mobile["cards"]


# --------------------------------------------------------------------------
# _load_page: every branch, against a real Chromium and a real HTTP server
# --------------------------------------------------------------------------

_TINY_PAGE_HTML = (
    b"<!doctype html><html><body><div id='output'></div>"
    b"<script src='/main.js'></script></body></html>"
)
_TINY_MAIN_JS_OK = b"window._testApi = { processEvent: function () {} };"
_TINY_MAIN_JS_THROWS = b"throw new Error('boot failed before _testApi');"


class _FlakyScriptHandler(http.server.BaseHTTPRequestHandler):
    """Serve the tiny page, aborting the first N requests for some paths.

    Class attributes are the per-test configuration: ``aborts`` maps a
    path to how many of its requests to abort, ``requests`` counts the
    requests seen per path.  An aborted request closes the socket before
    any bytes go out, which Chromium reports as a failed request
    (``net::ERR_EMPTY_RESPONSE``), the same shape as a request aborted
    by a host network change.
    """

    aborts: dict[str, int] = {}
    requests: dict[str, int] = {}
    main_js = _TINY_MAIN_JS_OK

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        """Serve ``/`` and ``/main.js``; abort while aborts remain."""
        cls = type(self)
        cls.requests[self.path] = cls.requests.get(self.path, 0) + 1
        if cls.aborts.get(self.path, 0) > 0:
            cls.aborts[self.path] -= 1
            self.close_connection = True
            return
        if self.path == "/main.js":
            body = cls.main_js
            ctype = "text/javascript"
        else:
            body = _TINY_PAGE_HTML
            ctype = "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Silence request logging."""


def _run_load_page(
    aborts: dict[str, int], main_js: bytes = _TINY_MAIN_JS_OK
) -> tuple[str, dict[str, int]]:
    """Serve the tiny page with the given per-path *aborts*, run
    :func:`_load_page` once and return ``(error message, requests seen
    per path)``; the message is empty when the load succeeded."""
    _FlakyScriptHandler.aborts = dict(aborts)
    _FlakyScriptHandler.requests = {}
    _FlakyScriptHandler.main_js = main_js
    httpd = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), _FlakyScriptHandler
    )
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    message = ""
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                page = browser.new_page()
                try:
                    _load_page(
                        page, f"http://127.0.0.1:{httpd.server_address[1]}/"
                    )
                except AssertionError as exc:
                    message = str(exc)
                assert page.evaluate("window.__probe = 1") == 1, (
                    "listeners removed, page still usable"
                )
            finally:
                browser.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=10)
    return message, _FlakyScriptHandler.requests


def test_load_page_retries_after_an_aborted_script_request() -> None:
    """One aborted ``main.js`` load is retried and the second load wins."""
    message, requests = _run_load_page({"/main.js": 1})
    assert message == ""
    assert requests == {"/": 2, "/main.js": 2}


def test_load_page_retries_after_an_aborted_document_request() -> None:
    """An aborted document request makes ``page.goto`` raise; that is
    recorded as a failed request and the reload wins."""
    message, requests = _run_load_page({"/": 1})
    assert message == ""
    assert requests == {"/": 2, "/main.js": 1}


def test_load_page_fails_fast_on_a_script_error() -> None:
    """A script that throws before installing the hook is a real failure:
    no retry, and the page error is in the message."""
    message, requests = _run_load_page({}, main_js=_TINY_MAIN_JS_THROWS)
    assert "(attempt 1)" in message
    assert "boot failed before _testApi" in message
    assert requests == {"/": 1, "/main.js": 1}


def test_load_page_gives_up_after_the_last_aborted_attempt() -> None:
    """Every attempt aborted: the last one raises with the failed request."""
    message, requests = _run_load_page({"/main.js": _PAGE_LOAD_ATTEMPTS + 1})
    assert f"(attempt {_PAGE_LOAD_ATTEMPTS})" in message
    assert "/main.js: net::ERR_EMPTY_RESPONSE" in message
    assert requests == {"/": _PAGE_LOAD_ATTEMPTS, "/main.js": _PAGE_LOAD_ATTEMPTS}

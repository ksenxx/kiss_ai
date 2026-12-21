# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: the webapp's event panels and task panel render intact.

The chat page's EVENT PANELS (thinking, assistant text, tool calls,
tool results, bash output, nested-agent panels, system/prompt panels,
merge review, result cards, timing badges) and the TASK PANEL that
opens every task of the thread (``.ev.task-panel``) are styled by
``main.css``; ``remote-codex.css`` (scoped under ``body.remote-chat``)
must restyle only the page CHROME (tab bar, composer, sidebar, history
rows, settings, modals), never the panels.

* Static test: ``remote-codex.css`` must contain NO rule targeting an
  event-panel selector or ``.task-panel``.
* Live test: the production ``RemoteAccessServer`` page renders a
  transcript with one instance of every panel type in headless
  Chromium, on a desktop and a phone-sized viewport; every probed panel
  must be present, the task panel must stay the user's bubble against
  the chat column's right edge (as wide as its text, at most 85% of the
  column) and the event panels must run the column's full width.  The
  bubble and its copy held at the chat's top edge (``.sticky-task``)
  draw one hairline, 1px of the panel border colour.  An
  open panel's card starts under its header, also under one that wraps
  (a long tool name, the question of an /ask answer).  The
  phone page is a touch screen: a panel's Copy button, hidden until
  hover with a mouse, shows there in full.
  Screenshots are saved for visual validation.
"""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import (
    Error,
    Page,
    Request,
    ViewportSize,
    sync_playwright,
)

from kiss.tests.conftest import goto_retrying_network_change

MEDIA_DIR = (
    Path(__file__).resolve().parents[2] / "webapp" / "media"
)
CODEX_CSS = MEDIA_DIR / "remote-codex.css"
# Selector fragments that identify EVENT PANELS (the task panel among
# them).  remote-codex.css must not target any of them.
FORBIDDEN_SELECTOR_PATTERNS = [
    r"\.task-panel",
    r"#output",
    r"\.tc\b",
    r"\.tc-",
    r"\.tr\b",
    r"\.tr\.",
    r"\.rc\b",
    r"\.rc-",
    r"\.rl\b",
    r"\.think\b",
    r"\.cnt\b",
    r"\.txt\b",
    r"\.md-body",
    r"\.tp\b",
    r"\.sys\b",
    r"\.llm-panel",
    r"\.bash-panel",
    r"\.system-prompt",
    r"\.prompt\b",
    r"\.prompt-",
    r"\.merge-",
    r"\.wt-result",
    r"\.panel-time",
    r"\.collapse-preview",
    r"\.adjacent-",
    r"\.ev\b",
]


def _css_selectors(css: str) -> list[str]:
    """Return every selector in *css* (top-level and inside @media)."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    # Drop @media prologues so their inner rules parse like top-level.
    css = re.sub(r"@media[^{]*\{", "", css)
    selectors: list[str] = []
    for m in re.finditer(r"([^{}]+)\{[^{}]*\}", css):
        sel = m.group(1).strip()
        if sel:
            selectors.append(sel)
    return selectors


@pytest.mark.parametrize("pattern", FORBIDDEN_SELECTOR_PATTERNS)
def test_remote_codex_does_not_restyle_event_or_task_panels(
    pattern: str,
) -> None:
    """remote-codex.css must not target event panels (the task panel
    among them), so they keep main.css's look verbatim."""
    offenders = [
        sel
        for sel in _css_selectors(CODEX_CSS.read_text(encoding="utf-8"))
        if re.search(pattern, sel)
    ]
    assert not offenders, (
        f"remote-codex.css must not restyle event panels or the task "
        f"panel (pattern {pattern!r}); offending selectors: {offenders}"
    )


# Renders one instance of every event-panel type plus the pinned task
# panel, exactly like a live transcript would.  Everything main.js can
# render from an output event goes through the PRODUCTION renderer
# (window._testApi.processEvent -> handleOutputEvent): the summary
# panel, the warning/error tool-result variants, the autocommit
# ok/err worktree lines, and the result card.  The remaining panels
# (thinking, markdown text, bash tool call, nested-agent panel,
# prompts, merge review, adjacent-task placeholders) are injected as
# the exact DOM main.js produces for them.
_INJECT_PAGE_JS = r"""
(() => {
  const out = document.getElementById('output');
  const welcome = document.getElementById('welcome');
  if (welcome) welcome.style.display = 'none';
  const app = document.getElementById('app');
  if (app) app.style.display = '';
  const loading = document.getElementById('kiss-server-loading');
  if (loading) loading.style.display = 'none';

  if (!window._testApi || typeof window._testApi.processEvent !== 'function') {
    throw new Error('production output renderer is unavailable');
  }
  // The transcript opens with its task panel, exactly as the daemon's
  // setTaskText + clear pair starts a task.
  const tabId = window._testApi.getActiveTabId();
  for (const ev of [
    {type: 'setTaskText', tabId,
     text: 'Fix the flux capacitor so the DeLorean can time travel again.'},
    {type: 'clear', tabId},
  ]) {
    window.dispatchEvent(new MessageEvent('message', {data: ev}));
  }
  if (!out.querySelector('.task-panel')) {
    throw new Error('the transcript did not open with its task panel');
  }
  // Rendered FIRST so the summary panel adopts no earlier siblings.
  window._testApi.processEvent({
    type: 'tool_call',
    name: 'summary',
    description: 'Recap of the last few steps.',
  });

  out.insertAdjacentHTML('beforeend', `
    <div class="think">Reasoning about panel typography.</div>
    <div class="ev txt md-body">Plain assistant text with
      <code>inline code</code> and a table.
      <pre><code class="hljs language-python">print("x")</code></pre>
      <table><tr><th>h</th></tr><tr><td>cell</td></tr></table>
    </div>
    <div class="ev tc collapsed">
      <div class="tc-h collapse-header">
        <span class="collapse-chv">\u25BE</span>Read
        <span class="collapse-preview">media/main.css</span></div>
      <div class="tc-b">collapsed body</div>
    </div>
    <div class="ev tc tc-bash">
      <div class="tc-h tc-h-bash collapse-header">
        <span class="collapse-chv">\u25BE</span>Bash
        <span class="collapse-preview">ls -la</span></div>
      <div class="tc-b">
        <div class="tc-arg"><span class="tc-arg-name">path:</span>
          <span class="tp">media/main.css</span></div>
        <pre><code class="language-bash">ls</code></pre>
      </div>
      <div class="bash-panel"><div class="bash-panel-content">main.css
</div></div>
      <div class="tr"><div class="rl">Result</div>
        <div class="tr-content">ok</div></div>
      <div class="panel-time">2.1s</div>
    </div>
    <div class="ev sys">system output line</div>
    <div class="llm-panel">
      <div class="llm-panel-hdr">Thoughts</div>
      <div class="ev txt">nested agent text</div>
    </div>
    <div class="ev system-prompt">
      <div class="system-prompt-h">System prompt</div>
      <div class="system-prompt-body md-body">system prompt body</div>
    </div>
    <div class="ev prompt">
      <div class="prompt-h">Prompt</div>
      <div class="prompt-body md-body">prompt body</div>
    </div>
    <div class="ev merge-info">
      <div class="merge-info-hdr">\u2731 Reviewing 1 change(s)</div>
      <div class="merge-info-body">Red = old, Green = new.</div>
      <div class="merge-file-diff">
        <div class="merge-file-name">a.py</div>
        <pre class="merge-ctx">context line</pre>
        <pre class="merge-hunk"><span class="merge-hunk-label">Hunk
          1</span>-old\n+new</pre>
      </div>
    </div>
    <div class="adjacent-loader">Loading previous task\u2026</div>
    <div class="adjacent-task">
      <div class="adjacent-task-placeholder">No newer task</div>
    </div>`);

  // Production-rendered variants: warning / error tool results,
  // autocommit ok + err worktree lines, and the result card.
  window._testApi.processEvent({type: 'warning', message: 'low disk'});
  window._testApi.processEvent({type: 'error', text: 'boom'});
  window._testApi.processEvent({
    type: 'autocommit_done', success: true, message: 'Committed 2 files.',
  });
  window._testApi.processEvent({
    type: 'autocommit_done', success: false, message: 'Commit failed.',
  });
  // Two open panels whose header wraps on a phone: a tool call with a
  // long name, and a finished /ask answer (its header holds the question).
  window._testApi.processEvent({
    type: 'tool_call',
    name: 'mcp__github-enterprise-server__create-or-update-file-contents-in-repository',
    description: 'Write the release notes.',
  });
  out.lastElementChild.querySelector('.tc-h').click();
  window._testApi.processEvent({
    type: 'ask_answer',
    question: 'Could you explain the difference between the new scheduling ' +
      'options and the old scheduling options, including the behavior of ' +
      'each on a remote machine?',
    text: 'The scheduling options differ in scope.',
    success: true,
  });
  window._testApi.processEvent({
    type: 'result',
    success: false,
    is_continue: true,
    summary: 'result card body text',
    total_tokens: 1200,
    cost: '$0.01',
  });

  return out.children.length;
})()
"""

# Event-panel probes: selector -> probe key.
PANEL_PROBES = {
    "think": ".think",
    "txt": ".ev.txt",
    "txtCode": ".ev.txt code",
    "txtPre": ".ev.txt pre",
    "txtPreCode": ".ev.txt pre code",
    "txtTh": ".ev.txt th",
    "txtTd": ".ev.txt td",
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
    "mergeInfo": ".ev.merge-info",
    "mergeInfoHdr": ".merge-info-hdr",
    "mergeInfoBody": ".merge-info-body",
    "mergeCtx": ".merge-ctx",
    "mergeHunk": ".merge-hunk",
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
    "taskPanel": "#output .task-panel",
    "taskPanelH": "#output .task-panel-h",
    "taskPanelText": "#output .task-panel-text",
    "taskPanelCopy": "#output .task-panel .panel-copy-btn",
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

_PROBE_STYLES_JS = (
    "(() => { const probes = "
    + json.dumps(PANEL_PROBES)
    + "; const props = "
    + json.dumps(COMPARED_PROPS)
    + r""";
  const styles = {};
  for (const key of Object.keys(probes)) {
    const el = document.querySelector(probes[key]);
    if (!el) { styles[key] = 'MISSING'; continue; }
    const cs = getComputedStyle(el);
    styles[key] = props.map(p => p + '=' + cs[p]).join(' | ');
  }
  const out = document.getElementById('output');
  const tp = out.querySelector('.task-panel');
  const tc = document.querySelector('.ev.tc');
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
  // both from the panel's top, and whether the header wraps.
  const cards = Array.from(out.querySelectorAll(
    ':is(.tc, .system-prompt, .prompt, .ask-answer):not(.collapsed)'
  )).map(panel => {
    const header = panel.firstElementChild;
    const headerStyle = getComputedStyle(header);
    const headerRect = header.getBoundingClientRect();
    return {
      panel: panel.className,
      cardTop: parseFloat(getComputedStyle(panel, '::before').top),
      headerEnd: headerRect.bottom - panel.getBoundingClientRect().top +
        parseFloat(headerStyle.marginBottom),
      wrapped: headerRect.height > 1.5 * parseFloat(headerStyle.lineHeight),
    };
  });
  // The hairline round the user's bubble and round its copy held at
  // the chat's top edge (.sticky-task, on screen: the transcript is
  // scrolled past the panel), beside a box with a line of the panel
  // border colour on its four sides.
  const border = el => {
    const cs = getComputedStyle(el);
    return [cs.borderWidth, cs.borderStyle, cs.borderColor, cs.outlineStyle];
  };
  const line = document.createElement('div');
  line.style.border = '1px solid var(--border)';
  document.body.appendChild(line);
  const hairline = border(line);
  line.remove();
  return {
    styles,
    cards,
    hairline,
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


def _start_remote_server(
    tmp_path: Path,
    ready: threading.Event,
    done: threading.Event,
    state: dict[str, object],
) -> None:
    """Run the production RemoteAccessServer until *done* is set."""
    from kiss.server.web_server import RemoteAccessServer
    from kiss.tests.local_ws import _generate_self_signed_cert

    certfile = tmp_path / "cert.pem"
    keyfile = tmp_path / "key.pem"
    _generate_self_signed_cert(certfile, keyfile)

    async def scenario() -> None:
        server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            work_dir=str(tmp_path),
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=tmp_path / "remote-url.json",
            local_endpoint_file=tmp_path / "sorcar-local.json",
        )
        started = False
        try:
            await server.start_async()
            started = True
            assert server._ws_server is not None
            state["port"] = next(
                iter(server._ws_server.sockets)
            ).getsockname()[1]
            ready.set()
            while not done.is_set():
                await asyncio.sleep(0.02)
        except BaseException as exc:  # pragma: no cover - defensive
            state["error"] = exc
            ready.set()
        finally:
            if started:
                await server.stop_async()

    asyncio.run(scenario())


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
    page: Page, url: str, screenshot: Path
) -> dict[str, Any]:
    """Load *url*, inject the transcript, screenshot, return probes."""
    _load_page(page, url)
    count = page.evaluate(_INJECT_PAGE_JS)
    assert count >= 16, "transcript injection failed"
    page.wait_for_selector(".rc", state="attached")
    # The chat followed the transcript past its task panel: the panel's
    # copy stands at the chat's top edge.
    page.wait_for_selector(".sticky-task", state="visible")
    page.screenshot(path=str(screenshot), full_page=False)
    probes: dict[str, Any] = page.evaluate(_PROBE_STYLES_JS)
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
    # hairline, 1px of the panel border colour, and no outline.
    assert probes["taskPanelBorder"] == probes["stickyTaskBorder"] == probes["hairline"], (
        f"[{label}] the task panel and its sticky copy draw the 1px hairline: "
        f"{probes['taskPanelBorder']}, {probes['stickyTaskBorder']}, {probes['hairline']}"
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


@pytest.mark.timeout(240)
def test_live_remote_panels_render(tmp_path: Path) -> None:
    """The production page renders every event panel and the task panel
    with their style, fonts and format intact on both a desktop and a
    phone-sized viewport.
    """
    shot_dir = Path(os.environ.get("KISS_PANEL_SHOT_DIR", str(tmp_path)))
    shot_dir.mkdir(parents=True, exist_ok=True)

    rem_ready = threading.Event()
    rem_done = threading.Event()
    rem_state: dict[str, object] = {}
    rem_thread = threading.Thread(
        target=_start_remote_server,
        args=(tmp_path, rem_ready, rem_done, rem_state),
        daemon=True,
    )
    rem_thread.start()

    try:
        assert rem_ready.wait(30), "RemoteAccessServer failed to start"
        err = rem_state.get("error")
        if isinstance(err, BaseException):
            raise AssertionError("remote server startup failed") from err

        probes: dict[str, dict[str, Any]] = {}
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
                        f"https://127.0.0.1:{rem_state['port']}/",
                        shot_dir / f"remote-panels-{label}.png",
                    )
                    page.close()
            finally:
                browser.close()
    finally:
        rem_done.set()
        rem_thread.join(timeout=30)
    assert not rem_thread.is_alive(), "RemoteAccessServer failed to stop"
    err = rem_state.get("error")
    if isinstance(err, BaseException):
        raise AssertionError("remote server thread failed") from err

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
    wrapped = {card["panel"].split()[1] for card in mobile["cards"] if card["wrapped"]}
    assert wrapped == {"tc", "ask-answer"}, mobile["cards"]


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

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: remote-webapp task-panel-matched typography + history rows.

Features on the remote webapp (served by ``RemoteAccessServer``):

1. The inline task panel (``.ev.task-panel``, the first event of a
   task's thread) inherits main.css's look verbatim (the page
   foreground over the user bubble's neutral wash, under a subtle 1px
   hairline;
   the remote page merely swaps the palette variables), its text the
   transcript's 14px reading size (``--fs-lg`` of the page's injected
   13px root size).  The event panels likewise keep main.css's
   typography — a contract pinned end to end by
   ``test_remote_panels.py``.
2. History rows (``.running-item``) are neutral on every surface and
   in both views: no pastel background, no coloured border, no
   per-chat ``--task-color`` custom property, no inline colours.  The
   legacy flat list (``#history-list.legacy-view``, Group by: None in
   the Filter and group menu, whose button sits right of the search
   box) is the same flat rows, newest first.  The chat-panel headers
   of the grouped view are plain rows on the list background (the
   neutral ``--hover`` fill only under the pointer); their tooltip is
   the chat's whole title.
3. A chat header and a task panel show an ellipsized title (a chat's
   on up to two lines, a task's on one) and the row's buttons above a
   smaller line with the time and machine. Only chat headers have a
   fold button. The other actions are in a menu.

The live tests boot the production ``RemoteAccessServer`` + headless
Chromium and assert the COMPUTED styles and the real layout boxes.
"""

from __future__ import annotations

import multiprocessing
import os
import re
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Locator, expect, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from kiss.agents.sorcar.machines import local_machine_name
from kiss.core.processes import process_identity
from kiss.tests.conftest import goto_retrying_network_change, posix_only
from kiss.tests.webapp.live_server_process import _start_live_server, readable
from kiss.tests.webapp.test_history_filter_menu import pick_filter_option


def _rgb_of(color: str) -> list[float]:
    """The RGB channels (0..255) of a computed ``rgb(...)`` /
    ``rgba(...)`` / ``color(srgb ...)`` color string."""
    nums = [float(n) for n in re.findall(r"[\d.]+", color.replace("srgb", ""))[:3]]
    return [n * 255 for n in nums] if "srgb" in color else nums


def _chroma_of(color: str) -> float:
    """The spread between the largest and smallest RGB channel (0..255)
    of a computed color string; 0 for a pure grey."""
    return max(_rgb_of(color)) - min(_rgb_of(color))


def _alpha_of(rgba: str) -> float:
    """The alpha (0..1) of a computed ``rgb(...)`` / ``rgba(...)`` /
    ``color(srgb ...)`` color string; 1 when the color is opaque."""
    nums = re.findall(r"[\d.]+", rgba.replace("srgb", ""))
    return float(nums[3]) if len(nums) > 3 else 1.0


_INJECT_PAGE_JS = r"""
(() => {
  const out = document.getElementById('output');
  // The transcript goes into a tab the daemon's tab registry knows
  // (createNewTab registers it with openTab; the page's initial tab
  // is registered only once a task runs in it).  The chat-panel
  // expand below opens the injected chat in another registered tab,
  // and the daemon's next tabs_state snapshot prunes every tab it
  // does not list -- an unregistered transcript tab vanished with
  // its injected panels whenever that snapshot landed before the
  // probes (it does once the daemon handshake is quick, e.g. late in
  // a warmed-up pytest process).
  window._testApi.createNewTab();
  const welcome = document.getElementById('welcome');
  if (welcome) welcome.style.display = 'none';
  const app = document.getElementById('app');
  if (app) app.style.display = '';
  const loading = document.getElementById('kiss-server-loading');
  if (loading) loading.style.display = 'none';

  // Open the transcript with its task panel (the typography
  // reference), exactly as the daemon's setTaskText + clear pair
  // starts a task.
  // The chat is marked running like a real task's chat: a Chats-panel
  // click below opens another chat, and the chat left behind is
  // retired unless it is busy -- an idle transcript would vanish
  // with its injected panels.
  const tabId = window._testApi.getActiveTabId();
  for (const ev of [
    {type: 'setTaskText', tabId, text: 'Fix the flux capacitor'},
    {type: 'clear', tabId},
    {type: 'status', tabId, running: true},
  ]) {
    window.dispatchEvent(new MessageEvent('message', {data: ev}));
  }
  if (!out.querySelector(':scope > .task-panel > .task-panel-text')) {
    throw new Error('the transcript did not open with its task panel');
  }

  out.insertAdjacentHTML('beforeend', `
    <div class="think">Reasoning about the task panel type.</div>
    <div class="ev txt md-body">Plain assistant text with
      <code>inline code</code> and a table.
      <pre><code class="hljs language-python">print("x")</code></pre>
      <table><tr><th>h</th></tr><tr><td>cell</td></tr></table>
    </div>
    <div class="ev tc tc-bash">
      <div class="tc-h tc-h-bash collapse-header">
        <span class="collapse-chv">\u25BE</span>Bash</div>
      <div class="tc-b">
        <div class="tc-arg"><span class="tc-arg-name">path:</span>
          <span class="tp">media/main.css</span></div>
        <pre><code class="language-bash">ls</code></pre>
      </div>
      <div class="bash-panel"><div class="bash-panel-content">main.css
</div></div>
      <div class="tr"><div class="rl">Result</div>
        <div class="tr-content">ok</div></div>
    </div>
    <div class="ev sys">system output line</div>
    <div class="llm-panel">
      <div class="llm-panel-hdr">Thoughts</div>
      <div class="ev txt">nested agent text</div>
    </div>
    <div class="ev system-prompt">
      <div class="system-prompt-h">System prompt</div>
      <div class="system-prompt-body">system prompt body</div>
    </div>
    <div class="ev prompt">
      <div class="prompt-h">Prompt</div>
      <div class="prompt-body">prompt body</div>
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
    <div class="ev wt-result-ok">Committed 2 files.</div>`);

  // Result card through the PRODUCTION renderer.
  if (!window._testApi || typeof window._testApi.processEvent !== 'function') {
    throw new Error('production output renderer is unavailable');
  }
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

_INJECT_HISTORY_JS = r"""
(overrides => {
  // Lay the sidebar out (the desktop remote page auto-docks it, but
  // be explicit).
  document.getElementById('sidebar').classList.add('open');
  // Neutralize the date-range filter too: the page's boot getHistory
  // response autofills #hf-from/#hf-to from the REAL task database's
  // dateRange, and when the oldest listed task is newer than this
  // session's fixed Nov-2023 timestamp (e.g. after parallel test
  // sessions mutate the shared DB) the From bound would
  // display:none the injected row.  Clearing the inputs and
  // dispatching ``change`` pins the empty range
  // (``historyDateRangeUserSet``) so no later autofill re-hides the
  // row — the same path the Date submenu's Clear dates button uses.
  for (const id of ['hf-from', 'hf-to']) {
    const el = document.getElementById(id);
    if (!el) continue;
    el.value = '';
    el.dispatchEvent(new Event('change', {bubbles: true}));
  }
  const session = {
    id: 'chat-abc123',
    task_id: 42,
    title: 'Test task',
    // A daemon before 2026-10-31 sent the text a second time as
    // `preview`; the page reads `title` first.
    preview: 'Test task preview',
    steps: 3,
    tokens: 1234,
    cost: 0.5,
    timestamp: 1700000000,
    startTs: 1700000000000,
    endTs: 1700000061000,
    work_dir: '/tmp/w',
    model: 'gpt-x',
    is_parallel: true,
    is_running: false,
    failed: false,
    has_events: true,
    ...overrides,
  };
  for (let generation = 0; generation <= 30; generation++) {
    window.postMessage(
      {type: 'history', offset: 0, generation, sessions: [session]},
      '*',
    );
  }
})
"""

_SHIELD_HISTORY_JS = r"""
(() => {
  // Block SERVER-pushed history re-renders for the rest of the test.
  //
  // The page runs against the production RemoteAccessServer, whose
  // WebSocket shim forwards every server frame to main.js via
  // ``window.dispatchEvent(new MessageEvent('message', ...))``.  When
  // sibling test sessions mutate the shared task database the server
  // broadcasts, the page re-requests history, and the real response
  // re-renders ``#history-list`` — deleting the row injected by
  // ``_INJECT_HISTORY_JS`` between two probes (observed as
  // ``null.querySelector`` under parallel suite runs).  Overriding
  // ``window.dispatchEvent`` drops those ``{type:'history'}`` frames;
  // the test's own injections use ``window.postMessage``, whose
  // browser-internal dispatch does not go through this override, so
  // they still render.  Installed AFTER the boot history render so
  // page initialization is unaffected.
  if (window.__kissHistoryShield) return;
  window.__kissHistoryShield = true;
  const orig = window.dispatchEvent.bind(window);
  window.dispatchEvent = ev => {
    if (ev && ev.type === 'message' && ev.data
        && ev.data.type === 'history') {
      return true;
    }
    return orig(ev);
  };
})()
"""

_EXPAND_GROUP_JS = r"""
(() => {
  // Chat panels are collapsed by default (the injected task is not
  // running): open the injected chat's panel so its row lays out.
  const g = document.querySelector('#history-list .history-chat-group');
  if (g && g.classList.contains('collapsed')) {
    // The "Show details" chevron only unfolds the task rows; it opens
    // no tab (the header itself would).
    g.querySelector('.history-chat-collapse').click();
  }
  return g ? !g.classList.contains('collapsed') : false;
})()
"""

_PROBE_STYLES_JS = r"""(() => {
  const tp = getComputedStyle(document.querySelector('#output .task-panel'));
  const tpText = getComputedStyle(
    document.querySelector('#output .task-panel .task-panel-text'),
  );
  const tpHeader = getComputedStyle(
    document.querySelector('#output .task-panel .task-panel-h'),
  );

  // The thinking text injected by _INJECT_TRANSCRIPT_JS: the task
  // panel's header must paint the SAME foreground (var(--dim)).
  const think = document.querySelector('#output .think');
  const thinkCs = think ? getComputedStyle(think) : null;

  // Resolve var(--fg) (the colour of the task text and of the task
  // panel's wash) to rgb().
  const fgProbe = document.createElement('div');
  fgProbe.style.color = 'var(--fg)';
  document.body.appendChild(fgProbe);
  const fgColor = getComputedStyle(fgProbe).color;
  fgProbe.remove();

  // The old per-chat accent (djb2 hash of the chat id), resolved to an
  // rgb() string: nothing on the row may carry it any more.
  const id = 'chat-abc123';
  let hash = 5381;
  for (let i = 0; i < id.length; i++) {
    hash = (hash << 5) + hash + id.charCodeAt(i);
    hash |= 0;
  }
  const hsl = 'hsl(' + (Math.abs(hash) % 360) + ', 55%, 75%)';
  const probe = document.createElement('div');
  probe.style.color = hsl;
  document.body.appendChild(probe);
  const oldAccent = getComputedStyle(probe).color;
  probe.remove();

  const row = document.querySelector('#history-list .running-item');
  const rowCs = row ? getComputedStyle(row) : null;
  return {
    taskPanelFontSize: tpText.fontSize,
    taskPanelColor: tpText.color,
    taskPanelHeaderColor: tpHeader.color,
    taskPanelBg: tp.backgroundColor,
    taskPanelWash: tp.backgroundImage,
    taskPanelBorderWidth: tp.borderTopWidth,
    taskPanelBorderStyle: tp.borderTopStyle,
    taskPanelBorderColor: tp.borderTopColor,
    thinkBg: thinkCs ? thinkCs.backgroundColor : 'MISSING',
    thinkColor: thinkCs ? thinkCs.color : 'MISSING',
    fgColor,
    oldAccent,
    row: rowCs ? {
      borderLeftWidth: rowCs.borderLeftWidth,
      borderLeftColor: rowCs.borderLeftColor,
      backgroundColor: rowCs.backgroundColor,
      color: rowCs.color,
    } : 'MISSING',
  };
})()"""


# Read with Group by: None chosen in the Filter and group menu.
_LEGACY_VIEW_PROBE_JS = r"""(() => {
  const button = document.getElementById('history-filter-btn');
  const search = document.getElementById('history-search');
  const bBox = button.getBoundingClientRect();
  const sBox = search.getBoundingClientRect();
  const list = document.getElementById('history-list');
  const row = list.querySelector(':scope > .running-item');
  const cs = getComputedStyle(row);
  return {
    buttonVisible: bBox.width > 0 && bBox.height > 0,
    buttonLeft: bBox.left,
    searchRight: sBox.right,
    legacyClass: list.classList.contains('legacy-view'),
    groups: list.querySelectorAll('.history-chat-group').length,
    borderRightWidth: cs.borderRightWidth,
    borderLeftWidth: cs.borderLeftWidth,
    borderRightColor: cs.borderRightColor,
    borderLeftColor: cs.borderLeftColor,
    inlineStyle: row.getAttribute('style'),
  };
})()"""


@contextmanager
def live_remote_server(tmp_path: Path, stop_seconds: float = 30) -> Iterator[int]:
    """Yield a real daemon's port; reap it before retiring test configuration.

    The child inherits the test's isolated KISS_HOME and settings on disk, not
    mutable module globals. It stops when this process closes its end of the
    stop pipe, which cannot wait for the child, or ends without closing it.
    A stalled shutdown is terminated, then killed if necessary, before
    reporting the timeout (with any body error as context).

    Args:
        tmp_path: The daemon's work directory; its certificate goes there too.
        stop_seconds: How long the daemon may take to stop on its own.
    """
    ctx = multiprocessing.get_context("spawn")
    receiving, sending = ctx.Pipe(duplex=False)
    stop, stopping = ctx.Pipe(duplex=False)
    process = ctx.Process(
        target=_start_live_server,
        args=(tmp_path, stop, sending),
        name=f"kiss-live-server-{tmp_path.name}",
        daemon=True,
    )
    process.start()
    sending.close()
    stop.close()
    try:
        assert receiving.poll(30), "RemoteAccessServer failed to start"
        status, value = receiving.recv()
        assert status == "ready", f"RemoteAccessServer startup failed: {value}"
        assert isinstance(value, int), value
        yield value
    finally:
        stopping.close()
        process.join(timeout=stop_seconds)
        timed_out = process.is_alive()
        if timed_out:
            process.terminate()
            process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        try:
            assert not process.is_alive(), "RemoteAccessServer could not be killed"
            assert not timed_out, "RemoteAccessServer failed to stop; child terminated"
            if readable(receiving):
                try:
                    status, value = receiving.recv()
                except EOFError:
                    pass
                else:
                    raise AssertionError(f"RemoteAccessServer failed while serving: {value}")
            assert process.exitcode == 0, f"RemoteAccessServer exited with {process.exitcode}"
        finally:
            receiving.close()
            if not process.is_alive():
                process.close()


@pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="requires POSIX process suspension")
def test_live_server_reaps_stalled_child_after_body_error(tmp_path: Path) -> None:
    """A suspended daemon cannot outlive a failing page setup or its fixture's config."""
    child = None
    pid = port = 0
    with pytest.raises(AssertionError, match="failed to stop; child terminated") as error:
        with live_remote_server(tmp_path, stop_seconds=1) as port:
            child = next(
                process
                for process in multiprocessing.active_children()
                if process.name == f"kiss-live-server-{tmp_path.name}"
            )
            assert child.pid is not None
            pid = child.pid
            os.kill(pid, signal.SIGSTOP)
            raise RuntimeError("settings page setup failed")
    assert isinstance(error.value.__context__, RuntimeError)
    assert str(error.value.__context__) == "settings page setup failed"
    assert child not in multiprocessing.active_children()
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    with socket.socket() as probe:
        probe.settimeout(2)
        assert probe.connect_ex(("127.0.0.1", port)) != 0


# Holds a daemon the way a test does and notes "<port> <daemon pid>" for the test.
_OWNER_SCRIPT = """\
import multiprocessing
import os
import sys
import time
from pathlib import Path

from kiss.tests.webapp.test_codex_task_panel_style import live_remote_server

served, note = Path(sys.argv[1]), Path(sys.argv[2])
with live_remote_server(served) as port:
    (daemon,) = multiprocessing.active_children()
    note.with_suffix(".tmp").write_text(f"{port} {daemon.pid}")
    os.replace(note.with_suffix(".tmp"), note)
    time.sleep(600)
"""


@posix_only("the owner is killed with SIGKILL")
def test_live_server_ends_when_its_owner_is_killed(tmp_path: Path) -> None:
    """A daemon whose test process was killed outright stops instead of serving on."""
    served = tmp_path / "served"
    served.mkdir()
    note = tmp_path / "owner.txt"
    owner = subprocess.Popen([sys.executable, "-c", _OWNER_SCRIPT, str(served), str(note)])
    daemon_pid, identity = 0, None
    try:
        deadline = time.monotonic() + 60
        while not note.exists():
            assert owner.poll() is None, "the owner ended before its daemon served"
            assert time.monotonic() < deadline, "the owner's daemon did not come up"
            time.sleep(0.05)
        port, daemon_pid = map(int, note.read_text().split())
        identity = process_identity(daemon_pid)
        assert identity is not None
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            pass
        owner.kill()
        owner.wait(timeout=10)
        deadline = time.monotonic() + 30
        while process_identity(daemon_pid) == identity:
            assert time.monotonic() < deadline, "the daemon outlived its killed owner"
            time.sleep(0.1)
        with socket.socket() as probe:
            probe.settimeout(2)
            assert probe.connect_ex(("127.0.0.1", port)) != 0
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait(timeout=10)
        if identity is not None and process_identity(daemon_pid) == identity:
            os.kill(daemon_pid, signal.SIGKILL)


@pytest.mark.timeout(180)
def test_live_task_panel_typography_and_history_rows(
    tmp_path: Path,
) -> None:
    """Served page + real Chromium: the task panel keeps main.css's
    look (the page foreground over the user bubble's neutral wash, no
    outline, its label in the thinking text's dim foreground) under the
    remote palette; chat headers are plain rows with no fill of their
    own; history rows are flat, carry no per-chat colour and are one
    line of text with no fold button."""
    with live_remote_server(tmp_path) as port:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--ignore-certificate-errors"])
            try:
                page = browser.new_page(
                    ignore_https_errors=True,
                    viewport={"width": 1400, "height": 900},
                )
                goto_retrying_network_change(
                    page,
                    f"https://127.0.0.1:{port}/",
                    wait_until="domcontentloaded",
                )
                page.wait_for_selector("#output", state="attached")
                count = page.evaluate(_INJECT_PAGE_JS)
                assert count >= 9, "transcript injection failed"
                page.wait_for_selector(
                    "#history-list .sidebar-empty, #history-list .sidebar-item",
                    state="attached",
                    timeout=60000,
                )
                page.evaluate(_SHIELD_HISTORY_JS)
                for attempt in range(3):
                    page.evaluate(_INJECT_HISTORY_JS, {})
                    try:
                        page.wait_for_selector(
                            "#history-list .running-item",
                            state="attached",
                            timeout=10000,
                        )
                        break
                    except PlaywrightTimeoutError:
                        if attempt == 2:
                            raise
                # The idle chat's panel starts collapsed: the row is
                # hidden under its chat header until the header opens
                # the panel.
                group_probe = page.evaluate(
                    """() => {
                        const g = document.querySelector(
                            '#history-list .history-chat-group'
                        );
                        const row = document.querySelector(
                            '#history-list .running-item'
                        );
                        return {
                            collapsed: g.classList.contains(
                                'collapsed'
                            ),
                            headerText: g.querySelector(
                                '.history-chat-title'
                            ).textContent,
                            titleLines: g.querySelector(
                                '.history-chat-title'
                            ).getBoundingClientRect().height / parseFloat(
                                getComputedStyle(
                                    g.querySelector('.history-chat-title')
                                ).lineHeight
                            ),
                            headerBg: getComputedStyle(
                                g.querySelector('.history-chat-header')
                            ).backgroundColor,
                            headerTooltip: g.querySelector(
                                '.history-chat-header'
                            ).getAttribute('data-tooltip'),
                            headerTitleAttr: g.querySelector(
                                '.history-chat-header'
                            ).hasAttribute('title'),
                            rowHidden: row.offsetParent === null,
                        };
                    }"""
                )
                assert group_probe["collapsed"] is True, (
                    "an idle chat's panel must start collapsed: " + repr(group_probe)
                )
                assert group_probe["rowHidden"] is True, (
                    "a collapsed chat panel must hide its task rows: " + repr(group_probe)
                )
                assert group_probe["headerText"] == "Test task", (
                    "the chat header shows the chat's first task text: " + repr(group_probe)
                )
                assert group_probe["titleLines"] == pytest.approx(1, abs=0.1), (
                    "a short title takes one line: " + repr(group_probe)
                )
                assert _alpha_of(group_probe["headerBg"]) == 0, (
                    "the chat header is a plain row with no fill of its own: "
                    + repr(group_probe)
                )
                assert group_probe["headerTooltip"] == "Test task", (
                    "the chat header's tooltip is its whole title: " + repr(group_probe)
                )
                assert group_probe["headerTitleAttr"] is False, (
                    "the chat header carries no title attribute: " + repr(group_probe)
                )
                # Under the pointer the header lights with a faint
                # neutral fill, never an accent band.
                header = page.locator("#history-list .history-chat-header").first
                header.hover()
                # The fill fades in over --dur-base: read it once the
                # background transition has run to its end.
                header.evaluate(
                    "el => Promise.all(el.getAnimations().map(a => a.finished))"
                )
                hover_bg = header.evaluate("el => getComputedStyle(el).backgroundColor")
                page.mouse.move(0, 0)
                assert 0.03 <= _alpha_of(hover_bg) <= 0.1, hover_bg
                # The light theme's ink is the blue-black #0b0f14
                # (chroma 9); an accent band is far more saturated.
                assert _chroma_of(hover_bg) <= 12, hover_bg
                page.evaluate(_EXPAND_GROUP_JS)
                page.wait_for_selector(
                    "#history-list .running-item",
                    state="visible",
                    timeout=10000,
                )
                # The shield must hold: replay the exact dispatch the
                # server shim uses for a pushed history refresh (empty
                # real DB ⇒ empty sessions) across every plausible
                # generation and assert the injected row survives.
                # Without the shield this deterministically clears
                # ``#history-list`` — the race that flaked this test
                # under parallel suite runs.
                survived = page.evaluate(
                    """() => {
                        for (let g = 0; g <= 60; g++) {
                            window.dispatchEvent(new MessageEvent(
                                'message',
                                {data: {type: 'history', offset: 0,
                                        generation: g, sessions: []}},
                            ));
                        }
                        return !!document.querySelector(
                            '#history-list .running-item'
                        );
                    }"""
                )
                assert survived, (
                    "server-pushed history refresh clobbered the "
                    "injected history row despite the dispatch shield"
                )
                # Only chat headers have a fold button. A finished
                # task's row carries one delete button (its
                # inline Delete / Cancel confirmation stays hidden), in
                # its "…" menu.
                buttons_probe = page.evaluate(
                    """() => {
                        const row = document.querySelector(
                            '#history-list .running-item'
                        );
                        return {
                            deleteButtons: row.querySelectorAll(
                                '.sidebar-item-delete'
                            ).length,
                            foldButtons: row.querySelectorAll(
                                '.sidebar-item-collapse'
                            ).length,
                        };
                    }"""
                )
                assert buttons_probe["deleteButtons"] == 1, (
                    "a finished task's panel renders one delete button: " + repr(buttons_probe)
                )
                assert buttons_probe["foldButtons"] == 0, (
                    "a history panel has no fold button: " + repr(buttons_probe)
                )
                # The task panel must hug its content: no
                # forced min-height and no oversized padding leaving
                # blank bands above/below the task text.
                spacing_probe = page.evaluate(
                    """() => {
                        const row = document.querySelector(
                            '#history-list .running-item'
                        );
                        const text = row.querySelector(
                            '.sidebar-item-text'
                        );
                        const sub = row.querySelector('.sidebar-item-sub');
                        const actions = row.querySelector(
                            '.sidebar-item-actions'
                        );
                        const cs = getComputedStyle(row);
                        const rowBox = row.getBoundingClientRect();
                        const textBox = text.getBoundingClientRect();
                        return {
                            minHeight: cs.minHeight,
                            paddingTop: parseFloat(cs.paddingTop),
                            paddingBottom: parseFloat(
                                cs.paddingBottom
                            ),
                            spaceAbove: textBox.top - rowBox.top,
                            spaceBelow:
                                rowBox.bottom - sub.getBoundingClientRect().bottom,
                            actionsOpen:
                                actions.matches(':popover-open'),
                            actionsHeight:
                                actions.getBoundingClientRect().height,
                        };
                    }"""
                )
                assert spacing_probe["minHeight"] in ("0px", "auto"), (
                    "a history panel must not reserve a min-height: " + repr(spacing_probe)
                )
                assert spacing_probe["paddingTop"] <= 8, (
                    "history panel must not pad extra space above "
                    "the task text: " + repr(spacing_probe)
                )
                assert spacing_probe["paddingBottom"] <= 8, (
                    "history panel must not pad extra space below "
                    "the task text: " + repr(spacing_probe)
                )
                # The blank band between the panel edge and the task
                # text itself must stay small: padding plus border
                # plus at most a few px of flex centering slack.
                assert spacing_probe["spaceAbove"] <= 12, (
                    "extra space above the task text in a history panel: " + repr(spacing_probe)
                )
                # Nothing lies under the task text and its small line:
                # the action strip is the row's "…" menu, closed and
                # out of the row's flow, so the same small band is all
                # that remains below them.
                assert spacing_probe["spaceBelow"] <= 12, (
                    "extra space below the task text in a history panel: " + repr(spacing_probe)
                )
                assert spacing_probe["actionsOpen"] is False, (
                    "the row's menu is closed until its button opens it: " + repr(spacing_probe)
                )
                assert spacing_probe["actionsHeight"] == 0, (
                    "a closed menu takes no room in the panel: " + repr(spacing_probe)
                )
                # The pointer has not been on the row: the style probe
                # reads the row's own fill, not its :hover background.
                probes = page.evaluate(_PROBE_STYLES_JS)
                # The legacy flat list: Group by: None in the menu of
                # the button right of the search box switches to it,
                # and its rows carry no per-chat colour bar (computed
                # style, not just the declaration).  Group by: Chat
                # brings the chat panels back.
                pick_filter_option(page, "group", "None")
                legacy = page.evaluate(_LEGACY_VIEW_PROBE_JS)
                pick_filter_option(page, "group", "Chat")
                legacy["restoredGroups"] = page.locator(
                    "#history-list .history-chat-group"
                ).count()
            finally:
                browser.close()

    assert legacy["buttonVisible"] is True, repr(legacy)
    assert legacy["buttonLeft"] >= legacy["searchRight"], (
        "the Filter and group button sits to the right of the search box: " + repr(legacy)
    )
    assert legacy["legacyClass"] is True and legacy["groups"] == 0, (
        "the legacy view is a flat list: " + repr(legacy)
    )
    assert legacy["borderRightWidth"] == legacy["borderLeftWidth"] == "1px", (
        "the legacy row carries no per-chat colour bar: " + repr(legacy)
    )
    # No row is outlined: the row of the task the chat on screen is
    # bound to is marked by the selection fill of
    # ``.running-item.history-active-task`` alone (pinned by
    # test_history_panel_tints).
    assert _alpha_of(legacy["borderRightColor"]) == 0, (
        "the legacy row's outline is transparent: " + repr(legacy)
    )
    assert _alpha_of(legacy["borderLeftColor"]) == 0, (
        "the legacy row's outline is transparent: " + repr(legacy)
    )
    assert legacy["inlineStyle"] is None, (
        "the legacy row carries no inline colour: " + repr(legacy)
    )
    assert legacy["restoredGroups"] >= 1, (
        "Group by: Chat restores the chat panels: " + repr(legacy)
    )
    assert float(probes["taskPanelFontSize"].removesuffix("px")) == pytest.approx(
        15, abs=0.01
    ), (
        "the task text is the transcript's prose size, --fs-prose "
        "(1.154rem of the injected 13px root size): " + repr(probes)
    )
    assert probes["thinkColor"] != "MISSING", (
        "the injected transcript must render a .think text block: " + repr(probes)
    )
    assert probes["taskPanelHeaderColor"] == probes["thinkColor"], (
        "the task panel header must use the SAME foreground as the "
        "thinking text (main.css .task-panel-h: var(--dim)): " + repr(probes)
    )
    assert probes["taskPanelColor"] == probes["fgColor"], (
        "the task text reads like a user message, in the page foreground "
        "(main.css .task-panel-text: var(--fg)): " + repr(probes)
    )
    # The thinking text is plain text inside the Thoughts panel, with no
    # tint of its own; the task panel alone is the user's bubble: a wash
    # of the brand gradient (--grad-brand-soft: its three hues at 12% in
    # this light page) over glass, under a subtle 1px hairline.
    assert _alpha_of(probes["thinkBg"]) == 0, (
        "the thinking text paints no background of its own: " + repr(probes)
    )
    wash = re.findall(r"color\(srgb [\d.]+ [\d.]+ [\d.]+ / ([\d.]+)\)", probes["taskPanelWash"])
    assert probes["taskPanelWash"].startswith("linear-gradient(") and wash == ["0.12"] * 3, (
        "the task panel wash is the brand gradient at 12%: " + repr(probes)
    )
    assert 0 < _alpha_of(probes["taskPanelBg"]) < 1, (
        "the wash lies over glass, not over an opaque fill: " + repr(probes)
    )
    assert probes["taskPanelBorderStyle"] == "solid", probes
    assert probes["taskPanelBorderWidth"] == "1px", (
        "the task panel carries a 1px hairline: " + repr(probes)
    )
    assert 0 < _alpha_of(probes["taskPanelBorderColor"]) <= 0.3, (
        "the task panel's hairline is subtle, a faint line: " + repr(probes)
    )

    row = probes["row"]
    assert row != "MISSING", "history row was not rendered"
    accent = probes["oldAccent"]
    assert row["borderLeftWidth"] != "4px", (
        f"the per-chat left border is gone; row: {row}"
    )
    assert row["borderLeftColor"] != accent, (
        f"nothing on the row may carry the old per-chat color {accent}; row: {row}"
    )
    assert row["backgroundColor"] != accent, (
        f"row background must not be the per-chat pastel; row: {row}"
    )
    # A flat row: no fill of its own; the page's editor.foreground (the
    # light palette's #0b0f14, the default theme) rather than a colour
    # of its own.
    assert row["backgroundColor"] == "rgba(0, 0, 0, 0)", row
    assert row["color"] == probes["fgColor"] == "rgb(11, 15, 20)", (
        f"row text must be the editor foreground; row: {row}"
    )


# A task text far longer than the history panel is wide.
_LONG_TASK = (
    "Measure how long the nightly import takes on every shard, compare it with "
    "last week's run and write the ten slowest tables into the report"
)

# A row of the Chats panel (a chat header or a task panel): its text's
# line, the small line under it, its "…" button and its menu.
_PROBE_ROW_LINE_JS = r"""row => {
  const text = row.querySelector(
    ':scope > .sidebar-item-text, :scope > .history-chat-title');
  const sub = row.querySelector(':scope > .sidebar-item-sub');
  const more = row.querySelector(':scope > .sidebar-item-more');
  const menu = row.querySelector(':scope > .sidebar-item-actions');
  const rowBox = row.getBoundingClientRect();
  const textBox = text.getBoundingClientRect();
  const subBox = sub.getBoundingClientRect();
  const moreBox = more.getBoundingClientRect();
  return {
    textLines: textBox.height / parseFloat(getComputedStyle(text).lineHeight),
    // Cut at the end of its one line, or after the last line of a clamp.
    ellipsized: getComputedStyle(text).webkitLineClamp === 'none'
      ? text.scrollWidth > text.clientWidth
        && getComputedStyle(text).textOverflow === 'ellipsis'
      : text.scrollHeight > text.clientHeight,
    aroundText: rowBox.height - textBox.height - subBox.height,
    subText: sub.textContent,
    subLines: subBox.height / parseFloat(getComputedStyle(sub).lineHeight),
    subUnderText: subBox.top >= textBox.bottom - 0.5 && subBox.left === textBox.left,
    subSmaller: parseFloat(getComputedStyle(sub).fontSize)
      < parseFloat(getComputedStyle(text).fontSize),
    moreOnTextLine: moreBox.top < textBox.bottom && moreBox.bottom > textBox.top,
    moreAfterText: moreBox.left >= textBox.right - 0.5,
    moreInsideRow: moreBox.right <= rowBox.right,
    menuOpen: menu.matches(':popover-open'),
    menuHeight: menu.getBoundingClientRect().height,
  };
}"""

# The open menu of a row: where it hangs and what each of its lines
# shows.
_PROBE_ROW_MENU_JS = r"""row => {
  const box = el => el.getBoundingClientRect();
  const more = row.querySelector(':scope > .sidebar-item-more');
  const menu = row.querySelector(':scope > .sidebar-item-actions');
  // The text a pseudo-element draws ('' when it draws none).
  const drawn = (el, pseudo) => {
    const content = getComputedStyle(el, pseudo).content;
    return /^".*"$/.test(content) ? content.slice(1, -1) : '';
  };
  const probe = document.createElement('i');
  probe.style.color = 'var(--error)';
  document.body.appendChild(probe);
  const errorColor = getComputedStyle(probe).color;
  probe.remove();
  const shown = [...menu.children].filter(el => el.getClientRects().length > 0);
  return {
    open: menu.matches(':popover-open'),
    label: menu.getAttribute('aria-label'),
    opener: more.getAttribute('aria-label'),
    belowButton: box(menu).top - box(more).bottom,
    rightEdges: box(menu).right - box(more).right,
    insideWindow: box(menu).left >= 0 && box(menu).top >= 0
      && box(menu).right <= innerWidth && box(menu).bottom <= innerHeight,
    tops: shown.map(el => box(el).top),
    buttons: shown.filter(el => el.tagName === 'BUTTON').map(el => ({
      name: drawn(el, '::after'),
      label: el.getAttribute('aria-label'),
      height: box(el).height,
      nameWidth: box(el).width - box(el.querySelector('svg')).width,
      icon: [box(el.querySelector('svg')).width, box(el.querySelector('svg')).height],
      destructive: getComputedStyle(el, '::after').color === errorColor,
    })),
    notes: shown.filter(el => el.tagName !== 'BUTTON').map(el => {
      const lead = el.querySelector('.sidebar-item-launched') || el;
      return drawn(lead, '::before') + el.textContent;
    }),
  };
}"""

_MENU_IS_OPEN_JS = (
    "row => row.querySelector(':scope > .sidebar-item-actions').matches(':popover-open')"
)


def _open_row_menu(row: Locator) -> dict[str, Any]:
    """Open the "…" menu of *row* as a user with a mouse does; returns its probe."""
    row.hover()
    row.locator(":scope > .sidebar-item-more").click()
    menu: dict[str, Any] = row.evaluate(_PROBE_ROW_MENU_JS)
    return menu


def _assert_two_line_row(line: dict[str, Any], what: str, text_lines: int = 1) -> None:
    """*line* (``_PROBE_ROW_LINE_JS``) is a long text cut with an
    ellipsis after *text_lines* lines, the "…" button at the end of its
    first line, over one smaller line, with the row's menu closed."""
    assert line["textLines"] == pytest.approx(text_lines, abs=0.1), f"{what}: {line}"
    assert line["ellipsized"] is True, f"{what}: a long text is cut with an ellipsis: {line}"
    assert line["subLines"] == pytest.approx(1, abs=0.1), f"{what}: {line}"
    assert line["subUnderText"] is True, f"{what}: the small line is under the text: {line}"
    assert line["subSmaller"] is True, f"{what}: the small line's font is smaller: {line}"
    assert line["aroundText"] <= 16, f"{what}: the row is as tall as its two lines: {line}"
    assert line["moreOnTextLine"] and line["moreAfterText"] and line["moreInsideRow"], (
        f'{what}: the "…" button ends the text\'s line: {line}'
    )
    assert line["menuOpen"] is False and line["menuHeight"] == 0, (
        f"{what}: the menu takes no room until it is opened: {line}"
    )


def _assert_row_menu(
    menu: dict[str, Any], label: str, names: list[str], notes: list[str],
) -> None:
    """*menu* (``_PROBE_ROW_MENU_JS``) hangs under its button and lists
    the buttons *names*, the destructive one last, then the lines
    matching the patterns *notes*."""
    assert menu["open"] is True and menu["label"] == menu["opener"] == label, menu
    assert menu["belowButton"] == pytest.approx(4, abs=0.5), menu
    assert menu["rightEdges"] == pytest.approx(0, abs=0.5), menu
    assert menu["insideWindow"] is True, menu
    # One line per button and per note, from top to bottom.
    assert len(menu["tops"]) == len(names) + len(notes), menu
    assert menu["tops"] == sorted(set(menu["tops"])), menu
    assert [button["name"] for button in menu["buttons"]] == names, menu
    for button in menu["buttons"]:
        # The name drawn beside the icon is the button's accessible name.
        assert button["name"] == button["label"], menu
        assert button["nameWidth"] > 40, menu
        assert button["height"] >= 30, menu
        assert button["icon"] == [14, 14], menu
    assert [button["destructive"] for button in menu["buttons"]] == [
        *[False] * (len(names) - 1), True,
    ], menu
    for note, pattern in zip(menu["notes"], notes, strict=True):
        assert re.fullmatch(pattern, note), menu


@pytest.mark.timeout(180)
def test_live_history_rows_show_time_and_machine_below_the_title(
    tmp_path: Path,
) -> None:
    """Served page + real Chromium: a chat header and a task panel of
    the task history show the time and machine under an ellipsized
    title (a chat's wraps onto a second line before it is cut, a
    task's is one line). The right end of its first line holds the "…"
    button, after the fold chevron on a header.  The "…" button opens
    the row's menu under it: one named
    line per action, the destructive one last, then when the task was
    launched and the machine it ran on (the daemon's own for a task
    that ran here).  Choosing a line closes the menu and acts on the
    row; Escape closes the menu and nothing else.

    The layout is measured from real layout boxes of the remote webapp
    exactly as ``RemoteAccessServer`` serves it (``body.remote-chat``
    + remote-codex.css).
    """
    with live_remote_server(tmp_path) as port:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--ignore-certificate-errors"])
            try:
                page = browser.new_page(
                    ignore_https_errors=True,
                    viewport={"width": 1400, "height": 900},
                )
                goto_retrying_network_change(
                    page,
                    f"https://127.0.0.1:{port}/",
                    wait_until="domcontentloaded",
                )
                assert page.evaluate("document.body.classList.contains('remote-chat')"), (
                    "the served page must be the remote webapp"
                )
                page.wait_for_selector(
                    "#history-list .sidebar-empty, #history-list .sidebar-item",
                    state="attached",
                    timeout=60000,
                )
                page.evaluate(_SHIELD_HISTORY_JS)
                long_remote_task = {
                    "title": _LONG_TASK,
                    "preview": _LONG_TASK,
                    "machine": "gpu-box",
                }
                for attempt in range(3):
                    page.evaluate(_INJECT_HISTORY_JS, long_remote_task)
                    try:
                        page.wait_for_selector(
                            "#history-list .running-item", state="attached", timeout=10000,
                        )
                        break
                    except PlaywrightTimeoutError:
                        if attempt == 2:
                            raise
                header = page.locator("#history-list .history-chat-header")
                task = page.locator("#history-list .running-item")
                header_line = header.evaluate(_PROBE_ROW_LINE_JS)
                header_menu = _open_row_menu(header)
                # Choosing a line of the menu closes it and acts on the
                # row: the pencil turns the title into a text box, which
                # Escape turns back.
                header.locator(":scope > .sidebar-item-actions > .history-chat-rename").click()
                rename_box = header.locator(".history-chat-title-input")
                rename_box.wait_for(state="visible", timeout=10000)
                header_menu_left_open = header.evaluate(_MENU_IS_OPEN_JS)
                page.keyboard.press("Escape")
                rename_box.wait_for(state="detached", timeout=10000)
                # The chevron left of the "…" button unfolds the chat's task rows.
                header.locator(":scope > .history-chat-collapse").click()
                task.wait_for(state="visible", timeout=10000)
                task_line = task.evaluate(_PROBE_ROW_LINE_JS)
                task_menu = _open_row_menu(task)
                page.keyboard.press("Escape")
                task_menu_left_open = task.evaluate(_MENU_IS_OPEN_JS)
                task_listed_after_escape = task.is_visible()
                # A chat that ran here names the machine of the daemon serving the page.
                page.evaluate(_INJECT_HISTORY_JS, {"title": "a task that ran here"})
                expect(header.locator(".sidebar-item-machine")).to_have_text(
                    local_machine_name(), timeout=10000,
                )
                local_menu = _open_row_menu(header)
                # A running task's line counts down the newest estimate
                # of its time left in days, hours and minutes.
                page.keyboard.press("Escape")
                eta_at = page.evaluate("Date.now()") + (26 * 60 + 3) * 60_000 + 30_000
                page.evaluate(
                    _INJECT_HISTORY_JS,
                    {"is_running": True, "machine": "gpu-box", "etaAt": eta_at},
                )
                expect(task.locator(".sidebar-item-sub")).to_have_text(
                    "1d 2h 4m left · gpu-box", timeout=10000,
                )
                expect(header.locator(".sidebar-item-sub")).to_have_text(
                    "1d 2h 4m left · gpu-box", timeout=10000,
                )
                # A running row without an estimate (a daemon of an earlier
                # release sends none) promises none; a task of this machine
                # names no machine.
                page.evaluate(_INJECT_HISTORY_JS, {"is_running": True})
                expect(task.locator(".sidebar-item-sub")).to_have_text(
                    "running", timeout=10000,
                )
            finally:
                browser.close()

    # Under the separator of its day the line ends with the hour and
    # minute the task ended.
    ended = r"done · gpu-box · \d\d:\d\d(\s[AP]M)?"
    _assert_two_line_row(header_line, "chat header", text_lines=2)
    assert re.fullmatch(ended, header_line["subText"]), header_line
    _assert_row_menu(
        header_menu,
        "Chat actions",
        ["Favourite chat", "Pin chat", "Edit the chat summary", "Delete chat"],
        [r"Last task .+ ago", r"on gpu-box"],
    )
    assert header_menu_left_open is False, "choosing a line closes the menu"
    _assert_two_line_row(task_line, "task panel")
    assert re.fullmatch(ended, task_line["subText"]), task_line
    _assert_row_menu(
        task_menu,
        "Task actions",
        ["Favourite task", "Pin task", "Copy task to clipboard", "Delete task"],
        [r"Launched .+ ago", r"on gpu-box"],
    )
    assert task_menu_left_open is False, "Escape closes the menu"
    assert task_listed_after_escape is True, "Escape closes the menu only"
    assert local_menu["notes"][-1] == f"on {local_machine_name()}", local_menu

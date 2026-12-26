# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Served page + real Chromium: the High contrast palettes and the strip on a phone.

* The Chats strip's High contrast button paints the dark palette at
  full contrast on the dark theme (black canvas, white text, white
  primary button) and the light palette at full contrast on the light
  theme (white canvas, black text, black primary button); a second
  press restores the standard palettes (``#f8fafc`` canvas with a
  ``#1f6fe5`` button, ``#0b0f14`` canvas with an ``#4d9fff`` button),
  and the button keeps its name.  The page inlines the palette block
  once.
* In each of the four palettes the coloured text of a tool card (a
  diff's changed words, the path link, the argument text and its faint
  label) and the faint label of a side-panel section keep 4.5:1
  against the fill painted behind them.
* A failure keeps its red: the label of a failed ``/ask`` answer is
  the failure colour, and a failed result inside its tool call has the
  wash of a failed result that stands alone.
* At a phone width both drop-downs of the strip along the top of
  the window (machine, working directory) share ONE row whatever their
  lengths: a machine name that fits in its half of the row is shown
  whole and the directory takes the rest, two long names halve the
  row, and what does not fit is cut with an ellipsis: a machine name
  loses its end, a directory its beginning (the last folder stays in
  view).  Each name's down chevron follows it directly.
* At a phone width the strip is the last thing in the window, from
  edge to edge, and the tab row (shown once the chat has a sub-agent's
  tab beside it) heads the window, clear of its top edge, with the
  transcript right under it.  In a wide window the tab row stands
  under the grip of the chat pane, which lies against the window's top
  edge, and the strip lies along the window's bottom edge as well.
* The tab row opens for a sub-agent that stays, and only for one: the
  sub-agent a daemon starts right after a Send for the task's first
  progress report is over 100 ms later with a fast model, and its tab
  then moves the transcript by nothing; the tab of one that stays is
  in the row at once and the row opens by a glide, never in one frame.
* High contrast, dark and light, lets nothing through: the back of a
  day label of the Chats list, under which the chats of its day
  scroll, and the phone's bar of four screens are opaque there, and
  see-through in the standard palettes.  (This one runs the page of
  ``scripts/ui_smoothness``, whose daemon has chats of several days.)
  A browser that cannot blur what lies under a surface is given the
  same opaque fills by the stylesheets' ``@supports not
  (backdrop-filter ...)`` blocks, which no test reaches: in Chromium,
  the one browser the tests run, no switch was found that takes
  ``backdrop-filter`` away (``CSS.supports`` stays true under
  ``--disable-blink-features=CSSBackdropFilter``, ``=BackdropFilter``
  and ``--disable-features=BackdropFilter``).
"""

from __future__ import annotations

import io
import itertools
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image
from playwright.sync_api import Page, sync_playwright

from kiss.server.web_server import _HIGH_CONTRAST_VARS_CSS, _build_html
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.webapp.test_chat_smoothness import REPO, _bring_composer, _harness
from kiss.tests.webapp.test_codex_task_panel_style import live_remote_server
from kiss.tests.webapp.test_pane_layout import (
    _CHEVRONS_JS,
    _assert_chevrons_follow_the_names,
)

_HIDE_AUTH_JS = "() => { document.getElementById('auth-modal').style.display = 'none'; }"

_PROBE_JS = """() => {
  const cs = (sel, prop) => getComputedStyle(document.querySelector(sel))[prop];
  return {
    light: document.body.classList.contains('light-theme'),
    high: document.body.classList.contains('high-contrast'),
    bodyBg: cs('body', 'backgroundColor'),
    bodyFg: cs('body', 'color'),
    send: cs('#send-btn', 'backgroundColor'),
    contrastLabel: document.getElementById('contrast-btn').getAttribute('aria-label'),
    themeLabel: document.getElementById('theme-btn').getAttribute('aria-label'),
  };
}"""

_STRIP_JS = """() => {
  const s = document.getElementById('top-strip').getBoundingClientRect();
  // Whether the characters [from, to) of the label's text lie inside
  // the label's box: a cut label clips the others behind its ellipsis.
  const inside = (label, from, to) => {
    if (!label.firstChild) return false;
    const range = document.createRange();
    range.setStart(label.firstChild, from);
    range.setEnd(label.firstChild, to);
    const r = range.getBoundingClientRect();
    const l = label.getBoundingClientRect();
    return r.width > 0 && r.left >= l.left - 1 && r.right <= l.right + 1;
  };
  // A drop-down is measured by its button, which shows the name.
  const box = id => {
    const button = document.querySelector('#' + id + '-wrap .strip-select-btn');
    const label = button.querySelector('.strip-select-label');
    const r = button.getBoundingClientRect();
    const n = label.textContent.length;
    return {left: r.left, right: r.right, top: r.top, width: r.width,
            shown: label.textContent, cut: label.scrollWidth > label.clientWidth,
            direction: getComputedStyle(label).direction,
            startShown: inside(label, 0, Math.min(n, 6)),
            endShown: inside(label, Math.max(0, n - 6), n)};
  };
  return {
    viewport: window.innerWidth,
    strip: {left: s.left, right: s.right, top: s.top, bottom: s.bottom, height: s.height},
    machine: box('chat-machine'),
    workdir: box('chat-workdir'),
  };
}"""

# Names the machine and a long working directory the way the daemon
# does (a ``configData`` frame) and measures the strip in the same
# task.  The page repaints both drop-downs when a daemon reply such as
# ``machines`` arrives, so a measurement taken by a later ``evaluate``
# can see the daemon's own names instead of these.
_LONG_DIR = "/home/someone/projects/a-very-long-directory-name/deeper"
_PHONE_STRIP_JS = (
    """machine => {
  const dir = '"""
    + _LONG_DIR
    + """';
  window.dispatchEvent(new MessageEvent('message', {data: {
    type: 'configData', machine,
    config: {work_dir: dir, recent_work_dirs: [{path: dir, ts: 1}]}}}));
  return ("""
    + _STRIP_JS
    + """)();
}"""
)


# A sub-agent of the chat on screen starts: its tab stands beside the
# chat's, so the tab row shows.
_OPEN_SUBAGENT_JS = """() => {
  window.dispatchEvent(new MessageEvent('message', {data: {
    type: 'openSubagentTab', tab_id: 'sub-1', description: 'A sub-agent',
    parent_tab_id: window._testApi.getActiveTabId()}}));
}"""
# Where the tab row, the transcript and the strip lie in the window.
_ROWS_JS = """() => {
  const box = id => {
    const r = document.getElementById(id).getBoundingClientRect();
    return {top: r.top, bottom: r.bottom, height: r.height};
  };
  const grip = document.querySelector('.pane-grip[data-pane="chat"]').getBoundingClientRect();
  return {tabs: box('tab-bar'), output: box('output'), strip: box('top-strip'),
          composer: box('input-area'), app: box('app'), grip: [grip.top, grip.bottom],
          viewport: window.innerHeight};
}"""

# One Bash call and one Edit call with their cards opened (the coloured
# text of a tool card, each kind on its own fill), then the failures: a
# Read call whose result failed, an error that stands alone and a
# failed /ask answer; last a Bash call that is still running, with its
# Stop button.
_TOOL_CARDS_JS = """() => {
  const add = ev => window._testApi.processEvent(ev);
  add({type: 'tool_call', name: 'Bash', command: 'ls', description: 'List the files'});
  add({type: 'tool_result', content: 'main.css', is_error: false});
  add({type: 'tool_call', name: 'Edit', path: 'media/main.css',
       old_string: 'border-radius: 6px;', new_string: 'border-radius: var(--radius-md);'});
  add({type: 'tool_call', name: 'Read', path: 'media/missing.css'});
  add({type: 'tool_result', content: 'ENOENT: no such file', is_error: true});
  add({type: 'error', text: 'boom'});
  add({type: 'ask_answer', question: 'Why?', text: 'No answer.', success: false});
  add({type: 'tool_call', name: 'Bash', command: 'make', description: 'Build'});
  document.querySelectorAll('.ev.tc.collapsed > .tc-h').forEach(h => h.click());
}"""
# The text pinned at 4.5:1: a tool card's coloured text, the dim
# argument text and its faint label on the card's sunken fill, the
# faint label of a side-panel section, and the Stop glyph of a step
# that is running.
_PINNED_TEXT = (
    ".diff-hl-del",
    ".diff-hl-add",
    ".tc-b .tp",
    ".tc-arg",
    ".tc-arg-name",
    "#meta-panel .meta-section-toggle > span",
    ".tc[data-start-ms]:not([data-time-done]) > .panel-stop-btn",
)

# The colours of the failures: the failure colour itself, the label of
# the failed answer, and the fill of a failed result inside its tool
# call and of one that stands alone.
_FAILURE_COLOURS_JS = """() => {
  const style = selector => getComputedStyle(document.querySelector(selector));
  const probe = document.createElement('span');
  probe.style.color = 'var(--status-fail)';
  document.body.appendChild(probe);
  const statusFail = getComputedStyle(probe).color;
  probe.remove();
  return {
    statusFail,
    answerLabel: style('.ask-answer.failed .ask-answer-label').color,
    resultInCall: style('.tc > .tr.err').backgroundColor,
    resultAlone: style('#output > .tr.err').backgroundColor,
  };
}"""

# WCAG contrast of the selector's text against the [r, g, b] fill.  The
# text colour is painted over the fill, as see-through as it and its
# element are, so a translucent one blends.
_CONTRAST_JS = """([selector, fill]) => {
  const ctx = document.createElement('canvas').getContext('2d');
  const luminance = colour => {
    ctx.fillStyle = colour;
    ctx.fillRect(0, 0, 1, 1);
    const [r, g, b] = Array.from(ctx.getImageData(0, 0, 1, 1).data.slice(0, 3), c =>
      (c / 255 <= 0.04045 ? c / 255 / 12.92 : ((c / 255 + 0.055) / 1.055) ** 2.4));
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const {color, opacity} = getComputedStyle(document.querySelector(selector));
  const ground = luminance('rgb(' + fill + ')');
  ctx.globalAlpha = opacity;
  const [lighter, darker] = [ground, luminance(color)].sort((a, b) => b - a);
  return (lighter + 0.05) / (darker + 0.05);
}"""


def _low_contrast_text(page: Page) -> dict[str, float]:
    """The ``_PINNED_TEXT`` elements whose text is under 4.5:1 against the
    fill behind it (the most common pixel of the element), with the ratio.
    """
    low = {}
    for selector in _PINNED_TEXT:
        png = page.locator(selector).first.screenshot(animations="disabled")
        raw = Image.open(io.BytesIO(png)).convert("RGB").tobytes()
        fill = Counter(raw[i : i + 3] for i in range(0, len(raw), 3)).most_common(1)[0][0]
        ratio = page.evaluate(_CONTRAST_JS, [selector, list(fill)])
        if ratio < 4.5:
            low[selector] = round(ratio, 2)
    return low


def test_page_inlines_the_high_contrast_palettes_once() -> None:
    page = _build_html()
    assert page.count(_HIGH_CONTRAST_VARS_CSS) == 1
    assert "body.remote-chat.high-contrast {" in page
    assert "body.remote-chat.light-theme.high-contrast {" in page
    # A black canvas is the dark high-contrast palette's alone, a black
    # primary button the light one's.
    assert page.count("--theme-editor-background: #000000;") == 1
    assert page.count("--theme-button-background: #000000;") == 1


def _press_strip_button(page, button_id: str) -> None:
    page.evaluate(f"() => document.getElementById('{button_id}').click()")


@pytest.mark.timeout(180)
def test_live_contrast_toggle_and_phone_strip(tmp_path: Path) -> None:
    with live_remote_server(tmp_path) as port:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--ignore-certificate-errors"])
            try:
                page = browser.new_page(
                    ignore_https_errors=True, viewport={"width": 1400, "height": 900}
                )
                goto_retrying_network_change(page, f"https://127.0.0.1:{port}/", wait_until="load")
                page.wait_for_selector("#output", state="attached")
                page.evaluate(_HIDE_AUTH_JS)
                page.wait_for_function(
                    "() => getComputedStyle(document.getElementById('send-btn'))"
                    ".backgroundColor === 'rgb(31, 111, 229)'",
                    timeout=10000,
                )
                low_light = page.evaluate(_PROBE_JS)
                page.evaluate(_TOOL_CARDS_JS)
                failures = page.evaluate(_FAILURE_COLOURS_JS)
                low_text = {"light": _low_contrast_text(page)}
                _press_strip_button(page, "contrast-btn")
                page.wait_for_function(
                    "() => getComputedStyle(document.getElementById('send-btn'))"
                    ".backgroundColor === 'rgb(0, 0, 0)'",
                    timeout=10000,
                )
                high_light = page.evaluate(_PROBE_JS)
                low_text["high-contrast light"] = _low_contrast_text(page)
                _press_strip_button(page, "theme-btn")
                page.wait_for_function(
                    "() => getComputedStyle(document.getElementById('send-btn'))"
                    ".backgroundColor === 'rgb(255, 255, 255)'",
                    timeout=10000,
                )
                high_dark = page.evaluate(_PROBE_JS)
                low_text["high-contrast dark"] = _low_contrast_text(page)
                _press_strip_button(page, "contrast-btn")
                page.wait_for_function(
                    "() => getComputedStyle(document.getElementById('send-btn'))"
                    ".backgroundColor === 'rgb(77, 159, 255)'",
                    timeout=10000,
                )
                low_dark = page.evaluate(_PROBE_JS)
                low_text["dark"] = _low_contrast_text(page)
                stored = page.evaluate(
                    "() => [localStorage.getItem('kissRemoteTheme'),"
                    " localStorage.getItem('kissRemoteContrast')]"
                )

                # The phone layout: the machine name and the directory
                # share one row, a short name as much as a long one.
                page.set_viewport_size({"width": 390, "height": 844})
                # The style sheet follows the width at once; the page
                # itself a frame later, on its media query's change.
                page.wait_for_function(
                    "() => !document.body.classList.contains('remote-desktop')"
                )
                short_name = page.evaluate(_PHONE_STRIP_JS, "koushik-sorcar")
                phone_chevrons = page.evaluate(_CHEVRONS_JS)
                long_name = page.evaluate(
                    _PHONE_STRIP_JS, "a-machine-with-a-very-long-registered-name-indeed"
                )
                page.evaluate(_OPEN_SUBAGENT_JS)
                # The row is displayed at once and has opened (main.js: openTabStrip).
                page.wait_for_function(
                    "() => { const row = document.getElementById('tab-bar');"
                    " return row.getClientRects().length > 0 && !row.getAnimations().length; }"
                )
                phone_rows = page.evaluate(_ROWS_JS)
                page.set_viewport_size({"width": 1400, "height": 900})
                page.wait_for_function(
                    "() => document.body.classList.contains('remote-desktop')"
                )
                wide_rows = page.evaluate(_ROWS_JS)
            finally:
                browser.close()

    assert low_light["light"] and not low_light["high"], low_light
    assert low_light["contrastLabel"] == "High contrast", low_light
    assert low_light["themeLabel"] == "Dark mode", low_light
    # The standard light palette: #f8fafc canvas, #0b0f14 text, #1f6fe5 button.
    assert low_light["bodyBg"] == "rgb(248, 250, 252)", low_light
    assert low_light["bodyFg"] == "rgb(11, 15, 20)", low_light
    assert low_light["send"] == "rgb(31, 111, 229)", low_light

    # Light high contrast: white canvas, black text, black button.
    assert high_light["light"] and high_light["high"], high_light
    assert high_light["contrastLabel"] == "High contrast", high_light
    assert high_light["bodyBg"] == "rgb(255, 255, 255)", high_light
    assert high_light["bodyFg"] == "rgb(0, 0, 0)", high_light
    assert high_light["send"] == "rgb(0, 0, 0)", high_light

    # Dark high contrast: black canvas, white text, white button.
    assert not high_dark["light"] and high_dark["high"], high_dark
    assert high_dark["themeLabel"] == "Light mode", high_dark
    assert high_dark["bodyBg"] == "rgb(0, 0, 0)", high_dark
    assert high_dark["bodyFg"] == "rgb(255, 255, 255)", high_dark
    assert high_dark["send"] == "rgb(255, 255, 255)", high_dark

    # Low contrast again restores the standard dark palette: #0b0f14
    # canvas, #e7edf3 text, #4d9fff button.
    assert not low_dark["light"] and not low_dark["high"], low_dark
    assert low_dark["bodyBg"] == "rgb(11, 15, 20)", low_dark
    assert low_dark["bodyFg"] == "rgb(231, 237, 243)", low_dark
    assert low_dark["send"] == "rgb(77, 159, 255)", low_dark
    assert stored == ["dark", "low"], stored
    assert not any(low_text.values()), f"text under 4.5:1: {low_text}"

    # The failed answer's label is the failure red, not the body colour;
    # the failed result keeps its wash inside the tool call's card.
    assert failures["answerLabel"] == failures["statusFail"] != low_light["bodyFg"], failures
    assert failures["resultInCall"] == failures["resultAlone"] != "rgba(0, 0, 0, 0)", failures

    _assert_chevrons_follow_the_names(phone_chevrons)
    # One row inside the viewport: the machine, then the directory, the
    # long directory cut with an ellipsis at its beginning: its label (the
    # path between two left-to-right marks, which keep the leading "/" in
    # front) runs right to left, so the last folder stays in view.
    for shot in (short_name, long_name):
        assert shot["viewport"] == 390, shot
        assert shot["machine"]["width"] > 40, shot
        assert shot["workdir"]["width"] > 100, shot
        assert shot["machine"]["left"] >= 0 and shot["workdir"]["right"] <= 390, shot
        assert shot["machine"]["right"] < shot["workdir"]["left"], shot
        assert shot["machine"]["top"] == shot["workdir"]["top"], shot
        workdir = shot["workdir"]
        assert workdir["shown"] == f"\u200e{_LONG_DIR}\u200e" and workdir["cut"], shot
        assert workdir["direction"] == "rtl", shot
        assert workdir["endShown"] and not workdir["startShown"], shot
        assert shot["machine"]["direction"] == "ltr", shot
    # A name that fits in its half of the row is shown whole; a long one
    # is cut too (at its end) and the two halve the row, which stays one
    # line tall.
    assert short_name["machine"]["shown"] == "koushik-sorcar", short_name
    assert not short_name["machine"]["cut"], short_name
    assert short_name["machine"]["startShown"] and short_name["machine"]["endShown"], short_name
    assert long_name["machine"]["cut"], long_name
    assert long_name["machine"]["startShown"] and not long_name["machine"]["endShown"], long_name
    assert long_name["machine"]["width"] == pytest.approx(
        long_name["workdir"]["width"], abs=1
    ), long_name
    assert long_name["strip"]["height"] == short_name["strip"]["height"], (
        short_name,
        long_name,
    )

    # The strip spans the top edge of the window and the tab row begins
    # where it ends. The composer ends just above the 44px screen
    # switcher.
    for shot in (short_name, long_name):
        assert shot["strip"]["top"] == 0, shot
        assert (shot["strip"]["left"], shot["strip"]["right"]) == (0, 390), shot
    assert phone_rows["strip"]["top"] == 0, phone_rows
    assert phone_rows["tabs"]["top"] == phone_rows["strip"]["bottom"] > 0, phone_rows
    assert phone_rows["tabs"]["height"] > 0, phone_rows
    assert phone_rows["output"]["top"] == phone_rows["tabs"]["bottom"], phone_rows
    assert phone_rows["composer"]["bottom"] == 844 - 44, phone_rows
    assert phone_rows["app"]["bottom"] == phone_rows["viewport"] == 844, phone_rows
    # A wide window has the strip along its top edge, the grip of the
    # chat pane under the strip, the tab row and the transcript under
    # the grip, and the composer down to its bottom edge.
    assert wide_rows["strip"]["top"] == wide_rows["app"]["top"] == 0, wide_rows
    assert wide_rows["grip"][0] == wide_rows["strip"]["bottom"] > 0, wide_rows
    assert wide_rows["tabs"]["top"] == wide_rows["grip"][1] > 0, wide_rows
    assert wide_rows["output"]["top"] == wide_rows["tabs"]["bottom"], wide_rows
    assert wide_rows["composer"]["bottom"] == wide_rows["viewport"] == 900, wide_rows


# The least share of itself that a fill paints, 1 where it is opaque, for the back of a day
# label of the Chats list and for the phone's bar: of the colour, or of the colours of the
# gradient, that the browser computed.
_LEAST_SHARES_JS = """() => {
  const least = fill => Math.min(...fill.match(/(?:rgba?|color)\\([^()]*\\)/g).map(colour => {
    const numbers = colour.match(/[\\d.]+/g).map(Number);
    return numbers.length > 3 ? numbers[3] : 1;
  }));
  const label = document.querySelector('#history-list .history-day-sep');
  const bar = getComputedStyle(document.getElementById('phone-nav'));
  return {
    label: least(getComputedStyle(label, '::before').backgroundColor),
    bar: least(bar.backgroundImage === 'none' ? bar.backgroundColor : bar.backgroundImage),
  };
}"""


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_high_contrast_lets_nothing_through(theme: str) -> None:
    """A day label's back and the phone's bar are see-through, and opaque in high contrast."""
    harness = _harness("session")
    server, url = harness.serve_page(REPO)
    shares = {}
    try:
        with sync_playwright() as playwright:
            for contrast in ("low", "high"):
                stored = {"kissRemoteTheme": theme, "kissRemoteContrast": contrast}
                session = harness.Session(playwright, url, "phone", storage=stored)
                try:
                    session.page.wait_for_selector(
                        "#history-list .history-day-sep", state="attached"
                    )
                    shares[contrast] = session.page.evaluate(_LEAST_SHARES_JS)
                finally:
                    session.close()
    finally:
        server.shutdown()

    assert shares["low"]["label"] < 1 and shares["low"]["bar"] < 1, shares
    assert shares["high"] == {"label": 1, "bar": 1}, shares


# After every frame from now on: when it was drawn, the top of the
# transcript, and the height and opacity the tab row is drawn with (no
# height while it is not displayed).
_WATCH_ROWS_JS = """() => {
  const output = document.getElementById('output');
  const row = document.getElementById('tab-bar');
  const frames = window.__rows = [];
  const frame = at => {
    frames.push({at, top: output.getBoundingClientRect().top,
      row: row.getBoundingClientRect().height, opacity: Number(getComputedStyle(row).opacity)});
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}"""
# What a daemon sends after a Send for the task's first progress report,
# a sub-agent of the task, as a page received it (the events and their
# times: the wire log of the ux review of phase 4): the sub-agent's tab
# is announced, 20 ms later named, and, unless the sub-agent *stays*,
# it is over 100 ms after that.  `booked`: the tab was in the row's
# list, and the row displayed, in the task of its announcement.  The
# answer comes one second after the Send, with the frames.
_SUBAGENT_AT_SEND_JS = """stays => new Promise(done => {
  const tab = window.__daemon.posted.find(command => command.type === 'submit').tabId;
  const sub = tab + '__sub_sub-1';
  const seen = {frames: window.__rows, booked: null};
  const post = event => window.postMessage(event, '*');
  window.addEventListener('message', event => {
    if (event.data.type !== 'new_tab') return;
    seen.booked = !!document.querySelector('#tab-list [data-tab-id="' + sub + '"]') &&
      getComputedStyle(document.getElementById('tab-bar')).display !== 'none';
  });
  setTimeout(post, 80, {type: 'new_tab', task_id: 'sub-1', parent_tab_id: tab, taskId: ''});
  setTimeout(post, 100, {type: 'openSubagentTab', tab_id: sub, parent_tab_id: tab,
    description: 'Report on the task', task_id: 'sub-1', isSubagentTab: true});
  if (!stays) {
    setTimeout(post, 200, {type: 'status', running: false, tabId: sub});
    setTimeout(post, 200, {type: 'subagentDone', tab_id: sub, task_id: 'sub-1'});
  }
  setTimeout(() => done(seen), 1000);
})"""
# The row stands open for the sub-agent of _SUBAGENT_AT_SEND_JS, which
# is over now; with *back* the next one begins 80 ms later, while the
# row closes.  `closed`: in the task of that end the row said hidden
# and could not be reached; `gone`: the frames in which the row was
# drawn at 0.9 or more of its opacity with fewer tabs than before;
# `left`: what the closing left on the row.  The answer comes 700 ms
# after the end, with the frames from just before it.
_SUBAGENT_OVER_JS = """back => new Promise(done => {
  const tab = window.__daemon.posted.find(command => command.type === 'submit').tabId;
  const row = document.getElementById('tab-bar');
  const seen = {frames: window.__rows, closed: null, gone: 0, left: null};
  const post = event => window.postMessage(event, '*');
  window.addEventListener('message', event => {
    if (event.data.type !== 'subagentDone') return;
    seen.closed = row.style.display === 'none' && (row.inert || !row.getClientRects().length);
  });
  let drawn = 2;
  const frame = () => {
    const tabs = row.querySelectorAll('.chat-tab').length;
    const clear = row.getClientRects().length && Number(getComputedStyle(row).opacity) >= 0.9;
    if (clear && tabs < drawn) seen.gone += 1;
    drawn = tabs;
    if (!seen.left) requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  post({type: 'status', running: false, tabId: tab + '__sub_sub-1'});
  post({type: 'subagentDone', tab_id: tab + '__sub_sub-1', task_id: 'sub-1'});
  if (back) {
    setTimeout(post, 80, {type: 'new_tab', task_id: 'sub-2', parent_tab_id: tab, taskId: ''});
    setTimeout(post, 80, {type: 'openSubagentTab', tab_id: tab + '__sub_sub-2',
      parent_tab_id: tab, description: 'Report again', task_id: 'sub-2', isSubagentTab: true});
  }
  setTimeout(() => {
    seen.left = {inert: row.inert, animations: row.getAnimations().length,
      tabs: row.querySelectorAll('.chat-tab').length};
    done(seen);
  }, 700);
})"""


@pytest.mark.parametrize("profile", ["desktop", "phone", "tablet"])
@pytest.mark.parametrize("case", ["closes", "returns", "still"])
def test_the_tab_row_closes_by_the_glide_it_opened_with(profile: str, case: str) -> None:
    """The row of a sub-agent that is over gives its room back in steps; back, it turns round."""
    harness = _harness("session")
    server, url = harness.serve_page(REPO)
    try:
        with sync_playwright() as playwright:
            touch = "desktop" if profile == "desktop" else "phone"
            session = harness.Session(playwright, url, touch)
            try:
                if case == "still":
                    session.page.emulate_media(reduced_motion="reduce")
                if profile == "tablet":
                    # Its chat fills the window and it is then held the other
                    # way: the row begins at the window's top edge.
                    session.resize(1024, 768)
                    session.press("#app > .kiss-expand-btn")
                    session.resize(768, 1024)
                _bring_composer(session)
                session.press("#task-input")
                session.type("Tidy the settings module", delay_ms=8)
                session.page.evaluate("() => { window.__daemon.holdAt = 1; }")
                session.page.evaluate(_WATCH_ROWS_JS)
                session.press("#send-btn")
                session.page.wait_for_function("() => window.__daemon.sent > 0")
                opened = session.page.evaluate(_SUBAGENT_AT_SEND_JS, True)
                session.page.evaluate(_WATCH_ROWS_JS)
                session.page.wait_for_function("() => window.__rows.length > 0")
                seen = session.page.evaluate(_SUBAGENT_OVER_JS, case == "returns")
            finally:
                session.close()
    finally:
        server.shutdown()

    assert session.errors == []
    assert seen["closed"], "the row is not closed for the page in the task of the sub-agent's end"
    tabs = 2 if case == "returns" else 1
    assert seen["left"] == {"inert": False, "animations": 0, "tabs": tabs}, seen["left"]
    # From the Send on: the row came, stood open (`first`) and went.
    frames = opened["frames"] + seen["frames"]
    rest, first, last = frames[0]["top"], seen["frames"][0], frames[-1]
    tall, far = first["row"], first["top"] - rest
    assert tall > 20 and far > 20 and first["opacity"] == 1, (rest, first)
    # A glide of 200 ms that eases out is never faster than twice its mean pace.
    hops = [
        round(after["top"] - before["top"], 1)
        for before, after in itertools.pairwise(frames)
        if abs(after["top"] - before["top"]) > 2 * far * (after["at"] - before["at"]) / 200 + 1
    ]
    if case == "still":
        # Reduced motion: the row is there in one frame, and gone in one.
        assert hops == [round(far, 1), -round(far, 1)] and last["row"] == 0, (hops, last)
        return
    assert hops == [], f"the transcript moved in one frame by (px): {hops}"
    assert seen["gone"] == 0, "a tab was gone before its row had faded"
    if case == "closes":
        assert last["row"] == 0 and last["top"] == pytest.approx(rest, abs=0.5), (rest, last)
        return
    # Back while it closed: the row turned round where it was seen, and is open in full.
    lowest = min(frame["row"] for frame in seen["frames"])
    assert 0 < lowest < tall - 2, f"the row was {lowest} px at its lowest, of {tall}"
    assert last["row"] == pytest.approx(tall, abs=0.5) and last["opacity"] == 1, last
    assert last["top"] == pytest.approx(first["top"], abs=0.5), (first, last)


# The row stands open for the sub-agent of _SUBAGENT_AT_SEND_JS.  With
# *comes* a second one begins and, once its tab stands, a sub-agent of
# the first: its tab comes between the two.  Without, that one is over
# while its tab holds the focus.  `task`: what the page said in the
# task of the event: whether the tab is in its books (`open`), the
# tabs that anything which looks for a tab finds in its row (`live`),
# and of the tab that went that it is out of the document (`closed`),
# that the row's selected tab has the focus, and its `picture`, which
# fades where it stood: out of reach (`inert`), how many of its
# elements say what they were (`named`), and whether each of them is
# drawn as the tab's was just before (`look`: its text, its box in
# the tab to the pixel and its paint; a ring that turns is told by
# its paint, not by its angle; the two looks where they differ).  `frames`,
# from 50 ms before the event: when, the opacity the tab or its
# picture is drawn with (0 while neither is in the row) and where
# (`own`), where the tab after it stands, the transcript's top.
# `left`: the row 500 ms after.
_TAB_BETWEEN_JS = """comes => new Promise(done => {
  const tab = window.__daemon.posted.find(command => command.type === 'submit').tabId;
  const list = document.getElementById('tab-list');
  const output = document.getElementById('output');
  const one = tab + '__sub_sub-1';
  const id = one + '__sub_sub-3';
  const tabOf = of => list.querySelector('[data-tab-id="' + of + '"]');
  const pictured = () => list.querySelector(':scope > [data-leaving]');
  const paint = ['display', 'color', 'backgroundColor', 'backgroundImage', 'maskImage',
    'borderRadius', 'borderTopWidth', 'borderTopColor', 'fontFamily', 'fontSize', 'fontWeight',
    'lineHeight', 'paddingLeft', 'paddingTop', 'overflow', 'textOverflow', 'whiteSpace'];
  const look = root => [root, ...root.querySelectorAll('*')].map(part => {
    const style = getComputedStyle(part);
    const within = part === root || part.offsetParent === root;
    return [part.children.length ? '' : part.textContent, part.offsetWidth, part.offsetHeight,
      part === root ? 0 : part.offsetLeft - (within ? 0 : root.offsetLeft + root.clientLeft),
      part === root ? 0 : part.offsetTop - (within ? 0 : root.offsetTop + root.clientTop),
      ...paint.map(name => style[name])];
  });
  const same = (one, other) => one.length === other.length && one.every((part, i) =>
    part.every((value, j) => typeof value === 'number'
      ? Math.abs(value - other[i][j]) <= 1 : value === other[i][j]));
  const post = event => window.postMessage(event, '*');
  const begin = (task, parent) => {
    post({type: 'new_tab', task_id: task, parent_tab_id: parent, taskId: ''});
    post({type: 'openSubagentTab', tab_id: parent + '__sub_' + task, parent_tab_id: parent,
      description: 'Report ' + task, task_id: task, isSubagentTab: true});
  };
  const seen = {frames: [], task: null, left: null};
  let chip = tabOf(id);
  let stood = null;
  window.addEventListener('message', event => {
    const told = event.data.type === (comes ? 'new_tab' : 'subagentDone');
    if (!told || event.data.task_id !== 'sub-3') return;
    seen.task = {open: window._testApi.openTabs().some(open => open.id === id),
      live: list.querySelectorAll('.chat-tab, [role="tab"], [data-tab-id]').length};
    if (comes) {
      chip = tabOf(id);
      return;
    }
    const picture = pictured();
    const named = !picture ? 0 : [picture, ...picture.querySelectorAll('*')].filter(el =>
      ['class', 'id', 'role', 'tabindex', 'data-tab-id'].some(name => el.hasAttribute(name)));
    Object.assign(seen.task, {focus: document.activeElement.dataset.tabId === tab,
      closed: !chip.isConnected,
      picture: picture && {inert: picture.inert, named: named.length,
        look: same(stood, look(picture)) || [stood, look(picture)]}});
  });
  const frame = at => {
    const drawn = chip && chip.isConnected ? chip : pictured();
    seen.frames.push({at, chip: drawn ? Number(getComputedStyle(drawn).opacity) : 0,
      own: drawn ? drawn.getBoundingClientRect().left : null,
      left: tabOf(tab + '__sub_sub-2').getBoundingClientRect().left,
      top: output.getBoundingClientRect().top});
    if (!seen.left) requestAnimationFrame(frame);
  };
  const tell = () => {
    if (comes) return begin('sub-3', one);
    chip.focus();
    stood = look(chip);
    post({type: 'status', running: false, tabId: id});
    post({type: 'subagentDone', tab_id: id, task_id: 'sub-3'});
  };
  const play = () => {
    requestAnimationFrame(frame);
    setTimeout(tell, 50);
    setTimeout(() => {
      const chips = Array.from(list.children);
      seen.left = {tabs: chips.length,
        animations: chips.filter(el => el.getAnimations().length).length};
      done(seen);
    }, 550);
  };
  if (comes) begin('sub-2', tab);
  setTimeout(play, comes ? 400 : 0);
})"""


def _tab_steps(seen: dict) -> tuple[float, list[tuple[float, float]], list[tuple[float, float]]]:
    """How far the tab after the one that came or went moved, its steps, and those that were hops.

    A step is (px the tab after it moved, the change of the tab's opacity) from one frame to
    the next; a hop is a step no fade or glide makes.
    """
    frames = seen["frames"]
    far = frames[-1]["left"] - frames[0]["left"]
    steps, hops = [], []
    for before, after in itertools.pairwise(frames):
        px, share, ms = (after[key] - before[key] for key in ("left", "chip", "at"))
        if px or share:
            steps.append((round(px, 1), round(share, 2)))
        # A glide of 200 ms and a fade of 100 ms are never faster than twice their mean pace.
        if abs(px) > 2 * abs(far) * ms / 200 + 1 or abs(share) > 2 * ms / 100 + 0.05:
            hops.append(steps[-1])
    return far, steps, hops


@pytest.mark.parametrize("profile", ["desktop", "phone"])
@pytest.mark.parametrize("case", ["comes", "leaves", "still"])
def test_a_tab_fades_into_and_out_of_an_open_row_while_the_next_one_glides(
    profile: str, case: str
) -> None:
    """A tab that comes between two tabs, or leaves them, fades; the tab after it glides."""
    harness = _harness("session")
    server, url = harness.serve_page(REPO)
    try:
        with sync_playwright() as playwright:
            session = harness.Session(playwright, url, profile)
            try:
                if case == "still":
                    session.page.emulate_media(reduced_motion="reduce")
                _bring_composer(session)
                session.press("#task-input")
                session.type("Tidy the settings module", delay_ms=8)
                session.page.evaluate("() => { window.__daemon.holdAt = 1; }")
                session.press("#send-btn")
                session.page.wait_for_function("() => window.__daemon.sent > 0")
                session.page.evaluate(_SUBAGENT_AT_SEND_JS, True)
                came = session.page.evaluate(_TAB_BETWEEN_JS, True)
                went = session.page.evaluate(_TAB_BETWEEN_JS, False)
            finally:
                session.close()
    finally:
        server.shutdown()

    assert session.errors == []
    far, steps, hops = _tab_steps(went if case == "leaves" else came)
    assert abs(far) > 20, far
    if case == "still":
        # Reduced motion: the tab is there in one frame, its name in one, and it is gone in one.
        assert steps[0][1] == 1 and len(steps) <= 2, steps
        assert _tab_steps(went)[1] == [(-round(far, 1), -1)], went["frames"]
    else:
        assert hops == [], f"in one frame the tab after it moved, the tab changed by: {hops}"
    # The page's books, its row and the focus are final in the task of the event: the tab that
    # went is out of the document, and what fades where it stood is a picture that nothing
    # which looks for a tab finds (none where nothing fades).
    assert came["task"] == {"open": True, "live": 4}, came["task"]
    picture = None if case == "still" else {"inert": True, "named": 0, "look": True}
    assert went["task"] == {
        "open": False,
        "live": 3,
        "focus": True,
        "closed": True,
        "picture": picture,
    }, went["task"]
    # Nothing is left of either way; the tab stood at its place, and the transcript at its own.
    assert came["left"] == {"tabs": 4, "animations": 0}, came["left"]
    assert went["left"] == {"tabs": 3, "animations": 0}, went["left"]
    frames = came["frames"] + went["frames"]
    assert len({round(frame["own"]) for frame in frames if frame["own"] is not None}) == 1
    assert len({frame["top"] for frame in frames}) == 1


@pytest.mark.parametrize("profile", ["desktop", "phone"])
@pytest.mark.parametrize("stays", [False, True])
def test_the_tab_row_opens_for_a_subagent_that_stays_only(profile: str, stays: bool) -> None:
    """A sub-agent that is over in a moment moves nothing; one that stays glides the row in."""
    harness = _harness("session")
    server, url = harness.serve_page(REPO)
    try:
        with sync_playwright() as playwright:
            session = harness.Session(playwright, url, profile)
            try:
                _bring_composer(session)
                session.press("#task-input")
                session.type("Tidy the settings module", delay_ms=8)
                session.page.evaluate("() => { window.__daemon.holdAt = 1; }")
                session.page.evaluate(_WATCH_ROWS_JS)
                session.press("#send-btn")
                session.page.wait_for_function("() => window.__daemon.sent > 0")
                seen = session.page.evaluate(_SUBAGENT_AT_SEND_JS, stays)
            finally:
                session.close()
    finally:
        server.shutdown()

    assert session.errors == []
    assert seen["booked"], "the tab is not in a displayed row in the task of its announcement"
    frames = seen["frames"]
    first, last = frames[0], frames[-1]
    moves = [
        (round(after["top"] - before["top"], 1), round(after["at"] - before["at"]))
        for before, after in itertools.pairwise(frames)
        if abs(after["top"] - before["top"]) > 0.5
    ]
    if not stays:
        assert moves == [], f"the transcript moved (px, in ms): {moves}"
        assert last["row"] == 0, last
        return
    # The row is open within the second: all of it, the transcript under it.
    assert last["row"] > 20 and last["opacity"] == 1, last
    assert last["top"] - first["top"] == pytest.approx(last["row"], abs=0.5), (first, last)
    # A glide of 200 ms that eases out is never faster than twice its mean pace.
    hops = [(by, ms) for by, ms in moves if abs(by) > 2 * last["row"] * ms / 200 + 1]
    assert hops == [], f"the row opened by hops (px, in ms): {hops} of {moves}"

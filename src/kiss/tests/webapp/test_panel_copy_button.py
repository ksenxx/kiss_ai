# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.webapp.remote_static_page are used by param name)
"""The copy button of a folded panel, in Chromium with the real CSS.

A folded tool call and a folded Trajectory panel keep their copy
button: under the pointer it shows, it sits in its panel's top right
corner, it is what a click there hits, and the click copies.  The
behaviour of the copy itself is driven in jsdom (panelCopy.test.js);
what jsdom cannot tell, that the stylesheet leaves the button seen
and anchored to its own panel, is checked here.
"""

from __future__ import annotations

from playwright.sync_api import Browser

from kiss.tests.conftest import turn_compact_mode_off
from kiss.tests.webapp.remote_static_page import (  # noqa: F401
    browser,
    open_desktop_page,
    remote_url,
)

# A task with two tool calls that ends: its panels fold into one
# Trajectory panel, which is folded too.
_RUN_TASK_JS = """() => {
  const tabId = window._testApi.getActiveTabId();
  const send = data => window.dispatchEvent(new MessageEvent('message', {data}));
  send({type: 'status', running: true, tabId, startTs: Date.now()});
  send({type: 'setTaskText', text: 'Read the files', tabId});
  send({type: 'clear', tabId, chat_id: 'chat-' + tabId});
  send({type: 'prompt', text: 'Read the files', tabId});
  for (const n of [1, 2]) {
    send({type: 'tool_call', name: 'Read', path: 'f' + n + '.txt', tabId});
    send({type: 'tool_result', name: 'Read', content: 'data ' + n, tabId});
  }
}"""

# The geometry of *sel*'s copy button, its own child, and of the panel.
_BUTTON_JS = """sel => {
  const panel = document.querySelector(sel);
  const btn = panel && panel.querySelector(':scope > .panel-copy-btn');
  if (!btn) return null;
  panel.scrollIntoView({block: 'center'});
  const p = panel.getBoundingClientRect(), b = btn.getBoundingClientRect();
  const cs = getComputedStyle(btn);
  const hit = document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2);
  return {
    panel: [p.left, p.top, p.right, p.bottom],
    button: [b.left, b.top, b.right, b.bottom],
    display: cs.display, visibility: cs.visibility, opacity: cs.opacity,
    hit: !!hit && btn.contains(hit),
  };
}"""

# How far (px) the button may stand from its panel's top right corner.
_CORNER = 16


def _check_folded_button(page, sel: str) -> None:
    """Hover the folded panel *sel* and check its copy button shows in
    its top right corner, takes the click there, and copies."""
    page.wait_for_selector(sel, state="visible")
    at_rest = page.evaluate(_BUTTON_JS, sel)
    assert at_rest is not None, sel
    left, top, right, bottom = at_rest["panel"]
    page.mouse.move((left + right) / 2, (top + bottom) / 2)
    page.wait_for_function(
        "sel => getComputedStyle(document.querySelector(sel)"
        ".querySelector(':scope > .panel-copy-btn')).opacity === '1'",
        arg=sel,
        timeout=10000,
    )
    seen = page.evaluate(_BUTTON_JS, sel)
    assert seen["display"] != "none" and seen["visibility"] == "visible", (sel, seen)
    b_left, b_top, b_right, b_bottom = seen["button"]
    assert b_right - b_left > 0 and b_bottom - b_top > 0, (sel, seen)
    # On its panel (its middle inside it), at the top right corner: the
    # button may stand a few pixels over the panel's edge, not away.
    assert left <= (b_left + b_right) / 2 <= right, (sel, seen)
    assert top <= (b_top + b_bottom) / 2 <= bottom, (sel, seen)
    assert abs(right - b_right) <= _CORNER and abs(b_top - top) <= _CORNER, (sel, seen)
    assert seen["hit"], (sel, seen)
    page.mouse.click((b_left + b_right) / 2, (b_top + b_bottom) / 2)
    page.wait_for_function(
        "sel => { const b = document.querySelector(sel)"
        ".querySelector(':scope > .panel-copy-btn');"
        " return b.classList.contains('copied') || b.classList.contains('copy-failed'); }",
        arg=sel,
        timeout=10000,
    )
    # The click copied; it did not unfold the panel under the button.
    assert page.evaluate(
        "sel => document.querySelector(sel).classList.contains('collapsed')", sel
    ), sel


def test_folded_panels_keep_a_visible_anchored_copy_button(
    browser: Browser, remote_url: str
) -> None:
    """A folded tool call and the folded Trajectory panel of an ended
    task each show their copy button under the pointer, in their own top
    right corner, and a click there copies."""
    page = open_desktop_page(browser, remote_url, 1280, "#task-input", seen=True)
    try:
        page.context.grant_permissions(["clipboard-read", "clipboard-write"])
        # Compact mode would fold the calls out of sight.
        turn_compact_mode_off(page)
        page.evaluate(_RUN_TASK_JS)
        tool = "#output .tc"
        page.wait_for_selector(tool, state="visible")
        if not page.evaluate(
            "sel => document.querySelector(sel).classList.contains('collapsed')", tool
        ):
            page.click(f"{tool} > .tc-h")
        page.wait_for_selector(f"{tool}.collapsed", state="visible")
        _check_folded_button(page, f"{tool}.collapsed")
        page.evaluate(
            "() => window.dispatchEvent(new MessageEvent('message', {data: "
            "{type: 'task_done', tabId: window._testApi.getActiveTabId()}}))"
        )
        _check_folded_button(page, "#output .trajectory.collapsed")
    finally:
        page.close()

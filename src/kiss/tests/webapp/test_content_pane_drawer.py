# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.server.test_explorer_scm_commands are used by param name)
"""End-to-end browser tests for the desktop remote page's content pane
and task-info panel.

* With no file, browser or terminal tab open there is no content pane:
  the chat fills the window between the history panel and the docked
  task-info panel, and never runs under the panel.
* The machine drop-down (this machine's name until a pick is made)
  leads a breadcrumb at the top left of the chat: the body colour at
  the medium weight, from the chat column's left edge, a ">" between
  it and the working directory.  Each name's down chevron follows it
  directly, however long the other entries of its list are.
* A file opened from the Explorer opens the content pane, which runs
  under the task-info panel, and slides the panel off the right edge
  (animated), leaving a drawer tab there; the tab brings the panel back
  ON TOP of the pane.
* A click in the content pane slides the panel off again.  Closing the
  last content tab docks the panel beside the chat again.

Every test drives a REAL headless Chromium (Playwright) against a REAL
:class:`RemoteAccessServer` over ``wss://`` whose work dir is a REAL
git repository — no mocks.
"""

from __future__ import annotations

import pytest

from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_workspace_sections import (
    _explorer_row,
    _open_page,
    browser,  # noqa: F401  (module fixture used by param name)
)

_RECT_JS = "sel => document.querySelector(sel).getBoundingClientRect().toJSON()"


def _rect(page, selector: str) -> dict:
    return dict(page.evaluate(_RECT_JS, selector))


def _body_has(page, cls: str) -> bool:
    return bool(page.evaluate("c => document.body.classList.contains(c)", cls))


_VIEW = "#content-tab-area .content-tab-view:not([style*='display: none']) "


def _open_file(page, name: str = "feature.txt") -> None:
    """Open *name* from the Explorer: a text file lands in the editor
    (Monaco, or the plain fallback), a Markdown file in its preview
    frame; both mount asynchronously."""
    page.wait_for_selector(".explorer-row.is-file", timeout=15000)
    _explorer_row(page, name).click()
    page.wait_for_selector("body.content-pane-open", state="attached", timeout=15000)
    page.wait_for_selector("#content-tab-area", state="visible", timeout=15000)
    page.wait_for_selector(
        _VIEW + ".monaco-editor, " + _VIEW + ".content-code-fallback, "
        + _VIEW + ".content-html-frame",
        timeout=30000,
    )


def _bring_panel_back(page) -> None:
    """The file open slid the task-info panel off the right edge; the
    drawer tab brings it back on top of the content pane."""
    page.wait_for_selector("body.meta-hidden", state="attached", timeout=5000)
    page.locator("#meta-drawer").click()
    page.wait_for_selector("body:not(.meta-hidden)", state="attached", timeout=5000)
    page.wait_for_function(
        "w => document.getElementById('meta-panel').getBoundingClientRect().right <= w + 1"
        " && document.getElementById('meta-panel').getBoundingClientRect().left < w - 100",
        arg=page.evaluate("innerWidth"),
        timeout=5000,
    )
    page.wait_for_function(
        "getComputedStyle(document.getElementById('meta-drawer')).visibility === 'hidden'",
        timeout=5000,
    )


def test_no_content_pane_until_a_file_opens_and_the_panel_overlays_it(browser, harness):
    context, page, _ = _open_page(browser, harness)
    try:
        assert not _body_has(page, "content-pane-open")
        assert page.locator("#content-tab-area").count() == 0 or page.locator(
            "#content-tab-area"
        ).is_hidden()
        assert page.locator("#pane-resizer").is_hidden()
        assert page.locator("#content-tab-bar").is_hidden()
        # The chat ends where the docked panel begins: no overlap.
        app = _rect(page, "#app")
        panel = _rect(page, "#meta-panel")
        output = _rect(page, "#output")
        assert app["right"] <= panel["left"] + 1
        assert output["right"] <= panel["left"] + 1
        assert output["width"] > 300

        _open_file(page)
        # The open slides the panel off the pane; the drawer brings it
        # back over it.
        _bring_panel_back(page)
        content = _rect(page, "#content-tab-area")
        panel = _rect(page, "#meta-panel")
        width = page.evaluate("innerWidth")
        # The pane runs to the window's right edge, under the panel...
        assert content["right"] == pytest.approx(width, abs=1)
        assert content["right"] > panel["left"] + 100
        # ...and the panel is the thing painted there.
        probe_x = panel["left"] + panel["width"] / 2
        probe_y = content["top"] + content["height"] / 2
        top = page.evaluate(
            "([x, y]) => { const el = document.elementFromPoint(x, y);"
            " return el && el.closest('#meta-panel') ? 'panel'"
            " : (el ? el.id || el.className : ''); }",
            [probe_x, probe_y],
        )
        assert top == "panel"
    finally:
        context.close()


# Lists a registered machine whose name is far longer than this
# machine's and measures both drop-downs in the same task (the daemon's
# next `machines` reply repaints the list): how far the right end of
# each drop-down, where its down chevron sits, is from the end of the
# name shown, and what of the header a click on the name and on the
# chevron lands on.
_CHEVRONS_JS = """() => {
  const header = document.getElementById('chat-header');
  const machines = document.getElementById('chat-machine');
  window.dispatchEvent(new MessageEvent('message', {data: {
    type: 'machines', checkedAt: 1, machines: [
      {name: machines.options[0].textContent, local: true, status: 'reachable'},
      {name: 'a-machine-with-a-very-long-registered-name-indeed', status: 'reachable'},
    ]}}));
  const measure = id => {
    const box = document.getElementById(id + '-wrap').getBoundingClientRect();
    const label = document.getElementById(id).previousElementSibling;
    const text = document.createRange();
    text.selectNodeContents(label);
    // The name ends where its text does, or where the label cuts it.
    const end = Math.min(
      text.getBoundingClientRect().right, label.getBoundingClientRect().right);
    const y = (box.top + box.bottom) / 2;
    const hit = x => document.elementsFromPoint(x, y).find(el => header.contains(el)).id;
    return {gap: box.right - end, hits: [hit((box.left + end) / 2), hit(box.right - 3)]};
  };
  return {listed: machines.options.length,
          machine: measure('chat-machine'), workdir: measure('chat-workdir')};
}"""


def _assert_chevrons_follow_the_names(chevrons: dict) -> None:
    """Check a ``_CHEVRONS_JS`` measurement: each down chevron follows its
    name directly, however long the other entries of the list are, and a
    click on the name or on the chevron lands on the native drop-down."""
    assert chevrons["listed"] == 2, chevrons
    for which in ("machine", "workdir"):
        assert 0 < chevrons[which]["gap"] <= 16, chevrons
        assert chevrons[which]["hits"] == ["chat-" + which] * 2, chevrons


def test_machine_name_leads_a_breadcrumb_at_the_top_left_of_the_chat(browser, harness):
    context, page, _ = _open_page(browser, harness)
    try:
        page.wait_for_function(
            "document.getElementById('chat-machine').textContent.length > 0",
            timeout=15000,
        )
        # The drop-down's selected entry (its inner_text would be every
        # option, registered machines included), the same daemon-stamped
        # name as the (hidden) status-bar span and as the Task Info
        # panel's Machine row (an unbound tab runs on this daemon).
        name = page.locator("#chat-machine").evaluate(
            "el => el.options[el.selectedIndex].textContent"
        )
        assert name == page.locator("#status-machine").text_content()
        page.wait_for_function(
            "name => document.getElementById('meta-machine').textContent === name",
            arg=name,
            timeout=15000,
        )
        style = page.evaluate(
            """() => {
              const el = document.getElementById('chat-machine').previousElementSibling;
              const cs = getComputedStyle(el);
              const probe = document.createElement('span');
              probe.style.color = 'var(--fg)';
              document.body.appendChild(probe);
              const fg = getComputedStyle(probe).color;
              probe.remove();
              const out = document.getElementById('output');
              const column = out.getBoundingClientRect().left
                + parseFloat(getComputedStyle(out).paddingLeft);
              return {shown: el.textContent, color: cs.color, fg,
                      weight: cs.fontWeight, column};
            }"""
        )
        # A breadcrumb, not a banner: the name in the body colour (no
        # green) at the medium weight.
        assert style["shown"] == name
        assert style["color"] == style["fg"]
        assert style["weight"] == "500"
        # The header strip ("machine > directory") sits at the top of the
        # chat pane: above the transcript and as wide as it, the app's
        # icon (the page's own favicon, loaded) at the transcript's own
        # left edge, the machine name right after it, left of the ">",
        # and the directory right of it.
        header = _rect(page, "#chat-header")
        output = _rect(page, "#output")
        assert header["bottom"] <= output["top"] + 1
        mid_header = header["left"] + header["width"] / 2
        mid_output = output["left"] + output["width"] / 2
        assert mid_header == pytest.approx(mid_output, abs=2)
        assert page.evaluate(
            """() => {
              const icon = document.getElementById('chat-header-icon');
              const favicon = document.querySelector('link[rel="icon"][type="image/png"]');
              return icon.complete && icon.naturalWidth > 0 && icon.src === favicon.href;
            }"""
        )
        icon = _rect(page, "#chat-header-icon")
        assert icon["left"] == pytest.approx(style["column"], abs=1)
        assert icon["width"] == pytest.approx(icon["height"], abs=0.5)
        machine = _rect(page, "#chat-machine")
        assert icon["right"] < machine["left"] <= icon["right"] + 8
        sep = _rect(page, "#chat-header-sep")
        workdir = _rect(page, "#chat-workdir")
        assert page.locator("#chat-header-sep").inner_text() == ">"
        assert machine["right"] <= sep["left"] + 1 <= workdir["left"]
        assert page.locator("#chat-workdir").input_value() == str(harness.work_dir)
        _assert_chevrons_follow_the_names(page.evaluate(_CHEVRONS_JS))
        # With a file open the strip stays over the chat, not the pane.
        _open_file(page)
        header = _rect(page, "#chat-header")
        output = _rect(page, "#output")
        assert header["right"] <= output["right"] + 1
        assert header["left"] + header["width"] / 2 == pytest.approx(
            output["left"] + output["width"] / 2, abs=2,
        )
    finally:
        context.close()


_BORDER_JS = """sel => {
  const cs = getComputedStyle(document.querySelector(sel));
  return [cs.borderBottomWidth, cs.borderBottomStyle, cs.borderBottomColor];
}"""


def test_machine_name_is_parted_from_the_chat_by_the_same_hairline_as_the_tab_rows(
    browser, harness
):
    """The strip ends in the 1px border every other boundary of the page
    uses, and with a file open that hairline runs on from the content
    tab row's: both rows end at the same height."""
    context, page, _ = _open_page(browser, harness)
    try:
        page.wait_for_function(
            "document.getElementById('chat-machine').textContent.length > 0",
            timeout=15000,
        )
        border = page.evaluate(_BORDER_JS, "#chat-header")
        assert border[0] == "1px" and border[1] == "solid"
        # The chat alone: the hairline is the only thing between the
        # name and the transcript.
        header = _rect(page, "#chat-header")
        output = _rect(page, "#output")
        assert header["bottom"] == pytest.approx(output["top"], abs=1)

        _open_file(page)
        assert page.evaluate(_BORDER_JS, "#content-tab-bar") == border
        header = _rect(page, "#chat-header")
        tabs = _rect(page, "#content-tab-bar")
        assert header["top"] == pytest.approx(tabs["top"], abs=1)
        assert header["bottom"] == pytest.approx(tabs["bottom"], abs=1)
        # The strip is a one-line drop-down (no list box) showing this
        # machine's name on one line that still ellipsizes: the row
        # stays exactly as tall as the tab row beside it.
        select = page.evaluate(
            """() => {
              const el = document.getElementById('chat-machine');
              const cs = getComputedStyle(el.previousElementSibling);
              return {tag: el.tagName, multiple: el.multiple, size: el.size,
                      value: el.value,
                      label: el.options[el.selectedIndex].text,
                      shown: el.previousElementSibling.textContent,
                      whiteSpace: cs.whiteSpace, overflow: cs.textOverflow};
            }"""
        )
        assert select["tag"] == "SELECT"
        assert not select["multiple"] and select["size"] <= 1
        assert select["value"] == "" and select["label"].strip()
        assert select["shown"] == select["label"]
        assert select["whiteSpace"] == "nowrap"
        assert select["overflow"] == "ellipsis"
    finally:
        context.close()


def test_click_in_the_pane_hides_the_panel_and_the_drawer_brings_it_back(browser, harness):
    context, page, _ = _open_page(browser, harness)
    try:
        _open_file(page)
        width = page.evaluate("innerWidth")
        height = page.evaluate("innerHeight")
        # The open itself hid the panel: the drawer shows and brings it
        # back.
        page.wait_for_selector("body.meta-hidden", state="attached", timeout=5000)
        assert page.locator("#meta-panel").get_attribute("inert") is not None
        page.wait_for_function(
            "getComputedStyle(document.getElementById('meta-drawer')).opacity === '1'",
            timeout=5000,
        )
        _bring_panel_back(page)
        assert page.locator("#meta-panel").get_attribute("inert") is None
        panel = _rect(page, "#meta-panel")
        content = _rect(page, "#content-tab-area")
        # The panel slides, it does not jump: a transform transition.
        transition = page.evaluate(
            "() => { const cs = getComputedStyle(document.getElementById('meta-panel'));"
            " return [cs.transitionProperty, cs.transitionDuration]; }"
        )
        assert "transform" in transition[0]
        assert transition[1] not in ("", "0s")
        # Drawer: invisible and untouchable while the panel is up.
        drawer = page.evaluate(
            "() => { const cs = getComputedStyle(document.getElementById('meta-drawer'));"
            " return [cs.display, cs.opacity, cs.pointerEvents, cs.visibility]; }"
        )
        assert drawer == ["flex", "0", "none", "hidden"]
        # Invisible, it is not in the tab order either.
        page.evaluate("document.getElementById('meta-drawer').focus()")
        assert page.evaluate("document.activeElement.id") != "meta-drawer"
        # The panel's own close button hides it too (a wide panel may
        # cover the whole pane): focus goes with it to the drawer...
        close = page.locator("#meta-close")
        assert close.is_visible()
        close.focus()
        close.click()
        page.wait_for_selector("body.meta-hidden", state="attached", timeout=5000)
        page.wait_for_function(
            "getComputedStyle(document.getElementById('meta-drawer')).opacity === '1'",
            timeout=5000,
        )
        assert page.evaluate("document.activeElement.id") == "meta-drawer"
        # ...and back to the close button when the drawer reopens it.
        page.keyboard.press("Enter")
        page.wait_for_selector("body:not(.meta-hidden)", state="attached", timeout=5000)
        assert page.evaluate("document.activeElement.id") == "meta-close"
        page.wait_for_function(
            "getComputedStyle(document.getElementById('meta-drawer')).visibility === 'hidden'",
            timeout=5000,
        )

        # A click in the editor, left of the panel.
        page.mouse.click(content["left"] + 40, content["top"] + content["height"] / 2)
        page.wait_for_selector("body.meta-hidden", state="attached", timeout=5000)
        assert page.locator("#meta-panel").get_attribute("inert") is not None
        page.wait_for_function(
            "w => document.getElementById('meta-panel').getBoundingClientRect().left >= w - 1",
            arg=width,
            timeout=5000,
        )
        # The drawer sits at the right edge, vertically centred, and
        # shows now.
        page.wait_for_function(
            "getComputedStyle(document.getElementById('meta-drawer')).opacity === '1'",
            timeout=5000,
        )
        d = _rect(page, "#meta-drawer")
        assert d["right"] == pytest.approx(width, abs=1)
        assert d["top"] + d["height"] / 2 == pytest.approx(height / 2, abs=2)
        assert d["width"] < 30 and d["height"] < 80
        assert page.locator("#meta-drawer").get_attribute("aria-expanded") == "false"
        # The editor now owns the whole width, nothing of the panel
        # over it.
        top = page.evaluate(
            "([x, y]) => { const el = document.elementFromPoint(x, y);"
            " return el && el.closest('#content-tab-area') ? 'pane' : ''; }",
            [panel["left"] + panel["width"] / 2, content["top"] + content["height"] / 2],
        )
        assert top == "pane"

        page.locator("#meta-drawer").click()
        page.wait_for_selector("body:not(.meta-hidden)", state="attached", timeout=5000)
        assert page.locator("#meta-panel").get_attribute("inert") is None
        page.wait_for_function(
            "w => document.getElementById('meta-panel').getBoundingClientRect().right <= w + 1"
            " && document.getElementById('meta-panel').getBoundingClientRect().left < w - 100",
            arg=width,
            timeout=5000,
        )
        page.wait_for_function(
            "getComputedStyle(document.getElementById('meta-drawer')).opacity === '0'",
            timeout=5000,
        )
        assert page.locator("#meta-drawer").get_attribute("aria-expanded") == "true"

        # Hide it again, then close the file: the panel docks beside the
        # chat, never hidden there.
        page.mouse.click(content["left"] + 40, content["top"] + content["height"] / 2)
        page.wait_for_selector("body.meta-hidden", state="attached", timeout=5000)
        page.click("#content-tab-list .chat-tab.active .chat-tab-close")
        page.wait_for_selector("body:not(.content-pane-open)", state="attached", timeout=15000)
        assert not _body_has(page, "meta-hidden")
        assert page.locator("#meta-panel").get_attribute("inert") is None
        page.wait_for_function(
            "w => document.getElementById('meta-panel').getBoundingClientRect().right <= w + 1"
            " && document.getElementById('meta-panel').getBoundingClientRect().left < w - 100",
            arg=width,
            timeout=5000,
        )
        app = _rect(page, "#app")
        panel = _rect(page, "#meta-panel")
        assert app["right"] <= panel["left"] + 1
        assert page.locator("#meta-drawer").is_hidden()
    finally:
        context.close()


def test_a_click_inside_the_preview_frame_hides_the_panel_too(browser, harness):
    """A Markdown file shows in a sandboxed preview frame whose clicks
    never reach the page; the focus the frame takes does."""
    context, page, _ = _open_page(browser, harness)
    try:
        _open_file(page, "README.md")
        _bring_panel_back(page)
        frame = _rect(page, _VIEW + ".content-html-frame")
        assert frame["width"] > 100 and frame["height"] > 100
        panel = _rect(page, "#meta-panel")
        # A click in the preview, left of the panel.
        x = min(frame["left"] + 40, panel["left"] - 40)
        page.mouse.click(x, frame["top"] + frame["height"] / 2)
        page.wait_for_selector("body.meta-hidden", state="attached", timeout=5000)
        page.locator("#meta-drawer").click()
        page.wait_for_selector("body:not(.meta-hidden)", state="attached", timeout=5000)
    finally:
        context.close()

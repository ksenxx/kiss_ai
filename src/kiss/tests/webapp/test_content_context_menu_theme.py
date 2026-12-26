# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` / `browser` module fixtures are
#   imported from sibling test modules and intentionally shadowed by
#   test parameters of the same name)
"""The content context menu takes the chat page's theme in both of its hosts.

``media/contentContextMenu.js`` styles its menu with the page's design
tokens (``var(--glass-raised,...)`` and so on), so in the chat page the
menu follows the theme.  The sandboxed preview iframe (an opaque origin)
inherits none of them, and the page it shows may use the same names for
its own purposes, so the bootstrap markup carries the values the tokens
have on the host page at that moment.  A token the host does not define
falls back to the dark palette's value in both hosts.  Only a browser
resolves ``var()`` and renders the iframe, so the real script is inlined
into a page served to Chromium from a tiny HTTP server on 127.0.0.1.

The values travel as data of the bootstrap script: one that holds
``</script>`` must not end it.  A preview that is already open follows a
later change of the page's appearance: the production page (a real
``RemoteAccessServer``) sends its frames the menu's stylesheet again when
the user switches the theme.

The menu fades in where it stands in both hosts; in the chat page it
fades out too when it closes (``KissPresence`` of ``main.js``).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from pathlib import Path

import pytest
from playwright.sync_api import FrameLocator, Locator, Page, expect

from kiss.tests.server.test_content_tab_file_links import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_chat_presence import BEFORE_START_JS
from kiss.tests.webapp.test_content_context_menu_paste_sweep1026 import inline_page
from kiss.tests.webapp.test_content_tab_file_links import (
    _inject_file_link,
    browser,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_result_ls_listing_file_links import _open_page

MENU_JS = Path(__file__).resolve().parents[2] / "webapp" / "media" / "contentContextMenu.js"

# The host defines five of the menu's tokens and leaves the rest (the
# shadow, the shortcut's colour, the spacing) to their fallbacks.  The
# previewed page sets the same names to other values on its own root,
# and posts itself a stylesheet for the menu the way the host does: the
# menu listens to the host alone.
PAGE = b"""<!DOCTYPE html><html><head><style>
body { --glass-raised: rgb(248, 250, 252); --fg: rgb(11, 15, 20); --glass-border: rgb(1, 2, 3);
       --hover: rgb(4, 5, 6); --radius-xl: 9px; }
</style></head><body>
<p id="text">Host text</p>
<iframe id="preview" sandbox="allow-scripts"></iframe>
<script>/*MENU_JS*/</script>
<script>
window.__menu = ContentContextMenu.installContentContextMenu(document);
document.getElementById('preview').srcdoc =
  '<style>:root { --glass-raised: red; --fg: red; --glass-border: red; --hover: red;' +
  ' --radius-xl: 30px; --faint: red; }</style><body><p id="text">Preview text</p>' +
  ContentContextMenu.contentContextMenuBootstrapHtml().trim() +
  '<script>postMessage({kissMenuCss: "#sorcar-content-context-menu{background:red}"}, "*")<' +
  '/script></body>';
</script>
</body></html>"""

# A token value that closes the bootstrap's <script> and opens one of its
# own (a quoted font family, U+2028 included), and a second preview fed
# while the host's --font-ui holds it; resolves once that preview loaded.
_HOSTILE_FONT = "\"X\u2028</script><script>document.body.dataset.injected='1'</script>\""
_ADD_PREVIEW_JS = """font => new Promise(resolve => {
  document.body.style.setProperty('--font-ui', font);
  const frame = document.createElement('iframe');
  frame.id = 'hostile';
  frame.setAttribute('sandbox', 'allow-scripts');
  frame.onload = resolve;
  frame.srcdoc = '<body><p id="text">Preview text</p>' +
    ContentContextMenu.contentContextMenuBootstrapHtml() + '</body>';
  document.body.append(frame);
})"""

# The preview frame of the content tab on screen, in the production page.
_FRAME = "#content-tab-area .content-tab-view:not([style*='display: none']) .content-html-frame"

# The colours the production page's own tokens give the menu's surface.
_PAGE_MENU_COLOURS_JS = """() => {
  const probe = document.createElement('div');
  probe.style.cssText = 'background: var(--glass-raised); color: var(--fg)';
  document.body.appendChild(probe);
  const style = getComputedStyle(probe);
  const colours = [style.backgroundColor, style.color];
  probe.remove();
  return colours;
}"""

# What the open menu looks like: its surface, its focused row (opening
# focuses the first enabled item) and a shortcut.
LOOK = """menu => {
  const style = getComputedStyle(menu);
  return {
    background: style.backgroundColor,
    color: style.color,
    border: style.borderTopColor,
    radius: style.borderTopLeftRadius,
    shadow: style.boxShadow,
    font: style.fontFamily,
    row: getComputedStyle(menu.querySelector('.sorcar-ctx-item:focus')).backgroundColor,
    row_height: menu.querySelector('.sorcar-ctx-item').offsetHeight,
    key: getComputedStyle(menu.querySelector('.sorcar-ctx-item:not(:focus) .sorcar-ctx-key')).color,
    focused_key: getComputedStyle(
      menu.querySelector('.sorcar-ctx-item:focus .sorcar-ctx-key')).color,
    comes_by: style.animationName,
  };
}"""

HOST_LOOK = {
    "background": "rgb(248, 250, 252)",
    "color": "rgb(11, 15, 20)",
    "border": "rgb(1, 2, 3)",
    "radius": "9px",
    "shadow": "rgba(0, 0, 0, 0.45) 0px 12px 40px 0px",
    "font": 'system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif',
    "row": "rgb(4, 5, 6)",
    "row_height": 32,
    "key": "rgb(131, 145, 160)",
    "focused_key": "rgb(11, 15, 20)",  # the row's ink: the faint one is too weak on its fill
    "comes_by": "sorcar-ctx-in",
}


def _open_menu(scope: Page | FrameLocator) -> Locator:
    """Right-click the text of *scope*'s document and return its menu."""
    scope.locator("#text").click(button="right", position={"x": 4, "y": 4})
    return scope.locator("#sorcar-content-context-menu")


def _close_menu(page: Page, menu: Locator) -> None:
    """Close *menu* with Escape: left open, the host's menu lies over the
    preview's text."""
    page.keyboard.press("Escape")
    menu.wait_for(state="detached")


def _look(page: Page, scope: Page | FrameLocator) -> dict[str, str]:
    """The look of the menu a right-click opens in *scope*'s document."""
    menu = _open_menu(scope)
    look: dict[str, str] = menu.evaluate(LOOK)
    _close_menu(page, menu)
    return look


@pytest.fixture
def host_page() -> Iterator[Page]:
    """The fixture page, the production context-menu script inlined, in Chromium."""
    body = PAGE.replace(b"/*MENU_JS*/", MENU_JS.read_bytes())
    with inline_page(body, clipboard=False) as page:
        yield page


@pytest.mark.timeout(180)
def test_menu_takes_the_host_page_theme_in_the_page_and_in_the_preview(host_page: Page) -> None:
    """The menu shows the host's token values in the host document and in the
    sandboxed preview, whose own values for the same names (and a stylesheet
    it posts itself) do not reach it; in the host it follows a later change
    of a token."""
    assert _look(host_page, host_page) == HOST_LOOK
    assert _look(host_page, host_page.frame_locator("#preview")) == HOST_LOOK

    host_page.evaluate("() => document.body.style.setProperty('--glass-raised', 'rgb(7, 8, 9)')")
    assert _look(host_page, host_page)["background"] == "rgb(7, 8, 9)"


@pytest.mark.timeout(180)
def test_a_token_value_cannot_end_the_preview_script(host_page: Page) -> None:
    """A token value that holds ``</script><script>...`` reaches the preview
    as text: the script it carries does not run, and the preview's menu
    shows the value like the host's."""
    host_page.evaluate(_ADD_PREVIEW_JS, _HOSTILE_FONT)
    preview = host_page.frame_locator("#hostile")
    assert preview.locator("body").get_attribute("data-injected") is None
    look = _look(host_page, preview)
    assert "dataset.injected" in look["font"], look
    assert look == _look(host_page, host_page)


@pytest.mark.timeout(180)
def test_an_open_preview_follows_the_page_theme(browser, harness) -> None:
    """In the production page the menu of a preview that is already open
    takes the new palette when the user switches the theme: on the first
    switch the menu has not been opened yet, on the second it has."""
    context, page, _sent = _open_page(browser, harness)
    try:
        path = Path(harness.work_dir) / "menu_theme.html"
        path.write_text(
            '<!DOCTYPE html><html><body><p id="text">Preview text</p></body></html>',
            encoding="utf-8",
        )
        _inject_file_link(page, str(path), "lnk-menu-theme")
        page.click("#lnk-menu-theme")
        page.wait_for_selector(_FRAME, timeout=30000)
        palettes: list[str] = []
        for _ in range(2):
            light = page.evaluate("() => document.body.classList.contains('light-theme')")
            page.evaluate("() => document.getElementById('theme-btn').click()")
            # The other palette is on the page from the frame after the press on.
            page.wait_for_function(
                "was => document.body.classList.contains('light-theme') !== was", arg=light,
            )
            background, colour = page.evaluate(_PAGE_MENU_COLOURS_JS)
            menu = _open_menu(page.frame_locator(_FRAME))
            expect(menu).to_have_css("background-color", background)
            expect(menu).to_have_css("color", colour)
            _close_menu(page, menu)
            palettes.append(background)
        assert palettes[0] != palettes[1], palettes
    finally:
        context.close()


# Every frame from now on: each menu element of the page with how it is
# shown.  The menu is found by its class: the one that fades out has no
# id meanwhile (KissPresence.remove of main.js).
_WATCH_MENU_JS = """
() => {
  const frames = window.__ctxFrames = [];
  const look = () => {
    frames.push([...document.querySelectorAll('.sorcar-ctx-menu')].map(menu => ({
      opacity: Number(getComputedStyle(menu).opacity),
      leaving: menu.hasAttribute('data-leaving'),
      closed: menu.inert,
      look: [getComputedStyle(menu).position, getComputedStyle(menu).backgroundColor,
        menu.getBoundingClientRect().left, menu.getBoundingClientRect().top],
    })));
    requestAnimationFrame(look);
  };
  requestAnimationFrame(look);
}
"""
_MENU_CAME_AND_WENT_JS = """since => {
  const frames = window.__ctxFrames.slice(since);
  const first = frames.findIndex(menus => menus.length);
  return first >= 0 && frames.slice(first).some(menus => !menus.length);
}"""
# Whether nothing of the page is on its way: the window takes a press on
# the open file's name (it takes none while the pictures of the blend
# that brought the file's pane stand over it: blendPane of main.js) and
# no animation waits for its start.
_AT_REST_JS = """() => {
  const name = document.querySelector('#content-tab-area .content-save-path');
  const box = name.getBoundingClientRect();
  const hit = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
  return name.contains(hit) && document.getAnimations().every(animation => !animation.pending);
}"""
# At the next key press, once the page's own listeners have run (the
# key closes the open menu), record as window.__afterKey the tag of the
# element that has the focus and what a click on that menu's Select All
# row selects.
_WATCH_NEXT_KEY_JS = """() => {
  const row = document.querySelector('#sorcar-content-context-menu [data-action="select-all"]');
  window.addEventListener('keydown', () => {
    getSelection().removeAllRanges();
    const focus = document.activeElement.tagName;
    row.click();
    window.__afterKey = [focus, getSelection().toString()];
  }, {once: true});
}"""


@pytest.mark.timeout(180)
def test_the_menu_comes_and_leaves_by_a_fade_in_the_chat_page(browser, harness) -> None:
    """The menu of the chat page fades in where it opens.  Closed, it is
    closed off at once and fades out, as it looked and where it stood,
    before it leaves the document: the
    focus has left it, its rows do nothing, and one closed while it
    fades in only fades out from there.  A menu asked for meanwhile is
    the only one; a frame a hair before the start of a fade draws what
    the fade sets out from; where motion is unwanted it is there and
    gone at once; nothing keeps a menu that is gone."""
    context, page, _sent = _open_page(browser, harness)
    try:
        path = Path(harness.work_dir) / "menu_fade.txt"
        path.write_text("some text\n", encoding="utf-8")
        _inject_file_link(page, str(path), "lnk-menu-fade")
        page.click("#lnk-menu-fade")
        name = page.locator("#content-tab-area .content-save-path")
        name.wait_for(timeout=30000)
        # The pane came by a blend of the window's two pictures
        # (blendPane of main.js), and the window answers no press before
        # the blend is over.
        page.wait_for_function("!document.activeViewTransition")
        # Five times slower, so that a busy machine draws the fades too,
        # once the page is at rest: Chromium gives an animation whose
        # start it has not told the page yet when its clock is slowed a
        # start five times as late as the page is old, and the blend
        # that brought the file's pane, caught so, would stand over the
        # window for minutes.
        cdp = context.new_cdp_session(page)
        cdp.send("Animation.enable")
        page.wait_for_function(_AT_REST_JS)
        cdp.send("Animation.setPlaybackRate", {"playbackRate": 0.2})
        page.evaluate(_WATCH_MENU_JS)
        page.evaluate(BEFORE_START_JS)
        menus = page.locator(".sorcar-ctx-menu")
        name.click(button="right")
        page.wait_for_function("window.__ctxFrames.at(-1).some(menu => menu.opacity === 1)")
        page.keyboard.press("Escape")
        assert menus.evaluate(
            "menu => [menu.inert, menu.hasAttribute('data-leaving')]"
        ) == [True, True]
        page.wait_for_function(_MENU_CAME_AND_WENT_JS, arg=0)
        seen = [menus[0] for menus in page.evaluate("window.__ctxFrames") if menus]
        came = [menu["opacity"] for menu in seen if not menu["leaving"]]
        left = [menu["opacity"] for menu in seen if menu["leaving"]]
        assert came[0] < 1 and came == sorted(came), came
        assert all(menu["closed"] == menu["leaving"] for menu in seen), seen
        assert len(left) >= 3 and left == sorted(left, reverse=True) and left[-1] < left[0], left
        looks = {tuple(menu["look"]) for menu in seen}
        assert len(looks) == 1 and seen[0]["look"][0] == "fixed", (
            f"the menu that leaves keeps its look and its place: {looks}"
        )
        # Closed while it fades in, with the focus on no control before it.
        page.evaluate("document.activeElement.blur()")
        since = page.evaluate("window.__ctxFrames.length")
        name.click(button="right")
        page.evaluate(_WATCH_NEXT_KEY_JS)
        page.wait_for_function("window.__ctxFrames.at(-1).some(menu => menu.opacity > 0.1)")
        page.keyboard.press("Escape")
        assert page.evaluate("window.__afterKey") == ["BODY", ""]
        page.wait_for_function(_MENU_CAME_AND_WENT_JS, arg=since)
        left = [
            menus[0]["opacity"]
            for menus in page.evaluate("window.__ctxFrames")[since:]
            if menus and menus[0]["leaving"]
        ]
        assert len(left) >= 3 and left[0] > 0 and left == sorted(left, reverse=True), left
        # A menu asked for while the last one fades is the only one: the
        # one that was leaving, back from the opacity it was seen at (it
        # was removed, and a new one came from nothing) with nothing on
        # it that its leaving put there; closed again on its way back,
        # it leaves from the opacity it is seen at then (it left from a
        # fainter one).  The fades stand still while each press is made,
        # the second one beside the menu that leaves (a press on that
        # one goes to nothing).
        name.click(button="right")
        page.wait_for_function("window.__ctxFrames.at(-1).some(menu => menu.opacity === 1)")
        own = "menu => [menu.id, menu.style.opacity, menu.style.animation]"
        fresh = menus.evaluate(own)
        cdp.send("Animation.setPlaybackRate", {"playbackRate": 0.1})
        page.keyboard.press("Escape")
        page.wait_for_function(
            "window.__ctxFrames.at(-1).some(menu => menu.leaving && menu.opacity < 0.5)"
        )
        cdp.send("Animation.setPlaybackRate", {"playbackRate": 0})
        since = page.evaluate(
            "() => { window.__ctxLeaver = document.querySelector('.sorcar-ctx-menu');"
            " return window.__ctxFrames.length; }"
        )
        name.click(button="right", position={"x": 2, "y": 2})
        assert menus.evaluate_all(
            "menus => menus.map(menu =>"
            " [menu.hasAttribute('data-leaving'), menu.inert, menu === window.__ctxLeaver])"
        ) == [[False, False, True]]
        assert menus.evaluate(own) == fresh
        cdp.send("Animation.setPlaybackRate", {"playbackRate": 0.1})
        page.wait_for_function(
            "window.__ctxFrames.at(-1).some(menu => !menu.leaving && menu.opacity > 0.7)"
        )
        cdp.send("Animation.setPlaybackRate", {"playbackRate": 0})
        page.keyboard.press("Escape")
        page.wait_for_function("window.__ctxFrames.at(-1).some(menu => menu.leaving)")
        cdp.send("Animation.setPlaybackRate", {"playbackRate": 0.2})
        menus.wait_for(state="detached")
        back = [menus[0] for menus in page.evaluate("window.__ctxFrames")[since:] if menus]
        left, came, went = (
            [menu["opacity"] for menu in run]
            for _, run in itertools.groupby(back, key=lambda menu: menu["leaving"])
        )
        assert came == sorted(came) and came[0] > left[-1] - 0.05, (left, came)
        assert went == sorted(went, reverse=True) and went[0] > came[-1] - 0.05, (came, went)
        assert page.evaluate("window.__before") == []
        page.emulate_media(reduced_motion="reduce")
        since = page.evaluate("window.__ctxFrames.length")
        name.click(button="right")
        page.wait_for_function(
            "since => window.__ctxFrames.slice(since).some(menus => menus.length)",
            arg=since,
        )
        menus.evaluate("menu => { window.__closed = new WeakRef(menu); }")
        page.keyboard.press("Escape")
        assert menus.count() == 0
        page.wait_for_function(_MENU_CAME_AND_WENT_JS, arg=since)
        assert {
            menu["opacity"]
            for menus in page.evaluate("window.__ctxFrames")[since:]
            for menu in menus
        } <= {1}
        cdp.send("HeapProfiler.collectGarbage")
        assert page.evaluate("window.__closed.deref() === undefined")
    finally:
        context.close()

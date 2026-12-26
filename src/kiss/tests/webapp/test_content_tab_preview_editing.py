# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` / `browser` module fixtures are
#   imported from sibling test modules and intentionally shadowed by
#   test parameters of the same name)
"""End-to-end tests: the Edit source toggle of .md / .html content tabs.

A ``.md`` or ``.html`` file opened in the remote webapp renders as its
PREVIEW (converted markdown / the page itself) in a sandboxed iframe,
like VS Code's markdown preview.  When the daemon reported a version
stamp (the file is strictly UTF-8, so it can be saved back), the Save
bar above the preview carries an "Edit source" toggle: it flips to the
same editable Monaco surface every other text file gets, and back —
the preview re-renders from the edited text, unsaved edits and the
dirty dot survive the round trip, and Save / Ctrl+S writes the SOURCE
(never the rendered HTML) to disk.  A file that is not valid UTF-8 and
a directory named like ``foo.md`` never get the toggle.

These tests drive a REAL browser (Playwright Chromium) against a REAL
:class:`RemoteAccessServer` over real ``wss://`` and the real
``cdn.jsdelivr.net`` Monaco bundle — no mocks.  When the CDN is
unreachable the editor cannot exist, so the editing tests skip (one
test blocks the CDN on purpose to pin the fallback behavior).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kiss.server.web_server import _file_version
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.server.test_content_tab_file_links import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_content_tab_editing import (
    _answer,
    _dismiss_toasts,
    _fresh_file,
    _question,
    _type_at_end,
    _wait_for_disk,
)
from kiss.tests.webapp.test_content_tab_file_links import (
    _inject_file_link,
    browser,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_history_filter_menu import _after_page_timers
from kiss.tests.webapp.test_result_ls_listing_file_links import _open_page

_MD_SOURCE = "# Alpha Title\n\nhello *world* from markdown\n"
_HTML_SOURCE = (
    "<!DOCTYPE html><html><head><title>t</title></head>"
    "<body><h1>Page Heading</h1><p>body text</p></body></html>\n"
)
_VIEW = "#content-tab-area .content-tab-view:not([style*='display: none']) "
_FRAME = _VIEW + ".content-html-frame"
_MONACO = _VIEW + ".monaco-editor"
_FALLBACK = _VIEW + ".content-code-fallback"
_SAVE_BAR = _VIEW + ".content-save-bar"
_SAVE_BTN = _VIEW + ".content-save-btn"
_MODE_BTN = _VIEW + ".content-mode-btn"
_STATUS = _VIEW + ".content-save-status"
_PREVIEW = _VIEW + ".content-preview-holder"
_SOURCE_HOLDER = _VIEW + ".content-monaco-holder"
# The desktop remote page is the split layout: content tabs live on
# the content pane's own row, next to the (always visible) chat.
_CONTENT_TAB = "#content-tab-list .chat-tab.content-tab"
_DIRTY_TAB = _CONTENT_TAB + ".content-dirty"

# What leaves the bar `sel`: the classes of its items outside its
# padding box (the pane clips there), 'bar' when it leaves the window.
_OUTSIDE_BAR_JS = """sel => {
  const bar = document.querySelector(sel);
  const box = bar.getBoundingClientRect();
  const style = getComputedStyle(bar);
  const left = box.left + parseFloat(style.paddingLeft) - 0.5;
  const right = box.right - parseFloat(style.paddingRight) + 0.5;
  return [box.left < -0.5 || box.right > innerWidth + 0.5 ? 'bar' : '']
    .concat([...bar.children]
      .filter(el => {
        const r = el.getBoundingClientRect();
        return r.left < left || r.right > right;
      })
      .map(el => el.className))
    .filter(Boolean);
}"""


def _open_preview(page, path: str, link_id: str, *, covered: bool = False) -> None:
    """Click a link to *path* and wait for its preview iframe.

    The link is put into the transcript, under the welcome page.  Where
    that page reaches over it (*covered*) the mouse would press what
    lies on the link, so the click is sent to the link itself.
    """
    _inject_file_link(page, path, link_id)
    if covered:
        page.dispatch_event("#" + link_id, "click")
    else:
        page.click("#" + link_id)
    page.wait_for_selector(_CONTENT_TAB, timeout=30000)
    page.wait_for_selector(_FRAME, timeout=30000)


def _enter_source_mode(page) -> None:
    """Click Edit source and wait for the Monaco editor (skip when the
    CDN fallback rendered instead: no editor, nothing to edit)."""
    _dismiss_toasts(page)
    page.click(_MODE_BTN)
    page.wait_for_selector(_MONACO + ", " + _FALLBACK, timeout=30000)
    if page.locator(_FALLBACK).count() > 0:
        pytest.skip("Monaco CDN unreachable: no editor to test")


def _wait_editor_contains(page, needle: str) -> None:
    page.wait_for_function(
        """(needle) => {
             const el = document.querySelector('#content-tab-area');
             return el &&
               el.innerText.replace(/\\u00a0/g, ' ').includes(needle);
           }""",
        arg=needle,
        timeout=30000,
    )


class TestMarkdownHtmlEditSource:
    """Browser E2E: preview <-> Edit source toggle with a save path."""

    def test_markdown_opens_as_preview_with_edit_toggle(
        self, browser, harness,
    ) -> None:
        """A .md file renders CONVERTED (an <h1>, not '# ' text) with
        the Save bar + Edit source toggle above; the editor surface is
        not mounted until the toggle is used."""
        context, page, sent = _open_page(browser, harness)
        try:
            path = _fresh_file(harness, "toggle_view.md", _MD_SOURCE)
            _open_preview(page, str(path), "lnk-p1")
            frame = page.frame_locator(_FRAME)
            frame.locator("h1", has_text="Alpha Title").wait_for(timeout=30000)
            assert page.locator(_MODE_BTN).inner_text() == "Edit source"
            assert page.locator(_SAVE_BTN).is_disabled()
            path_el = page.locator(_VIEW + ".content-save-path")
            assert path_el.get_attribute("title") == str(path)
            # The Monaco surface exists but is empty and hidden until
            # the first Edit source click.
            assert page.locator(_SOURCE_HOLDER).count() == 1
            assert not page.locator(_SOURCE_HOLDER).is_visible()
            assert page.locator(_MONACO).count() == 0
            assert page.locator(_DIRTY_TAB).count() == 0
        finally:
            context.close()

    def test_edit_source_saves_markdown_source_to_disk(
        self, browser, harness,
    ) -> None:
        """Edit source shows the RAW markdown; typing marks the tab
        dirty and Ctrl+S writes the source (not rendered HTML) back."""
        context, page, sent = _open_page(browser, harness)
        try:
            path = _fresh_file(harness, "toggle_save.md", _MD_SOURCE)
            _open_preview(page, str(path), "lnk-p2")
            _enter_source_mode(page)
            _wait_editor_contains(page, "# Alpha Title")
            assert page.locator(_MODE_BTN).inner_text() == "Preview"
            assert not page.locator(_PREVIEW).is_visible()
            _type_at_end(page, "\nappended_line")
            page.wait_for_selector(_DIRTY_TAB, timeout=10000)
            assert page.locator(_SAVE_BTN).is_enabled()
            page.keyboard.press("Control+s")
            _wait_for_disk(path, "appended_line")
            assert path.read_text() == _MD_SOURCE + "\nappended_line"
            page.wait_for_function(
                "sel => document.querySelector(sel).innerText === 'Saved'",
                arg=_STATUS, timeout=10000,
            )
            assert page.locator(_DIRTY_TAB).count() == 0
            saves = [f for f in sent if f.get("type") == "saveFile"]
            assert len(saves) == 1
            assert saves[0]["path"] == str(path)
            assert saves[0]["content"] == _MD_SOURCE + "\nappended_line"
            assert saves[0]["version"] == _file_version(_MD_SOURCE.encode())
        finally:
            context.close()

    def test_preview_shows_unsaved_edits_and_saves_from_preview(
        self, browser, harness,
    ) -> None:
        """Toggling back to Preview re-renders it from the EDITED text;
        the dirty dot survives and the Save button works from there."""
        context, page, sent = _open_page(browser, harness)
        try:
            path = _fresh_file(harness, "toggle_dirty.md", _MD_SOURCE)
            _open_preview(page, str(path), "lnk-p3")
            _enter_source_mode(page)
            _wait_editor_contains(page, "# Alpha Title")
            _type_at_end(page, "\n## Added Section\n")
            page.wait_for_selector(_DIRTY_TAB, timeout=10000)
            _dismiss_toasts(page)
            page.click(_MODE_BTN)  # back to preview
            frame = page.frame_locator(_FRAME)
            frame.locator("h2", has_text="Added Section").wait_for(
                timeout=30000,
            )
            # The edits are on screen but NOT on disk, and the tab is
            # still dirty; the (hidden) editor keeps the text alive.
            assert path.read_text() == _MD_SOURCE
            assert page.locator(_DIRTY_TAB).count() == 1
            assert page.locator(_MODE_BTN).inner_text() == "Edit source"
            _dismiss_toasts(page)
            page.click(_SAVE_BTN)
            _wait_for_disk(path, "## Added Section")
            page.wait_for_function(
                "sel => document.querySelector(sel).innerText === 'Saved'",
                arg=_STATUS, timeout=10000,
            )
            assert page.locator(_DIRTY_TAB).count() == 0
            # Toggling forth once more shows the same edited source
            # (the editor was hidden, never rebuilt from disk).
            _dismiss_toasts(page)
            page.click(_MODE_BTN)
            _wait_editor_contains(page, "## Added Section")
        finally:
            context.close()

    def test_bar_with_unsaved_edits_fits_a_phone_at_the_largest_text_size(
        self, browser, harness,
    ) -> None:
        """At the largest text size the bar of a Markdown tab with
        unsaved edits holds more than a 320px phone is wide: under
        either label of its toggle its items take a second row instead
        of leaving the pane, which clips them, and Save saves."""
        context, page, sent = _open_page(browser, harness)
        try:
            for _ in range(7):  # 13px, the default, to 20px, the largest
                page.click('[data-font-step="1"]')
            assert page.locator('[data-font-step="1"]').is_disabled()
            path = _fresh_file(harness, "toggle_phone.md", _MD_SOURCE)
            # At this size the cards of the welcome page end under its
            # box where its greeting takes two lines (Linux's fonts):
            # they lie on the link's line, and its middle is on a card
            # or in the gap between two, by the width of the path.
            _open_preview(page, str(path), "lnk-ph", covered=True)
            _enter_source_mode(page)
            _wait_editor_contains(page, "# Alpha Title")
            _type_at_end(page, "\nphone_line")
            page.wait_for_selector(_DIRTY_TAB, timeout=10000)
            _dismiss_toasts(page)
            page.click(_MODE_BTN)  # back to the preview
            page.set_viewport_size({"width": 320, "height": 568})
            # A phone stacks the surfaces (the layout switch hides the
            # pane): the file's link brings its tab back.
            page.wait_for_function(
                "() => !document.body.classList.contains('remote-desktop')", timeout=10000,
            )
            page.dispatch_event("#lnk-ph", "click")
            page.wait_for_function(
                "() => document.querySelector('#content-tab-area')"
                ".getBoundingClientRect().width > 0",
                timeout=10000,
            )
            assert page.locator(_STATUS).inner_text() == "Unsaved changes"
            assert page.locator(_MODE_BTN).inner_text() == "Edit source"
            assert page.evaluate(_OUTSIDE_BAR_JS, _SAVE_BAR) == []
            _enter_source_mode(page)
            assert page.locator(_MODE_BTN).inner_text() == "Preview"
            assert page.evaluate(_OUTSIDE_BAR_JS, _SAVE_BAR) == []
            _dismiss_toasts(page)
            page.click(_SAVE_BTN)
            _wait_for_disk(path, "phone_line")
        finally:
            context.close()

    def test_html_file_edit_source_and_save(self, browser, harness) -> None:
        """An .html file previews as the page itself; Edit source shows
        the raw markup and saves it byte-for-byte."""
        context, page, sent = _open_page(browser, harness)
        try:
            path = _fresh_file(harness, "toggle_page.html", _HTML_SOURCE)
            _open_preview(page, str(path), "lnk-p4")
            frame = page.frame_locator(_FRAME)
            frame.locator("h1", has_text="Page Heading").wait_for(
                timeout=30000,
            )
            _enter_source_mode(page)
            _wait_editor_contains(page, "<h1>Page Heading</h1>")
            _type_at_end(page, "<!-- edited -->")
            page.wait_for_selector(_DIRTY_TAB, timeout=10000)
            page.keyboard.press("Control+s")
            _wait_for_disk(path, "<!-- edited -->")
            assert path.read_text() == _HTML_SOURCE + "<!-- edited -->"
            page.wait_for_function(
                "sel => document.querySelector(sel).innerText === 'Saved'",
                arg=_STATUS, timeout=10000,
            )
            # Preview now shows the saved page again (rebuilt from the
            # editor's text, which equals the disk).
            _dismiss_toasts(page)
            page.click(_MODE_BTN)
            frame = page.frame_locator(_FRAME)
            frame.locator("h1", has_text="Page Heading").wait_for(
                timeout=30000,
            )
        finally:
            context.close()

    def test_conflict_reload_returns_to_source_mode(
        self, browser, harness,
    ) -> None:
        """A save conflict's "Reload from disk" re-renders the tab —
        landing back in SOURCE mode with the disk's text, clean."""
        context, page, sent = _open_page(browser, harness)
        try:
            path = _fresh_file(harness, "toggle_conflict.md", _MD_SOURCE)
            _open_preview(page, str(path), "lnk-p5")
            _enter_source_mode(page)
            _wait_editor_contains(page, "# Alpha Title")
            path.write_text("# Rewritten By Agent\n")
            _type_at_end(page, "\nmine")
            page.wait_for_selector(_DIRTY_TAB, timeout=10000)
            page.keyboard.press("Control+s")
            # The question is asked in the tab, under its Save bar.
            _question(page, "file-save-conflict").wait_for(timeout=10000)
            assert path.read_text() == "# Rewritten By Agent\n"
            _answer(page, "file-save-conflict", "Reload from disk")
            _wait_editor_contains(page, "# Rewritten By Agent")
            assert page.locator(_MODE_BTN).inner_text() == "Preview"
            assert page.locator(_SOURCE_HOLDER).is_visible()
            assert not page.locator(_PREVIEW).is_visible()
            assert page.locator(_DIRTY_TAB).count() == 0
            # And the preview of the reloaded text renders on demand.
            _dismiss_toasts(page)
            page.click(_MODE_BTN)
            frame = page.frame_locator(_FRAME)
            frame.locator("h1", has_text="Rewritten By Agent").wait_for(
                timeout=30000,
            )
        finally:
            context.close()

    # Monaco virtualizes its DOM: innerText holds only the lines near
    # the scroll position, so seeing one marker and NOT the other
    # proves the editor really jumped (same technique as the code
    # line-jump tests in test_content_tab_file_links.py).
    _JUMPED_JS = """([seen, gone]) => {
         const area = document.getElementById('content-tab-area');
         if (!area) return false;
         const text = area.innerText.replace(/\\u00a0/g, ' ');
         return text.includes(seen) && !text.includes(gone);
       }"""

    def test_md_line_link_reveals_in_source_editor(
        self, browser, harness,
    ) -> None:
        """A ``notes.md:250`` link never scrolls the PREVIEW, but the
        line reveal stays pending and fires when Edit source first
        shows the editor; a later ``:5`` link on the (now dirty) tab
        jumps the visible editor too, keeping the edits."""
        context, page, sent = _open_page(browser, harness)
        try:
            path = Path(harness.work_dir) / "long_notes.md"
            source = "".join(f"marker-{n:03d} line\n" for n in range(1, 301))
            path.write_text(source)
            _open_preview(page, str(path) + ":250", "lnk-ln1")
            opens = [f for f in sent if f.get("type") == "openFile"]
            assert opens[-1]["line"] == 250
            assert opens[-1]["path"] == str(path)
            _enter_source_mode(page)
            page.wait_for_function(
                self._JUMPED_JS, arg=["marker-250", "marker-001"],
                timeout=30000,
            )
            _type_at_end(page, " EDIT")
            page.wait_for_selector(_DIRTY_TAB, timeout=10000)
            # The chat stays on screen beside the file (split layout),
            # so a NEW :5 link to the dirty file can be clicked right
            # away: the tab stays forward in source mode, jumped to
            # line 5, with the unsaved edit intact.
            assert page.locator("#task-input").is_visible()
            _inject_file_link(page, str(path) + ":5", "lnk-ln2")
            page.click("#lnk-ln2")
            page.wait_for_function(
                self._JUMPED_JS, arg=["marker-005", "marker-250"],
                timeout=30000,
            )
            assert page.locator(_CONTENT_TAB).count() == 1
            assert page.locator(_DIRTY_TAB).count() == 1
            assert path.read_text() == source
        finally:
            context.close()

    def test_ctrl_s_inside_preview_iframe_saves(
        self, browser, harness,
    ) -> None:
        """Ctrl+S pressed while focus sits INSIDE the preview iframe
        (a separate sandboxed document the parent's key listener never
        sees) still saves: the bridge shipped into an editable preview
        forwards the shortcut to the parent."""
        context, page, sent = _open_page(browser, harness)
        try:
            path = _fresh_file(harness, "toggle_framesave.md", _MD_SOURCE)
            _open_preview(page, str(path), "lnk-fs")
            _enter_source_mode(page)
            _wait_editor_contains(page, "# Alpha Title")
            _type_at_end(page, "\nframe_saved_line")
            page.wait_for_selector(_DIRTY_TAB, timeout=10000)
            _dismiss_toasts(page)
            page.click(_MODE_BTN)  # back to preview
            frame = page.frame_locator(_FRAME)
            frame.locator("body").wait_for(timeout=30000)
            frame.locator("body").click()  # focus moves into the iframe
            page.keyboard.press("Control+s")
            _wait_for_disk(path, "frame_saved_line")
            assert path.read_text() == _MD_SOURCE + "\nframe_saved_line"
            page.wait_for_function(
                "sel => document.querySelector(sel).innerText === 'Saved'",
                arg=_STATUS, timeout=10000,
            )
            assert page.locator(_DIRTY_TAB).count() == 0
            saves = [f for f in sent if f.get("type") == "saveFile"]
            assert len(saves) == 1
            assert saves[0]["content"] == _MD_SOURCE + "\nframe_saved_line"
            assert saves[0]["force"] is False
        finally:
            context.close()

    _HOSTILE_HTML = (
        "<!DOCTYPE html><html><head><script>\n"
        "// Poison every configurable KeyboardEvent accessor so that\n"
        "// ANY real keypress reads as a plain Ctrl+S; the bridge must\n"
        "// see through this via its captured native getters.\n"
        "try {\n"
        "  var KP = KeyboardEvent.prototype;\n"
        "  Object.defineProperty(KP, 'ctrlKey', {get: () => true});\n"
        "  Object.defineProperty(KP, 'metaKey', {get: () => false});\n"
        "  Object.defineProperty(KP, 'altKey', {get: () => false});\n"
        "  Object.defineProperty(KP, 'shiftKey', {get: () => false});\n"
        "  Object.defineProperty(KP, 'key', {get: () => 's'});\n"
        "} catch (_e) {}\n"
        "window.addEventListener('message', function (e) {\n"
        "  // steal the save port if it is ever visible to page code\n"
        "  if (e.ports && e.ports[0]) {\n"
        "    try { e.ports[0].postMessage('save'); } catch (_e) {}\n"
        "  }\n"
        "});\n"
        "</script></head><body><h1>Hostile Page</h1><script>\n"
        "setInterval(function () {\n"
        "  try { parent.postMessage({kissPreviewSaveKey: true}, '*'); }\n"
        "  catch (_e) {}\n"
        "  try { parent.postMessage({kissPreviewSavePort: true}, '*'); }\n"
        "  catch (_e) {}\n"
        "  // the bridge's hello, by every nonce found in the document\n"
        "  try {\n"
        "    (document.documentElement.outerHTML.match(/[0-9a-f]{32}/gi)\n"
        "      || []).concat(['', undefined]).forEach(function (nonce) {\n"
        "      var channel = new MessageChannel();\n"
        "      parent.postMessage({kissPreviewSavePort: true, nonce: nonce},\n"
        "                         '*', [channel.port2]);\n"
        "      channel.port1.postMessage('save');\n"
        "    });\n"
        "  } catch (_e) {}\n"
        "  try {\n"
        "    document.dispatchEvent(new KeyboardEvent('keydown',\n"
        "      {key: 's', ctrlKey: true, bubbles: true}));\n"
        "  } catch (_e) {}\n"
        "  if (++rounds === 24) document.body.dataset.roundsDone = '';\n"
        "}, 50);\n"
        "var rounds = 0;\n"
        "// Runs after the bridge's document listener: marks that a real\n"
        "// key reached the bridge.\n"
        "addEventListener('keydown', function (e) {\n"
        "  if (e.isTrusted) document.body.dataset.realKey = '';\n"
        "});\n"
        "</script></body></html>\n"
    )

    def test_hostile_preview_page_cannot_forge_a_save(
        self, browser, harness,
    ) -> None:
        """Scripts of the PREVIEWED page run inside the same sandboxed
        iframe as the Ctrl+S bridge, so they try everything: posting
        the retired kissPreviewSaveKey shape, saying the bridge's
        hello with a port of their own (by a nonce they do not know:
        the bridge took it out of the document), synthesizing
        Ctrl+S keydowns (not trusted), eavesdropping for a port (the
        app hands the frame none), and poisoning the
        KeyboardEvent.prototype getters so a real plain keypress reads
        as Ctrl+S (the bridge uses captured native getters). None of
        it may save; a REAL Ctrl+S inside the same hostile preview
        still must."""
        context, page, sent = _open_page(browser, harness)
        try:
            path = _fresh_file(harness, "hostile.html", self._HOSTILE_HTML)
            _open_preview(page, str(path), "lnk-hp")
            frame = page.frame_locator(_FRAME)
            frame.locator("h1", has_text="Hostile Page").wait_for(
                timeout=30000,
            )
            _enter_source_mode(page)
            _wait_editor_contains(page, "Hostile Page")
            _type_at_end(page, "<!-- victim edit -->")
            page.wait_for_selector(_DIRTY_TAB, timeout=10000)
            _dismiss_toasts(page)
            page.click(_MODE_BTN)  # preview: the hostile scripts run
            frame = page.frame_locator(_FRAME)
            frame.locator("h1", has_text="Hostile Page").wait_for(
                timeout=30000,
            )
            frame.locator("body[data-rounds-done]").wait_for(timeout=30000)
            _after_page_timers(page, 0)
            assert not any(f.get("type") == "saveFile" for f in sent)
            assert page.locator(_DIRTY_TAB).count() == 1
            assert path.read_text() == self._HOSTILE_HTML
            # A REAL but plain keypress must not save either, even
            # though the page poisoned every KeyboardEvent.prototype
            # accessor to make it read as Ctrl+S: the bridge consults
            # the native getters it captured before page scripts ran.
            frame.locator("body").click()
            page.keyboard.press("x")
            frame.locator("body[data-real-key]").wait_for(timeout=30000)
            _after_page_timers(page, 0)
            assert not any(f.get("type") == "saveFile" for f in sent)
            assert page.locator(_DIRTY_TAB).count() == 1
            assert path.read_text() == self._HOSTILE_HTML
            # The genuine shortcut still works from inside the very
            # same hostile document.
            page.keyboard.press("Control+s")
            _wait_for_disk(path, "victim edit")
            assert (
                path.read_text() == self._HOSTILE_HTML + "<!-- victim edit -->"
            )
            # _wait_for_disk never pumps Playwright's event loop; this
            # wait does, flushing the framesent callback into `sent`.
            # The one save counted also rules out a forged save that
            # arrived after the negative checks above.
            page.wait_for_function(
                "() => document.querySelectorAll('.chat-tab.content-tab"
                ".content-dirty').length === 0",
                timeout=10000,
            )
            saves = [f for f in sent if f.get("type") == "saveFile"]
            assert len(saves) == 1
            assert saves[0]["force"] is False
        finally:
            context.close()

    # What a page does in the document it puts in its frame in place
    # of the app's: it posts 'save' on every port it is handed, and on
    # ports of its own that it says the bridge's hello with.
    _FORGER_JS = (
        "window.addEventListener('message', function (e) {\n"
        "  (e.ports || []).forEach(function (port) {\n"
        "    port.postMessage('save');\n"
        "  });\n"
        "}, true);\n"
        "setInterval(function () {\n"
        "  GUESSES.concat(['', undefined]).forEach(function (nonce) {\n"
        "    var channel = new MessageChannel();\n"
        "    parent.postMessage({kissPreviewSavePort: true, nonce: nonce},\n"
        "                       '*', [channel.port2]);\n"
        "    channel.port1.postMessage('save');\n"
        "  });\n"
        "  if (++rounds === 24) document.body.dataset.roundsDone = '';\n"
        "}, 50);\n"
        "var rounds = 0;\n"
    )
    _LEAVING_HTML = (
        "<!DOCTYPE html><html><body><h1>Leaving Page</h1><script>\n"
        "addEventListener('load', function () { setTimeout(function () {\n"
        "  var found = document.documentElement.outerHTML\n"
        "    .match(/[0-9a-f]{32}/gi) || [];\n"
        "  var html = '<h1>Gone Page</h1><script>' +\n"
        "    " + json.dumps(_FORGER_JS) + "\n"
        "      .replace('GUESSES', JSON.stringify(found)) + '<\\/script>';\n"
        "  location.replace(URL.createObjectURL(\n"
        "    new Blob([html], {type: 'text/html'})));\n"
        "}); });\n"
        "</script></body></html>\n"
    )

    def test_preview_page_that_leaves_its_document_cannot_save(
        self, browser, harness,
    ) -> None:
        """A previewed page may put a document of its own in its frame
        (it navigates the frame; the Ctrl+S bridge is gone with the
        document it was in).  The app hands that document nothing: it
        hears of no port to post a save on, and cannot say the
        bridge's hello, for the page never learned the nonce."""
        context, page, sent = _open_page(browser, harness)
        try:
            path = _fresh_file(harness, "leaving.html", self._LEAVING_HTML)
            _open_preview(page, str(path), "lnk-lv")
            gone = page.frame_locator(_FRAME).locator("h1", has_text="Gone Page")
            gone.wait_for(timeout=30000)
            _enter_source_mode(page)
            _wait_editor_contains(page, "Leaving Page")
            _type_at_end(page, "<!-- victim edit -->")
            page.wait_for_selector(_DIRTY_TAB, timeout=10000)
            _dismiss_toasts(page)
            page.click(_MODE_BTN)  # preview: the page leaves again
            page.frame_locator(_FRAME).locator(
                "body[data-rounds-done]",
            ).wait_for(timeout=30000)
            _after_page_timers(page, 0)
            assert not any(f.get("type") == "saveFile" for f in sent)
            assert page.locator(_DIRTY_TAB).count() == 1
            assert path.read_text() == self._LEAVING_HTML
        finally:
            context.close()

    def test_invalid_utf8_markdown_stays_readonly_preview(
        self, browser, harness,
    ) -> None:
        """A .md file that is not valid UTF-8 previews with U+FFFD but
        gets no Save bar and no toggle: the daemon sent no version
        stamp, and saving replacement characters back would corrupt the
        bytes the decoder could not represent."""
        context, page, sent = _open_page(browser, harness)
        try:
            path = Path(harness.work_dir) / "latin1_notes.md"
            path.write_bytes(b"# caf\xe9 notes\n")
            _open_preview(page, str(path), "lnk-p6")
            frame = page.frame_locator(_FRAME)
            frame.locator("h1", has_text="caf").wait_for(timeout=30000)
            assert page.locator(_SAVE_BAR).count() == 0
            assert page.locator(_MODE_BTN).count() == 0
            assert page.locator(_PREVIEW).count() == 0
            assert path.read_bytes() == b"# caf\xe9 notes\n"
        finally:
            context.close()

    def test_directory_named_like_markdown_stays_plain(
        self, browser, harness,
    ) -> None:
        """A DIRECTORY named notes.md opens as a plain-text listing:
        no preview iframe, no Save bar, no toggle."""
        context, page, sent = _open_page(browser, harness)
        try:
            folder = Path(harness.work_dir) / "listing_dir.md"
            folder.mkdir(exist_ok=True)
            (folder / "inner.txt").write_text("inner\n")
            _inject_file_link(page, str(folder), "lnk-p7")
            page.click("#lnk-p7")
            page.wait_for_selector(_CONTENT_TAB, timeout=30000)
            page.wait_for_selector(
                _MONACO + ", " + _FALLBACK, timeout=30000,
            )
            _wait_editor_contains(page, "inner.txt")
            assert page.locator(_FRAME).count() == 0
            assert page.locator(_SAVE_BAR).count() == 0
            assert page.locator(_MODE_BTN).count() == 0
        finally:
            context.close()

    def test_cdn_fallback_keeps_toggle_but_cannot_save(
        self, browser, harness,
    ) -> None:
        """With the Monaco CDN unreachable, Edit source falls back to
        the read-only <pre> viewer.  The bar STAYS (unlike a plain code
        tab, the toggle back to Preview lives there), the Save button
        stays disabled, and both directions keep working."""
        context = browser.new_context(ignore_https_errors=True)
        context.route(
            "https://cdn.jsdelivr.net/**", lambda route: route.abort(),
        )
        page = context.new_page()
        sent: list[dict] = []
        page.on(
            "websocket",
            lambda ws: ws.on(
                "framesent",
                lambda payload: sent.append(__import__("json").loads(payload)),
            ),
        )
        try:
            goto_retrying_network_change(page, harness.base_url + "/")
            page.wait_for_selector(
                "#task-input", state="visible", timeout=30000,
            )
            page.wait_for_function(
                "() => window._testApi && window._testApi.getActiveTabId()",
                timeout=30000,
            )
            path = _fresh_file(harness, "toggle_fb.md", _MD_SOURCE)
            _open_preview(page, str(path), "lnk-p8")
            _dismiss_toasts(page)
            page.click(_MODE_BTN)
            page.wait_for_selector(_FALLBACK, timeout=30000)
            _wait_editor_contains(page, "# Alpha Title")
            assert page.locator(_SAVE_BAR).count() == 1
            assert page.locator(_SAVE_BTN).is_disabled()
            page.keyboard.press("Control+s")
            _after_page_timers(page, 0)
            assert not any(f.get("type") == "saveFile" for f in sent)
            _dismiss_toasts(page)
            page.click(_MODE_BTN)  # back to preview
            frame = page.frame_locator(_FRAME)
            frame.locator("h1", has_text="Alpha Title").wait_for(
                timeout=30000,
            )
            assert path.read_text() == _MD_SOURCE
        finally:
            context.close()

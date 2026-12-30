# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from
#   kiss.tests.server.test_content_tab_file_links and is intentionally
#   shadowed by test parameters of the same name)
"""End-to-end tests: clicking a file link in a remote-webapp chat tab.

When the user clicks a file link (``span[data-path]``) in a chat
page served by the remote webapp, the frontend sends ``openFile``
over the WebSocket; :meth:`RemoteAccessServer._handle_open_file` reads
the file and replies with a ``fileContent`` event; ``media/main.js``
then opens the content in a SEPARATE content tab — code in a read-only
Monaco editor (with a ``pre``/highlight fallback when the CDN is
unreachable) and ``.html`` rendered as a webpage inside a sandboxed
iframe.

Content tabs must never interfere with the chat tabs of agents:

* opening/closing a content tab never sends ``closeTab``/``newTab``
  (or any other message) about a chat tab to the backend;
* the chat tab's input text and output DOM survive opening, switching
  and closing content tabs;
* closing a content tab leaves every chat tab intact.

The desktop remote page (the 1400px-wide default here) is the SPLIT
layout: the chat pane on the left stays on screen, and every content
tab is listed on the content pane's own row ``#content-tab-list`` on
the right, the shown one marked ``.active``.  The chat has no visible
tab of its own (a lone chat's group strip ``#tab-bar`` is hidden), so
readiness is waited for through the composer and ``window._testApi``.

These tests drive a REAL browser (Playwright Chromium) against a REAL
:class:`RemoteAccessServer` over real ``wss://`` — no mocks.
"""

from __future__ import annotations

import base64
import functools
import json
import os
import struct
import time
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright

from kiss.agents.sorcar.local_endpoint import bundle_frames
from kiss.core import singularity
from kiss.server import file_links, web_server
from kiss.server.office import _SIGNED_OUT
from kiss.tests.conftest import compact_mode_off, goto_retrying_network_change, posix_only
from kiss.tests.server.test_content_tab_file_links import (
    _ws_request,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.server.test_open_external_command import (
    recorded,
    recorder,  # noqa: F401  (fixture the opener fixture depends on)
)
from kiss.tests.server.test_open_in_browser import (
    opener,  # noqa: F401  (fixture used by param name)
)
from kiss.tests.server.test_scm_worktrees_and_actions import _PDF_BYTES
from kiss.tests.webapp.test_meta_panel_sections import _open_app

# Every open tab (chats, sub-agents, content tabs), as the page
# tracks them: chat tabs have no DOM entry unless their group strip is
# shown, so the DOM cannot be counted.
_OPEN_TAB_COUNT_JS = "window._testApi.openTabs().length"
# The content tab the content pane shows (split layout).
_ACTIVE_CONTENT_TAB = "#content-tab-list .chat-tab.content-tab.active"
# True once the content pane shows sample.py's code (Monaco renders
# spaces as U+00A0).
_SAMPLE_CODE_SHOWN_JS = """() => {
     const area = document.getElementById('content-tab-area');
     if (!area) return false;
     const text = area.innerText.replace(/\u00a0/g, ' ');
     return text.includes('def greet');
   }"""


@pytest.fixture(scope="module")
def browser():
    """One shared headless Chromium for every test in this module."""
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--ignore-certificate-errors"])
        yield b
        b.close()


def _explorer_file_row(name: str) -> str:
    """Selector for the Explorer row of the work dir's file *name*.

    The daemon reports native paths, so the separator before the name
    is ``\\`` on Windows (escaped for the CSS attribute string).
    """
    sep = os.sep.replace("\\", "\\\\")
    return f".explorer-row.is-file[data-explorer-path$='{sep}{name}']"


def _abort(route) -> None:
    route.abort()


def _open_page(
    browser,
    harness,
    *,
    compact_off: bool = False,
    abort_cdn: bool = False,
    received: list[dict] | None = None,
):
    """Open the webapp, wait for auth, and record every sent WS frame.

    With *compact_off* the fresh profile starts with Compact mode off
    (:func:`kiss.tests.conftest.compact_mode_off`); with *abort_cdn*
    every ``cdn.jsdelivr.net`` request fails, so viewers fall back;
    a *received* list collects the JSON frames the daemon sends.
    A setup failure closes the context before it propagates.

    Returns ``(context, page, sent_frames)`` where *sent_frames* is a
    live list of JSON-decoded frames the page sent over the WebSocket.
    """
    context = browser.new_context(ignore_https_errors=True)
    sent_frames: list[dict] = []

    def _on_ws(ws) -> None:
        def _on_sent(payload) -> None:
            try:
                sent_frames.append(json.loads(payload))
            except Exception:
                pass

        def _on_received(payload) -> None:
            for frame in bundle_frames(payload):
                try:
                    received.append(json.loads(frame))  # type: ignore[union-attr]
                except Exception:
                    pass

        ws.on("framesent", _on_sent)
        if received is not None:
            ws.on("framereceived", _on_received)

    try:
        if compact_off:
            compact_mode_off(context)
        if abort_cdn:
            context.route("https://cdn.jsdelivr.net/**", _abort)
        page = context.new_page()
        page.on("websocket", _on_ws)
        goto_retrying_network_change(page, harness.base_url + "/")
        _wait_ready(page)
    except BaseException:
        context.close()
        raise
    return context, page, sent_frames


def _wait_ready(page) -> None:
    """Wait until the page has a chat on screen: the composer is
    visible and the test API reports an active (chat) tab.  A lone
    chat's group strip is hidden, so its ``.chat-tab`` entry cannot be
    waited for."""
    page.wait_for_selector("#task-input", state="visible", timeout=30000)
    page.wait_for_function(
        "() => !!(window._testApi && window._testApi.getActiveTabId())",
        timeout=30000,
    )


def _delete(path: Path) -> None:
    """Delete the file *path* and wait until its name is gone.

    Windows keeps the name of a deleted file for as long as another
    program still holds the file, and refuses every open of it until
    then: asked for it meanwhile, the daemon reports that refusal
    ("Permission denied"), not a file that is not found.
    """
    path.unlink()
    deadline = time.monotonic() + 30
    while path.exists():
        assert time.monotonic() < deadline, f"{path} is still there after its delete"
        time.sleep(0.05)


def _inject_file_link(page, path: str, link_id: str) -> None:
    """Insert a file link span into the chat output, like linkified
    tool-call output would produce (``span.kiss-filelink[data-path]``).
    """
    page.evaluate(
        """([path, linkId]) => {
             const out = document.getElementById('output');
             const span = document.createElement('span');
             span.className = 'kiss-filelink';
             span.id = linkId;
             span.dataset.path = path;
             span.textContent = path;
             out.appendChild(span);
           }""",
        [path, link_id],
    )


def _hold_route(held: list, route) -> None:
    """Keep *route* unanswered in *held* until the test settles it."""
    held.append(route)


def _note_partial_clip(parts: list[str], response) -> None:
    """Append the Content-Range of *response* to *parts* when it is a
    206 (partial) answer for a ``/file/.../clip.mp4`` link."""
    if response.status == 206 and "/file/" in response.url and response.url.endswith("/clip.mp4"):
        parts.append(response.headers.get("content-range", ""))


def _recorded_clip_and_picture(page) -> tuple[bytes, bytes]:
    """A one-second MP4 video and a 4x4 PNG picture the browser of
    *page* makes from a canvas (MediaRecorder; no video tool needed)."""
    clip, png = page.evaluate(
        """async () => {
             const canvas = document.createElement('canvas');
             canvas.width = 64;
             canvas.height = 48;
             const ctx = canvas.getContext('2d');
             const stream = canvas.captureStream(30);
             const recorder = new MediaRecorder(stream, {mimeType: 'video/mp4'});
             const parts = [];
             recorder.ondataavailable = e => parts.push(e.data);
             const stopped = new Promise((resolve, reject) => {
               recorder.onstop = resolve;
               recorder.onerror = e => reject(e.error || new Error('recorder error'));
               setTimeout(() => reject(new Error('recorder did not stop in 15 s')), 15000);
             });
             try {
               recorder.start();
               for (let i = 0; i < 30; i++) {
                 ctx.fillStyle = `hsl(${i * 12}, 80%, 50%)`;
                 ctx.fillRect(0, 0, 64, 48);
                 await new Promise(r => setTimeout(r, 33));
               }
               recorder.stop();
               await stopped;
             } finally {
               stream.getTracks().forEach(t => t.stop());
             }
             const bytes = new Uint8Array(await new Blob(parts).arrayBuffer());
             let binary = '';
             bytes.forEach(b => (binary += String.fromCharCode(b)));
             canvas.width = 4;
             canvas.height = 4;
             const png = canvas.toDataURL('image/png').split(',')[1];
             return [btoa(binary), png];
           }""",
    )
    return base64.b64decode(clip), base64.b64decode(png)


class TestContentTabFileLinks:
    """Browser E2E: file links open formatted content tabs."""

    def test_code_link_opens_separate_tab_with_code(
        self, browser, harness,
    ) -> None:
        """Clicking a .py link opens a new content tab showing the code
        (Monaco, or the pre/code fallback when the CDN is unreachable)
        in the content pane while the chat, its composer and its draft
        stay on screen (split layout)."""
        context, page, sent = _open_page(browser, harness)
        try:
            page.fill("#task-input", "my precious draft")
            chat_tab_id = page.evaluate("() => window._testApi.getActiveTabId()")
            n_tabs_before = page.evaluate(_OPEN_TAB_COUNT_JS)
            _inject_file_link(
                page, str(harness.work_dir / "sample.py"), "lnk-code",
            )
            page.click("#lnk-code")
            page.wait_for_selector(_ACTIVE_CONTENT_TAB, timeout=30000)
            n_tabs_after = page.evaluate(_OPEN_TAB_COUNT_JS)
            assert n_tabs_after == n_tabs_before + 1
            label = page.locator(_ACTIVE_CONTENT_TAB + " .chat-tab-label")
            assert label.inner_text() == "sample.py"
            # The content tab is the content pane's, not the chat pane's:
            # the chat stays the active tab and nothing of it hides.
            assert page.evaluate("() => window._testApi.getActiveTabId()") == chat_tab_id
            assert page.locator("#tab-list .chat-tab.content-tab").count() == 0
            assert not page.evaluate(
                "() => document.body.classList.contains('content-tab-open')",
            )
            page.wait_for_selector(
                "#content-tab-area .content-tab-view", timeout=30000,
            )
            assert page.locator("#content-tab-area").is_visible()
            assert page.locator("#output").is_visible()
            assert page.locator("#input-area").is_visible()
            assert page.locator("#new-chat-btn").is_visible()
            assert page.locator("#more-btn").is_visible()
            assert page.locator("#task-input").is_visible()
            assert page.locator("#dictate-btn").is_visible()
            # "Inject promptlet" waits in the closed "..." menu; the
            # item itself is not hidden, as it is on a file screen
            # (body.content-tab-open).
            assert page.evaluate(
                "() => getComputedStyle(document.getElementById('tricks-btn')).display",
            ) != "none"
            assert page.locator("#model-picker").is_visible()
            assert page.locator("#send-btn").is_visible()
            assert page.input_value("#task-input") == "my precious draft"
            page.wait_for_function(_SAMPLE_CODE_SHOWN_JS, timeout=30000)
            monaco_used = page.locator(
                "#content-tab-area .monaco-editor",
            ).count() > 0
            fallback_used = page.locator(
                "#content-tab-area .content-code-fallback",
            ).count() > 0
            assert monaco_used or fallback_used
            # A second file takes the content pane; clicking the first
            # tab's entry on the content row brings it back, and the
            # chat draft is untouched throughout.
            _inject_file_link(
                page, str(harness.work_dir / "page.html"), "lnk-code-2",
            )
            page.click("#lnk-code-2")
            page.wait_for_selector(
                "#content-tab-area .content-html-frame", timeout=30000,
            )
            assert page.locator(
                _ACTIVE_CONTENT_TAB + " .chat-tab-label",
            ).inner_text() == "page.html"
            assert page.locator("#content-tab-list .chat-tab.content-tab").count() == 2
            page.click("#content-tab-list .chat-tab.content-tab:has-text('sample.py')")
            page.wait_for_function(
                """() => document.querySelector(
                     '#content-tab-list .chat-tab.content-tab.active .chat-tab-label'
                   ).textContent === 'sample.py'""",
                timeout=10000,
            )
            assert page.locator("#content-tab-area .content-html-frame").is_hidden()
            assert page.evaluate("() => window._testApi.getActiveTabId()") == chat_tab_id
            assert page.input_value("#task-input") == "my precious draft"
            assert page.locator("#output").is_visible()
        finally:
            context.close()

    def test_html_link_renders_webpage_in_sandboxed_iframe(
        self, browser, harness,
    ) -> None:
        """Clicking an .html link renders the page in a sandboxed
        iframe inside a separate content tab."""
        context, page, sent = _open_page(browser, harness)
        try:
            _inject_file_link(
                page, str(harness.work_dir / "page.html"), "lnk-html",
            )
            page.click("#lnk-html")
            page.wait_for_selector(
                "#content-tab-area .content-html-frame", timeout=30000,
            )
            iframe = page.locator("#content-tab-area .content-html-frame")
            assert iframe.get_attribute("sandbox") == "allow-scripts"
            frame = page.frame_locator("#content-tab-area .content-html-frame")
            assert (
                frame.locator("#marker").inner_text() == "KISS-HTML-MARKER"
            )
            label = page.locator(".chat-tab.content-tab .chat-tab-label")
            assert label.inner_text() == "page.html"
        finally:
            context.close()

    def test_big_html_page_renders_read_only(self, browser, harness) -> None:
        """An HTML page bigger than the editor cap (a shared chat page
        of a long task) still opens: it renders in the sandboxed iframe
        with no Save button and no source toggle (its bar holds the
        path and "Open in Browser" alone), since the daemon served
        it without a version stamp instead of "File too large".  The
        page spans several fileContent frames (``more`` on every one
        but the last), which the webapp joins: the last paragraph,
        from the last frame, renders along with the first."""
        big = harness.work_dir / "reports" / "chat-long-run-7.html"
        made_dir = not big.parent.exists()
        filler = "<p>" + "y" * 1000 + "</p>\n"
        context, page, sent = _open_page(browser, harness)
        try:
            big.parent.mkdir(exist_ok=True)
            big.write_text(
                "<!DOCTYPE html><html><body><h1 id=\"marker\">KISS-BIG-MARKER</h1>\n"
                + filler * (2 * web_server._FILE_CONTENT_CHUNK_CHARS // len(filler) + 1)
                + "<p id=\"last\">KISS-LAST-PIECE</p></body></html>\n",
                encoding="utf-8",
            )
            assert big.stat().st_size > 2 * web_server._FILE_CONTENT_CHUNK_CHARS
            _inject_file_link(page, str(big), "lnk-big-html")
            page.click("#lnk-big-html")
            page.wait_for_selector(
                "#content-tab-area .content-html-frame", timeout=60000,
            )
            frame = page.frame_locator("#content-tab-area .content-html-frame")
            assert frame.locator("#marker").inner_text() == "KISS-BIG-MARKER"
            assert frame.locator("#last").inner_text() == "KISS-LAST-PIECE"
            paragraphs = 2 * web_server._FILE_CONTENT_CHUNK_CHARS // len(filler)
            assert frame.locator("p").count() > paragraphs
            assert page.locator("#content-tab-area .content-save-btn").count() == 0
            assert page.locator("#content-tab-area .content-mode-btn").count() == 0
            assert page.locator(
                "#content-tab-area .content-save-bar .content-browser-btn",
            ).count() == 1
            assert page.locator(".notification-toast, .notice").filter(
                has_text="too large",
            ).count() == 0
            # One tab, opened once the last piece was in.
            assert page.locator("#content-tab-list .chat-tab.content-tab").count() == 1
            # Typing in the composer names the page as the file open in
            # the editor but does not send its text back: a read-only
            # preview has no buffer, said with an explicit null, and the
            # daemon reads the file's head from disk itself.
            page.fill("#task-input", "what does")
            deadline = time.monotonic() + 15
            while not [f for f in sent if f.get("type") == "complete"]:
                assert time.monotonic() < deadline, "no completion request was sent"
                page.wait_for_timeout(100)
            complete = [f for f in sent if f.get("type") == "complete"][-1]
            assert complete["activeFile"].endswith("chat-long-run-7.html"), complete
            assert "activeFileContent" in complete and complete["activeFileContent"] is None
        finally:
            context.close()
            big.unlink(missing_ok=True)
            if made_dir:
                big.parent.rmdir()

    def test_md_link_renders_converted_html_in_sandboxed_iframe(
        self, browser, harness,
    ) -> None:
        """Clicking a .md link converts the markdown to HTML and renders
        the result in a sandboxed iframe inside a separate content tab —
        never the raw markdown source in a code view."""
        context, page, sent = _open_page(browser, harness)
        try:
            _inject_file_link(
                page, str(harness.work_dir / "notes.md"), "lnk-md",
            )
            page.click("#lnk-md")
            page.wait_for_selector(
                "#content-tab-area .content-html-frame", timeout=30000,
            )
            iframe = page.locator("#content-tab-area .content-html-frame")
            assert iframe.get_attribute("sandbox") == "allow-scripts"
            frame = page.frame_locator("#content-tab-area .content-html-frame")
            assert frame.locator("h1").inner_text() == "KISS-MD-TITLE"
            assert frame.locator("strong").inner_text() == "bold"
            # The raw markdown syntax must not appear in the rendered page.
            assert "# KISS-MD-TITLE" not in frame.locator("body").inner_text()
            label = page.locator(".chat-tab.content-tab .chat-tab-label")
            assert label.inner_text() == "notes.md"
            # The Edit source surface stays dormant until its toggle is
            # clicked: the holder exists (hidden), but no editor was
            # mounted into it (see test_content_tab_preview_editing.py).
            holder = page.locator("#content-tab-area .content-monaco-holder")
            assert holder.count() == 1
            assert not holder.is_visible()
            assert page.locator("#content-tab-area .monaco-editor").count() == 0
        finally:
            context.close()

    def test_closing_content_tab_never_touches_backend_or_chat_tabs(
        self, browser, harness,
    ) -> None:
        """Opening and closing a content tab must not send closeTab (or
        any tab-lifecycle message) to the backend and must leave the
        chat tab fully intact."""
        context, page, sent = _open_page(browser, harness)
        try:
            page.fill("#task-input", "still here")
            chat_tab_id = page.evaluate("() => window._testApi.getActiveTabId()")
            _inject_file_link(
                page, str(harness.work_dir / "sample.py"), "lnk-close",
            )
            page.click("#lnk-close")
            page.wait_for_selector(_ACTIVE_CONTENT_TAB, timeout=30000)
            content_tab_id = page.locator(
                _ACTIVE_CONTENT_TAB,
            ).get_attribute("data-tab-id")
            sent.clear()
            page.click(_ACTIVE_CONTENT_TAB + " .chat-tab-close")
            page.wait_for_selector(
                ".chat-tab.content-tab", state="detached", timeout=30000,
            )
            page.wait_for_selector("#task-input", state="visible")
            assert page.input_value("#task-input") == "still here"
            # The content pane went away with its last tab; the chat is
            # untouched.
            assert not page.locator("#content-tab-area").is_visible()
            assert page.evaluate(
                "() => !document.body.classList.contains('content-pane-open')"
            )
            remaining = page.evaluate("() => window._testApi.openTabs()")
            assert [t["id"] for t in remaining if not t["isContentTab"]] == [chat_tab_id]
            assert not any(t["isContentTab"] for t in remaining)
            assert page.evaluate("() => window._testApi.getActiveTabId()") == chat_tab_id
            page.wait_for_timeout(500)
            for frame in sent:
                assert frame.get("type") != "closeTab"
                assert frame.get("tabId") != content_tab_id
        finally:
            context.close()

    def test_missing_file_shows_error_notification_no_tab(
        self, browser, harness,
    ) -> None:
        """A link to a nonexistent file shows an error toast and opens
        no content tab."""
        context, page, sent = _open_page(browser, harness)
        try:
            _inject_file_link(
                page, str(harness.work_dir / "nope.py"), "lnk-missing",
            )
            page.click("#lnk-missing")
            page.wait_for_selector(
                ".kiss-notification-error", timeout=30000,
            )
            toast = page.locator(".kiss-notification-error")
            assert "File not found" in toast.inner_text()
            assert page.locator(".chat-tab.content-tab").count() == 0
            assert page.locator("#output").is_visible()
        finally:
            context.close()

    def test_file_no_tab_shows_is_offered_as_a_download(
        self, browser, harness, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A file no tab shows opens a tab that says what it is; on a
        daemon that starts no program, Download is its one action and
        saves the file's bytes from its /file/ link.  A page that has
        KISS Office (the whole product's; a release has none) asks it
        for a clicked document first: the file is fetched for it, and
        this daemon, signed in to no tunnel server, says why the office
        does not open.  The document then opens as a release opens it
        at once, under that one notice."""
        office = singularity.installed()
        monkeypatch.setenv("KISS_HEADLESS", "1")
        data = b"PK\x03\x04\x00 a document no tab shows"
        (harness.work_dir / "minutes.docx").write_bytes(data)
        context, page, sent = _open_page(browser, harness)
        try:
            _inject_file_link(page, "minutes.docx", "lnk-docx")
            page.click("#lnk-docx")
            info = page.locator("#content-tab-area .content-file-info")
            info.wait_for(state="visible", timeout=30000)
            assert page.locator(_ACTIVE_CONTENT_TAB + " .chat-tab-label").inner_text() == (
                "minutes.docx"
            )
            assert info.locator(".content-file-info-meta").inner_text() == (
                f"{len(data)} bytes \u00b7 application/vnd.openxmlformats-officedocument"
                ".wordprocessingml.document"
            )
            actions = info.locator(".content-file-info-btn")
            assert actions.all_inner_texts() == ["Download"]
            with page.expect_download() as download:
                actions.first.click()
            assert download.value.suggested_filename == "minutes.docx"
            assert Path(download.value.path()).read_bytes() == data
            said = page.locator(".kiss-notification-error .kiss-notification-message")
            assert said.all_inner_texts() == (["Documents: " + _SIGNED_OUT] if office else [])
            opens = [f for f in sent if f.get("type") == "openFile"]
            assert [f.get("download") for f in opens] == ([True, None] if office else [None])
            assert not [f for f in sent if f.get("type") == "openWithDefaultApp"]
        finally:
            context.close()

    @posix_only("POSIX opener script")
    def test_daemon_opens_a_file_no_tab_shows_with_its_default_application(
        self, browser, harness, opener: Path,
    ) -> None:
        """On the daemon's own machine the file's tab has an "Open with
        Default App" button that has the daemon open the file: nothing
        is said, unless no application opens its type.  The document is
        one that KISS Office does not open either, so that a page with
        the office shows the same tab at once."""
        document = harness.work_dir / "minutes.pages"
        document.write_bytes(b"PK\x03\x04\x00")
        (harness.work_dir / "viewer.noapp").write_bytes(b"\0")
        received: list[dict] = []
        context, page, sent = _open_page(browser, harness, received=received)
        open_button = page.locator(
            "#content-tab-area .content-tab-view:visible "
            ".content-file-info-btn:has-text('Open with Default App')",
        )
        try:
            _inject_file_link(page, "minutes.pages", "lnk-pages")
            _inject_file_link(page, "viewer.noapp", "lnk-noapp")
            page.click("#lnk-pages")
            open_button.click(timeout=30000)
            assert recorded(opener, 1) == [str(document)]
            # The daemon's answer follows the opener's exit: it says the
            # file opened, and no toast comes while its tab is shown.
            deadline = time.monotonic() + 30
            while not [f for f in received if f.get("type") == "openWithDefaultAppResult"]:
                assert time.monotonic() < deadline, "no openWithDefaultAppResult came"
                page.wait_for_timeout(50)
            reply = next(f for f in received if f.get("type") == "openWithDefaultAppResult")
            request = next(f for f in sent if f.get("type") == "openWithDefaultApp")
            assert reply["opened"] is True and reply["token"] == request["token"], reply
            assert page.locator(".kiss-notification-error").count() == 0
            page.click("#lnk-noapp")
            page.locator(
                _ACTIVE_CONTENT_TAB + " .chat-tab-label:text-is('viewer.noapp')",
            ).wait_for(timeout=30000)
            open_button.click()
            toast = page.locator(".kiss-notification-error")
            toast.wait_for(timeout=30000)
            assert "Cannot display binary file: viewer.noapp" in toast.inner_text()
            assert page.locator(".chat-tab.content-tab").count() == 2
            commands = ("openFile", "openWithDefaultApp")
            assert [f["type"] for f in sent if f.get("type") in commands] == [*commands] * 2
        finally:
            context.close()

    def test_explorer_opens_every_file_type_in_a_tab(
        self, browser, harness, tmp_path: Path,
    ) -> None:
        """A click on an Explorer row opens the file in a content tab,
        whatever its type: code in an editor, a picture drawn, a video
        playing from its /file/ link (answered with byte ranges), a PDF
        in the pdf.js viewer's shell (its drawing is
        test_sidebar_menus' concern), and a binary file described with
        its download.  The Explorer itself is no content tab: it stays
        open in the side panel, in the place of the Apps grid, beside
        every file.  Each tab is screenshotted into the test's
        temporary folder."""
        context, page, sent = _open_page(browser, harness)
        clip_parts: list[str] = []
        page.on("response", functools.partial(_note_partial_clip, clip_parts))
        try:
            clip, png = _recorded_clip_and_picture(page)
            (harness.work_dir / "clip.mp4").write_bytes(clip)
            (harness.work_dir / "dot.png").write_bytes(png)
            (harness.work_dir / "report.pdf").write_bytes(_PDF_BYTES)
            checks = {
                "sample.py": """() => (window.monaco && monaco.editor.getModels()
                     .some(m => m.getValue().includes('def greet'))) ||
                   !!document.querySelector(
                     '.content-tab-view:not([hidden]) .content-code-fallback')""",
                "dot.png": """() => {
                     const img = document.querySelector('.content-tab-view img.content-image');
                     return !!img && img.complete && img.naturalWidth === 4;
                   }""",
                "clip.mp4": """() => {
                     const v = document.querySelector('.content-tab-view video.content-media');
                     return !!v && v.readyState >= 1 && v.duration > 0;
                   }""",
                "report.pdf": "() => !!document.querySelector('.content-tab-view .pdf-viewer')",
                "binary.bin": """() => {
                     const meta = document.querySelector(
                       '.content-tab-view .content-file-info-meta');
                     return !!meta &&
                       meta.textContent === '4 bytes \u00b7 application/octet-stream';
                   }""",
            }
            # The Explorer opens once, in the side panel, and takes no tab.
            _open_app(page, "explorer")
            explorer = page.locator("#meta-app-host #explorer-app")
            for n, (name, shown) in enumerate(checks.items(), start=1):
                # Each file takes focus. The Explorer stays open beside it.
                page.locator(_explorer_file_row(name)).click(timeout=30000)
                page.locator(
                    _ACTIVE_CONTENT_TAB + f" .chat-tab-label:text-is('{name}')",
                ).wait_for(timeout=30000)
                page.wait_for_function(shown, timeout=30000)
                assert page.locator("#content-tab-list .chat-tab.content-tab").count() == n
                expect(explorer).to_be_in_viewport()
                page.screenshot(path=str(tmp_path / f"explorer-{name}.png"))
            assert page.locator(".kiss-notification-error").count() == 0
            # The player streamed the clip in byte ranges from its link.
            assert clip_parts, "no 206 answer for the clip's /file/ link"
            download = page.locator(".content-tab-view a.content-file-info-btn")
            with page.expect_download() as saved:
                download.click()
            assert Path(saved.value.path()).read_bytes() == b"\x00\x01\x02\x03"
            assert not [f for f in sent if f.get("download")]
        finally:
            context.close()
            for name in ("clip.mp4", "dot.png", "report.pdf"):
                (harness.work_dir / name).unlink(missing_ok=True)

    # A whole-test bound: the scenario waits on media loads many times.
    @pytest.mark.timeout(300)
    def test_player_whose_link_is_gone_asks_again_and_plays_on(
        self, browser, harness,
    ) -> None:
        """The daemon keeps its /file/ links in memory, the most recent
        ones only: a player whose link is gone (pushed out by newer ones
        here; all of them are after a restart) is answered 404 for the
        part it needs next.  It asks for the file again and goes on
        where it was, and the tab shows no error.  A player that asks
        for a file that is gone by then leaves the sentence that it
        stopped loading, once, and no download from its dead link; so
        does one whose tab is reloaded by hand while its request is on
        its way, when that reload brings no file either."""
        # Two minutes of sound, more than one answer of its link carries:
        # a seek to its end needs a part the player has not got.
        samples = struct.pack("<2h", 1000, -1000) * (44100 * 60)
        sound = (
            b"RIFF" + struct.pack("<I", 36 + len(samples)) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, 1, 44100, 88200, 2, 16)
            + b"data" + struct.pack("<I", len(samples)) + samples
        )
        assert len(sound) > web_server._FILE_LINK_CHUNK_BYTES
        errors: list[str] = []
        context, page, sent = _open_page(browser, harness)
        try:
            page.on("pageerror", lambda error: errors.append(str(error)))
            (harness.work_dir / "long.wav").write_bytes(sound)
            _open_app(page, "explorer")
            page.locator(_explorer_file_row("long.wav")).click(timeout=30000)
            loaded = """() => {
                 const a = document.querySelector('.content-tab-view audio.content-media');
                 return !!a && a.readyState >= 1 && a.duration > 100;
               }"""
            page.wait_for_function(loaded, timeout=30000)
            other = {"type": "openFile", "path": str(harness.work_dir / "binary.bin")}
            for _ in range(file_links.MAX_LINKS):
                harness.run(_ws_request(harness, other))
            target = page.evaluate(
                """() => {
                     const a = document.querySelector('.content-tab-view audio.content-media');
                     window.lostPlayer = a;
                     a.currentTime = a.duration - 2;
                     return a.currentTime;
                   }""",
            )
            page.wait_for_function(
                """target => {
                     const a = document.querySelector('.content-tab-view audio.content-media');
                     return !!a && a !== window.lostPlayer && a.readyState >= 1 &&
                       !a.error && a.currentTime === target;
                   }""",
                arg=target,
                timeout=30000,
            )
            assert page.locator(".content-tab-view .content-file-info").count() == 0
            # The error on screen: one that was closed fades out, marked.
            toast = page.locator(".kiss-notification-error:not([data-leaving])")
            assert toast.count() == 0
            # It plays, so its next lost link is asked for again.  The
            # file is deleted first.  A player that has not asked for a
            # part by itself meanwhile is sent to one between the two it
            # has (the head, the last two seconds).
            page.evaluate(
                """async () => {
                     const a = document.querySelector('.content-tab-view audio.content-media');
                     a.muted = true;
                     await Promise.race([a.play(), new Promise((_, reject) =>
                       setTimeout(() => reject(new Error('play() did not settle')), 15000))]);
                     a.pause();
                   }""",
            )
            _delete(harness.work_dir / "long.wav")
            for _ in range(file_links.MAX_LINKS):
                harness.run(_ws_request(harness, other))
            page.evaluate(
                """() => {
                     const a = document.querySelector('.content-tab-view audio.content-media');
                     if (a) a.currentTime = a.duration - 14;
                   }""",
            )
            note = page.locator(".content-tab-view .content-file-info-note")
            note.wait_for(timeout=30000)
            assert note.inner_text() == "It stopped loading. Reload it to play it again."
            assert page.locator(".content-tab-view .content-media").count() == 0
            assert page.locator(".content-tab-view a.content-file-info-btn").count() == 0
            assert "File not found" in toast.inner_text()
            # The reload of what the tab says now (the toast, which lies
            # over the button, is closed first) brings no file either:
            # the one sentence stays.
            page.click(".kiss-notification-error .kiss-notification-close")
            page.click(".content-tab-view .content-refresh-btn")
            toast.wait_for(timeout=30000)
            assert note.count() == 1
            tokens = [f.get("token") for f in sent if f.get("type") == "openFile"]
            assert tokens == ["open:1", "reload:1", "reload:2", "reload:3"]
            # The file is back, and the tab's reload plays it again.  It
            # is deleted once more, and this time the reload is clicked
            # while the lost player's request is on its way: in the very
            # turn that reports the loss.  Neither brings the file, and
            # the tab says that it stopped loading.  This player is lost
            # while it plays what it has of the file: started again, it
            # reports `playing` and plays nothing.
            (harness.work_dir / "long.wav").write_bytes(sound)
            page.click(".kiss-notification-error .kiss-notification-close")
            page.click(".content-tab-view .content-refresh-btn")
            page.wait_for_function(loaded, timeout=30000)
            assert note.count() == 0
            _delete(harness.work_dir / "long.wav")
            for _ in range(file_links.MAX_LINKS):
                harness.run(_ws_request(harness, other))
            page.evaluate(
                """async () => {
                     const a = document.querySelector('.content-tab-view audio.content-media');
                     a.addEventListener('error', () => {
                       a.pause();
                       a.play();
                       document.querySelector('.content-tab-view .content-refresh-btn').click();
                     });
                     a.addEventListener('playing', () => { window.lostPlaying = !!a.error; });
                     a.muted = true;
                     await Promise.race([a.play(), new Promise((_, reject) =>
                       setTimeout(() => reject(new Error('play() did not settle')), 15000))]);
                   }""",
            )
            toast.wait_for(timeout=30000)
            assert "File not found" in toast.inner_text()
            assert note.count() == 1
            assert note.inner_text() == "It stopped loading. Reload it to play it again."
            assert page.locator(".content-tab-view .content-media").count() == 0
            assert page.locator(".content-tab-view a.content-file-info-btn").count() == 0
            tokens = [f.get("token") for f in sent if f.get("type") == "openFile"]
            assert tokens[4:] == ["reload:4", "reload:5", "reload:6"]
            assert page.evaluate("window.lostPlaying") is True
            assert errors == []
        finally:
            try:
                context.close()
            finally:
                (harness.work_dir / "long.wav").unlink(missing_ok=True)

    def test_relative_path_resolves_against_work_dir(
        self, browser, harness,
    ) -> None:
        """A relative file link resolves against the tab's work dir."""
        context, page, sent = _open_page(browser, harness)
        try:
            _inject_file_link(page, "sample.py", "lnk-rel")
            page.click("#lnk-rel")
            page.wait_for_selector(".chat-tab.content-tab", timeout=30000)
            page.wait_for_function(_SAMPLE_CODE_SHOWN_JS, timeout=30000)
        finally:
            context.close()

    def test_line_suffix_link_opens_content_tab(
        self, browser, harness,
    ) -> None:
        """A ``path:line`` link (as linkifyFilePaths produces) opens the
        file — the ``:line`` suffix is parsed off, not sent as path."""
        context, page, sent = _open_page(browser, harness)
        try:
            _inject_file_link(
                page,
                str(harness.work_dir / "sample.py") + ":2",
                "lnk-line",
            )
            page.click("#lnk-line")
            page.wait_for_selector(".chat-tab.content-tab", timeout=30000)
            label = page.locator(".chat-tab.content-tab .chat-tab-label")
            assert label.inner_text() == "sample.py"
        finally:
            context.close()

    # Waits until the shown content tab shows the code AROUND *marker*
    # (`xNNN`, a line of longcode.py). Monaco virtualizes its DOM, so
    # innerText holds only the lines near the scroll position: seeing
    # the marker and NOT seeing `x1 =`, the first line, proves the view
    # jumped. The pre/code fallback renders every line, so there the
    # marker's text must lie inside the pre's visible box.
    _JUMPED_TO_LINE_JS = """marker => {
         const area = document.getElementById('content-tab-area');
         if (!area) return false;
         const pre = [...area.querySelectorAll('.content-code-fallback')]
           .find(p => p.getClientRects().length > 0);
         if (pre) {
           const walker = document.createTreeWalker(pre, NodeFilter.SHOW_TEXT);
           for (let node = walker.nextNode(); node; node = walker.nextNode()) {
             const at = node.data.indexOf(marker);
             if (at < 0) continue;
             const range = document.createRange();
             range.setStart(node, at);
             range.setEnd(node, at + marker.length);
             const line = range.getBoundingClientRect();
             const box = pre.getBoundingClientRect();
             return line.height > 0 && line.top >= box.top && line.bottom <= box.bottom;
           }
           return false;
         }
         const text = area.innerText.replace(/\\u00a0/g, ' ');
         return text.includes(marker) && !text.includes('x1 =');
       }"""

    def _write_long_file(self, harness) -> str:
        """Create a 300-line python file in the harness work dir."""
        path = harness.work_dir / "longcode.py"
        path.write_text(
            "".join(f"x{n} = {n}\n" for n in range(1, 301)),
        )
        return str(path)

    def test_line_suffix_link_jumps_to_line(self, browser, harness) -> None:
        """A ``path:250`` link on a 300-line file opens the content tab
        scrolled to line 250, like an editor's line jump."""
        context, page, sent = _open_page(browser, harness)
        try:
            path = self._write_long_file(harness)
            _inject_file_link(page, path + ":250", "lnk-jump")
            page.click("#lnk-jump")
            page.wait_for_selector(".chat-tab.content-tab", timeout=30000)
            page.wait_for_function(
                self._JUMPED_TO_LINE_JS, arg="x250", timeout=30000,
            )
            open_file = [f for f in sent if f.get("type") == "openFile"]
            assert open_file and open_file[-1]["line"] == 250
            assert open_file[-1]["path"] == path
        finally:
            context.close()

    def test_out_of_range_line_clamps_to_last_line(
        self, browser, harness,
    ) -> None:
        """A ``:9999`` suffix on a 300-line file clamps to the end of
        the document instead of erroring, like VS Code does."""
        context, page, sent = _open_page(browser, harness)
        try:
            path = self._write_long_file(harness)
            _inject_file_link(page, path + ":9999", "lnk-clamp")
            page.click("#lnk-clamp")
            page.wait_for_selector(".chat-tab.content-tab", timeout=30000)
            page.wait_for_function(
                self._JUMPED_TO_LINE_JS, arg="x300", timeout=30000,
            )
        finally:
            context.close()

    def test_fallback_pre_scrolls_to_line_when_cdn_unreachable(
        self, browser, harness,
    ) -> None:
        """With the Monaco CDN unreachable the pre/code fallback still
        honors the ``:NN`` suffix by scrolling to the line."""
        # Every CDN request fails, so ensureMonaco() fails fast and the
        # pre/code fallback renders instead.
        context, page, sent = _open_page(browser, harness, abort_cdn=True)
        try:
            path = self._write_long_file(harness)
            _inject_file_link(page, path + ":250", "lnk-fb")
            page.click("#lnk-fb")
            page.wait_for_selector(
                "#content-tab-area .content-code-fallback", timeout=30000,
            )
            page.wait_for_function(self._JUMPED_TO_LINE_JS, arg="x250", timeout=30000)
        finally:
            context.close()

    def test_hidden_open_jumps_when_tab_shown(self, browser, harness) -> None:
        """Hiding the content tab while the code is still loading must
        not lose the jump: the pending line is revealed when the tab
        becomes visible again.  The editor's loader request is held
        until the tab is hidden, then failed, so the code (the pre/code
        fallback) renders behind a display:none surface."""
        held: list = []
        context, page, sent = _open_page(browser, harness)
        try:
            page.route("**/vs/loader.js", functools.partial(_hold_route, held))
            # Record, when the code's fallback first attaches, whether
            # its view was hidden then (no layout boxes).
            page.evaluate(
                """() => new MutationObserver((records, observer) => {
                     const pre = document.querySelector('.content-code-fallback');
                     if (!pre) return;
                     window.__fallbackDrawnHidden =
                       pre.closest('.content-tab-view').getClientRects().length === 0;
                     observer.disconnect();
                   }).observe(document.body, {childList: true, subtree: true})""",
            )
            path = self._write_long_file(harness)
            _inject_file_link(page, path + ":250", "lnk-bg")
            page.click("#lnk-bg")
            page.wait_for_selector(_ACTIVE_CONTENT_TAB, timeout=30000)
            # Hide the content tab by opening another file over it in
            # the content pane (the chat pane stays; a content tab is
            # never swapped out for the chat in the split layout).
            _inject_file_link(page, str(harness.work_dir / "page.html"), "lnk-bg-2")
            page.click("#lnk-bg-2")
            page.wait_for_selector(
                "#content-tab-list .chat-tab.content-tab.active:has-text('page.html')",
                timeout=30000,
            )
            deadline = time.monotonic() + 30
            while not held:
                assert time.monotonic() < deadline, "the editor loader was never requested"
                page.wait_for_timeout(50)
            code_tab = page.locator(
                "#content-tab-list .chat-tab.content-tab:has-text('longcode.py')",
            )
            code_view = page.locator(
                f"#content-tab-area .content-tab-view"
                f"[data-tab-id='{code_tab.get_attribute('data-tab-id')}']",
            )
            assert code_view.is_hidden()
            held.pop().abort()
            code_view.locator(".content-code-fallback").wait_for(
                state="attached", timeout=30000,
            )
            # ensureMonaco's own 10 s timeout can render the fallback
            # before the loader is failed; either way it must have been
            # drawn behind the hidden surface.
            assert page.evaluate("() => window.__fallbackDrawnHidden") is True
            assert code_view.is_hidden()
            page.click(
                "#content-tab-list .chat-tab.content-tab:has-text('longcode.py')"
                " .chat-tab-label",
            )
            page.wait_for_function(self._JUMPED_TO_LINE_JS, arg="x250", timeout=30000)
        finally:
            while held:
                held.pop().abort()
            context.close()

    def test_clicking_same_link_twice_reuses_tab(
        self, browser, harness,
    ) -> None:
        """Clicking the same file link twice opens exactly one tab."""
        context, page, sent = _open_page(browser, harness)
        try:
            _inject_file_link(
                page, str(harness.work_dir / "sample.py"), "lnk-dup",
            )
            page.click("#lnk-dup")
            page.wait_for_selector(_ACTIVE_CONTENT_TAB, timeout=30000)
            # Another file takes the content pane first, so the second
            # click has to bring the existing tab back, not just leave
            # the shown one alone.
            _inject_file_link(page, str(harness.work_dir / "page.html"), "lnk-dup-2")
            page.click("#lnk-dup-2")
            page.wait_for_selector(
                "#content-tab-list .chat-tab.content-tab.active:has-text('page.html')",
                timeout=30000,
            )
            # The chat (and so the link) stays on screen in the split layout.
            page.wait_for_selector("#lnk-dup", state="visible")
            page.click("#lnk-dup")
            page.wait_for_selector(
                _ACTIVE_CONTENT_TAB + ":has-text('sample.py')", timeout=30000,
            )
            assert page.locator("#content-tab-list .chat-tab.content-tab").count() == 2
            assert page.locator(
                "#content-tab-list .chat-tab.content-tab:has-text('sample.py')",
            ).count() == 1
        finally:
            context.close()

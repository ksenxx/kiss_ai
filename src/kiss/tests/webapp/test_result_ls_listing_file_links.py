# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from
#   kiss.tests.server.test_content_tab_file_links and is intentionally
#   shadowed by test parameters of the same name)
"""Browser E2E: paths that highlight.js splits stay whole clickable links.

A result panel whose ``<pre><code>`` block holds a GNU ``ls -l`` listing
of absolute paths is tokenized by highlight.js (the ``/home/...``
listing auto-detects as Swift, whose grammar reads ``/home/`` and
``/kiss/`` as regexp literals).  Every path then spans several text
nodes and ``linkifyFilePaths()`` used to see only fragments, so the
reader got inert paths.  ``mergeSplitPathText()`` in ``media/main.js``
folds each split path back into one text node before linkifying.

This drives REAL Chromium (Playwright) against a REAL
:class:`RemoteAccessServer` over ``wss://``: the result frame is
delivered as a window ``message`` event exactly like the remote shim
does, the ``checkPaths`` -> ``pathsExist`` round-trip goes through the
real server against real files, and a click on the merged link opens a
real content tab.  The listing pins ``class="language-swift"`` so the
split does not depend on auto-detection heuristics of the hljs build.
"""

from __future__ import annotations

import json

import pytest

from kiss.tests.server.test_content_tab_file_links import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp import test_content_tab_file_links as content_tab
from kiss.tests.webapp.test_content_tab_file_links import (
    browser,  # noqa: F401  (module fixture used by param name)
)


def _open_page(browser, harness):
    """Open the desktop webapp (split layout) with Compact mode off, the
    content-tab suite's opener: returns ``(context, page, sent_frames)``
    once the chat is ready."""
    return content_tab._open_page(browser, harness, compact_off=True)


def _ls_listing(harness) -> str:
    """A GNU ``ls -ld "$PWD"/*`` style listing of the harness files."""
    wd = harness.work_dir
    return (
        f"-rw-rw-r--  1 ksen ksen  71830 Sep 15 07:29 {wd / 'sample.py'}\n"
        f"-rw-rw-r--  1 ksen ksen   2639 Sep  1 18:25 {wd / 'notes.md'}\n"
        f"-rw-rw-r--  1 ksen ksen  49260 Sep 15 23:23 {wd / 'page.html'}\n"
        f"-rw-rw-r--  1 ksen ksen 662614 Sep 15 03:58 {wd / 'missing.lock'}\n"
    )


def _path_sel(path: str) -> str:
    """CSS selector for the link span of *path* (backslashes escaped: a
    Windows path inside an attribute string would otherwise be parsed
    as CSS escapes)."""
    return f'#output .rc-body pre code [data-path="{path.replace(chr(92), chr(92) * 2)}"]'


def _deliver_result(page, summary_html: str) -> None:
    """Deliver a ``result`` frame the way the remote shim does."""
    page.evaluate(
        """(summary) => {
             window.dispatchEvent(new MessageEvent('message', {data: {
               type: 'result', summary, success: true,
               total_tokens: 1, cost: '$0.01',
             }}));
           }""",
        summary_html,
    )


class TestResultLsListingFileLinks:
    """Browser E2E: split-by-hljs listing paths are whole clickable links."""

    def test_split_paths_become_whole_links_and_open(
        self, browser, harness,
    ) -> None:
        context, page, sent = _open_page(browser, harness)
        try:
            listing = _ls_listing(harness)
            _deliver_result(
                page,
                '<h3>Output of <code>ls -ld "$PWD"/*</code></h3>'
                '<pre><code class="language-swift">'
                + listing
                + "</code></pre>",
            )
            sample = str(harness.work_dir / "sample.py")
            notes = str(harness.work_dir / "notes.md")
            html_file = str(harness.work_dir / "page.html")
            missing = str(harness.work_dir / "missing.lock")

            page.wait_for_selector(_path_sel(sample), timeout=30000)
            code = page.locator("#output .rc-body pre code")
            # Highlighting is kept: the block is a Swift-tokenized hljs block.
            assert "hljs" in (code.get_attribute("class") or "")
            assert code.locator('span[class^="hljs-"]').count() > 0
            # The block text is unchanged by the merge.
            assert code.evaluate("el => el.textContent") == listing

            link_paths = page.evaluate(
                """() => Array.from(
                     document.querySelectorAll('#output .rc-body [data-path]'),
                   ).map(el => [el.dataset.path, el.textContent])"""
            )
            assert sorted(link_paths) == sorted(
                [[sample, sample], [notes, notes], [html_file, html_file]],
            ), link_paths
            # No path-fragment links such as "/tmp/" and no leftovers.
            assert page.locator("#output [data-path-candidate]").count() == 0
            missing_state = page.evaluate(
                """(p) => {
                     const el = document.querySelector(
                       '#output [data-path-missing="' + CSS.escape(p) + '"]');
                     return el ? el.textContent : null;
                   }""",
                missing,
            )
            assert missing_state == missing

            # The whole-path link opens the real file in a content tab on
            # the desktop split layout's content pane; the chat stays.
            chat_id = page.evaluate("window._testApi.getActiveTabId()")
            content_tabs = page.locator("#content-tab-list .chat-tab.content-tab")
            assert content_tabs.count() == 0
            page.click(_path_sel(notes))
            page.wait_for_selector(
                "#content-tab-list .chat-tab.content-tab.active", timeout=30000,
            )
            assert content_tabs.count() == 1
            label = content_tabs.locator(".chat-tab-label")
            assert label.inner_text() == "notes.md"
            assert page.evaluate("window._testApi.getActiveTabId()") == chat_id
            assert page.locator("#task-input").is_visible()
            assert page.locator("#output").is_visible()
            opens = [f for f in sent if f.get("type") == "openFile"]
            assert [f["path"] for f in opens] == [notes], json.dumps(opens)
        finally:
            context.close()


def _deliver(page, *events: dict) -> None:
    """Deliver *events* of the chat on screen the way the remote shim does."""
    page.evaluate(
        """(events) => {
             const tabId = window._testApi.getActiveTabId();
             for (const event of events) {
               window.dispatchEvent(new MessageEvent('message', {data: {...event, tabId}}));
             }
           }""",
        list(events),
    )


class TestPanelFileLinks:
    """Browser E2E: what is done to a panel later leaves its file links whole.

    As above, the page is the real one in Chromium, and the daemon
    (over ``wss://``) says which of the paths are files.
    """

    def test_summary_call_leaves_a_highlighted_blocks_link_alone(self, browser, harness) -> None:
        """A ``summary`` tool call adopts the panels of the steps it
        recounts and has the code of its panel highlighted.  A block
        that is highlighted already is left as it is: its file link is
        still the element the daemon's verdict made a link of, the
        daemon is not asked about the file again, and highlight.js is
        not handed the block a second time (it would say so)."""
        context, page, sent = _open_page(browser, harness)
        try:
            logged: list[str] = []
            page.on("console", lambda message: logged.append(message.text))
            sample = str(harness.work_dir / "sample.py")
            notes = str(harness.work_dir / "notes.md")
            _deliver(
                page,
                {"type": "status", "running": True},
                {"type": "text_delta", "text": f"see\n\n```\ncat {sample}\n```\n"},
                {"type": "text_end"},
            )
            link = page.wait_for_selector(
                f"#output pre code[data-highlighted] [data-path={json.dumps(sample)}]",
                timeout=30000,
            )
            _deliver(page, {"type": "tool_call", "name": "summary", "description": "- read it"})
            assert page.locator("#output .summary-sub pre code[data-highlighted]").count() == 1
            # The daemon's verdict on a second file: whatever the page asked before is sent by now.
            _deliver(page, {"type": "text_delta", "text": f"and {notes}"}, {"type": "text_end"})
            page.wait_for_selector(f"#output [data-path={json.dumps(notes)}]", timeout=30000)

            assert link.evaluate("el => el.isConnected && el.dataset.path") == sample
            asked = [f for f in sent if f.get("type") == "checkPaths" and sample in f["paths"]]
            assert len(asked) == 1, json.dumps(asked)
            assert not [text for text in logged if "previously highlighted" in text]
        finally:
            context.close()

    @pytest.mark.parametrize("may_write", [True, False], ids=["clipboard-api", "fallback"])
    def test_copy_keeps_a_streamed_file_path_on_its_line(
        self, browser, harness, may_write: bool
    ) -> None:
        """The Copy button of a Bash call's output puts the line the
        command streamed on the clipboard as it is shown: the path of a
        file, a link once the daemon has found the file, stays on the
        line it is in.  Where the page may not write the clipboard, the
        copy goes through a selected helper field, which leaves none
        behind."""
        context, page, _ = _open_page(browser, harness)
        try:
            context.grant_permissions(
                ["clipboard-read", "clipboard-write"] if may_write else ["clipboard-read"]
            )
            write = page.evaluate(
                "() => navigator.permissions.query({name: 'clipboard-write'}).then(p => p.state)"
            )
            assert (write == "granted") is may_write
            fields = page.evaluate("() => document.querySelectorAll('body > textarea').length")
            # The fallback copies by the browser's own copy command.
            page.evaluate(
                "() => { window.copies = 0;"
                " document.addEventListener('copy', () => window.copies++); }"
            )
            sample = str(harness.work_dir / "sample.py")
            # A line of each case's own: the clipboard outlives the context,
            # so a copy that took nothing would read the other case's line.
            line = f"Log {'api' if may_write else 'fallback'}: {sample} done"
            _deliver(
                page,
                {"type": "status", "running": True},
                {"type": "tool_call", "name": "Bash", "command": "make", "description": "build"},
                {"type": "system_output", "text": line + "\n"},
            )
            output = "#output .tc-bash > .bash-panel"
            page.wait_for_selector(
                f"{output} [data-path={json.dumps(sample)}]", state="attached", timeout=30000,
            )
            # The call's panel is folded to its description: the reader unfolds it.
            page.click("#output .tc-bash.collapsed > .collapse-header")
            page.click(f"{output} > .panel-copy-btn")
            page.wait_for_selector(f"{output} > .panel-copy-btn.copied", timeout=30000)
            assert page.evaluate("() => navigator.clipboard.readText()") == line
            assert (
                page.evaluate("() => document.querySelectorAll('body > textarea').length")
                == fields
            )
            assert page.evaluate("() => window.copies") == (0 if may_write else 1)
        finally:
            context.close()

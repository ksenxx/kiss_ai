# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""History typography through real SQLite, WSS, rendering and Chromium layout."""

import time
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright

from kiss.agents.sorcar import persistence
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.server.test_content_tab_file_links import _ServerHarness
from kiss.tests.webapp.test_history_filter_menu import pick_filter_option

_FONT = """el => {
    const style = getComputedStyle(el);
    return [style.fontFamily, style.fontSize, style.fontWeight, style.fontStyle];
}"""


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_history_task_text_matches_chat_header(theme: str, tmp_path: Path) -> None:
    """Task text matches its header in grouped/flat views on both themes.

    History is populated through real persistence, not injected UI messages.
    """
    harness = _ServerHarness()
    try:
        title = "History task typography matches its chat header"
        # The label must use the finish, not the launch four hours earlier.
        finished = int(time.time() * 1000) - 210 * 60_000
        task_id, _ = persistence._add_task(
            title, "history-font-chat", {
                "work_dir": str(harness.work_dir),
                "startTs": finished - 4 * 3_600_000,
                "endTs": finished,
            },
        )
        persistence._save_task_result("done", task_id=task_id)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=["--ignore-certificate-errors"])
            try:
                page = browser.new_page(
                    ignore_https_errors=True, viewport={"width": 1200, "height": 900},
                )
                goto_retrying_network_change(page, harness.base_url + "/")
                page.wait_for_selector("#task-input", state="visible")
                page.wait_for_function(
                    "window._testApi && window._testApi.getActiveTabId()"
                )
                page.evaluate(
                    """theme => {
                        document.body.classList.toggle('light-theme', theme === 'light');
                    }""",
                    theme,
                )
                header = page.locator(".history-chat-title").filter(has_text=title)
                expect(header).to_be_visible()
                header_font = header.evaluate(_FONT)
                assert header_font[2] == "400"
                # Under the separator of its day: the hour and minute the
                # task ended, and no machine for a task of this one.
                label = "done · " + page.evaluate(
                    "ms => new Intl.DateTimeFormat("
                    "[], {hour: '2-digit', minute: '2-digit'}).format(ms)",
                    finished,
                )
                expect(page.locator(".history-chat-header > .sidebar-item-sub")).to_have_text(label)
                # The "Show details" chevron left of the chat's "…" button
                # unfolds its task rows (a click on the header itself opens
                # the chat).
                page.click(".history-chat-header > .history-chat-collapse")
                text = page.locator("#history-list .running-item > .sidebar-item-text")
                expect(text).to_be_visible()
                expect(text).to_have_text(title)
                subtitle = page.locator("#history-list .running-item > .sidebar-item-sub")
                expect(subtitle).to_be_visible()
                expect(subtitle).to_have_text(label)
                assert text.evaluate(_FONT) == header_font

                # Hovering must not change its font.
                text.hover()
                assert text.evaluate(_FONT) == header_font
                page.screenshot(path=str(tmp_path / f"history-font-{theme}.png"))

                # The same task retains its typography in the flat list
                # (Group by: None in the Filter and group menu).
                pick_filter_option(page, "group", "None")
                expect(page.locator("#history-list")).to_have_class("legacy-view")
                expect(subtitle).to_have_text(label)
                expect(text).to_be_visible()
                assert text.evaluate(_FONT) == header_font
            finally:
                browser.close()
    finally:
        harness.stop()

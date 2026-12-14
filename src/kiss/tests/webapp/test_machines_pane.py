# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.server.test_explorer_scm_commands /
#   kiss.tests.webapp.test_workspace_sections are re-exported
#   for pytest by name)
"""The Machines pane in a real browser, against a real daemon and a second one.

The owner brings the Machines pane of the task-info panel on show, adds
the second daemon by its URL and password, renames it,
restarts it and deletes it with the pane's own inline controls, and
puts an example of ``/machine`` into the chat's text box; the header's
machine drop-down follows every step, also on a second page of the
owner that nobody touches.  Nothing is restarted: the
session's ``KISS_REBOOT_COMMAND`` (the root ``conftest.py``), which the
second daemon inherits, appends a line to ``kiss-reboot-marker`` in the
home of the daemon that ran it.
"""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Page, expect

from kiss.agents.sorcar import machines as mach
from kiss.tests.conftest import goto_retrying_network_change, mark_version_seen
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_workspace_sections import (
    browser,  # noqa: F401  (module fixture used by param name)
)

_OPTIONS_JS = "Array.from(document.getElementById('chat-machine').options, o => o.value)"


def _row(name: str) -> str:
    """The selector of the pane's row of the registered machine *name*."""
    return f'#meta-machines-pane .machines-row[data-machine="{name}"]'


def _show_pane(page: Page) -> None:
    """Bring the Machines pane on show: unfold its sub panel and, where
    the sub panel holds the pane behind a tab, pick that tab."""
    if page.locator("#meta-users.collapsed").count():
        page.click("#meta-users .meta-section-toggle")
    tab = page.locator('[role="tab"][aria-controls="meta-machines-pane"]')
    if tab.count():
        tab.click()
    expect(page.locator("#meta-machines-pane")).to_be_visible()


def test_the_owner_adds_renames_reboots_and_deletes_a_machine(
    browser, harness, tmp_path: Path,
) -> None:
    """Every control of the pane does its work on the registry and on the other machine."""
    mach.save_machines([])
    remote = start_remote_daemon(tmp_path / "remote-home", password="pw-remote")
    context = browser.new_context(ignore_https_errors=True)
    mark_version_seen(context)
    page = context.new_page()
    other = context.new_page()
    pane = page.locator("#meta-machines-pane")
    try:
        for opened in (other, page):
            goto_retrying_network_change(opened, harness.base_url + "/")
            opened.wait_for_selector("#task-input", state="visible", timeout=30000)
        _show_pane(page)
        # This machine alone, which is neither renamed nor deleted here.
        expect(pane.locator(".machines-row")).to_have_count(1)
        expect(pane.locator(".machines-row .machines-state")).to_have_text("this machine")
        expect(pane.locator(".machines-row button:visible")).to_have_text(["Reboot"])

        # Add: the URL and the password of the other daemon, under a name.
        pane.get_by_role("button", name="Add a machine").click()
        pane.get_by_label("Its URL and password").check()
        pane.get_by_label("URL", exact=True).fill(remote.url)
        pane.get_by_label("The machine’s password").fill("pw-remote")
        pane.get_by_label("Name (optional)").fill("box")
        pane.get_by_role("button", name="Add", exact=True).click()
        expect(page.locator(_row("box") + " .machines-state")).to_have_text(
            "reachable", timeout=30000,
        )
        expect(pane.locator(".machines-add-note")).to_contain_text("box")
        expect(pane.locator(".machines-add-form")).to_be_hidden()
        assert "box" in page.evaluate(_OPTIONS_JS)
        other.wait_for_function(f"{_OPTIONS_JS}.includes('box')", timeout=5000)

        # Rename: the name becomes a box, Enter renames.
        pane.get_by_role("button", name="Rename box").click()
        box = pane.get_by_label("New name for box")
        expect(box).to_be_focused()
        expect(box).to_have_value("box")
        box.fill("lab")
        box.press("Enter")
        expect(page.locator(_row("lab") + " .machines-note")).to_have_text(
            "box is now called lab.", timeout=30000,
        )
        expect(page.locator(_row("box"))).to_have_count(0)
        page.wait_for_function(f"{_OPTIONS_JS}.includes('lab')", timeout=5000)
        assert "box" not in page.evaluate(_OPTIONS_JS)
        other.wait_for_function(f"{_OPTIONS_JS}.includes('lab')", timeout=5000)
        assert "box" not in other.evaluate(_OPTIONS_JS)

        # Reboot: asked in the row, done by the other daemon in its own home.
        pane.get_by_role("button", name="Reboot lab").click()
        expect(page.locator(_row("lab") + " .machines-question-text")).to_have_text(
            "Reboot lab? Tasks running there are interrupted.",
        )
        page.locator(_row("lab")).get_by_role("button", name="Reboot", exact=True).click()
        expect(page.locator(_row("lab") + " .machines-note")).to_have_text(
            "lab is rebooting.", timeout=30000,
        )
        marker = remote.home / "kiss-reboot-marker"
        for _ in range(100):
            if marker.exists():
                break
            page.wait_for_timeout(100)
        assert marker.read_text(encoding="utf-8") == "rebooted\n"

        # Delete: asked in the row; the machine leaves the list and the drop-down.
        pane.get_by_role("button", name="Delete lab").click()
        page.locator(_row("lab")).get_by_role("button", name="Delete", exact=True).click()
        expect(page.locator(_row("lab"))).to_have_count(0, timeout=30000)
        expect(pane.locator(".machines-row")).to_have_count(1)
        page.wait_for_function(f"!{_OPTIONS_JS}.includes('lab')", timeout=5000)
        other.wait_for_function(f"!{_OPTIONS_JS}.includes('lab')", timeout=5000)
        assert mach.load_machines() == []

        # An example of /machine goes into the chat's text box.
        pane.get_by_role("button", name="Put /machine list into the chat box").click()
        expect(page.locator("#task-input")).to_have_value("/machine list")
        expect(page.locator("#task-input")).to_be_focused()
    finally:
        context.close()
        remote.stop()
        mach.save_machines([])

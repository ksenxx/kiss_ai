# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the module fixture imported from
#   kiss.tests.webapp.test_workspace_sections is re-exported
#   for pytest by name)
"""The Machines pane in a real browser, against a real daemon and a second one.

The owner opens the Machines app from the right sidebar, adds
the second daemon by its URL and password, restarts it and deletes it
with the pane's own inline controls, and
puts an example of ``/machine`` into the chat's text box; the top strip's
machine drop-down follows every step, also on a second page of the
owner that nobody touches.  A machine is one line of the pane: its fold
button unfolds the rest under it, with the graph of the machine's load,
which the page asks for as long as the pane shows it; the fold buttons
stand in one column, also while a row asks.  Nothing is restarted: the
session's ``KISS_REBOOT_COMMAND`` (the root ``conftest.py``), which the
second daemon inherits, appends a line to ``kiss-reboot-marker`` in the
home of the daemon that ran it.  Each daemon has a ``KISS_HOME`` of its
own, so the machine registry the test fills is the test's alone.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import pytest
from playwright.sync_api import Locator, Page, WebSocket, expect

from kiss.agents.sorcar import machines as mach
from kiss.tests.conftest import goto_retrying_network_change, mark_version_seen
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.test_explorer_scm_commands import ExplorerHarness
from kiss.tests.webapp.test_history_filter_menu import _after_page_timers
from kiss.tests.webapp.test_meta_panel_sections import _open_app
from kiss.tests.webapp.test_workspace_sections import (
    browser,  # noqa: F401  (module fixture used by param name)
)

_OPTIONS_JS = "Array.from(document.getElementById('chat-machine').options, o => o.value)"
# Where the left edges of the buttons of a locator are across the page: one, in a column.
_LEFT_EDGES_JS = "buttons => [...new Set(buttons.map(b => b.getBoundingClientRect().left))]"
# More than the pane's period between two asks (LOAD_POLL_MS in machinesPane.js).
_PAST_ONE_POLL_MS = 3500


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[ExplorerHarness]:
    """A real daemon whose ``KISS_HOME``, and so its machine registry, is the test's own."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "local-home"))
    daemon = ExplorerHarness()
    try:
        yield daemon
    finally:
        daemon.stop()


def _row(name: str) -> str:
    """The selector of the pane's row of the registered machine *name*."""
    return f'#meta-machines-pane .machines-row[data-machine="{name}"]'


def _show_pane(page: Page) -> None:
    """Open or return to the Machines app in the side panel."""
    _open_app(page, "machines")
    expect(page.locator("#meta-app-host #machines-app #meta-machines-pane")).to_be_visible()


def _note_load_request(asked: list[str], frame: str | bytes) -> None:
    """Keep *frame*, which a page sent to its daemon, in *asked* when it asks for a load."""
    if '"getMachineLoad"' in str(frame):
        asked.append(str(frame))


def _watch_socket(asked: list[str], socket: WebSocket) -> None:
    """Have every frame a page sends over *socket* looked at (``_note_load_request``)."""
    socket.on("framesent", partial(_note_load_request, asked))


def _expect_no_load_asked(page: Page, asked: list[str]) -> None:
    """*page* asks for no load for longer than the pane's period, on the page's own clock.

    The first wait is a barrier: a frame the page sent before it is
    recorded by the time it returns.  The pane's timer is due within the
    second wait, so its tick has run (and asked nothing) when that returns.
    """
    _after_page_timers(page, 0)
    before = len(asked)
    _after_page_timers(page, _PAST_ONE_POLL_MS)
    assert asked[before:] == []


def _expect_load_asked(page: Page, asked: list[str]) -> None:
    """*page* asks for a load within ten seconds."""
    before = len(asked)
    for _ in range(100):
        if len(asked) > before:
            return
        page.wait_for_timeout(100)
    raise AssertionError("no load was asked for")


def _expect_load(row: Locator) -> None:
    """The unfolded *row* shows the load of its machine.

    The graph has a line of two samples or more for the processors and for the
    memory, and under it the latest figure of each and of the busiest disk ("n/a"
    where the machine's system does not tell) and the time the graph spans.
    """
    figures = {"cpu": r"CPU \d+%", "memory": r"Memory \d+%", "io": r"I/O (\d+%|n/a)"}
    for series, figure in figures.items():
        expect(row.locator(f'.machines-load-legend [data-series="{series}"]')).to_have_text(
            re.compile(f"^{figure}$"), timeout=30000,
        )
    for series in ("cpu", "memory"):
        expect(row.locator(f'polyline[data-series="{series}"]')).to_have_attribute(
            "points", re.compile(r"^\S+ \S+"), timeout=30000,
        )
    expect(row.locator(".machines-load-span")).to_have_text("last 5 min")
    expect(row.locator(".machines-load-graph")).to_be_visible()


def test_the_owner_adds_reboots_and_deletes_a_machine(
    browser, harness, tmp_path: Path,
) -> None:
    """Every control of the pane does its work on the registry and on the other machine."""
    with contextlib.ExitStack() as cleanup:
        remote = start_remote_daemon(tmp_path / "remote-home", password="pw-remote")
        cleanup.callback(remote.stop)
        context = browser.new_context(ignore_https_errors=True)
        cleanup.callback(context.close)
        mark_version_seen(context)
        page = context.new_page()
        other = context.new_page()
        pane = page.locator("#meta-machines-pane")
        asked: list[str] = []
        page.on("websocket", partial(_watch_socket, asked))
        for opened in (other, page):
            goto_retrying_network_change(opened, harness.base_url + "/")
            opened.wait_for_selector("#task-input", state="visible", timeout=30000)
        _show_pane(page)
        # This machine alone, on one line that ends in its fold button.  Unfolded, the
        # row shows the machine's load and its one button: Reboot.
        here = pane.locator(".machines-row")
        expect(here).to_have_count(1)
        expect(here.locator(".machines-state")).to_have_text("this machine")
        expect(here.locator("button:visible")).to_have_count(1)
        assert asked == []
        here.get_by_role("button", name=re.compile("^Details of ")).click()
        expect(here.locator("button:visible")).to_have_text(["", "Reboot"])
        _expect_load(here)

        # Another app takes the place of Machines in the panel. Requests stop
        # until Machines is open again.
        _open_app(page, "explorer")
        expect(pane).to_be_hidden()
        _expect_no_load_asked(page, asked)
        _show_pane(page)
        _expect_load_asked(page, asked)
        # The back button puts the Apps grid in the window's place: the window
        # stays in the panel, hidden. Opening the app again restores the
        # unfolded row and starts polling again.
        page.click("#meta-app-back")
        expect(page.locator("#meta-launcher")).to_be_visible()
        expect(page.locator("#meta-app-host #machines-app")).to_be_attached()
        expect(pane).to_be_hidden()
        _expect_no_load_asked(page, asked)
        _show_pane(page)
        _expect_load_asked(page, asked)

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

        # The other machine's line has the Delete button after the fold button.  Unfolded,
        # the row shows the load that machine measured of itself, and its other buttons.
        expect(page.locator(_row("box") + " button:visible")).to_have_count(2)
        expect(page.locator(_row("box") + " .machines-details")).to_be_hidden()
        pane.get_by_role("button", name="Details of box").click()
        _expect_load(page.locator(_row("box")))
        assert any('"box"' in frame for frame in asked)

        # Even the owner has no button, edit box or command example for a rename.
        expect(pane.get_by_role("button", name=re.compile("^Rename"))).to_have_count(0)
        expect(pane.locator(".machines-row input")).to_have_count(0)
        expect(pane).not_to_contain_text("/machine rename")

        # Reboot: asked in the row, done by the other daemon in its own home.
        pane.get_by_role("button", name="Reboot box").click()
        expect(page.locator(_row("box") + " .machines-question-text")).to_have_text(
            "Reboot box? Tasks running there are interrupted.",
        )
        page.locator(_row("box")).get_by_role("button", name="Reboot", exact=True).click()
        expect(page.locator(_row("box") + " .machines-note")).to_have_text(
            "box is rebooting.", timeout=30000,
        )
        marker = remote.home / "kiss-reboot-marker"
        # The command creates the file before it writes the line: wait for the line.
        for _ in range(100):
            if marker.exists() and marker.read_text(encoding="utf-8"):
                break
            page.wait_for_timeout(100)
        assert marker.read_text(encoding="utf-8") == "rebooted\n"

        # Delete: asked in the row, whose Delete button is off show meanwhile, in its place:
        # the fold buttons of both rows stay in their one column.  The machine leaves the
        # list and the drop-down.
        folds = pane.locator('.machines-row [data-act="more"]')
        column = folds.evaluate_all(_LEFT_EDGES_JS)
        assert len(column) == 1
        pane.get_by_role("button", name="Delete box").click()
        expect(page.locator(_row("box") + ' [data-act="remove"]')).to_be_hidden()
        assert folds.evaluate_all(_LEFT_EDGES_JS) == column
        page.locator(_row("box")).get_by_role("button", name="Delete", exact=True).click()
        expect(page.locator(_row("box"))).to_have_count(0, timeout=30000)
        expect(pane.locator(".machines-row")).to_have_count(1)
        page.wait_for_function(f"!{_OPTIONS_JS}.includes('box')", timeout=5000)
        other.wait_for_function(f"!{_OPTIONS_JS}.includes('box')", timeout=5000)
        assert mach.load_machines() == []

        # An example of /machine goes into the chat's text box.
        pane.get_by_role("button", name="Put /machine list into the chat box").click()
        expect(page.locator("#task-input")).to_have_value("/machine list")
        expect(page.locator("#task-input")).to_be_focused()

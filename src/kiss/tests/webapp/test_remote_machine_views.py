# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from
# test_explorer_scm_commands and named as a parameter below)
"""E2E tests: the Explorer and Source Control follow the machine a tab runs on.

The real remote webapp (an in-process ``RemoteAccessServer`` whose
working directory is a git repository) with a real second daemon
(:mod:`kiss.tests.remote_daemon`) registered as machine ``box``, whose
working directory is another repository, driven by headless Chromium:

* picking ``box`` in the machine drop-down rebuilds the Explorer on
  box's working directory (its files, not this daemon's; the folder
  added to this daemon's Explorer is left out) and the Source Control
  view on box's repository (its branch and commit);
* a file clicked in box's Explorer opens with box's content, and a
  save writes it on box;
* picking this machine again brings this daemon's folders back;
* the folder a command for box names is box's, for a page that sends
  no credential too (this daemon keeps such a page inside its own
  working directory, which says nothing about box's folders).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, sync_playwright
from websockets.asyncio.client import connect

from kiss.agents.sorcar import machines as mach
from kiss.tests.conftest import goto_retrying_network_change, pick_in_strip, posix_only
from kiss.tests.remote_daemon import RemoteDaemon, forget_machines, start_remote_daemon
from kiss.tests.server.conftest import no_verify_ssl
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    _git,
    _request,
    harness,  # noqa: F401  (module fixture)
    sign_in_as_owner,
)
from kiss.tests.webapp.test_workspace_sections import _show_view


@pytest.fixture(scope="module")
def browser():
    """One shared headless Chromium for every test in this module."""
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--ignore-certificate-errors"])
        yield b
        b.close()


class Box:
    """The remote daemon ``box`` whose working directory is a repository."""

    def __init__(self, harness: ExplorerHarness, cleanup: contextlib.ExitStack) -> None:
        root = Path(harness.tmpdir)
        self.work = root / "box-work"
        self.work.mkdir()
        _git(self.work, "init", "-q", "-b", "box-main")
        (self.work / "box-notes.txt").write_text("notes kept on the box\n", newline="\n")
        (self.work / "box-dir").mkdir()
        (self.work / "box-dir" / "inner.txt").write_text("inner\n", newline="\n")
        _git(self.work, "add", "-A")
        _git(self.work, "commit", "-q", "-m", "box: the only commit")
        self.home = root / "box-home"
        self.daemon: RemoteDaemon = start_remote_daemon(
            self.home, password="pw-box", config={"work_dir": str(self.work)},
        )
        cleanup.callback(self.daemon.stop)
        forget_machines()
        mach.add_and_introduce("box", self.daemon.url, "pw-box")


@pytest.fixture(scope="module")
def box(harness: ExplorerHarness) -> Iterator[Box]:
    with contextlib.ExitStack() as cleanup:
        cleanup.callback(forget_machines)
        yield Box(harness, cleanup)


ROOT_PATHS = (
    "() => [...document.querySelectorAll('#explorer-tree > .explorer-row.is-root')]"
    ".map(r => r.dataset.explorerPath)"
)
FILE_NAMES = (
    "() => [...document.querySelectorAll('#explorer-tree .explorer-row.is-file')]"
    ".map(r => r.textContent.trim())"
)


def _open(browser: Browser, harness: ExplorerHarness, owner: bool = False) -> Page:
    context = browser.new_context(
        ignore_https_errors=True, viewport={"width": 1280, "height": 900},
        service_workers="block",
    )
    try:
        if owner:
            sign_in_as_owner(context, harness)
        context.add_init_script(
            "localStorage.setItem('kissTipsOptOut', '1');"
            # A folder added to this daemon's Explorer earlier.
            "localStorage.setItem('kiss-explorer-roots', JSON.stringify(['"
            + str(harness.plain_dir).replace("\\", "\\\\") + "']));",
        )
        page = context.new_page()
        goto_retrying_network_change(page, harness.base_url + "/")
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        page.wait_for_function(
            "() => [...document.querySelectorAll('#chat-machine option')]"
            ".some(o => o.value === 'box')",
            timeout=20000,
        )
        # Explorer lists its folders once its app is on screen.
        _show_view(page, "explorer")
        page.wait_for_selector(".explorer-row.is-file", timeout=15000)
    except BaseException:
        context.close()
        raise
    return page


def _wait_roots(page: Page, roots: list[str]) -> None:
    page.wait_for_function(
        "(roots) => JSON.stringify((" + ROOT_PATHS + ")()) === JSON.stringify(roots)",
        arg=roots, timeout=15000,
    )


def _wait_branch(page: Page, branch: str) -> None:
    page.wait_for_function(
        "(b) => document.getElementById('scm-branch').textContent === b",
        arg=branch, timeout=15000,
    )


def test_machine_pick_shows_the_machines_explorer_and_source_control(
    browser: Browser, harness: ExplorerHarness, box: Box,
) -> None:
    page = _open(browser, harness, owner=True)
    try:
        assert page.evaluate(ROOT_PATHS) == [str(harness.work_dir), str(harness.plain_dir)]
        assert "README.md" in page.evaluate(FILE_NAMES)
        pick_in_strip(page, "chat-machine", "box")
        _wait_roots(page, [str(box.work)])
        page.wait_for_function(
            "() => (" + FILE_NAMES + ")().includes('box-notes.txt')", timeout=15000,
        )
        names = page.evaluate(FILE_NAMES)
        assert "README.md" not in names, names
        _show_view(page, "scm")
        _wait_branch(page, "box-main")
        page.wait_for_function(
            "() => [...document.querySelectorAll('#scm-graph .scm-commit')]"
            ".some(c => c.textContent.includes('box: the only commit'))",
            timeout=15000,
        )
        # Home again: this daemon's repository and folders.
        pick_in_strip(page, "chat-machine", "")
        _wait_branch(page, "main")
        _show_view(page, "explorer")
        _wait_roots(page, [str(harness.work_dir), str(harness.plain_dir)])
        page.wait_for_function(
            "() => (" + FILE_NAMES + ")().includes('README.md')", timeout=15000,
        )
    finally:
        page.context.close()


def test_a_file_of_the_machine_opens_and_saves_there(
    browser: Browser, harness: ExplorerHarness, box: Box,
) -> None:
    page = _open(browser, harness)
    try:
        pick_in_strip(page, "chat-machine", "box")
        page.wait_for_function(
            "() => (" + FILE_NAMES + ")().includes('box-notes.txt')", timeout=15000,
        )
        page.locator(".explorer-row.is-file", has_text="box-notes.txt").click()
        # The editor comes from a CDN; without it the page shows the file as plain text.
        page.wait_for_function(
            "() => document.querySelector('.content-code-fallback') || (window.monaco"
            " && monaco.editor.getModels()"
            ".some(m => m.getValue().includes('notes kept on the box')))",
            timeout=20000,
        )
        if page.locator(".content-code-fallback").count() > 0:
            pytest.skip("Monaco CDN unreachable: no editor to test")
        page.evaluate(
            "() => monaco.editor.getModels().find(m => m.getValue().includes('notes kept'))"
            ".setValue('notes edited from afar\\n')"
        )
        page.wait_for_selector(".content-save-btn:not([disabled])", timeout=10000)
        page.click(".content-save-btn")
        page.wait_for_function(
            "() => [...document.querySelectorAll('.content-save-status')]"
            ".some(e => e.textContent === 'Saved')",
            timeout=15000,
        )
        assert (box.work / "box-notes.txt").read_text() == "notes edited from afar\n"
        assert not (harness.work_dir / "box-notes.txt").exists()
    finally:
        page.context.close()


async def _shell_folder(harness: ExplorerHarness, work_dir: str, machine: str) -> str:
    """Where the shell a page with no credential opens on *machine* starts, else the refusal."""
    async with asyncio.timeout(60), connect(harness.ws_url, ssl=no_verify_ssl()) as ws:
        await ws.send(json.dumps({"type": "auth", "password": ""}))
        output = ""
        while True:
            msg = json.loads(await ws.recv())
            if msg.get("type") == "auth_ok":
                await ws.send(json.dumps({
                    "type": "terminalOpen", "tab_id": "term-box", "cols": 100, "rows": 30,
                    "workDir": work_dir, "machine": machine,
                }))
            elif msg.get("type") == "terminalOpened":
                await ws.send(json.dumps({
                    "type": "terminalInput", "tab_id": "term-box",
                    "data": 'echo "in=[$(pwd -P)]"\n',
                }))
            elif msg.get("type") == "terminalError":
                return str(msg["text"])
            elif msg.get("type") == "terminalData":
                output += str(msg["data"])
                # The typed line is echoed too: it has the ``$`` the answer has not.
                found = re.search(r"in=\[([^\]$]+)\]", output)
                if found:
                    await ws.send(json.dumps({"type": "terminalClose", "tab_id": "term-box"}))
                    return found.group(1)


@posix_only("a terminal tab needs a pty")
def test_a_page_that_sends_no_credential_names_the_machines_own_folders(
    harness: ExplorerHarness, box: Box,
) -> None:
    """The folder of a command for box is box's: its shell starts there, its status is read there.

    ``box.work`` lies outside this daemon's working directory, where
    this daemon keeps a page that sends no credential.  A name no
    machine is registered under lifts nothing: the command is refused,
    and without a machine the folder is this daemon's own again.
    """
    work = str(box.work)
    assert harness.run(_shell_folder(harness, work, "box")) == os.path.realpath(work)
    status = _request(
        harness, {"type": "gitStatus", "workDir": work, "machine": "box"}, "gitStatus",
        local=False,
    )
    assert (status["workDir"], status["branch"]) == (work, "box-main")

    assert harness.run(_shell_folder(harness, work, "nowhere")) == (
        "nowhere is not a registered machine"
    )
    stranger = _request(
        harness, {"type": "gitStatus", "workDir": work, "machine": "nowhere"}, "gitStatus",
        local=False,
    )
    assert stranger == {
        "type": "gitStatus", "error": "no machine named 'nowhere'", "machine": "nowhere",
    }
    here = _request(harness, {"type": "gitStatus", "workDir": work}, "gitStatus", local=False)
    assert (here["workDir"], here["branch"]) == (str(harness.work_dir), "main")

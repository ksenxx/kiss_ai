# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `service` and `bash_shell` fixtures are imported from
#   kiss.tests.server.test_audit1013_terminal_open_lock and are intentionally
#   shadowed by test parameters of the same name)
"""E2E: two opens of one terminal tab on one connection, closed while one or both wait.

On a machine's daemon every browser connection of the local daemon
forwards its ``terminalOpen`` over the machine's one stream, so two
opens of the same tab carry the same ``connId``.  Each open registers
an ``_Opening`` that ``close``, ``viewer_gone`` and ``shutdown`` flag,
and deregisters it when done.  The two are equal by value, so the
openings compare by identity: an open that finishes removes its own,
never the other one still waiting for its turn (which ``close`` would
then miss, and the waiting open would start a shell for the closed tab
or re-attach a detached one to a dead connection).

The harmful order is forced with a :class:`Pause` at
``TerminalService._start``, which an open enters after registering
and before it asks for the spawn lock: the first open is held there,
the second one starts the tab's shell and finishes, and the tab is
closed while the first is still registered.  The order opens queue in
behind another tab's spawn (held as in
``test_audit1013_terminal_open_lock``) is checked too.  In neither does
the closed tab get a shell of a waiting open, and a later open starts a
fresh one.
"""

from __future__ import annotations

import sys
import threading
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.server.terminal_tab import TerminalService
from kiss.tests.conftest import wait_for
from kiss.tests.server.pause import Pause, on_thread
from kiss.tests.server.test_audit1013_terminal_open_lock import (
    _open_in_thread,
    bash_shell,  # noqa: F401  (fixture used by param name)
    held_spawn,
    service,  # noqa: F401  (fixture used by param name)
    wait_for_openings,
)
from kiss.tests.server.test_terminal_tab_service import session_count

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="terminal tabs need a pty")


def _opens_afresh(svc: TerminalService, printer: Any, work: Path, before: int) -> None:
    """A later open of the closed tab starts a new shell that runs a command."""
    svc.open("tab-t", "stream", str(work), 80, 24)
    opened = printer.of_type("terminalOpened", "stream")
    assert len(opened) == before + 1 and opened[-1]["attached"] is False
    svc.input("tab-t", "stream", "echo fresh-$((1+1))\n")
    printer.wait_for(lambda: "fresh-2" in printer.output("tab-t"))


def test_both_waiting_opens_of_a_closed_tab_start_no_shell(
    service: Any, bash_shell: Path, tmp_path: Path,
) -> None:
    svc, printer = service
    work = tmp_path / "work"
    work.mkdir()
    # Another tab's spawn holds the spawn lock.
    with held_spawn() as spawn:
        holder = _open_in_thread(svc, "tab-x", "conn-x", work)
        assert spawn.paused.wait(10.0)
        first = _open_in_thread(svc, "tab-t", "stream", work)
        second = _open_in_thread(svc, "tab-t", "stream", work)
        wait_for_openings(svc, 3)  # the holder's and both of tab-t's are registered
        assert holder.is_alive() and first.is_alive() and second.is_alive()
        svc.close("tab-t", "stream")
    for opener in (holder, first, second):
        opener.join(10.0)
        assert not opener.is_alive()

    assert [e["tab_id"] for e in printer.of_type("terminalOpened")] == ["tab-x"]
    assert session_count(svc) == 1
    _opens_afresh(svc, printer, work, 0)


def test_an_open_that_finishes_first_leaves_the_earlier_open_closable(
    service: Any, bash_shell: Path, tmp_path: Path,
) -> None:
    """The second open's shell comes up and its open ends before the first one's.

    The tab is then closed: the first open, still registered, is
    flagged by the close and starts no shell once let go.
    """
    svc, printer = service
    work = tmp_path / "work"
    work.mkdir()
    first = threading.Thread(
        target=svc.open, args=("tab-t", "stream", str(work), 80, 24), daemon=True,
    )
    with Pause(TerminalService._start.__code__, partial(on_thread, first)) as hold:
        first.start()
        assert hold.paused.wait(10.0)
        svc.open("tab-t", "stream", str(work), 80, 24)
        assert len(printer.of_type("terminalOpened", "stream")) == 1
        wait_for_openings(svc, 1)  # the first open's, which the second must not have removed
        svc.close("tab-t", "stream")
        hold.release()
        first.join(10.0)
        assert not first.is_alive() and not hold.expired
    assert wait_for(lambda: session_count(svc) == 0, 30.0), "the closed tab's shell lives on"
    assert len(printer.of_type("terminalOpened", "stream")) == 1
    _opens_afresh(svc, printer, work, 1)

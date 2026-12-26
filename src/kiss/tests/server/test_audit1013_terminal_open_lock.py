# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a slow shell spawn must not stall the other terminal tabs.

``TerminalService.open`` used to hold the service lock while it forked
the shell (``_spawn``: start-up files, ``pty.fork``, the first
``TIOCSWINSZ``).  ``input``/``resize``/``close``/``viewer_gone`` take
the same lock on the server loop, so every keystroke of every other
terminal tab waited for the fork to finish.

The spawn is held here for real, with no test double: a
:class:`~kiss.tests.server.pause.Pause` holds the opening thread where
it enters ``_spawn``, under the spawn lock (a FIFO in the place of the
start-up file no longer holds it: the service replaces it unread).
Before the fix the ``input`` on the other tab blocks on the lock for as
long as the spawn is held; after it the keystrokes reach the first
shell and its output comes back while the second spawn is still held.

The second test (Linux only: it reads ``/proc``) drives two ``open``
calls for the same tab id that arrive while no session exists.  Opens
are serialized by the spawn lock, so the second waits for the first's
shell and re-attaches to it: one shell, one ``terminalOpened
attached=False`` and one ``attached=True``.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.core.processes import find_bash
from kiss.server.terminal_tab import TerminalService
from kiss.tests.conftest import wait_for
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_terminal_tab_service import ConnPrinter, own_history, session_count

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="terminal tabs need a pty",
)


@pytest.fixture
def bash_shell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ``$SHELL`` at a wrapper NAMED ``bash`` and ``$KISS_HOME`` at a temp dir.

    The name makes the service write its ``bashrc`` start-up file under
    ``$KISS_HOME/terminal`` on every spawn; the wrapper itself runs bash
    without any dotfile (it drops the ``--rcfile`` the service passes,
    so the content of that file never matters), with a home and history
    of its own (``own_history``).
    """
    bash = find_bash()
    assert bash, "the terminal tests need bash on PATH"
    wrapper = tmp_path / "shell" / "bash"
    wrapper.parent.mkdir()
    wrapper.write_text(f'#!/bin/sh\n{own_history(tmp_path)}exec "{bash}" --noprofile --norc\n')
    wrapper.chmod(0o755)
    monkeypatch.setenv("SHELL", str(wrapper))
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "home"))
    return tmp_path / "home" / "terminal" / "bashrc"


@pytest.fixture
def service() -> Any:
    printer = ConnPrinter()
    svc = TerminalService(printer)
    yield svc, printer
    svc.shutdown()


def _any_spawn(values: dict[str, Any]) -> bool:
    return True


def held_spawn() -> Pause:
    """Return a hold of the next shell spawn, where it starts under the spawn lock.

    A context manager: ``paused`` is set once an open is held, and
    ``release`` (or leaving the block) lets it fork.
    """
    return Pause(TerminalService._spawn.__code__, _any_spawn)


def _open_in_thread(svc: TerminalService, tab_id: str, conn_id: str, cwd: Path) -> threading.Thread:
    thread = threading.Thread(
        target=svc.open, args=(tab_id, conn_id, str(cwd), 80, 24), daemon=True,
    )
    thread.start()
    return thread


def _has_openings(svc: TerminalService, count: int) -> bool:
    with svc._lock:
        return len(svc._openings) == count


def wait_for_openings(svc: TerminalService, count: int) -> None:
    """Wait until *count* opens are registered with *svc* (pending: waiting or forking)."""
    assert wait_for(partial(_has_openings, svc, count), 10.0), (
        f"{count} opens were expected to be pending"
    )


def _shells_in(cwd: Path) -> list[int]:
    """Return the pids of this process's live children whose cwd is *cwd*."""
    me = os.getpid()
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            # Bytes: a process name (in parentheses) is any bytes, not ASCII.
            with open(f"/proc/{entry}/stat", "rb") as handle:
                fields = handle.read().rsplit(b")", 1)[1].split()
            if int(fields[1]) != me or fields[0] == b"Z":
                continue
            if os.readlink(f"/proc/{entry}/cwd") == str(cwd):
                found.append(int(entry))
        except OSError:
            continue
    return found


def test_input_on_another_tab_is_not_blocked_by_a_slow_spawn(
    service: Any, bash_shell: Path, tmp_path: Path,
) -> None:
    svc, printer = service
    work = tmp_path / "work"
    work.mkdir()
    svc.open("tab-a", "conn-1", str(work), 80, 24)
    assert len(printer.of_type("terminalOpened", "conn-1")) == 1
    assert bash_shell.is_file()

    with held_spawn() as spawn:
        opener = _open_in_thread(svc, "tab-b", "conn-2", work)
        assert spawn.paused.wait(10.0), "tab-b's spawn was expected to be held"
        typer = threading.Thread(
            target=svc.input, args=("tab-a", "conn-1", "echo marker-$((40+2))\n"),
            daemon=True,
        )
        typer.start()
        typer.join(3.0)
        assert not typer.is_alive(), "input on tab-a blocked behind tab-b's spawn"
        sizer = threading.Thread(target=svc.resize, args=("tab-a", "conn-1", 120, 40), daemon=True)
        sizer.start()
        sizer.join(3.0)
        assert not sizer.is_alive(), "resize on tab-a blocked behind tab-b's spawn"
        printer.wait_for(lambda: "marker-42" in printer.output("tab-a"), timeout=5.0)
        assert opener.is_alive(), "tab-b's spawn should still be held"
    opener.join(10.0)
    assert not opener.is_alive()
    assert bash_shell.is_file()
    opened = printer.of_type("terminalOpened", "conn-2")
    assert len(opened) == 1 and opened[0]["tab_id"] == "tab-b" and opened[0]["attached"] is False
    assert session_count(svc) == 2
    svc.input("tab-b", "conn-2", "echo from-b-$((40+2))\n")
    printer.wait_for(lambda: "from-b-42" in printer.output("tab-b"), timeout=5.0)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="inspects shells through /proc")
def test_concurrent_opens_of_one_tab_keep_a_single_shell(
    service: Any, bash_shell: Path, tmp_path: Path,
) -> None:
    svc, printer = service
    work = tmp_path / "race"
    work.mkdir()
    # The first open is held in its spawn; the second waits for it (one
    # spawn at a time) and finds its shell.
    with held_spawn() as spawn:
        first = _open_in_thread(svc, "tab-r", "conn-1", work)
        assert spawn.paused.wait(10.0)
        second = _open_in_thread(svc, "tab-r", "conn-2", work)
        wait_for_openings(svc, 2)
        assert first.is_alive() and second.is_alive()
    first.join(10.0)
    second.join(10.0)
    assert not first.is_alive() and not second.is_alive()

    assert session_count(svc) == 1
    opened = printer.of_type("terminalOpened")
    assert sorted(e["attached"] for e in opened) == [False, True]
    assert {e["tab_id"] for e in opened} == {"tab-r"}
    # One shell was forked: one live child in the work dir, no zombie.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and len(_shells_in(work)) != 1:
        time.sleep(0.05)
    assert len(_shells_in(work)) == 1
    # The shell now belongs to the connection whose open came second (a re-attach).
    owner = [e["connId"] for e in opened if e["attached"]][0]
    svc.input("tab-r", owner, "echo survivor-$((40+2))\n")
    printer.wait_for(lambda: "survivor-42" in printer.output("tab-r"), timeout=5.0)
    svc.close("tab-r")
    printer.wait_for(lambda: printer.of_type("terminalExit"), timeout=5.0)
    assert session_count(svc) == 0
    assert _shells_in(work) == []

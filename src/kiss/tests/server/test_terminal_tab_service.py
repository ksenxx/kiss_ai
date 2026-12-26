# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the terminal-tab service behind the remote webapp's "Terminal".

:class:`kiss.server.terminal_tab.TerminalService` runs a real shell on a
real pty here: output streams as ``terminalData`` events to the owning
connection only, the pty follows ``resize``, the shell's exit code
arrives as ``terminalExit``, a tab that was closed hangs its shell up
(and kills one that ignores the hang-up, its foreground job with it), a
dropped connection keeps the shell for a re-attach until the grace period
runs out, and ``shutdown`` reaps everything.

The Windows branch of ``open`` (no :mod:`pty`) and a shell spawn that
raises cannot be reached on the Linux hosts these tests run on without
replacing module globals, so they are not exercised here.  The browser
half (xterm.js, the "..." menu item, the tab) is covered by
``tests/webapp/test_remote_terminal_tab.py``. The writer's defensive
``BlockingIOError``/``OSError`` handlers cover a kernel readiness change
or an invalid descriptor; the public API has one writer and never closes
its descriptor before that writer, so those failures cannot be forced
here without replacing an OS call or violating descriptor ownership.
``_wait_out``'s ``ChildProcessError`` handler needs someone else to
collect a given-up shell before its waiting thread does, and nothing in
the service or in a test may: the pid could already be another process's.

The service runs the developer's ``$SHELL`` as an interactive login
shell, dotfiles included (a ``cd`` in ``~/.zshrc`` moves it out of the
work dir, zsh refuses the first ``exit`` while a job runs and prompts
with ``%``, not ``$``).  The tests therefore point ``SHELL`` at
:func:`hermetic_shell`, a wrapper for ``bash --noprofile --norc``.
"""

from __future__ import annotations

import os
import re
import selectors
import shlex
import shutil
import signal
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.channel_workspace import enter_workspace, exit_workspace
from kiss.core.processes import find_bash
from kiss.server import terminal_tab
from kiss.server.terminal_tab import TerminalService, default_shell
from kiss.tests.conftest import (
    no_descriptor_left,
    nproc_limit_lowered_to_one,
    thread_start_can_be_starved,
)
from kiss.tests.server.pause import Pause, Pauses

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="terminal tabs need a pty",
)


def session_count(svc: TerminalService) -> int:
    """Return how many shells *svc* is running."""
    with svc._lock:
        return len(svc._sessions)


def own_history(directory: Path) -> str:
    """Return the wrapper line that gives a test shell a ``$HOME`` and ``$HISTFILE`` of its own.

    bash cuts ``$HISTFILE`` (``~/.bash_history`` by default) down to
    ``$HISTSIZE`` entries as it starts and appends its input to it as
    it exits, ``--norc`` or not: a test shell run with the developer's
    ``$HOME`` rewrote their history.

    Args:
        directory: The per-test temp dir; the home is ``shell-home`` in it.

    Returns:
        A ``/bin/sh`` ``export`` line, newline included.
    """
    home = directory / "shell-home"
    home.mkdir(exist_ok=True)
    history = shlex.quote(str(home / ".bash_history"))
    return f"export HOME={shlex.quote(str(home))} HISTFILE={history}\n"


def hermetic_shell(directory: Path) -> Path:
    """Write and return a ``$SHELL`` for the tests: bash without any dotfile.

    The wrapper execs ``bash --noprofile --norc`` with the arguments the
    service passes (``-l`` on macOS), so the shell starts in the work
    dir whatever the developer's own shell and rc files do, exits on
    the first ``exit``, prompts with ``$`` (its own ``PS1``: bash's
    default prompt ends in ``#`` for root, and an exported ``PS1`` would
    replace it) and prints nothing first
    (macOS's ``/bin/bash`` greets a login shell with its "now zsh"
    notice unless ``BASH_SILENCE_DEPRECATION_WARNING`` is set), with a
    home and history of its own (:func:`own_history`).

    Args:
        directory: Where to write the wrapper (a per-test temp dir).

    Returns:
        The absolute path of the executable wrapper.
    """
    bash = find_bash()
    assert bash, "the terminal tests need bash on PATH"
    wrapper = directory / "test-shell"
    wrapper.write_text(
        "#!/bin/sh\n"
        "export BASH_SILENCE_DEPRECATION_WARNING=1 PS1='$ '\n"
        f"{own_history(directory)}"
        f'exec "{bash}" --noprofile --norc "$@"\n'
    )
    wrapper.chmod(0o755)
    return wrapper


@pytest.fixture(autouse=True)
def _bash_without_dotfiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHELL", str(hermetic_shell(tmp_path)))


class ConnPrinter:
    """Collects the per-connection events the service broadcasts."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.lock = threading.Lock()

    def broadcast(self, event: dict[str, Any]) -> None:
        with self.lock:
            self.events.append(dict(event))

    def of_type(self, kind: str, conn_id: str | None = None) -> list[dict[str, Any]]:
        with self.lock:
            return [
                e for e in self.events
                if e["type"] == kind and (conn_id is None or e["connId"] == conn_id)
            ]

    def output(self, tab_id: str, conn_id: str | None = None) -> str:
        return "".join(
            e["data"] for e in self.of_type("terminalData", conn_id) if e["tab_id"] == tab_id
        )

    def wait_for(self, predicate: Any, timeout: float = 30.0) -> None:
        """Poll *predicate* until it holds; fail with every event seen so far.

        The default bound covers a shell that is only starting: under a
        full-suite load the hermetic bash has taken more than 10 s from
        spawn to its first prompt (the pty echo of typed input arrives
        long before).
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.02)
        with self.lock:
            seen = [(e["type"], e.get("tab_id"), e.get("data", "")) for e in self.events]
        raise AssertionError(f"timed out waiting for terminal events; got {seen!r}")


def _wait_until(predicate: Any, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not met in time")


def _alive(pid: int) -> bool:
    """Return whether *pid* still exists (an orphan killed is reaped by init at once).

    Only an observation: a pid that was reused reads as alive and fails
    the test, but no test signals a pid it read, which after the
    process's exit may be another process's (:func:`lifetime_loop`).
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def lifetime_loop(keep: Path, body: str = ":") -> str:
    """Return a ``sh`` loop running *body* while *keep* exists, five minutes at most.

    A test's job that outlives its shell by design, or that the service
    should kill, ends on its own when the :func:`keep` fixture removes
    *keep* at the test's end: the test never kills a pid itself.
    """
    marker = shlex.quote(str(keep))
    return (
        f"n=0; while [ -e {marker} ] && [ $n -lt 3000 ]; "
        f"do {body}; sleep 0.1; n=$((n+1)); done"
    )


@pytest.fixture
def keep(tmp_path: Path) -> Iterator[Path]:
    """The marker of :func:`lifetime_loop`: removed when the test ends."""
    marker = tmp_path / "keep"
    marker.touch()
    yield marker
    marker.unlink(missing_ok=True)  # a test may end what it keeps alive sooner


@pytest.fixture
def service() -> Any:
    printer = ConnPrinter()
    svc = TerminalService(printer)
    yield svc, printer
    svc.shutdown()


def test_default_shell_falls_back_when_shell_env_is_not_executable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SHELL", "/nonexistent/shell-xyz")
    argv = default_shell()
    assert os.access(argv[0], os.X_OK)
    assert argv[0].endswith(("bash", "sh"))
    monkeypatch.setenv("SHELL", argv[0])
    assert default_shell()[0] == argv[0]


def test_shell_runs_in_the_work_dir_and_streams_to_its_connection_only(
    service: Any, tmp_path: Path,
) -> None:
    svc, printer = service
    svc.open("tab-a", "conn-1", str(tmp_path), 100, 30)
    opened = printer.of_type("terminalOpened", "conn-1")
    assert len(opened) == 1
    assert opened[0]["tab_id"] == "tab-a"
    assert opened[0]["attached"] is False

    svc.input("tab-a", "conn-1", "echo marker-$((40+2)); pwd; stty size\n")
    printer.wait_for(
        lambda: "42" in printer.output("tab-a") and "30 100" in printer.output("tab-a"),
    )
    out = printer.output("tab-a")
    assert "marker-42" in out
    assert str(tmp_path) in out
    # Every event names the owning connection and nothing else.
    assert {e["connId"] for e in printer.events} == {"conn-1"}

    # Another connection can neither type into nor resize the shell.
    svc.input("tab-a", "conn-2", "echo intruder\n")
    svc.resize("tab-a", "conn-2", 10, 10)
    # Non-text input is ignored.
    svc.input("tab-a", "conn-1", 123)
    svc.input("tab-a", "conn-1", "")
    svc.input("tab-a", "conn-1", 'echo "size-$((1+2))=$(stty size)"\n')
    printer.wait_for(lambda: re.search(r"size-3=\d+ \d+\r?\n", printer.output("tab-a")))
    assert "size-3=30 100" in printer.output("tab-a")
    svc.resize("tab-a", "conn-1", 120, 40)
    svc.input("tab-a", "conn-1", "stty size\n")
    printer.wait_for(lambda: "40 120" in printer.output("tab-a"))
    assert "intruder" not in printer.output("tab-a")

    svc.input("tab-a", "conn-1", "exit 3\n")
    printer.wait_for(lambda: printer.of_type("terminalExit"))
    assert printer.of_type("terminalExit")[0] == {
        "type": "terminalExit", "tab_id": "tab-a", "code": 3, "connId": "conn-1",
    }
    assert session_count(svc) == 0
    # Commands for a gone tab are no-ops.
    svc.input("tab-a", "conn-1", "echo late\n")
    svc.resize("tab-a", "conn-1", 80, 24)
    svc.close("tab-a", "conn-1")


def test_a_shell_gets_no_workspace_of_a_channel_task(service: Any, tmp_path: Path) -> None:
    """The workspace of a channel task that runs as the shell is opened is not the shell's.

    It is the daemon's own (``channel_workspace``); a shell that was
    given it kept it for good, for every program started in it.
    """
    svc, printer = service
    assert enter_workspace("account-a", timeout=5)
    try:
        svc.open("tab-w", "conn-1", str(tmp_path), 80, 24)
    finally:
        exit_workspace("account-a")
    svc.input("tab-w", "conn-1", 'echo "workspace=[${KISS_CHANNEL_WORKSPACE-none}]"\n')
    printer.wait_for(lambda: re.search(r"workspace=\[[\w-]+\]", printer.output("tab-w")))
    assert "workspace=[none]" in printer.output("tab-w")


def test_dimensions_are_clamped_and_defaulted(service: Any, tmp_path: Path) -> None:
    svc, printer = service
    svc.open("tab-b", "conn-1", str(tmp_path), "wide", 5000)
    svc.input("tab-b", "conn-1", "stty size\n")
    printer.wait_for(lambda: "1000 80" in printer.output("tab-b"))
    svc.resize("tab-b", "conn-1", 0, True)
    svc.input("tab-b", "conn-1", "stty size\n")
    printer.wait_for(lambda: "24 1" in printer.output("tab-b"))


def test_missing_work_dir_falls_back_to_home(service: Any, tmp_path: Path) -> None:
    svc, printer = service
    svc.open("tab-c", "conn-1", str(tmp_path / "gone"), 80, 24)
    svc.input("tab-c", "conn-1", 'echo "in=[$(pwd -P)]"\n')
    home = f"in=[{os.path.realpath(os.path.expanduser('~'))}]"
    printer.wait_for(lambda: home in printer.output("tab-c"))


def test_close_hangs_up_and_kills_a_shell_that_ignores_sighup(
    service: Any, tmp_path: Path, keep: Path,
) -> None:
    """The kill reaches the shell's foreground job too: it inherited the
    ignored SIGHUP and runs in a process group of its own (job control)."""
    svc, printer = service
    pid_file = tmp_path / "job.pid"
    job = shlex.quote(f"echo $$ > {shlex.quote(str(pid_file))}; {lifetime_loop(keep)}")
    svc.open("tab-d", "conn-1", str(tmp_path), 80, 24)
    with svc._lock:
        session = svc._sessions["tab-d"]
    svc.input("tab-d", "conn-1", f"trap '' HUP; /bin/sh -c {job}\n")
    printer.wait_for(lambda: pid_file.exists() and pid_file.read_text().strip().isdigit())
    job_pid = int(pid_file.read_text())
    # A stranger cannot close it; the owner can.
    svc.close("tab-d", "conn-2")
    assert session_count(svc) == 1
    svc.close("tab-d", "conn-1")
    svc.close("tab-d", "conn-1")  # idempotent
    printer.wait_for(lambda: printer.of_type("terminalExit"), timeout=30)
    assert printer.of_type("terminalExit")[0]["code"] != 0
    assert session.killed_at is not None, "the hang-up was never escalated to a kill"
    assert session_count(svc) == 0
    _wait_until(lambda: not _alive(job_pid))


@pytest.mark.skipif(not thread_start_can_be_starved(), reason="requires enforced RLIMIT_NPROC")
@pytest.mark.parametrize("drop", ["close", "viewer_gone"])
def test_a_shell_whose_timer_thread_cannot_start_is_not_stranded(
    service: Any, tmp_path: Path, drop: str
) -> None:
    """``close`` (its SIGKILL timer) and a dropped connection (its grace
    timer) each start a thread; when none can start, the shell is torn
    down at once rather than left registered with nothing to end it."""
    svc, printer = service
    ready = tmp_path / "hup-ignored"
    svc.open("no-thread", "c1", str(tmp_path), 80, 24)
    svc.input("no-thread", "c1", f"trap '' HUP; echo > {shlex.quote(str(ready))}\n")
    printer.wait_for(ready.exists)
    with nproc_limit_lowered_to_one():
        if drop == "close":
            svc.close("no-thread", "c1")
        else:
            svc.viewer_gone("c1")
    printer.wait_for(lambda: printer.of_type("terminalExit"), timeout=15)
    assert session_count(svc) == 0
    svc.close("no-thread", "c1")  # nothing left: harmless


def test_close_lets_a_cooperative_shell_exit_at_once(service: Any, tmp_path: Path) -> None:
    """A shell that honours the hang-up exits on it: no kill is sent."""
    svc, printer = service
    svc.open("tab-e", "conn-1", str(tmp_path), 80, 24)
    with svc._lock:
        session = svc._sessions["tab-e"]
    printer.wait_for(lambda: printer.output("tab-e"))
    svc.close("tab-e", "conn-1")
    printer.wait_for(lambda: printer.of_type("terminalExit"), timeout=30)
    assert session.killed_at is None, "a shell that exits on SIGHUP was killed"


def test_shell_exit_is_reported_even_when_a_background_child_keeps_the_pty(
    service: Any, tmp_path: Path, keep: Path,
) -> None:
    """A background child keeps the pty's slave side open after the shell
    exits, so no EOF arrives on the master: the reader must notice the
    exit through ``waitpid`` instead."""
    svc, printer = service
    # The child outlives its shell by design; it ends with the test (``keep``).
    svc.open("tab-f", "conn-1", str(tmp_path), 80, 24)
    svc.input("tab-f", "conn-1", f"({lifetime_loop(keep)}) & echo bg-$((2+3)); exit 5\n")
    printer.wait_for(lambda: printer.of_type("terminalExit"), timeout=15)
    assert printer.of_type("terminalExit")[0]["code"] == 5
    assert "bg-5" in printer.output("tab-f")


def test_dropped_connection_keeps_the_shell_for_a_reattach(
    service: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc, printer = service
    svc.open("tab-g", "conn-1", str(tmp_path), 80, 24)
    # Computed values: the pty's echo of the typed line never contains them.
    svc.input("tab-g", "conn-1", "MARK=kept-$((6*7)); echo set-$((1+1))\n")
    printer.wait_for(lambda: "set-2" in printer.output("tab-g"), timeout=20)
    svc.viewer_gone("conn-1")
    svc.viewer_gone("conn-never")  # no shells: nothing happens
    assert session_count(svc) == 1
    # The reconnecting page re-opens with the same tab id from a new
    # connection and gets the SAME shell back (its variables intact),
    # and everything from then on goes to the new connection only.
    with printer.lock:
        boundary = len(printer.events)
    svc.open("tab-g", "conn-2", str(tmp_path), 90, 25)
    opened = printer.of_type("terminalOpened", "conn-2")
    assert opened and opened[-1]["attached"] is True
    svc.input("tab-g", "conn-2", 'echo "got-$((2+3))=$MARK"; stty size\n')
    printer.wait_for(lambda: re.search(
        r"got-5=kept-42\r?\n25 90\r?\n", printer.output("tab-g", "conn-2"),
    ))
    with printer.lock:
        after = printer.events[boundary:]
    assert {e["connId"] for e in after} == {"conn-2"}

    # Without a re-attach the shell is hung up once the grace runs out.
    monkeypatch.setattr(terminal_tab, "GRACE_SECONDS", 0.3)
    svc.viewer_gone("conn-2")
    printer.wait_for(lambda: printer.of_type("terminalExit"), timeout=15)
    assert session_count(svc) == 0


def test_resize_right_after_open_wins_over_the_opening_size(
    service: Any, tmp_path: Path,
) -> None:
    """A re-attach (or resize) that follows ``open`` at once must leave the
    pty at ITS size once the shell is up.  The opening size is applied on
    the master by the parent, in program order with the later ioctls; a
    forked child applying it before its exec could run after them on a
    loaded machine and the shell would start at the opening size."""
    svc, printer = service
    svc.open("tab-i", "conn-1", str(tmp_path), 80, 24)
    svc.viewer_gone("conn-1")
    svc.open("tab-i", "conn-2", str(tmp_path), 90, 25)
    svc.resize("tab-i", "conn-2", 100, 30)
    svc.input("tab-i", "conn-2", "stty size\n")
    printer.wait_for(lambda: "30 100" in printer.output("tab-i"), timeout=20)
    assert "24 80" not in printer.output("tab-i")


def test_a_shell_that_exits_at_once_still_reports_opened_before_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``terminalOpened`` is announced before the reader starts, so even
    ``true`` as the shell yields opened -> exit, never the reverse."""
    true = shutil.which("true")  # /bin/true on Linux, /usr/bin/true on macOS
    assert true
    monkeypatch.setenv("SHELL", true)
    printer = ConnPrinter()
    svc = TerminalService(printer)
    for i in range(10):
        svc.open(f"tab-{i}", "conn-1", str(tmp_path), 80, 24)
    printer.wait_for(lambda: len(printer.of_type("terminalExit")) == 10)
    for i in range(10):
        kinds = [e["type"] for e in printer.events if e["tab_id"] == f"tab-{i}"]
        assert kinds[0] == "terminalOpened"
        assert kinds[-1] == "terminalExit"
    assert session_count(svc) == 0


def test_streaming_background_child_does_not_hide_the_shell_exit(
    service: Any, tmp_path: Path, keep: Path,
) -> None:
    """A child that keeps printing after the shell exited must neither
    keep the tab alive nor starve the exit report.

    The child publishes its readiness itself, after its trap, and its
    computed ticks are on the tab before the shell is told to exit.
    It ends with the test (``keep``).
    """
    svc, printer = service
    ready = shlex.quote(str(tmp_path / "streaming"))
    loop = lifetime_loop(keep, "echo tick-$((20+1))")
    svc.open("tab-k", "conn-1", str(tmp_path), 80, 24)
    svc.input("tab-k", "conn-1", f"(trap '' HUP; : > {ready}; {loop}) &\n")
    printer.wait_for(
        lambda: (tmp_path / "streaming").exists() and "tick-21" in printer.output("tab-k"),
        timeout=20,
    )
    svc.input("tab-k", "conn-1", "exit 5\n")
    printer.wait_for(lambda: printer.of_type("terminalExit"), timeout=15)
    assert printer.of_type("terminalExit")[0]["code"] == 5
    assert session_count(svc) == 0


@pytest.mark.skipif(sys.platform != "linux", reason="inspects /proc")
def test_a_new_shell_does_not_inherit_older_pty_masters(service: Any, tmp_path: Path) -> None:
    svc, printer = service
    svc.open("tab-m", "conn-1", str(tmp_path), 80, 24)
    svc.open("tab-n", "conn-1", str(tmp_path), 80, 24)
    # The ``masters=`` marker is built from a shell variable so the echoed
    # command line never contains it literally; only the command's output
    # does, so the wait cannot be satisfied by the echo alone.
    svc.input("tab-n", "conn-1", "k=masters; echo $k=$(ls -l /proc/$$/fd | grep -c ptmx)\n")
    printer.wait_for(lambda: re.search(r"masters=\d+\r?\n", printer.output("tab-n")))
    found = re.search(r"masters=(\d+)\r?\n", printer.output("tab-n"))
    assert found and found.group(1) == "0"


def _stubborn(svc: TerminalService, tab_id: str, directory: Path, keep: Path) -> None:
    """Open *tab_id* with a shell that ignores the hang-up; return once it does."""
    ready = directory / f"{tab_id}.trapped"
    svc.open(tab_id, "conn-1", str(directory), 80, 24)
    svc.input(
        tab_id, "conn-1",
        f"trap '' HUP; : > {shlex.quote(str(ready))}; {lifetime_loop(keep)}\n",
    )
    _wait_until(ready.exists, timeout=30.0)


def _kills_tab(values: dict[str, Any], tab_id: str) -> bool:
    return bool(values["session"].tab_id == tab_id)


def test_shutdown_reaps_every_shell(service: Any, tmp_path: Path, keep: Path) -> None:
    svc, printer = service
    svc.open("tab-i", "conn-1", str(tmp_path), 80, 24)
    _stubborn(svc, "tab-j", tmp_path, keep)
    svc.shutdown()
    assert session_count(svc) == 0
    assert len(printer.of_type("terminalExit")) == 2
    svc.shutdown()  # nothing left: returns at once


def test_shutdown_starts_no_shell_for_an_open_behind_it(
    service: Any, tmp_path: Path, keep: Path,
) -> None:
    """A ``terminalOpen`` that arrives while the daemon stops gets no shell.

    While ``shutdown`` waited for a shell that ignores the hang-up, a
    tab whose shell had already left could open a new one (a page
    reloading): nothing hung that shell up, and ``shutdown`` returned
    at its deadline with it still running.  The stubborn shell's kill
    is held, so the open lands while ``shutdown`` is still waiting.
    """
    svc, printer = service
    svc.open("quick", "conn-1", str(tmp_path), 80, 24)
    _stubborn(svc, "stubborn", tmp_path, keep)
    stopping = threading.Thread(target=svc.shutdown, daemon=True)
    kill = Pause(TerminalService._kill_if_alive.__code__, partial(_kills_tab, tab_id="stubborn"))
    with kill:
        stopping.start()
        try:
            printer.wait_for(
                lambda: any(e["tab_id"] == "quick" for e in printer.of_type("terminalExit")),
            )
            assert kill.paused.wait(15), "the stubborn shell's kill never came"
            assert stopping.is_alive(), "shutdown returned with a shell still running"
            svc.open("quick", "conn-2", str(tmp_path), 80, 24)
            assert not printer.of_type("terminalOpened", "conn-2")
        finally:
            kill.release()
            stopping.join(10)
    assert not stopping.is_alive(), "shutdown did not return"
    # A shell started for conn-2 would never be hung up: this wait fails.
    _wait_until(lambda: session_count(svc) == 0)
    assert not printer.of_type("terminalError", "conn-2")


def test_close_interrupts_a_full_pty_write(
    service: Any, tmp_path: Path, keep: Path,
) -> None:
    """A foreground child retaining the slave cannot strand the input writer.

    The child reads nothing while *keep* exists (five minutes at most),
    so the writer stays stuck until the close kills it.
    """
    svc, printer = service
    pid_file = tmp_path / "foreground.pid"
    script = (
        "import os, pathlib, time; "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        f"[time.sleep(0.1) for _ in range(3000) if os.path.exists({str(keep)!r})]"
    )
    svc.open("blocked-write", "c1", str(tmp_path), 80, 24)
    with svc._lock:
        session = svc._sessions["blocked-write"]
    writer = next(t for t in threading.enumerate() if t.name == "terminal-write-blocked-")
    python = shlex.quote(sys.executable)
    svc.input(
        "blocked-write", "c1",
        f"stty raw -echo; trap '' HUP; {python} -c {shlex.quote(script)}\n",
    )
    printer.wait_for(lambda: pid_file.exists() and pid_file.read_text().isdigit())
    svc.input("blocked-write", "c1", "x" * (1024 * 1024))
    # The writer took the first 64 KiB piece and is stuck writing it.
    _wait_until(lambda: session.writes.qsize() < 16)
    # Input that the shell does not read is held only up to the bound
    # (1024 pieces), a frame that does not fit is dropped whole (no
    # paste loses its tail), and a full queue still lets the writer end.
    # Each frame is one piece while the writer is stuck: the loop is
    # bounded by the queue's capacity, whatever the writer does.
    for _ in range(terminal_tab._MAX_QUEUED_INPUT):
        if session.writes.qsize() >= 1023:
            break
        svc.input("blocked-write", "c1", "y")
    assert writer.is_alive() and session_count(svc) == 1
    assert session.writes.qsize() == 1023
    svc.input("blocked-write", "c1", "p" * (64 * 1024 + 1))
    assert session.writes.qsize() == 1023
    for _ in range(8):
        svc.input("blocked-write", "c1", "y")
    assert session.writes.qsize() == 1024
    svc.close("blocked-write", "c1")
    printer.wait_for(lambda: printer.of_type("terminalExit"))
    writer.join(5)
    assert not writer.is_alive(), "PTY input writer survived terminalExit"


def _after_reap(values: dict[str, Any], session: Any) -> bool:
    return session.reaped and threading.current_thread().name == "terminal-read-reaped"


def test_reconnect_never_attaches_to_a_reaped_shell(service: Any, tmp_path: Path) -> None:
    """Hold the real output drain after waitpid; reopening must refuse the dead shell."""
    svc, printer = service
    svc.open("reaped", "c1", str(tmp_path), 80, 24)
    with svc._lock:
        session = svc._sessions["reaped"]
    after_reap = partial(_after_reap, session=session)
    with Pause(selectors.DefaultSelector.select.__code__, after_reap) as gate:
        svc.input("reaped", "c1", "exit\n")
        assert gate.paused.wait(15), "reader did not reach its post-reap drain"
        svc.open("reaped", "c2", str(tmp_path), 80, 24)
        assert not printer.of_type("terminalOpened", "c2")
        assert printer.of_type("terminalError", "c2")
    printer.wait_for(lambda: printer.of_type("terminalExit", "c1"))
    svc.open("reaped", "c2", str(tmp_path), 80, 24)
    assert printer.of_type("terminalOpened", "c2")[0]["attached"] is False


def _starve_worker(values: dict[str, Any], name: str, limits: ExitStack) -> bool:
    if values["self"].name == name:
        limits.enter_context(nproc_limit_lowered_to_one())
    return False


@pytest.mark.skipif(not thread_start_can_be_starved(), reason="requires enforced RLIMIT_NPROC")
@pytest.mark.parametrize("worker", ["read", "write"])
def test_worker_start_failure_leaves_no_terminal(
    service: Any, tmp_path: Path, worker: str,
) -> None:
    """Starve each actual worker start after fork, without replacing any product code."""
    svc, printer = service
    with ExitStack() as limits, Pause(
        threading.Thread.start.__code__,
        partial(_starve_worker, name=f"terminal-{worker}-starved", limits=limits),
    ):
        svc.open("starved", "c1", str(tmp_path), 80, 24)
    assert session_count(svc) == 0
    assert not printer.of_type("terminalOpened")
    assert printer.of_type("terminalError")
    _wait_until(lambda: not any(t.name.endswith("-starved") for t in threading.enumerate()))
    svc.open("starved", "c2", str(tmp_path), 80, 24)
    assert printer.of_type("terminalOpened", "c2")[0]["attached"] is False
    svc.shutdown()
    _wait_until(lambda: not any(t.name.endswith("-starved") for t in threading.enumerate()))


def _starve_reader_selector(
    values: dict[str, Any], limits: ExitStack, starved: threading.Event,
) -> bool:
    if threading.current_thread().name.startswith("terminal-read-"):
        limits.enter_context(no_descriptor_left())
        starved.set()
    return False


def test_reader_selector_failure_releases_the_session(service: Any, tmp_path: Path) -> None:
    """A reader denied its selector (EMFILE after the fork) reaps the shell and frees the tab.

    The descriptor limit is lowered on the reader thread itself, at the
    entry of the real selector constructor, after the shell was forked
    and the session registered: the reader must then kill and reap the
    shell, report the failure and the exit, release the writer, and
    leave the tab free for a fresh shell.
    """
    svc, printer = service
    starved = threading.Event()
    with ExitStack() as limits, Pause(
        selectors.DefaultSelector.__init__.__code__,
        partial(_starve_reader_selector, limits=limits, starved=starved),
    ):
        svc.open("emfile", "c1", str(tmp_path), 80, 24)
        assert starved.wait(10), "the reader never reached its selector"
        printer.wait_for(lambda: printer.of_type("terminalExit"), timeout=15)
    assert session_count(svc) == 0
    assert "Too many open files" in printer.of_type("terminalError", "c1")[0]["text"]
    _wait_until(lambda: not any(t.name.endswith("-emfile") for t in threading.enumerate()))
    svc.open("emfile", "c2", str(tmp_path), 80, 24)
    assert printer.of_type("terminalOpened", "c2")[0]["attached"] is False
    svc.shutdown()
    _wait_until(lambda: not any(t.name.endswith("-emfile") for t in threading.enumerate()))


def test_terminal_exit_flushes_incomplete_utf8(service: Any, tmp_path: Path) -> None:
    """A truncated final character is replaced before terminalExit, never silently lost."""
    svc, printer = service
    svc.open("utf8", "c1", str(tmp_path), 80, 24)
    svc.input("utf8", "c1", "exec printf '\\342'\n")
    printer.wait_for(lambda: printer.of_type("terminalExit"))
    assert printer.output("utf8").endswith("\ufffd")


def test_malformed_surrogate_paste_still_reaches_shell(service: Any, tmp_path: Path) -> None:
    """One invalid JS code unit does not discard the rest of a paste."""
    svc, printer = service
    svc.open("surrogate", "c1", str(tmp_path), 80, 24)
    svc.input("surrogate", "c1", "v='x\ud800y'; printf '\\n%s\\n' \"$v\"; exit\n")
    printer.wait_for(lambda: printer.of_type("terminalExit"))
    assert "\r\nx?y\r\n" in printer.output("surrogate")


# A "shell" the daemon cannot collect after its kill: it lets a child of
# its own trace it (``PTRACE_SEIZE``), and the kernel shows a dead tracee
# to its tracer first, which here never looks, so the daemon's ``waitpid``
# finds nothing until the tracer is gone.  The tracer leaves the shell's
# session and pty (no hang-up or kill reaches it, and the master sees
# EOF once the shell is dead) and writes its pid, 0 where this host
# forbids tracing, to the file named by the first argument.  It waits
# 30 s at most for the shell's go-ahead (EOF if the shell died first)
# and stays while the file named by the second argument (the test's
# ``keep``, which it removes to let the shell be collected) exists,
# five minutes at most.
_HELD_BACK_SHELL = """\
import ctypes, os, select, sys, time
libc = ctypes.CDLL(None, use_errno=True)
libc.ptrace.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
allowed, allow = os.pipe()
tracer = os.fork()
if tracer == 0:
    os.close(allow)
    os.setsid()
    if not select.select([allowed], [], [], 30)[0] or not os.read(allowed, 1):
        os._exit(1)
    os.close(allowed)
    traced = libc.ptrace(0x4206, os.getppid(), None, None) == 0  # PTRACE_SEIZE
    null = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(null, fd)
    with open(sys.argv[1] + ".tmp", "w") as out:
        out.write(str(os.getpid() if traced else 0))
    os.rename(sys.argv[1] + ".tmp", sys.argv[1])
    for _ in range(3000 if traced else 0):
        if not os.path.exists(sys.argv[2]):
            break
        time.sleep(0.1)
    os._exit(0)
os.close(allowed)
libc.prctl(0x59616D61, tracer, 0, 0, 0)  # PR_SET_PTRACER: Yama lets that child attach
os.write(allow, b"x")
os.close(allow)
time.sleep(300)
"""

held_back = pytest.mark.skipif(
    sys.platform != "linux", reason="holds the shell's exit back with ptrace",
)


def _held_back_shell(directory: Path, keep: Path) -> tuple[str, Path]:
    """Write the held-back shell: its command line and the file its tracer's pid appears in.

    The test unlinks *keep* to end the tracer (no signal to a pid that
    may by then be another process's); the tracer then lets the daemon
    collect the shell.
    """
    script = directory / "held_back_shell.py"
    script.write_text(_HELD_BACK_SHELL)
    pid_file = directory / "tracer.pid"
    command = " ".join(
        shlex.quote(str(part)) for part in (sys.executable, script, pid_file, keep)
    )
    return command, pid_file


def _tracer_of(pid_file: Path) -> int:
    """Return the pid of the tracer holding the shell back (skip where tracing is forbidden)."""
    _wait_until(pid_file.exists, timeout=30.0)
    tracer = int(pid_file.read_text())
    if not tracer:
        pytest.skip("this host lets no process trace another")
    return tracer


@held_back
@pytest.mark.parametrize(
    "starved",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not thread_start_can_be_starved(), reason="requires enforced RLIMIT_NPROC",
            ),
        ),
    ],
    ids=["waited-for", "no-thread-to-wait"],
)
def test_a_shell_that_cannot_be_collected_after_its_kill_frees_its_tab(
    service: Any, tmp_path: Path, keep: Path, starved: bool,
) -> None:
    """Hung up, killed, then given up on: the tab is free, the shell is collected later.

    The reader used to wait for the shell without a bound, its tab,
    writer and pty master stuck with it.  Without a thread left to wait
    for the shell (*starved*) the tab is freed all the same, and the
    service still collects the shell with no other terminal open: its
    own reader waits for it.  It used to stay a zombie until the reader
    of another shell looked for its exit, for good when none came.
    """
    svc, printer = service
    command, pid_file = _held_back_shell(tmp_path, keep)
    svc.open("held", "c1", str(tmp_path), 80, 24)
    with svc._lock:
        shell_pid = svc._sessions["held"].pid
    svc.input("held", "c1", f"exec {command}\n")
    _tracer_of(pid_file)
    try:
        with ExitStack() as limits, Pause(
            threading.Thread.start.__code__,
            partial(_starve_worker, name="terminal-wait-held" if starved else "", limits=limits),
        ):
            svc.close("held", "c1")
            printer.wait_for(lambda: printer.of_type("terminalExit"), timeout=15)
        assert printer.of_type("terminalExit")[0]["code"] == -signal.SIGKILL
        assert session_count(svc) == 0
        if not starved:
            # The tab is free at once, though the old shell is still not collected.
            svc.open("held", "c1", str(tmp_path), 80, 24)
            assert len(printer.of_type("terminalOpened")) == 2
        assert _alive(shell_pid)
    finally:
        keep.unlink()  # the tracer ends: the daemon can collect the shell
    # Starved, no other shell is open whose reader could look: its own reader collects it.
    _wait_until(lambda: not _alive(shell_pid))
    if starved:
        svc.open("held", "c1", str(tmp_path), 80, 24)
        assert len(printer.of_type("terminalOpened")) == 2


def _close_own_tab(values: dict[str, Any]) -> bool:
    values["self"].close(values["tab_id"])
    return False


def _note_session(values: dict[str, Any], seen: list[Any]) -> bool:
    seen.append(values["session"])
    return True


@held_back
def test_a_cancelled_open_does_not_wait_for_a_shell_that_cannot_be_collected(
    service: Any, tmp_path: Path, keep: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An open closed while it forks kills its shell and returns within bounds."""
    svc, printer = service
    command, pid_file = _held_back_shell(tmp_path, keep)
    shell = tmp_path / "held-back-shell"
    shell.write_text(f"#!/bin/sh\nexec {command}\n")
    shell.chmod(0o755)
    monkeypatch.setenv("SHELL", str(shell))
    discarded: list[Any] = []
    discard = Pause(TerminalService._discard.__code__, partial(_note_session, seen=discarded))
    opener = threading.Thread(
        target=svc.open, args=("held", "c1", str(tmp_path), 80, 24), daemon=True,
    )
    # The tab is closed as its spawn starts, and the discard of the forked
    # shell is held until its tracer is attached.
    with Pauses(Pause(TerminalService._spawn.__code__, _close_own_tab), discard):
        opener.start()
        assert discard.paused.wait(30), "the cancelled open did not discard its shell"
        _tracer_of(pid_file)
        try:
            discard.release()
            opener.join(3 * terminal_tab._HANGUP_TIMEOUT)
            assert not opener.is_alive(), "the cancelled open waits for its shell without a bound"
            assert _alive(discarded[0].pid)
        finally:
            keep.unlink()  # the tracer ends: the daemon can collect the shell
    opener.join(10)
    assert session_count(svc) == 0 and not printer.of_type("terminalOpened")
    _wait_until(lambda: not _alive(discarded[0].pid))

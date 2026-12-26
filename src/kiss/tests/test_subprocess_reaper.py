# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The subprocess reaper plugin stops every process a test run leaves behind.

Each test writes a small pytest project into ``tmp_path`` (outside this
repository, so the root ``conftest.py`` is not picked up), runs pytest
on it in a fresh interpreter with ``-p kiss.tests.subprocess_reaper``,
and then checks from the outside that the processes the inner tests
started -- and deliberately never stopped -- are gone, and that the run
reported who leaked them.

Not exercised here: the Windows branches of ``_leads_own_group`` /
``kill_process_group`` (POSIX host), and what only fires when a child
exits, or is reaped by another thread, in the microseconds between the
liveness check and the signal (the ``ProcessLookupError`` / ``OSError``
fallbacks, and the group signal ``_signal`` then skips).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from kiss.core.processes import pid_alive
from kiss.tests.conftest import IS_WINDOWS, posix_only, source_pinned_env

_SLEEPER = "import time; time.sleep(600)"

_LEAK_TEST = f"""
import subprocess, sys
from pathlib import Path

def test_leak():
    proc = subprocess.Popen([sys.executable, "-c", {_SLEEPER!r}], start_new_session=True)
    Path(__file__).with_name("leaked.pid").write_text(str(proc.pid))
"""

# ``pid_alive`` rather than ``os.kill(pid, 0)``: on Windows the latter is
# not a probe but ``TerminateProcess`` (and raises ``WinError 87`` for a
# pid that is gone).
_ASSERT_DEAD = """
from pathlib import Path
from kiss.core.processes import pid_alive

def test_earlier_process_is_gone():
    assert not pid_alive(int(Path(__file__).with_name("leaked.pid").read_text()))
"""


_ASSERT_ALIVE = """
from pathlib import Path
from kiss.core.processes import pid_alive

def test_earlier_process_is_still_running():
    assert pid_alive(int(Path(__file__).with_name("leaked.pid").read_text()))
"""


def _run_pytest(
    project: Path, *launcher: str, optimized: bool = False
) -> subprocess.CompletedProcess[str]:
    """Run pytest on *project* in a fresh interpreter with the reaper plugin loaded.

    *launcher* is a command line the interpreter is started through (``unshare ...``);
    *optimized* runs it as ``python -O`` with plain asserts, so that no ``assert`` runs;
    otherwise an inherited ``PYTHONOPTIMIZE`` is dropped, so that every ``assert`` runs.
    """
    env = {key: value for key, value in source_pinned_env().items()
           if not key.startswith("PYTEST_") and key != "PYTHONOPTIMIZE"}
    if optimized:
        env["PYTHONOPTIMIZE"] = "1"
    return subprocess.run(
        [
            *launcher, sys.executable, "-m", "pytest", "-p", "kiss.tests.subprocess_reaper",
            "-p", "no:cacheprovider", *(["--assert=plain"] if optimized else []), "-q",
            str(project),
        ],
        capture_output=True, text=True, env=env, cwd=project, timeout=180, check=False,
    )


def _write(project: Path, name: str, source: str) -> None:
    (project / name).write_text(textwrap.dedent(source), encoding="utf-8")


def _leaked_pid(project: Path, name: str = "leaked.pid") -> int:
    return int((project / name).read_text())


def _assert_leaked_child_gone(project: Path, report: str) -> None:
    """Assert the child the inner run recorded in ``leaked.pid`` was terminated and is gone.

    *report* is the inner run's output: the reaper names the child and, judging by
    its own process handle, marks it ``(still running)`` if it survived the kill.
    The pid probe after the run is POSIX only: once the inner run has reaped the
    child, a Windows pid is soon reused (this run is one of many), so a live
    process there may be a new one.
    """
    pid = _leaked_pid(project)
    assert f"terminated: pid {pid}: " in report and "(still running)" not in report, report
    if not IS_WINDOWS:
        assert not pid_alive(pid)


# The inner projects' bounded waits for their children (``from readiness import ...``).
_READINESS = """
import os, time

def _exited(proc):
    return os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)

def wait_for_text(path, proc=None, timeout=60):
    '''Wait until *path* holds text; fail if *proc* exits first or *timeout* s pass.

    *proc* is checked with ``WNOWAIT``, so its exit status stays for the reaper.'''
    deadline = time.monotonic() + timeout
    while not (path.exists() and path.read_text()):
        assert time.monotonic() < deadline, f"{path.name} was never written"
        if proc is not None:
            exited = _exited(proc)
            assert exited is None, f"the child exited ({exited}) before writing {path.name}"
        time.sleep(0.01)

def wait_for_exit(proc, timeout=60):
    '''Return *proc*'s exit status once it exits, without reaping it.'''
    deadline = time.monotonic() + timeout
    while (exited := _exited(proc)) is None:
        assert time.monotonic() < deadline, "the child did not exit"
        time.sleep(0.01)
    return exited.si_status
"""


def test_process_leaked_by_a_test_is_gone_before_the_next_test(tmp_path: Path) -> None:
    _write(tmp_path, "test_a_leak.py", _LEAK_TEST)
    _write(tmp_path, "test_b_check.py", _ASSERT_DEAD)

    result = _run_pytest(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
    assert "LeakedSubprocessWarning: test test_a_leak.py::test_leak left 1 subprocess(es)" in (
        result.stdout
    )
    assert _SLEEPER in result.stdout  # test_b_check asserted the child is gone


def test_process_that_exits_on_its_own_is_not_reported(tmp_path: Path) -> None:
    _write(
        tmp_path, "test_quick.py", """
        import subprocess, sys

        def test_run_to_completion():
            subprocess.run([sys.executable, "-c", "pass"], check=True)
            with subprocess.Popen([sys.executable, "-c", "pass"]) as proc:
                proc.wait()
        """,
    )

    result = _run_pytest(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
    assert "LeakedSubprocessWarning" not in result.stdout
    assert "subprocess_reaper" not in result.stdout


def test_module_fixture_process_lives_exactly_as_long_as_its_module(tmp_path: Path) -> None:
    _write(
        tmp_path, "test_a_shared.py", f"""
        import os, subprocess, sys
        import pytest
        from pathlib import Path

        @pytest.fixture(scope="module")
        def server():
            proc = subprocess.Popen([sys.executable, "-c", {_SLEEPER!r}])
            Path(__file__).with_name("leaked.pid").write_text(str(proc.pid))
            yield proc

        def test_one(server):
            assert server.poll() is None

        def test_two(server):
            assert server.poll() is None
        """,
    )
    _write(tmp_path, "test_b_check.py", _ASSERT_DEAD)

    result = _run_pytest(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "3 passed" in result.stdout
    assert "module-scoped fixture 'server' (test_a_shared.py) left 1 subprocess(es)" in (
        result.stdout
    )


def test_setupclass_process_lives_exactly_as_long_as_its_class(tmp_path: Path) -> None:
    _write(
        tmp_path, "test_a_class.py", f"""
        import subprocess, sys, unittest
        from pathlib import Path

        class Server(unittest.TestCase):
            @classmethod
            def setUpClass(cls):
                cls.proc = subprocess.Popen([sys.executable, "-c", {_SLEEPER!r}])
                Path(__file__).with_name("leaked.pid").write_text(str(cls.proc.pid))

            def test_one(self):
                self.assertIsNone(self.proc.poll())

            def test_two(self):
                self.assertIsNone(self.proc.poll())
        """,
    )
    _write(tmp_path, "test_b_check.py", _ASSERT_DEAD)

    result = _run_pytest(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "3 passed" in result.stdout
    assert "class-scoped fixture '_unittest_setUpClass_fixture_Server'" in result.stdout


def test_process_started_outside_any_test_is_terminated_at_session_end(tmp_path: Path) -> None:
    _write(
        tmp_path, "conftest.py", f"""
        import subprocess, sys
        from pathlib import Path

        proc = subprocess.Popen([sys.executable, "-c", {_SLEEPER!r}])
        Path(__file__).with_name("leaked.pid").write_text(str(proc.pid))
        """,
    )
    _write(tmp_path, "test_noop.py", "def test_noop():\n    pass\n")

    result = _run_pytest(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "subprocess_reaper: the session left 1 subprocess(es) running; terminated:" in (
        result.stdout
    )
    _assert_leaked_child_gone(tmp_path, result.stdout)


@pytest.mark.parametrize("optimized", [False, True], ids=["asserts", "python-O"])
def test_owned_asyncio_subprocess_is_left_to_its_owner_until_session_end(
    tmp_path: Path, optimized: bool
) -> None:
    """A child something still references (here: a module global holding the
    asyncio ``Process``) is not the test's leak: it survives into the next
    test and is swept when the run ends -- under ``python -O`` too, where the
    test's bucket must still be closed although no ``assert`` runs."""
    _write(
        tmp_path, "test_a_async.py", f"""
        import asyncio, sys
        from pathlib import Path

        KEEP = []

        async def start():
            proc = await asyncio.create_subprocess_exec(sys.executable, "-c", {_SLEEPER!r})
            KEEP.append(proc)
            Path(__file__).with_name("leaked.pid").write_text(str(proc.pid))

        def test_start():
            asyncio.run(start())
        """,
    )
    _write(tmp_path, "test_b_check.py", _ASSERT_ALIVE)

    result = _run_pytest(tmp_path, optimized=optimized)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
    assert "LeakedSubprocessWarning" not in result.stdout
    assert "subprocess_reaper: the session left 1 subprocess(es) running; terminated:" in (
        result.stdout
    )
    _assert_leaked_child_gone(tmp_path, result.stdout)


@posix_only("waitid")
def test_owner_of_a_child_that_exited_still_gets_its_exit_status(tmp_path: Path) -> None:
    """Whether a child is still owned is decided before anything reaps it: an
    asyncio ``Process`` on a loop that is not running reads its child's exit
    status once the loop runs again, for a plain child and a group leader alike."""
    _write(
        tmp_path, "test_status.py", """
        import asyncio, os, sys

        LOOP = asyncio.new_event_loop()
        KEEP = []
        EXIT_LATER = "import time; time.sleep(1); raise SystemExit(7)"

        def test_start_children_that_exit():
            for options in ({}, {"start_new_session": True}):
                proc = LOOP.run_until_complete(
                    asyncio.create_subprocess_exec(sys.executable, "-c", EXIT_LATER, **options)
                )
                os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
                KEEP.append(proc)

        def test_their_owner_reads_the_status():
            assert [LOOP.run_until_complete(proc.wait()) for proc in KEEP] == [7, 7]
            LOOP.close()
        """,
    )

    result = _run_pytest(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout


def test_a_child_a_worker_thread_starts_is_the_workers(tmp_path: Path) -> None:
    """A child another thread starts while a class fixture sets up is not that
    fixture's, and a worker that keeps its child only in a local variable owns it:
    both children survive into the next test, stopped by their owners."""
    _write(
        tmp_path, "test_workers.py", f"""
        import subprocess, sys, threading
        import pytest

        SLEEPER = [sys.executable, "-c", {_SLEEPER!r}]
        KEEP = []
        LOCAL_WORKERS = []
        STATUS_SEEN_BY_THE_LOCAL_WORKER = []
        launch, launched, launched_locally, release = (threading.Event() for _ in range(4))

        def keep_in_a_list():
            launch.wait()
            KEEP.append(subprocess.Popen(SLEEPER))
            launched.set()

        def keep_in_a_local():
            proc = subprocess.Popen(SLEEPER)
            launched_locally.set()
            release.wait()
            STATUS_SEEN_BY_THE_LOCAL_WORKER.append(proc.poll())
            proc.kill()
            proc.wait()

        @pytest.fixture(scope="module")
        def worker():
            threading.Thread(target=keep_in_a_list).start()
            yield
            KEEP[0].kill()
            KEEP[0].wait()

        class TestWhileAClassFixtureSetsUp:
            @pytest.fixture(scope="class")
            def short_lived(self):
                launch.set()
                launched.wait()

            def test_workers_launch(self, worker, short_lived):
                LOCAL_WORKERS.append(threading.Thread(target=keep_in_a_local))
                LOCAL_WORKERS[0].start()
                launched_locally.wait()

        def test_both_children_survived(worker):
            release.set()
            LOCAL_WORKERS[0].join()
            assert STATUS_SEEN_BY_THE_LOCAL_WORKER == [None]
            assert KEEP[0].poll() is None
        """,
    )

    result = _run_pytest(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
    assert "subprocess_reaper" not in result.stdout
    assert "LeakedSubprocessWarning" not in result.stdout


@pytest.mark.parametrize("ending", ["teardown", "pytest.exit"])
def test_a_workers_child_a_nested_session_in_a_fixture_defers_is_still_the_workers(
    tmp_path: Path, ending: str
) -> None:
    """A child a module worker starts during a test of a nested session that a class
    fixture runs is deferred past that class fixture, whose sweep spares nothing,
    also when ``pytest.exit`` in that test skips its teardown."""
    _write(
        tmp_path, "test_worker.py", f"""
        import subprocess, sys, threading
        from pathlib import Path
        import pytest

        KEEP = []
        launch, launched = threading.Event(), threading.Event()
        INNER = "import test_worker\\ndef test_inner():\\n    test_worker.launch.set()\\n" \\
            "    test_worker.launched.wait()\\n"
        EXIT_CODE = pytest.ExitCode.OK
        if {ending!r} == "pytest.exit":
            INNER += "    import pytest\\n    pytest.exit('stop')\\n"
            EXIT_CODE = pytest.ExitCode.INTERRUPTED

        def keep_in_a_list():
            launch.wait()
            KEEP.append(subprocess.Popen([sys.executable, "-c", {_SLEEPER!r}]))
            launched.set()

        @pytest.fixture(scope="module")
        def worker():
            threading.Thread(target=keep_in_a_list).start()
            yield
            KEEP[0].kill()
            KEEP[0].wait()

        class TestANestedSessionInAClassFixture:
            @pytest.fixture(scope="class")
            def nested(self, worker):
                inner = Path(__file__).with_name("inner")
                inner.mkdir()
                (inner / "test_inner.py").write_text(INNER)
                args = ["-p", "kiss.tests.subprocess_reaper", "-p", "no:cacheprovider", str(inner)]
                assert pytest.main(args) == EXIT_CODE

            def test_in_the_class(self, nested):
                pass

        def test_the_workers_child_survived(worker):
            assert KEEP[0].poll() is None
        """,
    )

    result = _run_pytest(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
    assert "LeakedSubprocessWarning" not in result.stdout


def test_a_nested_session_leaves_the_enclosing_sessions_children_alone(tmp_path: Path) -> None:
    """Neither a nested session nor one aborted in ``pytest_sessionstart`` sweeps the
    enclosing session's children, and the aborted one does not stop the enclosing
    session from sweeping them at its end."""
    _write(
        tmp_path, "test_nested.py", f"""
        import subprocess, sys
        from pathlib import Path
        import pytest

        KEEP = []

        class AbortAtStart:
            @pytest.hookimpl(trylast=True)
            def pytest_sessionstart(self, session):
                pytest.exit("aborted at start")

        def test_keep_a_child():
            KEEP.append(subprocess.Popen([sys.executable, "-c", {_SLEEPER!r}]))

        def test_run_nested_sessions():
            inner = Path(__file__).with_name("inner")
            inner.mkdir()
            (inner / "test_inner.py").write_text("def test_inner():\\n    pass\\n")
            args = ["-p", "kiss.tests.subprocess_reaper", "-p", "no:cacheprovider", str(inner)]
            assert pytest.main(args, plugins=[AbortAtStart()]) == pytest.ExitCode.INTERRUPTED
            assert pytest.main(args) == 0
            assert KEEP[0].poll() is None
        """,
    )

    result = _run_pytest(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
    assert "subprocess_reaper: the session left 1 subprocess(es) running" in result.stdout
    assert "subprocess_reaper: the process" not in result.stderr


@posix_only("os.fork")
def test_a_fork_child_starts_and_exits_while_the_lock_is_held(tmp_path: Path) -> None:
    """A fork child does not inherit the lock in the state its parent held it
    in: it starts a subprocess and runs the exit sweep without waiting forever.
    Nor does it inherit its parent's session: a session it runs sweeps its own
    leftovers at the end."""
    _write(
        tmp_path, "test_fork.py", f"""
        import os, signal, subprocess, sys, time
        from pathlib import Path
        import pytest
        from kiss.tests import subprocess_reaper

        def test_fork_while_the_lock_is_held():
            inner = Path(__file__).with_name("inner")
            inner.mkdir()
            (inner / "test_inner.py").write_text("def test_inner():\\n    pass\\n")
            args = ["-p", "kiss.tests.subprocess_reaper", "-p", "no:cacheprovider", str(inner)]
            with subprocess_reaper._stack_lock:
                pid = os.fork()
                if pid == 0:
                    code = 1
                    try:
                        subprocess.run([sys.executable, "-c", "pass"], check=True)
                        sleeper = subprocess.Popen([sys.executable, "-c", {_SLEEPER!r}])
                        ran = pytest.main(args)
                        swept = sleeper.poll() is not None
                        if not swept:
                            sleeper.kill()
                            sleeper.wait()
                        subprocess_reaper._sweep_at_exit()
                        code = 0 if ran == 0 and swept else 1
                    finally:
                        os._exit(code)
            deadline = time.monotonic() + 60
            while (status := os.waitpid(pid, os.WNOHANG)) == (0, 0):
                if time.monotonic() > deadline:
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                    break
                time.sleep(0.05)
            assert status == (pid, 0)
        """,
    )

    result = _run_pytest(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout


def test_process_started_on_first_use_of_a_shared_fixture_is_not_killed(tmp_path: Path) -> None:
    """The Playwright shape: a module-scoped fixture yields a tool that
    starts its driver lazily inside the first test.  The driver belongs to
    the tool, so it must survive that test's teardown, and the fixture's
    own teardown stopping it leaves nothing to report."""
    _write(
        tmp_path, "test_lazy.py", f"""
        import subprocess, sys
        import pytest

        class Tool:
            proc = None

            def use(self):
                if self.proc is None:
                    self.proc = subprocess.Popen([sys.executable, "-c", {_SLEEPER!r}])
                assert self.proc.poll() is None

        @pytest.fixture(scope="module")
        def tool():
            tool = Tool()
            yield tool
            tool.proc.terminate()
            tool.proc.wait()

        def test_first_use_starts_the_driver(tool):
            tool.use()

        def test_second_use_finds_it_running(tool):
            tool.use()
        """,
    )

    result = _run_pytest(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
    assert "LeakedSubprocessWarning" not in result.stdout
    assert "subprocess_reaper" not in result.stdout


@posix_only("SIG_IGN")
def test_child_that_ignores_sigterm_is_killed(tmp_path: Path) -> None:
    _write(tmp_path, "readiness.py", _READINESS)
    _write(
        tmp_path, "test_stubborn.py", """
        import subprocess, sys
        from pathlib import Path
        from readiness import wait_for_text

        STUBBORN = (
            "import signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "open(sys.argv[1], 'w').write('ready'); time.sleep(600)"
        )

        def test_leak():
            ready = Path(__file__).with_name("ready")
            proc = subprocess.Popen([sys.executable, "-c", STUBBORN, str(ready)])
            Path(__file__).with_name("leaked.pid").write_text(str(proc.pid))
            wait_for_text(ready, proc)
        """,
    )

    started = time.monotonic()
    result = _run_pytest(tmp_path)
    elapsed = time.monotonic() - started

    assert result.returncode == 0, result.stdout + result.stderr
    # SIGTERM was ignored, so the sweep had to sit out the grace period
    # before SIGKILL -- and must not have waited for the 600 s sleep.
    assert 5 < elapsed < 60, elapsed
    assert "left 1 subprocess(es)" in result.stdout
    assert "(still running)" not in result.stdout
    assert not pid_alive(_leaked_pid(tmp_path))


@posix_only("SIG_IGN, flock")
@pytest.mark.parametrize(
    "when", ["term-grace", "lock-wait", "handoff", "deferral", "session-sweep"]
)
def test_a_sweep_cut_short_by_ctrl_c_is_finished_by_a_later_one(
    tmp_path: Path, when: str
) -> None:
    """Ctrl-C while the test's sweep waits out a stubborn child's grace period,
    waits for the lock to hand the child on, has just taken the test's bucket off
    the stack, has half handed an owned child on, or while the session's sweep has
    half collected it, leaves the child reachable: a later sweep kills it and
    reports it once.  The child holds a lock on ``ready`` while it lives (a pid
    could be a stranger's by the check) and exits once ``stop`` exists."""
    _write(tmp_path, "readiness.py", _READINESS)
    _write(
        tmp_path, "test_interrupted.py", f"""
        import _thread, gc, signal, subprocess, sys, threading, time
        from pathlib import Path
        import pytest
        from kiss.tests import subprocess_reaper
        from readiness import wait_for_text

        STUBBORN = (
            "import fcntl, os, signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "ready = open(sys.argv[1], 'w'); fcntl.flock(ready, fcntl.LOCK_EX); "
            "ready.write('ready'); ready.flush(); deadline = time.monotonic() + 300\\n"
            "while not os.path.exists(sys.argv[2]) and time.monotonic() < deadline: "
            "time.sleep(0.05)"
        )
        held = threading.Event()
        KEEP = []
        # Where a line trace raises KeyboardInterrupt: the function and the state of
        # its locals at the instant to interrupt.
        GAPS = {{
            "handoff": (subprocess_reaper._sweep_test, lambda local: True),
            "deferral": (
                subprocess_reaper._sweep_test,
                lambda local: local.get("deferred")
                and local["deferred"][0] in subprocess_reaper._stack[0]
                and local["deferred"][0] in local["bucket"],
            ),
            "session-sweep": (
                subprocess_reaper._sweep_buckets,
                lambda local: local.get("leftovers") and local["buckets"][0],
            ),
        }}

        def interrupt_at_the_gap(frame, event, arg):
            function, at_the_gap = GAPS[{when!r}]
            if frame.f_code is not function.__code__:
                return None
            if at_the_gap(frame.f_locals):
                raise KeyboardInterrupt
            return interrupt_at_the_gap

        def hold_the_lock_then_interrupt(main):
            with subprocess_reaper._stack_lock:
                held.set()
                time.sleep(0.5)  # the sweep now waits for the lock
                signal.pthread_kill(main, signal.SIGINT)
                time.sleep(0.5)

        def at_the_sweeps_collection(phase, info):
            if phase == "start" and info["generation"] == 2:
                gc.callbacks.remove(at_the_sweeps_collection)
                main = threading.get_ident()
                threading.Thread(target=hold_the_lock_then_interrupt, args=(main,)).start()
                held.wait()

        @pytest.fixture
        def ctrl_c_during_the_sweep():
            yield
            if {when!r} == "lock-wait":
                gc.callbacks.append(at_the_sweeps_collection)
            elif {when!r} == "term-grace":
                threading.Timer(1.0, _thread.interrupt_main).start()
            else:
                sys.settrace(interrupt_at_the_gap)

        def test_leak(ctrl_c_during_the_sweep):
            here = Path(__file__).parent
            proc = subprocess.Popen(
                [sys.executable, "-c", STUBBORN, str(here / "ready"), str(here / "stop")]
            )
            wait_for_text(here / "ready", proc)
            if {when!r} in ("deferral", "session-sweep"):
                KEEP.append(proc)  # owned: the test's sweep defers it
        """,
    )

    import fcntl  # POSIX only

    try:
        result = _run_pytest(tmp_path)
        try:
            with (tmp_path / "ready").open() as ready:
                fcntl.flock(ready, fcntl.LOCK_EX | fcntl.LOCK_NB)
            survived = False
        except BlockingIOError:
            survived = True
    finally:
        (tmp_path / "stop").touch()
    output = result.stdout + result.stderr
    assert "KeyboardInterrupt" in output, output
    assert not survived, output
    assert output.count("subprocess(es) running; terminated: ") == 1, output
    assert "left 1 subprocess(es) running" in output, output


@posix_only("process groups")
def test_group_leader_is_terminated_with_its_descendants(tmp_path: Path) -> None:
    _write(tmp_path, "readiness.py", _READINESS)
    _write(
        tmp_path, "test_tree.py", f"""
        import subprocess, sys
        from pathlib import Path
        from readiness import wait_for_text

        # The leader ignores SIGTERM (so the group gets SIGKILL too) and
        # starts a grandchild that survives the leader's death unless the
        # whole group is signalled.
        LEADER = '''
        import signal, subprocess, sys, time
        from pathlib import Path
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        child = subprocess.Popen([sys.executable, "-c", {_SLEEPER!r}])
        Path(sys.argv[1]).write_text(str(child.pid))
        time.sleep(600)
        '''

        def test_leak():
            grandchild_pid = Path(__file__).with_name("grandchild.pid")
            proc = subprocess.Popen(
                [sys.executable, "-c", LEADER, str(grandchild_pid)], start_new_session=True
            )
            Path(__file__).with_name("leaked.pid").write_text(str(proc.pid))
            wait_for_text(grandchild_pid, proc)
        """,
    )

    result = _run_pytest(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "left 1 subprocess(es)" in result.stdout
    assert not pid_alive(_leaked_pid(tmp_path))
    assert not pid_alive(_leaked_pid(tmp_path, "grandchild.pid"))


@posix_only("process groups")
def test_group_survivors_are_killed_after_the_leader_exits(tmp_path: Path) -> None:
    """The double-fork daemon shape: the leader forks a SIGTERM-ignoring
    grandchild into its own process group and exits at once, so at sweep
    time only the group -- not the tracked child -- is alive.  The test
    waits for the leader's exit without reaping it, as a test that drops
    its ``Popen`` does: the leader's pid names the group only until it is
    reaped (the next test)."""
    _write(tmp_path, "readiness.py", _READINESS)
    _write(
        tmp_path, "test_daemon.py", """
        import subprocess, sys
        from pathlib import Path
        from readiness import wait_for_exit, wait_for_text

        GRANDCHILD = (
            "import signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "open(sys.argv[1], 'w').write('ready'); time.sleep(600)"
        )
        LEADER = (
            "import subprocess, sys; "
            "child = subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]]); "
            "open(sys.argv[3], 'w').write(str(child.pid))"
        )

        def test_leak():
            ready = Path(__file__).with_name("ready")
            grandchild_pid = Path(__file__).with_name("grandchild.pid")
            proc = subprocess.Popen(
                [sys.executable, "-c", LEADER, GRANDCHILD, str(ready), str(grandchild_pid)],
                start_new_session=True,
            )
            # the leader is gone before the sweep
            assert wait_for_exit(proc) == 0
            wait_for_text(ready)
        """,
    )

    result = _run_pytest(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "left 1 subprocess(es)" in result.stdout
    assert "(still running)" not in result.stdout
    assert not pid_alive(_leaked_pid(tmp_path, "grandchild.pid"))


@posix_only("process groups")
def test_group_leader_that_exited_alone_is_reaped_and_not_reported(tmp_path: Path) -> None:
    """A leader nobody waited for is a zombie, itself a member of its group: the sweep
    counts the other members, finds none, reaps it and reports no leak."""
    _write(
        tmp_path, "test_quick_leader.py", """
        import os, subprocess, sys
        import pytest

        PIDS = []

        def test_start_a_leader_and_never_wait_for_it():
            proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
            os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
            PIDS.append(proc.pid)

        def test_the_sweep_reaped_it():
            with pytest.raises(ChildProcessError):
                os.waitid(os.P_PID, PIDS[0], os.WEXITED | os.WNOHANG | os.WNOWAIT)
        """,
    )

    result = _run_pytest(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
    assert "LeakedSubprocessWarning" not in result.stdout


def test_stranger_with_the_pid_of_a_reaped_group_leader_is_not_signalled(tmp_path: Path) -> None:
    """A group leader the test reaped, its group empty, has no pid of its own any more:
    the kernel may hand the number to an unrelated process, and the group that process
    leads is not the test's, whether the stranger still runs or has left a child in its
    group and been reaped itself.  The inner run is pid 1 of a private PID namespace,
    where ``ns_last_pid`` chooses the next pid and orphans become the run's children;
    the strangers are no ``Popen``, so the plugin does not track them, and a second
    inner test finds them running (their pids mean nothing outside the namespace)."""
    unshare = ("unshare", "--user", "--map-root-user", "--pid", "--fork", "--kill-child",
               "--mount-proc")
    if shutil.which("unshare") is None or subprocess.run(
            [*unshare, "true"], capture_output=True, check=False, timeout=30).returncode != 0:
        pytest.skip("needs a pid namespace of its own (unshare, user namespaces)")
    _write(
        tmp_path, "test_a_recycle.py", f"""
        import os, subprocess, sys
        from pathlib import Path

        HERE = Path(__file__).parent
        PARENT = (
            "import subprocess, sys; "
            "child = subprocess.Popen([sys.executable, '-c', {_SLEEPER!r}]); "
            "open(sys.argv[1], 'w').write(str(child.pid))"
        )

        def stranger_with_the_pid_of(leader, *args):
            Path("/proc/sys/kernel/ns_last_pid").write_text(str(leader.pid - 1))
            stranger = os.posix_spawn(
                sys.executable, [sys.executable, "-c", *args], os.environ, setpgroup=0
            )
            assert stranger == leader.pid
            return stranger

        def test_reap_leaders_whose_pids_strangers_get():
            leader = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
            leader.wait()
            (HERE / "leaked.pid").write_text(str(stranger_with_the_pid_of(leader, {_SLEEPER!r})))
            # reaped behind the ``Popen``'s back, and so is the stranger, which leaves a child
            leader = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
            os.waitpid(leader.pid, 0)
            parent = stranger_with_the_pid_of(leader, PARENT, str(HERE / "orphan.pid"))
            assert os.waitpid(parent, 0) == (parent, 0)
            assert os.getpgid(int((HERE / "orphan.pid").read_text())) == leader.pid
        """,
    )
    _write(
        tmp_path, "test_b_check.py", """
        import os, signal
        from pathlib import Path

        def test_strangers_are_still_running():
            for name in ("leaked.pid", "orphan.pid"):
                stranger = int(Path(__file__).with_name(name).read_text())
                assert os.waitpid(stranger, os.WNOHANG) == (0, 0), name
                os.kill(stranger, signal.SIGKILL)
        """,
    )

    result = _run_pytest(tmp_path, *unshare)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
    assert "LeakedSubprocessWarning" not in result.stdout


def test_fixture_and_teardown_cleanup_run_before_the_sweep(tmp_path: Path) -> None:
    """A fixture or ``tearDown`` that stops its own process is not reported:
    the sweep runs after them and finds nothing left."""
    _write(
        tmp_path, "test_tidy.py", f"""
        import subprocess, sys, unittest
        import pytest

        @pytest.fixture(scope="module")
        def server():
            proc = subprocess.Popen([sys.executable, "-c", {_SLEEPER!r}])
            yield proc
            proc.terminate()
            proc.wait()

        def test_uses_server(server):
            assert server.poll() is None

        class Tidy(unittest.TestCase):
            def setUp(self):
                self.proc = subprocess.Popen([sys.executable, "-c", {_SLEEPER!r}])

            def tearDown(self):
                self.proc.kill()
                self.proc.wait()

            def test_uses_process(self):
                self.assertIsNone(self.proc.poll())
        """,
    )

    result = _run_pytest(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
    assert "LeakedSubprocessWarning" not in result.stdout


def test_run_cut_short_by_pytest_exit_is_swept_at_interpreter_exit(tmp_path: Path) -> None:
    """``pytest.exit`` skips the teardown phase, so the test's bucket is
    still open when the session ends; the ``atexit`` sweep takes it."""
    _write(
        tmp_path, "test_exit.py", f"""
        import subprocess, sys
        import pytest
        from pathlib import Path

        def test_leak_then_exit():
            proc = subprocess.Popen([sys.executable, "-c", {_SLEEPER!r}])
            Path(__file__).with_name("leaked.pid").write_text(str(proc.pid))
            pytest.exit("stop right here")
        """,
    )

    result = _run_pytest(tmp_path)

    assert "stop right here" in result.stdout
    assert "subprocess_reaper: the process left 1 subprocess(es) running; terminated:" in (
        result.stderr
    )
    _assert_leaked_child_gone(tmp_path, result.stderr)

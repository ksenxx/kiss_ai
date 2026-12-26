# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests reproducing (and verifying the fix for) Chromium browser leaks.

Long-horizon tasks accumulated open Chromium windows because:

1. ``WebUseTool`` never recorded the browser OS PID, and a failed
   graceful ``close()`` (wedged driver, cross-thread greenlet error)
   was silently swallowed — the Chromium process leaked forever.
2. The LLM agent had no tool to close the browser mid-task
   (``get_tools()`` excluded ``close``).
3. Every parallel sub-agent launched its own visible Chromium in an
   escalated ``browser_profile_N`` directory that was never cleaned.

These tests use a REAL headless Chromium (no mocks) and assert on the
actual OS process state via :func:`kiss.core.processes.pid_alive`.
"""

import functools
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

import pytest

from kiss.agents.sorcar import web_stealth
from kiss.agents.sorcar.web_use_tool import (
    WebUseTool,
    _stop_playwright,
    _terminate_pid_escalating,
    _under_timer,
    _Watchdog,
    _watchdog_kill,
)
from kiss.core.processes import (
    kill_env_marked,
    pid_alive,
    process_identity,
    run_process_group,
    signal_unreaped_child,
)
from kiss.tests.conftest import posix_only, source_pinned_env
from kiss.tests.server.pause import Pause, on_thread

_posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX process/signal semantics required"
)


#: Never a live process: above every POSIX pid_max (Linux caps it at 2**22,
#: macOS at 99998).  A reaped child's pid would do only until it is reused.
_DEAD_PID = 2**22 + 1


def _wait_dead(pid: int, timeout: float = 10.0) -> bool:
    """Poll until *pid* exits, returning True if it died within *timeout*."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not pid_alive(pid):
            return True
        time.sleep(0.1)
    return not pid_alive(pid)


@contextmanager
def _frozen(driver_pid: int, thaw_after: float) -> Iterator[None]:
    """Hold this process's child *driver_pid* stopped (SIGSTOP) for the block.

    A timer thaws it after *thaw_after* seconds should the block hang.
    Both signals go through :func:`signal_unreaped_child`: the block kills
    and reaps the driver, and its pid may name a stranger by then.
    """
    thaw = threading.Timer(thaw_after, signal_unreaped_child, (driver_pid, signal.SIGCONT))
    thaw.daemon = True
    thaw.start()
    try:
        assert signal_unreaped_child(driver_pid, signal.SIGSTOP), "the driver was not frozen"
        yield
    finally:
        thaw.cancel()
        thaw.join(10)
        signal_unreaped_child(driver_pid, signal.SIGCONT)


def _launch(tool: WebUseTool) -> int:
    """Open a page so the browser launches; return its recorded OS PID."""
    result = tool.go_to_url("about:blank")
    assert not result.startswith("Error"), result
    pid = tool._browser_pid
    assert pid is not None, "browser PID was not recorded at launch"
    assert pid_alive(pid), "recorded browser PID is not a live process"
    return pid


@_posix_only
class TestBrowserProcessKilledOnClose:
    """close() must guarantee the Chromium OS process actually exits."""

    def test_close_kills_chromium_process(self, tmp_path):
        tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
        try:
            pid = _launch(tool)
        finally:
            tool.close()
        assert _wait_dead(pid), f"Chromium (pid {pid}) leaked after close()"

    @pytest.mark.parametrize("abandon", [False, True], ids=["accepted", "late-launch"])
    def test_cross_thread_close_kills_process(self, tmp_path, abandon):
        """Reproduces leak cause: cross-thread close.

        Sync-Playwright objects are greenlet-bound to their creating
        thread, so ``context.close()`` from another thread raises
        ``greenlet.error`` — previously swallowed at debug level,
        leaking the Chromium process (this is exactly what happened on
        the atexit path for browsers created in ThreadPoolExecutor
        workers).  The PID-kill fallback must still terminate it.

        ``playwright.stop()`` fails the same way, and its request never
        reaches the Node driver (closing the driver's stdin is left to
        the event loop, which no longer turns): the driver process must
        be killed and reaped as well, or one ``node run-driver`` stays
        for every closed tool until the daemon exits.
        """
        # A launch can install Chromium for 900 s. A thread join alone cannot
        # contain it; the child and any detached browser are bounded externally.
        home = str(tmp_path / "child-home")
        try:
            result = run_process_group(
                [
                    sys.executable,
                    "-c",
                    "import os, tempfile; tmp = tempfile.gettempdir(); "
                    f"import {__name__} as t; "
                    "os.environ['TMPDIR'] = tempfile.tempdir = tmp; "
                    f"t._cross_thread_close({str(tmp_path / 'prof')!r}, {abandon!r})",
                ],
                timeout=360,
                env=source_pinned_env(KISS_HOME=home, KISS_BROWSER_SCENARIO=home),
            )
            assert result.returncode == 0, result.stdout + result.stderr
        finally:
            kill_env_marked(f"KISS_BROWSER_SCENARIO={home}")

    def test_ensure_browser_relaunch_kills_previous_process(self, tmp_path):
        """A crash-recovery relaunch must not leave the old process behind."""
        tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
        try:
            old_pid = _launch(tool)
            tool._on_page_crash(tool._page)
            assert tool.go_to_url("about:blank").startswith("Page:")
            new_pid = tool._browser_pid
            assert new_pid is not None
            assert _wait_dead(old_pid), f"old Chromium (pid {old_pid}) leaked across relaunch"
        finally:
            tool.close()
        assert _wait_dead(new_pid)

    def test_kill_refuses_mismatched_process_identity(self):
        """PID-reuse guard: never signal a process that is not our browser.

        Points the recorded browser PID at a real, live, unrelated child
        process with a non-matching identity fingerprint; the kill
        fallback must refuse to signal it.
        """
        victim = subprocess.Popen(["sleep", "30"])
        tool = WebUseTool(user_data_dir=None, headless=True)
        try:
            tool._browser_pid = victim.pid
            tool._browser_identity = "bogus-identity-recorded-long-ago"
            tool._kill_browser_process()
            assert victim.poll() is None, "unrelated process was killed despite identity mismatch"
            assert tool._browser_pid is None
        finally:
            victim.terminate()
            victim.wait()
            tool.close()

    def test_signal_never_reaches_a_stranger_that_took_the_browsers_pid(self):
        """PID-reuse guard, the window inside one escalation step.

        The identity check and the signal are two steps: a browser that
        exits (reaped at once by the driver, its parent) and whose pid
        the kernel hands to a stranger between them had the stranger
        signalled.  Run in a child pid namespace, where the next pid
        can be chosen (``ns_last_pid``), so the reuse is forced for sure
        instead of waiting for the pid counter to wrap.
        """
        if shutil.which("unshare") is None:
            pytest.skip("unshare is not installed")
        # --kill-child: a timed-out run's kill of unshare ends the probe too.
        namespace = ["unshare", "-Urpf", "--mount-proc", "--kill-child"]
        if subprocess.run([*namespace, "true"], capture_output=True, timeout=60).returncode:
            pytest.skip("unprivileged user namespaces are unavailable")
        probe = f"import {__name__} as t; t._signal_after_pid_reuse()"
        result = subprocess.run(
            [*namespace, sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        report = json.loads(result.stdout.strip().splitlines()[-1])
        assert report["stranger"] == report["target"], report
        assert report["stranger_exit"] is None, f"the stranger was signalled: {report}"

    @posix_only("the driver is frozen with SIGSTOP")
    def test_stop_of_a_stalled_driver_is_bounded(self):
        """A driver that stops draining its pipe (frozen here) must not hold
        ``_stop_playwright`` for good: it is killed and reaped instead."""
        playwright = web_stealth.playwright_api().sync_playwright().start()
        driver_pid = playwright._impl_obj._connection._transport._proc.pid
        started = time.monotonic()
        with _frozen(driver_pid, 60):
            _stop_playwright(playwright)
        elapsed = time.monotonic() - started
        assert elapsed < 30, f"the stop waited {elapsed:.0f}s for the frozen driver"
        assert _wait_dead(driver_pid), f"Playwright driver (pid {driver_pid}) leaked"

    @posix_only("the driver is frozen with SIGSTOP")
    def test_close_with_a_stalled_driver_is_bounded(self, tmp_path):
        """A driver that stops answering (frozen here) must not hold the
        public ``close()`` for good.  The graceful close went to the driver
        with no deadline of its own, and the close watchdog's kill of
        Chromium unwedges nothing when the driver observes no exit: the
        close is cut off on the Python side instead, the driver discarded
        like a dead one (Chromium killed by pid, the driver killed and
        reaped by the bounded stop)."""
        tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
        pid = _launch(tool)
        driver_pid = tool._playwright._impl_obj._connection._transport._proc.pid
        started = time.monotonic()
        with _frozen(driver_pid, 90):
            assert tool.close() == "Browser closed."
        elapsed = time.monotonic() - started
        assert elapsed < 60, f"close() waited {elapsed:.0f}s for the frozen driver"
        assert tool._playwright is None and tool._context is None
        assert _wait_dead(pid), f"Chromium (pid {pid}) leaked after close()"
        assert _wait_dead(driver_pid), f"Playwright driver (pid {driver_pid}) leaked"


def _cross_thread_close(profile: str, abandon: bool) -> None:
    """Run the ownership handshake, including a launch released after cancellation."""
    tool = WebUseTool(user_data_dir=profile, headless=True)
    ready, decision = threading.Event(), threading.Event()
    accepted = False
    accepting = True
    ownership = threading.Lock()
    errors: list[BaseException] = []
    pids: dict[str, int] = {}
    deadline = time.monotonic() + 240

    def worker() -> None:
        nonlocal accepting
        try:
            try:
                pids["browser"] = _launch(tool)
                pids["driver"] = tool._playwright._impl_obj._connection._transport._proc.pid
                ready.set()
                assert decision.wait(max(0, deadline - time.monotonic())), "no ownership decision"
            finally:
                with ownership:
                    accepting = False
                    transferred = accepted
                if not transferred:
                    tool.close()
        except BaseException as exc:
            errors.append(exc)
        finally:
            ready.set()  # failures must wake the receiving thread too

    thread = threading.Thread(target=worker, daemon=True)
    held = Pause(_launch.__code__, functools.partial(on_thread, thread))
    try:
        with held if abandon else nullcontext():
            thread.start()
            if abandon:
                assert held.paused.wait(30), "worker never reached launch"
                decision.set()  # revoke acceptance before releasing the late launch
                held.release()
            else:
                assert ready.wait(max(0, deadline - time.monotonic())), "worker launch timed out"
                assert "driver" in pids, f"browser failed to launch: {errors}"
                assert pid_alive(pids["driver"]), "the Playwright driver is not live"
                with ownership:
                    assert accepting, "worker already reclaimed ownership"
                    accepted = True
                decision.set()
    finally:
        # No transfer can be accepted after this point. A late/failing worker
        # closes its own tool; only an acknowledged transfer is closed here.
        decision.set()
        try:
            if thread.ident is not None:
                thread.join(max(0, deadline - time.monotonic()))
        finally:
            if accepted:
                tool.close()
        assert not thread.is_alive(), "worker outlived the scenario deadline"
        if errors:
            raise BaseExceptionGroup("browser worker failed", errors)
    assert pids, "worker never launched"
    for name, pid in pids.items():
        assert _wait_dead(pid), f"{name} (pid {pid}) leaked after cross-thread close()"


def _signal_after_pid_reuse() -> None:
    """Terminate a process whose pid a stranger took over mid-call; report what happened.

    Runs in a child pid namespace (see the test): holds
    ``_terminate_pid_escalating`` between its identity check and its
    signal (at the ``logger.warning`` that announces the kill), lets the
    target exit and be reaped, gives its pid to a stranger through
    ``ns_last_pid``, releases the call and prints a JSON line with the
    stranger's exit status (``None`` while it lives).
    """
    target = subprocess.Popen(["sleep", "60"])
    identity = process_identity(target.pid)
    announcing = Pause(
        logging.Logger.warning.__code__, lambda frame: "Killing leaked" in str(frame.get("msg"))
    )
    done = threading.Event()
    with announcing:
        worker = threading.Thread(
            target=_terminate_then_set, args=(target.pid, identity, done), daemon=True
        )
        worker.start()
        assert announcing.paused.wait(30), "the kill was never announced"
        target.kill()
        target.wait()
        stranger = None
        for _ in range(5):  # another fork can slip in between; retry
            with open("/proc/sys/kernel/ns_last_pid", "w") as counter:
                counter.write(str(target.pid - 1))
            stranger = subprocess.Popen(["sleep", "60"])
            if stranger.pid == target.pid:
                break
            stranger.kill()
            stranger.wait()
        assert stranger is not None
        announcing.release()
        assert done.wait(30), "the kill attempt never returned (its traceback is above)"
        assert not announcing.expired, "the hold ended on its own before the pid was reused"
    time.sleep(0.5)
    report = {"target": target.pid, "stranger": stranger.pid, "stranger_exit": stranger.poll()}
    stranger.kill()
    stranger.wait()
    print(json.dumps(report), flush=True)


def _terminate_then_set(pid: int, identity: str | None, done: threading.Event) -> None:
    """Thread body: run ``_terminate_pid_escalating(pid, identity)``, then set *done*."""
    _terminate_pid_escalating(pid, identity)
    done.set()


_windows_only = pytest.mark.skipif(
    sys.platform != "win32", reason="Windows ends no child process with its parent"
)
# The base interpreter, not a venv launcher that would sit between a
# script and the processes it starts.
_PYTHON = getattr(sys, "_base_executable", sys.executable)
_TREE_SCRIPT = """\
import os, subprocess, sys, time
from pathlib import Path
level, folder = int(sys.argv[1]), Path(sys.argv[2])
if level:
    subprocess.Popen([sys.executable, __file__, str(level - 1), str(folder)])
marker = folder / f"{level}.pid"
part = marker.with_suffix(".part")
part.write_text(str(os.getpid()))
os.replace(part, marker)
time.sleep(300)
"""


def _wait_tree(root: subprocess.Popen, folder: Path, timeout: float = 30) -> set[int]:
    """Wait for all three independent ready markers, never for an inherited pipe."""
    deadline = time.monotonic() + timeout
    markers = [folder / f"{level}.pid" for level in range(3)]
    while not all(marker.exists() for marker in markers):
        assert root.poll() is None, "tree root exited before startup"
        assert time.monotonic() < deadline, "tree startup timed out"
        time.sleep(0.02)
    return {int(marker.read_text()) for marker in markers}


def _end_child(proc: subprocess.Popen, tree: bool = False) -> None:
    """A failed tree kill must not skip the direct child's bounded kill and reap."""
    try:
        if tree:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=60
            )
    finally:
        try:
            proc.kill()
        finally:
            proc.wait(60)


def test_tree_startup_missing_marker_times_out(tmp_path):
    """A live ancestor cannot keep an incomplete startup protocol waiting forever."""
    script = tmp_path / "tree.py"
    script.write_text(_TREE_SCRIPT)
    root = subprocess.Popen([_PYTHON, str(script), "0", str(tmp_path)])
    try:
        with pytest.raises(AssertionError, match="tree startup timed out"):
            _wait_tree(root, tmp_path, timeout=0.3)
        assert root.poll() is None
    finally:
        _end_child(root)


def _windows_descendants(pid: int) -> set[int]:
    """Return the live descendants of *pid*, as PowerShell's process list records them.

    A process counts only if it started after its recorded parent: the
    number may have belonged to an earlier process whose orphans still
    name it (seen here when a leak left by one test outlived its root and
    Chromium was given the root's number).
    """
    listing = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_Process | ForEach-Object "
            '{ "$($_.ProcessId) $($_.ParentProcessId) $([long]$_.CreationDate.Ticks)" }',
        ],
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout.split()
    started: dict[int, int] = {}
    children: dict[int, list[int]] = {}
    for child_id, parent_id, ticks in zip(listing[::3], listing[1::3], listing[2::3], strict=True):
        started[int(child_id)] = int(ticks)
        children.setdefault(int(parent_id), []).append(int(child_id))
    found: set[int] = set()
    pending = [pid]
    while pending:
        parent = pending.pop()
        for child in children.get(parent, []):
            if child not in found and child != pid and started[child] >= started[parent]:
                found.add(child)
                pending.append(child)
    return found


@_windows_only
class TestWindowsKillEndsBrowserChildren:
    """A killed Chromium's children must go with it, and nothing else may.

    Not staged here: an orphan whose dead parent's number was later given
    to the browser (refused by the creation-time check).  Windows hands a
    chosen number out again only after cycling through its free ones: on
    the test box, even freshly booted, no reuse came within 120 s of
    spawning, and the spawning itself grew the process table past 500k.
    """

    def test_kill_ends_the_whole_tree_and_spares_a_stranger(self, tmp_path):
        """Through a real watchdog: the root's death ends the guarded wait,
        which ends the watchdog, and the children must be gone by then."""
        script = tmp_path / "tree.py"
        script.write_text(_TREE_SCRIPT)
        # Register each cleanup before attempting the next spawn. ExitStack
        # runs the other callback even if taskkill, kill, or wait fails.
        with ExitStack() as cleanup:
            root = subprocess.Popen([_PYTHON, str(script), "2", str(tmp_path)])
            cleanup.callback(_end_child, root, tree=True)
            stranger = subprocess.Popen(
                ["ping", "-n", "300", "127.0.0.1"], stdout=subprocess.DEVNULL
            )
            cleanup.callback(_end_child, stranger)
            tree = _wait_tree(root, tmp_path)
            assert root.pid in tree and len(tree) == 3, tree
            watchdog = _Watchdog(0.2, _watchdog_kill, (root.pid, process_identity(root.pid)))
            _under_timer(watchdog, functools.partial(root.wait, 60))
            assert watchdog.acted, "the watchdog never fired"
            leaked = {pid for pid in tree if not _wait_dead(pid, 5.0)}
            assert not leaked, f"child processes {sorted(leaked)} outlived the killed root"
            assert stranger.poll() is None, "a process outside the tree was killed"

    def test_watchdog_kill_ends_chromiums_child_processes(self, tmp_path):
        tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
        try:
            pid = _launch(tool)
            children = _windows_descendants(pid)
            assert children, "Chromium started no child processes"
            _watchdog_kill(pid, tool._browser_identity)
            assert _wait_dead(pid), f"Chromium (pid {pid}) survived the watchdog"
            # TerminateProcess only starts a process's exit; a much longer
            # wait would let children that notice the lost browser exit
            # on their own and hide the leak.
            leaked = {child for child in children if not _wait_dead(child, 1.0)}
            assert not leaked, f"Chromium's child processes {sorted(leaked)} leaked"
        finally:
            tool.close()


@_posix_only
class TestCloseBrowserTool:
    """The agent must be able to close the browser mid-task via a tool."""

    def test_close_browser_tool_is_registered(self, tmp_path):
        tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
        try:
            names = [t.__name__ for t in tool.get_tools()]
            assert "close_browser" in names
            assert "close" not in names
        finally:
            tool.close()

    def test_close_browser_kills_process_and_relaunches(self, tmp_path):
        tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
        try:
            pid = _launch(tool)
            msg = tool.close_browser()
            assert "closed" in msg.lower()
            assert _wait_dead(pid), f"Chromium (pid {pid}) survived close_browser()"
            new_pid = _launch(tool)
            assert new_pid != pid
        finally:
            tool.close()
        assert _wait_dead(new_pid)


@_posix_only
class TestEphemeralProfile:
    """Sub-agent browsers use throwaway profiles removed on close."""

    def test_ephemeral_profile_removed_on_close(self):
        tool = WebUseTool(headless=True, ephemeral=True)
        try:
            pid = _launch(tool)
            profile = tool.user_data_dir
            assert profile is not None and os.path.isdir(profile)
        finally:
            tool.close()
        assert _wait_dead(pid)
        assert not os.path.exists(profile), "ephemeral profile dir leaked"

    def test_ephemeral_close_without_launch(self):
        """A tool that never launched has no profile directory to leak."""
        tool = WebUseTool(headless=True, ephemeral=True)
        assert tool.user_data_dir is None
        tool.close()
        assert tool.user_data_dir is None

    def test_ephemeral_profile_removed_again_after_revival(self):
        """close() → revive (relaunch) → close() must delete the profile
        both times: the ephemeral marker survives the first close."""
        tool = WebUseTool(headless=True, ephemeral=True)
        try:
            pid1 = _launch(tool)
            profile = tool.user_data_dir
            assert profile is not None
            tool.close()
            assert _wait_dead(pid1)
            assert not os.path.exists(profile)
            pid2 = _launch(tool)
            assert os.path.isdir(profile)
        finally:
            tool.close()
        assert _wait_dead(pid2)
        assert not os.path.exists(profile), "ephemeral profile dir leaked after revival"


@_posix_only
class TestStaleEscalationDirCleanup:
    """Stale ``<profile>_N`` escalation dirs (dead lock PID) are removed."""

    def test_stale_escalation_dirs_cleaned_at_launch(self, tmp_path):
        base = tmp_path / "profile"
        base.mkdir()
        for i in (1, 2):
            stale = tmp_path / f"profile_{i}"
            stale.mkdir()
            os.symlink(f"testhost-{_DEAD_PID}", str(stale / "SingletonLock"))
        tool = WebUseTool(user_data_dir=str(base), headless=True)
        try:
            pid = _launch(tool)
            assert not (tmp_path / "profile_1").exists(), "stale profile_1 not cleaned"
            assert not (tmp_path / "profile_2").exists(), "stale profile_2 not cleaned"
        finally:
            tool.close()
        assert _wait_dead(pid)

    @posix_only("Chromium's SingletonLock symlink is the POSIX profile lock")
    def test_live_escalation_dir_is_preserved(self, tmp_path):
        base = tmp_path / "profile"
        base.mkdir()
        live = tmp_path / "profile_1"
        live.mkdir()
        os.symlink(f"testhost-{os.getpid()}", str(live / "SingletonLock"))
        tool = WebUseTool(user_data_dir=str(base), headless=True)
        try:
            pid = _launch(tool)
            assert (tmp_path / "profile_1").exists(), "live escalation dir was deleted"
        finally:
            tool.close()
        assert _wait_dead(pid)


class TestSubagentBrowserPolicy:
    """Browsing is headless everywhere; sub-agents also get a throwaway profile."""

    def test_subagent_gets_headless_ephemeral_browser(self):
        from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent

        agent = ChatSorcarAgent("subagent-browser-policy-test")
        agent._subagent_info = {"parent_task_id": "", "parent_tab_id": ""}
        try:
            agent._get_tools()
            tool = agent.web_use_tool
            assert tool is not None
            assert tool._headless is True
            assert tool._ephemeral is True
            assert tool.user_data_dir is None, "ephemeral profile created before any launch"
        finally:
            if agent.web_use_tool is not None:
                agent.web_use_tool.close()

    def test_top_level_agent_keeps_headless_persistent_browser(self):
        from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent

        agent = ChatSorcarAgent("toplevel-browser-policy-test")
        try:
            agent._get_tools()
            tool = agent.web_use_tool
            assert tool is not None
            assert tool._headless is True
            assert tool._ephemeral is False
        finally:
            if agent.web_use_tool is not None:
                agent.web_use_tool.close()

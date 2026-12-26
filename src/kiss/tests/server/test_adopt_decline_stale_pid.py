# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E test: declined cloudflared adoption must never kill a reused PID.

Commit 3fe9b33d added ``_terminate_declined_cloudflared`` so a
declined-but-alive cloudflared is not orphaned.  But the pidfile
records only a bare integer PID — if kiss-web (or the machine) died
without unlinking the pidfile and the OS later recycled that PID for
an UNRELATED process, the decline path would SIGTERM (and after ~2s
SIGKILL) an innocent process.  The pre-commit code never signalled the
recorded PID, so this was a regression.

The fix verifies the process behind the PID still looks like a
cloudflared binary (``ps -o comm=`` basename) before sending any
signal; a mismatch only unlinks the stale pidfile.

A later change made the adoption path symmetric with the watchdog: a
live cloudflared whose reachable metrics endpoint reports zero ready
connections (the mid-reconnect signature) is now adopted tentatively
when its public URL is known, instead of being terminated — killing it
rotated the public URL on every kiss-web restart (e.g. one triggered
by ``./install.sh``) that landed mid-reconnect.  Termination on the
decline path is reserved for processes whose URL cannot be discovered
at all or whose metrics endpoint is persistently unreachable (the
watchdog could never monitor such a tunnel).

These tests use a real subprocess, a real HTTP metrics server, and a
real pidfile.  No mocks.
"""

from __future__ import annotations

import http.server
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from kiss.server import web_server as ws
from kiss.tests.conftest import posix_only, serve_http, wait_for

# A sibling daemon publishing its tunnel's record into the pidfile named
# by argv[1].  Once imported it creates the file argv[2] and waits (60 s
# at most) for the file argv[3] before the write; it creates the file
# argv[4] once a probe of the write's lock found it held by another.
_PUBLISH_FROM_SIBLING = """
import sys, time
from pathlib import Path
from kiss.core import file_lock
from kiss.server import web_server as ws
ws._CLOUDFLARED_PIDFILE = Path(sys.argv[1])
Path(sys.argv[2]).touch()
deadline = time.monotonic() + 60
while not Path(sys.argv[3]).exists():
    if time.monotonic() > deadline:
        sys.exit("the test never released the publication")
    time.sleep(0.01)
def announce_the_contended_lock(frame, event, arg):
    if event == "return" and frame.f_code is file_lock._try_lock.__code__ and arg is False:
        sys.setprofile(None)
        Path(sys.argv[4]).touch()
sys.setprofile(announce_the_contended_lock)
ws._save_cloudflared_pidfile(222, 2222, "https://successor.trycloudflare.com")
"""

# Run as pid 1 of a pid namespace of its own, where the next pid can be chosen
# (``ns_last_pid``).  A tunnel, the ``cloudflared`` named by argv[1], is retired, and as its
# identity check number *check* returns it ends and a stranger takes its pid: before the
# SIGTERM, then (the tunnel deaf to SIGTERM) before the SIGKILL.  A tunnel that obeys
# SIGTERM and is reaped (here by a thread, an adopted one by its parent) ends the wait for
# it.  Last, a seccomp filter refuses ``pidfd_open`` (system call 434) with ``ENOSYS``, as
# a kernel older than the call or a sandbox does, and a deaf tunnel is retired by its pid.
# Prints, for each retirement with a stranger, whether the stranger got the pid and its
# exit status (``None``: it runs), the obedient tunnel's exit status and whether its
# retirement returned well within the grace period, and the exit status of the tunnel
# retired without a pidfd.
_RETIRE_WHILE_THE_PID_PASSES_ON = """
import ctypes, json, struct, subprocess, sys, threading, time
from kiss.server import web_server as ws

UP = "import time; print('up', flush=True); time.sleep(60)"
DEAF = "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); " + UP


def started(executable, code):
    process = subprocess.Popen([executable, "-c", code], stdout=subprocess.PIPE)
    process.stdout.readline()
    return process


def retire(code, grace_s, check):
    tunnel = started(sys.argv[1], code)
    strangers = []

    def pass_the_pid_on(frame, event, arg):
        nonlocal check
        if event == "return" and frame.f_code is ws._looks_like_cloudflared.__code__ and arg:
            check -= 1
            if not check:
                sys.setprofile(None)
                tunnel.kill()
                tunnel.wait()
                with open("/proc/sys/kernel/ns_last_pid", "w") as last:
                    last.write(str(tunnel.pid - 1))
                strangers.append(started(sys.executable, UP))

    sys.setprofile(pass_the_pid_on)
    try:
        ws._terminate_cloudflared_pid(tunnel.pid, grace_s)
    finally:
        sys.setprofile(None)
    stranger = strangers[0]
    try:
        status = stranger.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        status = None
    stranger.kill()
    stranger.wait()
    return {"reused": stranger.pid == tunnel.pid, "stranger": status}


report = {"SIGTERM": retire(UP, 0, 1), "SIGKILL": retire(DEAF, 0.2, 2)}
tunnel = started(sys.argv[1], UP)
threading.Thread(target=tunnel.wait).start()
began = time.monotonic()
ws._terminate_cloudflared_pid(tunnel.pid, 20)
report["obeyed"] = [tunnel.wait(), time.monotonic() - began < 10]
code = b"".join(struct.pack("HBBI", *instruction) for instruction in (
    (0x20, 0, 0, 0), (0x15, 0, 1, 434), (0x06, 0, 0, 0x00050000 | 38),
    (0x06, 0, 0, 0x7FFF0000)))
filter_ = ctypes.create_string_buffer(code)
program = ctypes.create_string_buffer(struct.pack("HP", 4, ctypes.addressof(filter_)))
libc = ctypes.CDLL(None, use_errno=True)
assert libc.prctl(38, 1, 0, 0, 0) == 0 and libc.prctl(22, 2, program) == 0
tunnel = started(sys.argv[1], DEAF)
ws._terminate_cloudflared_pid(tunnel.pid, 0.2)
report["no pidfd"] = tunnel.wait(timeout=30)
print(json.dumps(report))
"""


class _MetricsHandler(http.server.BaseHTTPRequestHandler):
    """Serves /ready reporting a confirmed-unhealthy tunnel."""

    ready_connections = 0
    hostname: str | None = None

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        if self.path.startswith("/ready"):
            body = json.dumps({"readyConnections": self.ready_connections})
        elif self.path.startswith("/quicktunnel") and self.hostname:
            body = json.dumps({"hostname": self.hostname})
        else:
            body = ""
        data = body.encode()
        self.send_response(200 if body else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        pass


# Threads a case left running past their join, each case's with its folder
# and the pidfile path it replaced: no later case moves the path or deletes
# the folder under them, and the path is restored once they have ended.
_LEFT_RUNNING: list[
    tuple[list[threading.Thread], tempfile.TemporaryDirectory[str], Path | None]
] = []


class TestAdoptDeclineStalePid(unittest.TestCase):
    """A reused (non-cloudflared) PID in the pidfile must not be killed."""

    thread_join_timeout = 30.0

    def setUp(self) -> None:
        if any(t.is_alive() for threads, _, _ in _LEFT_RUNNING for t in threads):
            raise AssertionError("a thread of an earlier case still resolves its pidfile path")
        while _LEFT_RUNNING:  # the earliest case's path is restored last
            _, folder, ws._CLOUDFLARED_PIDFILE = _LEFT_RUNNING.pop()
            folder.cleanup()
        # The oldest cleanup, so it runs last: a thread or process a test
        # left (and its cleanups ended) cannot touch the real pidfile.
        self._threads: list[threading.Thread] = []
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._restore_pidfile_path, ws._CLOUDFLARED_PIDFILE)
        ws._CLOUDFLARED_PIDFILE = Path(self._tmp.name) / "cloudflared.pid"
        self._procs: list[subprocess.Popen[bytes]] = []
        self.addCleanup(self._kill_procs)

    def _restore_pidfile_path(self, path: Path | None) -> None:
        """Put the pidfile path back to *path* and delete the folder once the test's threads end.

        A thread still running after its 30 s join would resolve the
        restored path for its unlink or write: the path and the folder
        stay the test's, the test fails and the next case's ``setUp``
        refuses to run until that thread has ended.
        """
        # A thread whose start failed (ident None) never runs and is not joined.
        started = [thread for thread in self._threads if thread.ident is not None]
        for thread in started:
            thread.join(self.thread_join_timeout)
        alive = [thread for thread in started if thread.is_alive()]
        if alive:
            _LEFT_RUNNING.append((alive, self._tmp, path))
            raise AssertionError(f"pidfile path left at the test's, threads still run: {alive}")
        ws._CLOUDFLARED_PIDFILE = path
        self._tmp.cleanup()

    def _kill_procs(self) -> None:
        for p in self._procs:
            if p.poll() is None:
                p.kill()
                p.wait()

    def _start_unhealthy_metrics_server(self) -> int:
        """Start a real metrics server reporting readyConnections=0."""
        return serve_http(self, _MetricsHandler)

    def _start_healthy_metrics_server(self, hostname: str) -> int:
        """Start a real metrics server of a ready tunnel advertising *hostname*."""
        handler = type("_Healthy", (_MetricsHandler,), {
            "ready_connections": 1, "hostname": hostname,
        })
        return serve_http(self, handler)

    def test_healthy_metrics_port_does_not_adopt_a_recycled_pid(self) -> None:
        """A21-4 (audit 2026-11-07): the identity check applies to a healthy candidate too.
        The stale record's pid is this test process, and its recorded metrics port
        is now a READY tunnel of someone else: adopting would advertise that
        tunnel's URL as ours and watch an unrelated process."""
        port = self._start_healthy_metrics_server("someone-elses.trycloudflare.com")
        self._write_pidfile(os.getpid(), port)
        local_port = port + 1

        result = ws._try_adopt_existing_cloudflared(local_port)

        self.assertIsNone(result, "a recycled pid was adopted on a healthy metrics port")
        self.assertFalse(
            ws._cloudflared_pidfile().exists(),
            "stale (non-cloudflared) pidfile must still be unlinked",
        )

    def _write_pidfile(self, pid: int, metrics_port: int) -> None:
        ws._cloudflared_pidfile().write_text(json.dumps({
            "pid": pid,
            "metrics_port": metrics_port,
            "url": "https://saved.trycloudflare.com",
        }))

    def test_unrelated_process_with_reused_pid_survives(self) -> None:
        """Decline path must not signal a PID that is not cloudflared."""
        port = self._start_unhealthy_metrics_server()
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._procs.append(proc)
        self._write_pidfile(proc.pid, port)

        result = ws._try_adopt_existing_cloudflared()

        self.assertIsNone(result, "unhealthy tunnel must not be adopted")
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            self.assertIsNone(
                proc.poll(),
                "decline path killed an unrelated process whose PID was "
                "recycled from a stale cloudflared pidfile",
            )
            time.sleep(0.05)
        self.assertFalse(
            ws._cloudflared_pidfile().exists(),
            "stale (non-cloudflared) pidfile must still be unlinked",
        )

    def test_retiring_a_declined_pid_keeps_a_successors_record(self) -> None:
        """A21-3 (audit 2026-11-07): the unlink after the termination wait spares a
        record a successor daemon published meanwhile.  The recorded pid is this
        test process (not a cloudflared, so nothing is signalled) and the
        successor's publication lands at the entry of the unlink itself."""
        ws._save_cloudflared_pidfile(os.getpid(), 1111, None)
        unlink_code = ws._unlink_cloudflared_pidfile.__code__

        def _publish_successor(frame: object, event: str, arg: object) -> None:
            if event == "call" and getattr(frame, "f_code", None) is unlink_code:
                sys.settrace(None)
                ws._save_cloudflared_pidfile(222, 2222, "https://successor.trycloudflare.com")
            return None

        sys.settrace(_publish_successor)
        try:
            ws._terminate_declined_cloudflared(os.getpid(), grace_s=0.1)
        finally:
            sys.settrace(None)
        record = ws._load_cloudflared_pidfile()
        self.assertEqual(
            (record or {}).get("pid"), 222, f"the successor's record was deleted: {record}",
        )

    def test_a_stranger_that_took_the_tunnels_pid_after_a_check_is_not_signalled(self) -> None:
        """V13-F1 (audit 2026-11-21): a signal reaches the process that was checked, or none.

        The identity check and the signal are two steps.  A tunnel that ended in
        between (an adopted one is reaped at once) and whose pid the kernel handed
        on had the stranger terminated, or killed after the grace period: the
        retirement now holds the tunnel by a pidfd from before its first check.
        Without pidfds the pid is signalled right after its check, as before, and
        a tunnel is still retired.  Run in a pid namespace of its own, where the
        next pid can be chosen, so the reuse is forced for sure.  A pid nobody
        holds any more is not even checked (nor logged as recycled).
        """
        unshare = ["unshare", "--user", "--map-root-user", "--pid", "--fork", "--kill-child",
                   "--mount-proc"]
        pidfd = [sys.executable, "-c", "import os; os.close(os.pidfd_open(os.getpid()))"]
        if shutil.which("unshare") is None or subprocess.run(
                [*unshare, *pidfd], capture_output=True, check=False, timeout=30).returncode != 0:
            self.skipTest("needs pidfds and a pid namespace of its own (unshare, user namespaces)")
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        with self.assertNoLogs(ws.logger, level="INFO"):
            ws._terminate_cloudflared_pid(gone.pid, 0)
        link = Path(self._tmp.name) / "cloudflared"
        os.symlink(sys.executable, link)
        done = subprocess.run(
            [*unshare, sys.executable, "-c", _RETIRE_WHILE_THE_PID_PASSES_ON, str(link)],
            capture_output=True, text=True, check=False, timeout=120,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))},
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        spared = {"reused": True, "stranger": None}
        self.assertEqual(
            json.loads(done.stdout),
            {"SIGTERM": spared, "SIGKILL": spared, "obeyed": [-15, True], "no pidfd": -9},
        )

    def _start_retirement_held_at_unlink(
        self, pid: int,
    ) -> tuple[threading.Thread, threading.Event]:
        """Retire *pid*'s record on a thread held right before its unlink.

        Returns the thread and the event that lets it go on.  While it
        is held, the record was read and compared and the unlink has
        not run: the window a successor's publication used to fall in.
        Whether the hold ended by that event (not by its 30 s timeout)
        lands in :attr:`gate_opened`; a cleanup lets the thread go on,
        and the path's restoration waits for it.
        """
        self.gate_opened: list[bool] = []
        code = ws._unlink_cloudflared_pidfile.__code__
        lines, first = inspect.getsourcelines(ws._unlink_cloudflared_pidfile)
        unlink_line = first + next(
            i for i, text in enumerate(lines) if "pidfile().unlink(" in text
        )
        held = threading.Event()
        go = threading.Event()

        def _trace(frame: object, event: str, arg: object) -> Any:
            if (
                getattr(frame, "f_code", None) is code and event == "line"
                and getattr(frame, "f_lineno", 0) == unlink_line and not held.is_set()
            ):
                held.set()
                self.gate_opened.append(go.wait(30))
            return _trace

        def _retire() -> None:
            sys.settrace(_trace)
            try:
                ws._unlink_cloudflared_pidfile(pid)
            finally:
                sys.settrace(None)

        thread = threading.Thread(target=_retire, daemon=True)
        self._threads.append(thread)
        self.addCleanup(go.set)
        thread.start()
        self.assertTrue(held.wait(10), "the retirement never reached its unlink")
        return thread, go

    def _assert_successor_record_kept(self) -> None:
        self.assertEqual(
            self.gate_opened, [True], "the retirement's hold timed out before the test let it go",
        )
        record = ws._load_cloudflared_pidfile()
        self.assertEqual(
            (record or {}).get("pid"), 222, f"the successor's record was deleted: {record}",
        )

    def test_a_publication_during_the_retirement_waits_for_it(self) -> None:
        """V7-F1 (audit 2026-11-08): the retirement's read, comparison and unlink
        are one locked step.  A successor publishing between the read and the
        unlink waits for the retirement instead of losing its record to it."""
        ws._save_cloudflared_pidfile(111, 1111, "https://retired.trycloudflare.com")
        retirement, go = self._start_retirement_held_at_unlink(111)
        publisher = threading.Thread(
            target=ws._save_cloudflared_pidfile,
            args=(222, 2222, "https://successor.trycloudflare.com"),
            daemon=True,
        )
        self._threads.append(publisher)
        publisher.start()
        try:
            publisher.join(0.5)
            self.assertTrue(
                publisher.is_alive(), "the publication did not wait for the retirement",
            )
        finally:
            go.set()
            retirement.join(10)
            publisher.join(10)
        self.assertFalse(retirement.is_alive() or publisher.is_alive())
        self._assert_successor_record_kept()

    def test_a_sibling_daemons_publication_waits_for_the_retirement(self) -> None:
        """The exclusion is a file lock: a sibling daemon's publication waits too."""
        ws._save_cloudflared_pidfile(111, 1111, "https://retired.trycloudflare.com")
        folder = Path(self._tmp.name)
        ready, release, errors = folder / "ready", folder / "release", folder / "sibling.err"
        attempting = folder / "attempting"
        # The sibling is started (and imported) before the retirement is
        # held, so the hold's timeout does not run during its start.
        with errors.open("wb") as stderr:
            sibling = subprocess.Popen(
                [sys.executable, "-c", _PUBLISH_FROM_SIBLING, str(ws._cloudflared_pidfile()),
                 str(ready), str(release), str(attempting)],
                stdout=subprocess.DEVNULL,
                stderr=stderr,
            )
        self._procs.append(sibling)
        self.assertTrue(
            wait_for(lambda: ready.exists() or sibling.poll() is not None, 60)
            and ready.exists(),
            f"the sibling never got ready: {errors.read_text(errors='replace')}",
        )
        retirement, go = self._start_retirement_held_at_unlink(111)
        release.touch()
        try:
            # Well within the hold's 30 s: the sibling's probe of the lock
            # failed, as the retirement holds it.
            self.assertTrue(
                wait_for(lambda: attempting.exists() or sibling.poll() is not None, 20)
                and attempting.exists(),
                f"the sibling never found the lock held: {errors.read_text(errors='replace')}",
            )
            try:
                sibling.wait(0.5)
            except subprocess.TimeoutExpired:
                pass
            self.assertIsNone(
                sibling.poll(), "the sibling's publication did not wait for the retirement",
            )
        finally:
            go.set()
            retirement.join(10)
        self.assertEqual(sibling.wait(30), 0, errors.read_text(errors="replace"))
        self._assert_successor_record_kept()

    def test_similarly_named_process_survives(self) -> None:
        """An exact-name check: ``cloudflared-helper`` must NOT be killed."""
        port = self._start_unhealthy_metrics_server()
        link = Path(self._tmp.name) / "cloudflared-helper"
        os.symlink(sys.executable, link)
        proc = subprocess.Popen(
            [str(link), "-c", "import time; time.sleep(60)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._procs.append(proc)
        self._write_pidfile(proc.pid, port)

        result = ws._try_adopt_existing_cloudflared()

        self.assertIsNone(result)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            self.assertIsNone(
                proc.poll(),
                "decline path killed a similarly-named but unrelated "
                "process (prefix match instead of exact match)",
            )
            time.sleep(0.05)

    @posix_only("a symlink named cloudflared cannot rename a Windows process image")
    def test_real_cloudflared_mid_reconnect_is_adopted_tentatively(
        self,
    ) -> None:
        """A live cloudflared with 0 ready connections and a known URL
        is ADOPTED, not killed.

        ``readyConnections == 0`` on a reachable metrics endpoint is
        the mid-reconnect signature (network switch, wake from sleep).
        The watchdog tolerates that state for minutes before rotating
        the URL; the adoption path must not be stricter, or every
        kiss-web restart landing mid-reconnect (e.g. one triggered by
        ``./install.sh``) kills a recoverable tunnel and resets the
        public URL.
        """
        port = self._start_unhealthy_metrics_server()
        link = Path(self._tmp.name) / "cloudflared"
        os.symlink(sys.executable, link)
        proc = subprocess.Popen(
            [str(link), "-c", "import time; time.sleep(60)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._procs.append(proc)
        self._write_pidfile(proc.pid, port)

        result = ws._try_adopt_existing_cloudflared()

        self.assertEqual(
            result,
            (proc.pid, port, "https://saved.trycloudflare.com"),
            "mid-reconnect cloudflared with a known URL must be "
            "adopted tentatively so the public URL is preserved",
        )
        self.assertIsNone(
            proc.poll(),
            "mid-reconnect cloudflared was killed by the adoption path",
        )
        self.assertTrue(
            ws._cloudflared_pidfile().exists(),
            "pidfile of a tentatively adopted cloudflared must remain",
        )

    @posix_only("a symlink named cloudflared cannot rename a Windows process image")
    def test_real_cloudflared_without_known_url_is_terminated(self) -> None:
        """A 0-ready cloudflared whose URL is unknown IS terminated.

        Without a public URL the tunnel cannot be advertised, so the
        decline path must still reap the process (no orphan leak) and
        unlink its pidfile.
        """
        port = self._start_unhealthy_metrics_server()
        link = Path(self._tmp.name) / "cloudflared"
        os.symlink(sys.executable, link)
        proc = subprocess.Popen(
            [str(link), "-c", "import time; time.sleep(60)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._procs.append(proc)
        ws._cloudflared_pidfile().write_text(json.dumps({
            "pid": proc.pid,
            "metrics_port": port,
        }))

        result = ws._try_adopt_existing_cloudflared()

        self.assertIsNone(result)
        deadline = time.monotonic() + 4.0
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertIsNotNone(
            proc.poll(),
            "declined cloudflared was left running (orphan process leak)",
        )
        self.assertFalse(
            ws._cloudflared_pidfile().exists(),
            "pidfile of the declined cloudflared was not unlinked",
        )


def test_the_pidfile_path_waits_for_every_started_thread() -> None:
    """A thread that never started does not block the restore; one left running pins the path.

    While a case's thread still runs, its pidfile path and folder stay and
    the next case refuses to start; once it has ended the next case puts
    the original path back first.
    """
    release = threading.Event()

    class Case(TestAdoptDeclineStalePid):
        thread_join_timeout = 0.2

        def test_unstarted_thread(self) -> None:
            self._threads.append(threading.Thread(target=int))

        def test_thread_left_running(self) -> None:
            thread = threading.Thread(target=release.wait, args=(30,), daemon=True)
            self._threads.append(thread)
            thread.start()

        def test_nothing(self) -> None:
            pass

    original = ws._CLOUDFLARED_PIDFILE
    try:
        unstarted = unittest.TestResult()
        Case("test_unstarted_thread").run(unstarted)
        assert unstarted.wasSuccessful(), unstarted.errors + unstarted.failures
        assert ws._CLOUDFLARED_PIDFILE == original

        left = unittest.TestResult()
        Case("test_thread_left_running").run(left)
        assert len(left.failures) == 1, left.errors + left.failures
        pinned = ws._CLOUDFLARED_PIDFILE
        assert pinned is not None and pinned != original and pinned.parent.is_dir()
        blocked = unittest.TestResult()
        Case("test_nothing").run(blocked)
        assert "still resolves its pidfile path" in str(blocked.failures), blocked.failures
        assert ws._CLOUDFLARED_PIDFILE == pinned and pinned.parent.is_dir()
    finally:
        release.set()
        for threads, _, _ in _LEFT_RUNNING:
            for thread in threads:
                thread.join(10)
    after = unittest.TestResult()
    Case("test_nothing").run(after)
    assert after.wasSuccessful(), after.errors + after.failures
    assert not pinned.parent.exists()
    assert ws._CLOUDFLARED_PIDFILE == original


if __name__ == "__main__":
    unittest.main()

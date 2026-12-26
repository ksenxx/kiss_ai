# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``_read_url_from_stderr`` must keep draining a surviving subprocess.

Concurrency audit (W5) regression: after the URL wait timed out, the
reader thread used to stop at the next stderr line while the callers
kept the ``cloudflared`` process alive (quick tunnel via the metrics
fallback, named tunnel unconditionally).  With nobody reading the
pipe, the child blocks on its next stderr write once the 64 KiB pipe
buffer fills — for cloudflared a whole-process deadlock — and the
tunnel watchdog, unable to reach the wedged metrics endpoint, never
restarts it.

Real subprocesses only; the child writes well past the pipe capacity
after the timeout so a stopped drain makes it hang.  It starts its
flood only once the test closes its stdin, after the URL wait returned.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from kiss.server.web_server import (
    RemoteAccessServer,
    _parse_quick_tunnel_url,
    _read_url_from_stderr,
)
from kiss.tests.conftest import install_fake_cloudflared

_LINES_AFTER_TIMEOUT = 4000
"""4000 x ~100 B lines = ~400 KiB, several times the pipe capacity."""


def _drain_thread(proc: subprocess.Popen[str]) -> threading.Thread | None:
    """Return the live stderr drain thread of *proc*, or None."""
    name = f"cloudflared-stderr-drain-{proc.pid}"
    return next((t for t in threading.enumerate() if t.name == name), None)


def _close_child(proc: subprocess.Popen[str]) -> None:
    """Kill *proc* if it still runs, reap it and close its pipes."""
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=5)
    for pipe in (proc.stdin, proc.stderr):
        if pipe is not None:
            pipe.close()


class TestStderrDrainSurvivesTimeout(unittest.TestCase):
    """The drain must outlive the URL wait for as long as the child lives."""

    def test_drain_outlives_url_timeout_and_exits_at_eof(self) -> None:
        proc = subprocess.Popen(
            [
                sys.executable, "-u", "-c",
                "import sys\n"
                "sys.stderr.write('INF starting, no url here\\n')\n"
                "sys.stdin.read()\n"
                f"for i in range({_LINES_AFTER_TIMEOUT}):\n"
                "    sys.stderr.write('INF ' + ('x' * 90) + f' {i}\\n')\n",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        try:
            url = _read_url_from_stderr(
                proc, _parse_quick_tunnel_url, timeout=0.2,
            )
            self.assertIsNone(url)
            reader = _drain_thread(proc)
            assert reader is not None, "no drain thread after the URL timeout"
            self.assertTrue(reader.is_alive())
            assert proc.stdin is not None
            proc.stdin.close()  # the flood starts only now
            # A drained child finishes its flood in well under a
            # second; an undrained one blocks forever on the full pipe.
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.fail(
                    "child blocked on a full stderr pipe: the drain "
                    "thread stopped after the URL timeout",
                )
            self.assertEqual(proc.returncode, 0)
            reader.join(5)
            self.assertFalse(reader.is_alive(), "drain thread must exit at stderr EOF")
        finally:
            _close_child(proc)

    def test_url_returned_and_drain_continues(self) -> None:
        """Happy path: the URL is returned early and draining goes on."""
        proc = subprocess.Popen(
            [
                sys.executable, "-u", "-c",
                "import sys\n"
                "sys.stderr.write('INF https://w5.trycloudflare.com\\n')\n"
                f"for i in range({_LINES_AFTER_TIMEOUT}):\n"
                "    sys.stderr.write('INF ' + ('y' * 90) + f' {i}\\n')\n",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        try:
            url = _read_url_from_stderr(
                proc, _parse_quick_tunnel_url, timeout=5,
            )
            self.assertEqual(url, "https://w5.trycloudflare.com")
            proc.wait(timeout=10)
            self.assertEqual(proc.returncode, 0)
        finally:
            _close_child(proc)


class TestDrainSurvivesInvalidUtf8(unittest.TestCase):
    """The drain must survive a non-UTF-8 byte in a cloudflared log line.

    F3 regression (reviewer R3 finding 3): the production ``Popen`` in
    ``_spawn_cloudflared`` decoded stderr strictly, so one invalid byte
    raised ``UnicodeDecodeError`` inside the sole drain thread and
    killed it; the live cloudflared then blocked on its next write once
    the pipe filled.  The fake cloudflared below writes ``b"bad\\xff\\n"``
    first and then floods stderr well past the pipe capacity; only a
    surviving drain lets it finish.
    """

    def test_child_finishes_flood_after_invalid_byte(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_dir = Path(tmp.name)
        install_fake_cloudflared(
            tmp_dir,
            "import sys\n"
            "sys.stderr.buffer.write(b'bad\\xff\\n')\n"
            "sys.stderr.buffer.flush()\n"
            f"for i in range({_LINES_AFTER_TIMEOUT}):\n"
            "    sys.stderr.write('INF ' + ('z' * 90) + f' {i}\\n')\n"
            "    sys.stderr.flush()\n",
        )
        old_path = os.environ.get("PATH", "")
        os.environ["PATH"] = f"{tmp_dir}{os.pathsep}{old_path}"
        self.addCleanup(os.environ.__setitem__, "PATH", old_path)
        server = RemoteAccessServer(
            use_tunnel=False,
            url_file=tmp_dir / "remote-url.json",
            local_endpoint_file=tmp_dir / "kiss-local.json",
        )
        # The undrained child blocks on the full pipe during the
        # fail-fast window, so it is still alive and gets published.
        server._spawn_cloudflared(["--url", "http://x"], launch_prefix=[])
        proc = server._tunnel_proc
        assert proc is not None
        try:
            self.assertIsNone(proc.poll(), "child must still be alive")
            url = _read_url_from_stderr(
                proc, _parse_quick_tunnel_url, timeout=0.2,
            )
            self.assertIsNone(url)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.fail(
                    "child blocked on a full stderr pipe: the drain "
                    "thread died on the invalid UTF-8 byte",
                )
            self.assertEqual(proc.returncode, 0)
        finally:
            _close_child(proc)


if __name__ == "__main__":
    unittest.main()

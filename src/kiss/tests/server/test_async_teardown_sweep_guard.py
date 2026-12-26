# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regression tests for the asyncTearDown orphan-sweep guard.

The root ``tests/conftest.py`` joins every live ``orphan-task-sweep``
thread before a test's teardown closes its database connection.  That
guard originally wrapped only the sync ``tearDown`` — but CPython's
``IsolatedAsyncioTestCase._callTearDown`` awaits ``asyncTearDown``
FIRST, and dozens of async server test files close the connection
inside ``asyncTearDown``.  A sweep still inside ``db.execute(...)`` at
that moment dereferences a freed connection and kills the whole pytest
process with SIGSEGV (observed order-dependently in large
``tests/webapp`` runs, e.g. ``test_per_window_reply_isolation``
tearing down while ``_recover_orphaned_tasks`` was mid-SQL).

These tests drive the real race in a pytest subprocess.  The scenario
holds the real sweep spawned by ``AgentServer.__init__`` at the entry
of its thread body (a :class:`~kiss.tests.server.pause.Pause`), so it
provably outlives the test body, and lets it go only when the guard's
``join_orphan_sweeps`` starts:

* run WITH the root conftest guard loaded — the guard releases and
  joins the sweep, which has ended when the ``asyncTearDown`` body
  runs, so the run passes;
* run WITHOUT the guard — the scenario's teardown observes the held
  sweep still alive and fails with the race marker, proving the
  scenario opens the pre-fix crash window and the guard is what
  closes it.

No mocks: the subprocess uses the real ``AgentServer``, the real
sweep thread, and the real SQLite database.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_RACE_MARKER = "orphan-task-sweep still running when asyncTearDown body started"

_SCENARIO_SOURCE = f'''
"""Race scenario: async fixture teardown vs. the real orphan sweep."""
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import kiss.agents.sorcar.persistence as th
from kiss.server.server import AgentServer
from kiss.tests.server.pause import Pause, Pauses, any_call

# The sweep thread is held at the entry of its body until the guard
# starts joining it (or the teardown lets it go).
SWEEP = Pause(AgentServer._run_orphan_sweep.__code__, any_call)


def release_sweep(_frame_locals: dict) -> bool:
    """At the guard's entry: let the held sweep go on, never hold the guard."""
    SWEEP.release()
    return False


def pauses() -> Pauses:
    """The sweep hold, plus the guard's release when the guard is loaded."""
    guard = sys.modules.get("kiss.tests.conftest")
    if guard is None:
        return Pauses(SWEEP)
    return Pauses(SWEEP, Pause(guard.join_orphan_sweeps.__code__, release_sweep))


class SweepTeardownRace(unittest.IsolatedAsyncioTestCase):
    """Mirror of the production fixture pattern that used to SIGSEGV."""

    async def asyncSetUp(self) -> None:
        self._saved = (th._DB_PATH, th._KISS_DIR)
        kiss_dir = Path(tempfile.mkdtemp(prefix="kiss_sweep_race_"))
        th._KISS_DIR = kiss_dir
        th._DB_PATH = kiss_dir / "history.db"
        self._pauses = pauses().__enter__()
        # Spawns the real "orphan-task-sweep" daemon thread.
        self.server = AgentServer()
        assert SWEEP.paused.wait(30), "the sweep thread never started"

    async def test_teardown_races_the_sweep(self) -> None:
        """Finish at once, while the sweep is held at its entry."""

    async def asyncTearDown(self) -> None:
        try:
            alive = [
                t
                for t in threading.enumerate()
                if t.name == "orphan-task-sweep" and t.is_alive()
            ]
            assert not alive, "{_RACE_MARKER}"
            assert not SWEEP.expired, "the guard never released the sweep"
        finally:
            self._pauses.__exit__(None, None, None)
            self.server._orphan_sweep_thread.join(timeout=30)
            # The production async fixtures' close of this thread's
            # connection, then the paths restored.
            th._close_thread_db()
            th._DB_PATH, th._KISS_DIR = self._saved
'''


def _run_scenario(guarded: bool) -> subprocess.CompletedProcess[str]:
    """Run the race scenario in a pytest subprocess.

    Args:
        guarded: When True the root ``kiss.tests.conftest`` (which
            carries the sweep-join guard) is loaded as a plugin,
            exactly as it is in normal test runs; when False the
            scenario runs bare, as pytest ran before the guard existed.

    Returns:
        The completed subprocess, with combined stdout/stderr text.
    """
    tmp = Path(tempfile.mkdtemp(prefix="kiss_sweep_guard_"))
    scenario = tmp / "test_sweep_race_scenario.py"
    scenario.write_text(_SCENARIO_SOURCE, encoding="utf-8")
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        str(scenario),
        "-q",
        "--show-capture=no",
        "-p",
        "no:cacheprovider",
    ]
    if guarded:
        cmd += ["-p", "kiss.tests.conftest"]
    env = dict(os.environ)
    env["KISS_HOME"] = str(tmp / "kiss_home")
    env.pop("PYTEST_CURRENT_TEST", None)
    return subprocess.run(
        cmd,
        cwd=tmp,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


class TestAsyncTeardownSweepGuard(unittest.TestCase):
    """The conftest guard must join sweeps before asyncTearDown runs."""

    def test_unguarded_scenario_detects_the_race(self) -> None:
        """Without the guard the sweep outlives the test body.

        The scenario fails its liveness assertion with the race marker:
        the held sweep is still running when ``asyncTearDown`` starts,
        the pre-fix crash window the guard exists to close.
        """
        result = _run_scenario(guarded=False)
        self.assertEqual(
            result.returncode,
            1,
            "the unguarded scenario did not fail its test:\n"
            f"rc={result.returncode}\n{result.stdout}\n{result.stderr}",
        )
        self.assertTrue(
            _RACE_MARKER in result.stdout + result.stderr,
            "scenario failed for an unrelated reason:\n"
            f"rc={result.returncode}\n{result.stdout}\n{result.stderr}",
        )

    def test_guarded_scenario_passes(self) -> None:
        """With the guard loaded the same scenario must pass cleanly."""
        result = _run_scenario(guarded=True)
        self.assertEqual(
            result.returncode,
            0,
            "guarded scenario did not pass:\n"
            f"rc={result.returncode}\n{result.stdout}\n{result.stderr}",
        )

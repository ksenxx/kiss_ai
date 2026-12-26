# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: no task can start once the self-update is launching.

``_run_update_when_idle`` used to observe "no active tasks", yield to
the event loop several times (executor hops for the install-script
lookup and the spawn) and only then start ``install.sh``, which
restarts the daemon.  A ``run`` submitted in that window started a
task the restart killed mid-flight.

The fix is a run-admission barrier (``AgentServer._update_installing``):
the idle poller raises it in the SAME ``STATE_LOCK`` critical section
as its idle verdict (:meth:`RemoteAccessServer._arm_update_barrier_if_idle`),
a direct Update click raises it before spawning, and ``_cmd_run``
refuses a fresh task while it is up.  The barrier is lowered when the
installer exits (any exit code) or the spawn fails, so a daemon the
installer did not restart accepts tasks again.

The daemon is real (local WSS transport, fake PyPI endpoint, stub
``install.sh`` scripts); admitted runs use a model name that is not
configured, so ``_run_task`` takes its own "No model available" exit
after registering the run — no model is ever called and nothing is
patched.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import kiss.server.agent_state as agent_state
import kiss.server.web_server as ws
from kiss.tests.local_ws import LocalReader, LocalWriter
from kiss.tests.server.parallel_agent_harness import override_attribute
from kiss.tests.server.test_update_available_check import _UpdateCheckTestBase

TAB = "tab-a0924-barrier"
_UNKNOWN_MODEL = "audit0924-barrier-no-such-model"

# Blocks until the release file appears (see test_update_when_idle.py);
# gives up once the tmpdir is gone because it runs detached.
HELD_INSTALL_SH = """#!/bin/bash
while [ ! -e "{release}" ]; do
    [ -d "{tmpdir}" ] || exit 5
    sleep 0.05
done
exit 0
"""

FAILING_INSTALL_SH = """#!/bin/bash
echo "boom" >&2
exit 1
"""


async def _close_writer(writer: LocalWriter) -> None:
    writer.close()
    try:
        await writer.wait_closed()
    except Exception:
        pass


def _capture_errors(step: Callable[[], None], errors: list[BaseException]) -> None:
    try:
        step()
    except BaseException as exc:  # re-raised by the test on its own thread
        errors.append(exc)


class _UpdateBarrierTestBase(_UpdateCheckTestBase):
    """A daemon with a stub ``install.sh`` and one tab ``TAB`` for the barrier suites.

    Every resource gets its cleanup when it is acquired, so a failed
    wait in the teardown (a tab that never goes idle, an installer that
    never exits) cannot skip the base teardown that stops the daemon,
    the PyPI stub and restores persistence and the module globals.
    """

    TAB = TAB
    # ``ws._IDLE_UPDATE_POLL_S`` for the test, ``None`` to keep the default.
    IDLE_POLL_S: float | None = None

    async def asyncSetUp(self) -> None:
        if self.IDLE_POLL_S is not None:
            override_attribute(self, ws, "_IDLE_UPDATE_POLL_S", self.IDLE_POLL_S)
        await super().asyncSetUp()
        # The base teardown runs as a cleanup, after this class's
        # asyncTearDown and even when that (or the rest of setUp) fails.
        self.addAsyncCleanup(_UpdateCheckTestBase.asyncTearDown, self)
        self.addCleanup(self._clear_tab)
        self.install_root = Path(self.tmpdir) / "kiss_ai"
        self.install_root.mkdir()
        self.server._install_root = self.install_root
        self.server._update_log_path = Path(self.tmpdir) / "update.log"
        self.release = Path(self.tmpdir) / "release"
        self._install_stub(HELD_INSTALL_SH.format(release=self.release, tmpdir=self.tmpdir))
        self.agent_server = self.server._agent_server
        self._clear_tab()

    async def asyncTearDown(self) -> None:
        self.release.write_text("")
        await self._finish_installer()
        await self._wait_tab_idle()

    # -- helpers --------------------------------------------------------

    async def _finish_installer(self) -> None:
        """Wait for a running installer to exit, killing it after 5 s (bounded)."""
        proc = self.server._update_proc
        if proc is None or proc.poll() is not None:
            return
        try:
            await asyncio.to_thread(proc.wait, 5)
        except subprocess.TimeoutExpired:
            proc.kill()
            await asyncio.to_thread(proc.wait, 5)

    def _install_stub(self, body: str) -> None:
        script = self.install_root / "install.sh"
        script.write_text(body)
        script.chmod(0o755)

    def _clear_tab(self) -> None:
        with agent_state.STATE_LOCK:
            stale = [st.task_id for st in agent_state.snapshot() if st.tab_id == self.TAB]
        for task_id in stale:
            agent_state.unregister(task_id)

    def _run_cmd(self, prompt: str) -> dict[str, Any]:
        return {
            "type": "run", "tabId": self.TAB, "prompt": prompt, "workDir": self.tmpdir,
            "model": _UNKNOWN_MODEL, "useWorktree": False, "autoCommit": False,
            "classifyTasks": False,
        }

    def _barrier_up(self) -> bool:
        with agent_state.STATE_LOCK:
            return bool(self.agent_server._update_installing)

    def _installer_running(self) -> bool:
        proc = self.server._update_proc
        return proc is not None and proc.poll() is None and not self.server._update_starting

    def _tab_idle(self) -> bool:
        with agent_state.STATE_LOCK:
            st = agent_state.find_by_tab(self.TAB)
            return st is None or (st.task_thread is None and not st.is_task_active)

    async def _client(self) -> tuple[LocalReader, LocalWriter]:
        reader, writer = await self._connect_local()
        self.addAsyncCleanup(_close_writer, writer)
        await self._send_ready(writer, self.TAB)
        return reader, writer

    async def _send(self, writer: LocalWriter, cmd: dict[str, object]) -> None:
        writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await writer.drain()

    async def _wait_until(self, predicate: Any, what: str, timeout: float = 30.0) -> None:
        # The default fits a fresh process on Windows, where the first run
        # keeps its tab busy for about 6 s of imports.
        deadline = asyncio.get_running_loop().time() + timeout
        while not predicate():
            if asyncio.get_running_loop().time() >= deadline:
                raise AssertionError(f"timed out waiting for {what}")
            await asyncio.sleep(0.02)

    async def _wait_pending_idle(self, reader: LocalReader, expected: bool) -> None:
        """Read ``update_available`` events until one says ``pendingIdle`` is *expected*."""
        for _ in range(200):
            ev = await self._wait_for_event(reader, "update_available")
            if ev.get("pendingIdle") is expected:
                return
        raise AssertionError(f"never saw pendingIdle={expected}")

    async def _wait_installer_running(self) -> None:
        await self._wait_until(self._installer_running, "the installer to be running")

    async def _wait_tab_idle(self) -> None:
        await self._wait_until(self._tab_idle, "the tab to go idle")

    async def _run_and_expect(
        self, reader: LocalReader, writer: LocalWriter, prompt: str, admitted: bool,
    ) -> None:
        """Send a ``run`` on TAB and assert the update barrier refused or admitted it."""
        await self._send(writer, self._run_cmd(prompt))
        if admitted:
            # The admitted run reaches the runner's own model check.
            result = await self._wait_for_event(reader, "result")
            self.assertEqual(result.get("tabId"), self.TAB)
            self.assertIn("No model available", str(result.get("text")))
            await self._wait_tab_idle()
            st = agent_state.find_by_tab(self.TAB)
            assert st is not None
            self.assertEqual(st.last_user_prompt, prompt)
            return
        status = await self._wait_for_event(reader, "status")
        self.assertEqual(status.get("tabId"), self.TAB)
        self.assertFalse(status.get("running"))
        err = await self._wait_for_event(reader, "error")
        self.assertEqual(err.get("tabId"), self.TAB)
        self.assertIn("update is being installed", str(err.get("text")))
        # Nothing was registered for the tab: no state, no thread.
        with agent_state.STATE_LOCK:
            self.assertIsNone(agent_state.find_by_tab(self.TAB))


class TestUpdateRunBarrier(_UpdateBarrierTestBase):
    """Fresh runs are refused while the installer is launching or running."""

    IDLE_POLL_S = 0.05

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self._hold = threading.Event()
        self.addCleanup(self._hold.set)

    async def _submit_and_expect_refusal(
        self, reader: LocalReader, writer: LocalWriter,
    ) -> None:
        await self._run_and_expect(reader, writer, "started during the update", admitted=False)

    async def _submit_and_expect_admission(
        self, reader: LocalReader, writer: LocalWriter,
    ) -> None:
        await self._run_and_expect(reader, writer, "started after the update", admitted=True)

    # -- tests ----------------------------------------------------------

    async def test_direct_update_refuses_runs_until_the_installer_exits(self) -> None:
        reader, writer = await self._client()
        await self._wait_for_event(reader, "update_available")
        self.assertFalse(self._barrier_up())

        await self._send(writer, {"type": "runUpdate"})
        notice = await self._wait_for_event(reader, "notice")
        self.assertIn("getting installed", str(notice["text"]))
        await self._wait_installer_running()
        self.assertTrue(self._barrier_up())
        await self._submit_and_expect_refusal(reader, writer)

        # The installer exits (a run the daemon survived): the barrier
        # drops and the same submit is admitted.
        self.release.write_text("")
        await self._wait_until(lambda: not self._barrier_up(), "the barrier to drop")
        await self._submit_and_expect_admission(reader, writer)

    async def test_idle_poller_arms_barrier_with_its_idle_verdict(self) -> None:
        busy = agent_state.AgentState(
            "a0924-barrier-busy", tab_id="tab-a0924-busy", is_task_active=True,
        )
        agent_state.register(busy)
        try:
            reader, writer = await self._client()
            await self._wait_for_event(reader, "update_available")
            await self._send(writer, {"type": "updateWhenIdle"})
            await self._wait_until(
                lambda: self.server._update_when_idle_armed, "the poller to arm",
            )
            # A live task keeps both the installer AND the barrier down.
            await asyncio.sleep(ws._IDLE_UPDATE_POLL_S * 6)
            self.assertFalse(self._barrier_up())
            self.assertIsNone(self.server._update_proc)

            # The task ends: from the poller's idle verdict on, no new
            # task may start — before, during and after the spawn.
            busy.is_task_active = False
            await self._wait_until(self._barrier_up, "the barrier to rise")
            await self._wait_installer_running()
            self.assertTrue(self._barrier_up())
            await self._submit_and_expect_refusal(reader, writer)

            self.release.write_text("")
            await self._wait_until(lambda: not self._barrier_up(), "the barrier to drop")
            await self._submit_and_expect_admission(reader, writer)
        finally:
            agent_state.unregister(busy.task_id, busy)

    async def test_failed_installer_lowers_the_barrier(self) -> None:
        self._install_stub(FAILING_INSTALL_SH)
        reader, writer = await self._client()
        await self._wait_for_event(reader, "update_available")
        await self._send(writer, {"type": "runUpdate"})
        err = await self._wait_for_event(reader, "error")
        self.assertIn("update failed", str(err.get("text")))
        self.assertFalse(self._barrier_up())
        await self._submit_and_expect_admission(reader, writer)

    async def test_running_task_still_accepts_steering_during_update(self) -> None:
        # A task that was already running when the update started is
        # the user's explicit choice: typing into its tab still steers
        # it instead of being refused.
        worker = threading.Thread(target=self._hold.wait, daemon=True)
        worker.start()
        running = agent_state.AgentState(
            "a0924-barrier-running", tab_id=TAB, server_owned=True,
            task_thread=worker, is_task_active=True,
        )
        agent_state.register(running)
        try:
            reader, writer = await self._client()
            await self._wait_for_event(reader, "update_available")
            await self._send(writer, {"type": "runUpdate"})
            await self._wait_installer_running()
            self.assertTrue(self._barrier_up())

            await self._send(writer, self._run_cmd("steer the running task"))
            echo = await self._wait_for_event(reader, "prompt")
            self.assertEqual(echo.get("text"), "steer the running task")
            self.assertEqual(echo.get("tabId"), TAB)
            with agent_state.STATE_LOCK:
                self.assertEqual(
                    running.pending_user_messages, ["steer the running task"],
                )
        finally:
            self._hold.set()
            agent_state.unregister(running.task_id, running)

    async def test_barrier_not_armed_while_a_task_thread_is_installed(self) -> None:
        # ``busy()`` counts an installed worker thread even before the
        # run raises ``is_task_active`` (the start window): the idle
        # re-verification must refuse to arm for it too.
        worker = threading.Thread(target=self._hold.wait, daemon=True)
        worker.start()
        starting = agent_state.AgentState(
            "a0924-barrier-starting", tab_id="tab-a0924-starting",
            server_owned=True, task_thread=worker,
        )
        agent_state.register(starting)
        # The check only arms for a pending "Update when idle" of the
        # caller's generation.
        self.server._update_when_idle_armed = 1
        try:
            self.assertFalse(
                await asyncio.to_thread(self.server._arm_update_barrier_if_idle, 1),
            )
            self.assertFalse(self._barrier_up())
        finally:
            agent_state.unregister(starting.task_id, starting)
        self.assertFalse(
            await asyncio.to_thread(self.server._arm_update_barrier_if_idle, 2),
        )
        self.assertFalse(self._barrier_up())
        self.assertTrue(
            await asyncio.to_thread(self.server._arm_update_barrier_if_idle, 1),
        )
        self.assertTrue(self._barrier_up())
        with agent_state.STATE_LOCK:
            self.agent_server._update_installing = False
        self.server._update_when_idle_armed = 0

    async def test_cmd_run_refuses_under_barrier_without_state_or_thread(self) -> None:
        # No installer involved: the barrier set the way the daemon
        # sets it is enough for ``_cmd_run`` to refuse with the
        # status/error pair and register nothing (a worker thread is
        # only ever created together with the tab's state).
        reader, writer = await self._client()
        await self._wait_for_event(reader, "update_available")
        self.server._set_update_barrier(True)
        try:
            await self._submit_and_expect_refusal(reader, writer)
        finally:
            self.server._set_update_barrier(False)
        await self._submit_and_expect_admission(reader, writer)

    async def test_arming_and_admission_never_overlap(self) -> None:
        # Stress the atomicity: an arming attempt races a submit many
        # times.  Whatever the interleaving, a run must never be found
        # alive under a raised barrier — either the submit saw the
        # barrier (refused) or the poller saw the live thread (deferred).
        violations = 0
        try:
            for i in range(25):
                with agent_state.STATE_LOCK:
                    self.agent_server._update_installing = False
                self.server._update_when_idle_armed = 1
                self._clear_tab()
                outcome = await self._race_arm_and_submit(f"race {i}")
                self.assertIsInstance(outcome["armed"], bool)
                if outcome["live_under_barrier"]:
                    violations += 1
                await self._wait_tab_idle()
        finally:
            with agent_state.STATE_LOCK:
                self.agent_server._update_installing = False
            self.server._update_when_idle_armed = 0
        self.assertEqual(violations, 0)

    async def _race_arm_and_submit(self, prompt: str) -> dict[str, Any]:
        """Start an arming attempt and a submit together; return both outcomes.

        Bounded throughout: the start barrier times out, the joins are
        off-loop with a deadline, and the barrier is aborted on the way
        out so a contestant whose partner never started cannot wait
        forever.  A contestant's exception is re-raised here.
        """
        start = threading.Barrier(2, timeout=5)
        outcome: dict[str, Any] = {}
        errors: list[BaseException] = []

        def arm() -> None:
            start.wait()
            outcome["armed"] = self.server._arm_update_barrier_if_idle(1)

        def submit() -> None:
            start.wait()
            self.agent_server._cmd_run(self._run_cmd(prompt))
            with agent_state.STATE_LOCK:
                st = agent_state.find_by_tab(TAB)
                outcome["live_under_barrier"] = (
                    st is not None
                    and st.task_thread is not None
                    and bool(self.agent_server._update_installing)
                )

        threads = [
            threading.Thread(target=_capture_errors, args=(step, errors), daemon=True)
            for step in (arm, submit)
        ]
        try:
            for thread in threads:
                thread.start()
            for thread in threads:
                await asyncio.to_thread(thread.join, 10)
                self.assertFalse(thread.is_alive(), "a contestant is stuck")
        finally:
            start.abort()
        if errors:
            raise errors[0]
        return outcome

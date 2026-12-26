# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the live session monitor never shows a torn usage triple.

Round-4 fix.  ``AgentServer._overlay_live_metrics`` (the live-metrics
overlay of the history/session monitor) read ``total_tokens_used``,
``budget_used`` and ``total_steps`` as three separate property reads on
a running ``RelentlessAgent``.  Each such property read sums the
agent's append-only usage ledger afresh, so a concurrent attribution
(a sub-agent bank, a server-thread abandoned-subagent reclaim) landing
between two of the reads made the monitor display an impossible mix —
for example the old cost with the new tokens and steps.

The fix routes the overlay through :func:`task_runner._subtask_metrics`
(one coherent ``usage_snapshot()`` call on ledger-bearing agents, the
same per-attribute fallback as before on plain agent-shaped objects).

Real ``AgentServer``, a real ``ChatSorcarAgent`` with the real
usage ledger, and a real writer thread performing the production
single-record attribution; no mocks.  Every attribution writes the
fixed ratio 100 tokens : 0.5 USD : 1 step, so ANY coherent prefix of
the ledger satisfies ``tokens == steps * 100`` and
``cost == steps * 0.5`` exactly (0.5 sums without rounding error) —
a torn read is the only way to break the invariant.

A free-running writer usually finished in its first timeslice under the
GIL, so racing reads against it almost never overlapped an attribution.
The reader is instead held (:class:`~kiss.tests.server.pause.Pause`)
inside the overlay at the entry of ``live_usage_snapshot`` while one
attribution lands; the overlay must report the post-attribution totals,
which it misses if any part of the triple is read before that call.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.core.kiss_agent import KISSAgent
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.server.pause import Pause, on_thread

_WRITES = 4000
"""Attributions the writer thread performs (bounds the ledger sums)."""


class TestMonitorUsageSnapshot:
    """``_overlay_live_metrics`` reads one coherent usage snapshot."""

    def setup_method(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved = (th._DB_PATH, th._KISS_DIR)
        kiss_dir = Path(self.tmpdir) / ".kiss"
        kiss_dir.mkdir(parents=True, exist_ok=True)
        th._KISS_DIR = kiss_dir
        th._DB_PATH = kiss_dir / "history.db"

    def teardown_method(self) -> None:
        agent_state.agent_states.clear()
        th._close_thread_db()
        th._DB_PATH, th._KISS_DIR = self.saved
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_overlay_never_tears_across_concurrent_attribution(self) -> None:
        server = AgentServer()
        agent = ChatSorcarAgent("monitor snapshot agent")
        agent_state.register(agent_state.AgentState(
            "7", agent=agent, tab_id="tab-snap", server_owned=True,
        ))

        def overlay_once() -> dict[str, Any]:
            """Perform one overlay read and assert the coherence invariant."""
            session: dict[str, Any] = {"tokens": 0, "cost": 0.0, "steps": 0}
            server._overlay_live_metrics(session, "7")
            steps = session["steps"]
            assert session["tokens"] == steps * 100, f"torn read: {session!r}"
            assert session["cost"] == steps * 0.5, f"torn read: {session!r}"
            return session

        half = _WRITES // 2
        for _ in range(half):
            agent._attribute_usage(0.5, 100, 1)
        results: list[dict[str, Any]] = []

        def read() -> None:
            """Overlay once on the reader thread and keep the session."""
            results.append(overlay_once())

        reader = threading.Thread(target=read, daemon=True)
        # The reader is held inside the overlay at the entry of the one
        # snapshot call while an attribution lands: any part of the
        # triple read before that call would miss it and tear.
        with Pause(
            RelentlessAgent.live_usage_snapshot.__code__, partial(on_thread, reader),
        ) as held:
            reader.start()
            try:
                assert held.paused.wait(timeout=30), "the overlay never took its snapshot"
                agent._attribute_usage(0.5, 100, 1)
            finally:
                held.release()
                reader.join(timeout=30)
        assert not reader.is_alive(), "the overlay stalled"
        assert [r["steps"] for r in results] == [half + 1], "the attribution was missed"
        for _ in range(_WRITES - half - 1):
            agent._attribute_usage(0.5, 100, 1)

        # The final, quiescent overlay reports the full ledger.
        session = overlay_once()
        assert session["tokens"] == _WRITES * 100
        assert session["cost"] == _WRITES * 0.5
        assert session["steps"] == _WRITES


class TestRunningRowIncludesExecutorSpend:
    """The History row of a running task shows banked PLUS in-flight spend.

    ``usage_snapshot()`` on a ``RelentlessAgent`` covers only the banked
    ledger (previous sessions, folded sub-tasks); the session in flight
    lives on ``_current_executor`` until it is banked at session end.
    The overlay used to add that executor's steps but not its cost and
    tokens, so a task's row sat at the previous sessions' total (zero
    for a first session) while its chat header showed the live spend.
    """

    def setup_method(self) -> None:
        TestMonitorUsageSnapshot.setup_method(self)  # type: ignore[arg-type]

    def teardown_method(self) -> None:
        TestMonitorUsageSnapshot.teardown_method(self)  # type: ignore[arg-type]

    def test_overlay_adds_the_in_flight_executor(self) -> None:
        server = AgentServer()
        agent = ChatSorcarAgent("running row agent")
        agent._attribute_usage(0.5, 20, 1)  # banked by an earlier session
        executor = KISSAgent("session executor")
        executor._reset(
            "gpt-6-astra", True, 10, 100.0,
            {"api_key": "sk-test", "base_url": "http://127.0.0.1:9/v1"}, verbose=False,
        )
        executor._update_tokens_and_budget_from_response(SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=1_000, completion_tokens=100,
                prompt_tokens_details=None, completion_tokens_details=None,
            ),
        ))
        assert executor.budget_used == (1_000 * 10.0 + 100 * 50.0) / 1e6
        agent._current_executor = executor
        agent_state.register(agent_state.AgentState(
            "8", agent=agent, tab_id="tab-running-row", server_owned=True,
        ))

        session: dict[str, Any] = {"tokens": 0, "cost": 0.0, "steps": 0}
        server._overlay_live_metrics(session, "8")
        assert session["cost"] == 0.5 + 0.015
        assert session["tokens"] == 20 + 1_100
        assert session["steps"] == 1

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Startup-time recovery of orphan ``Agent Failed Abruptly`` rows.

Production failure signature (rows 2143, 2140, 2139, 2136 in the
shipped ``history.db``):

* ``result == "Agent Failed Abruptly"`` (the sentinel written by
  :func:`_add_task` at task-creation time), AND
* ``extra`` is the 5-key ``early_extra`` dict only — no ``tokens`` /
  ``cost`` / ``auto_commit_mode``, AND
* the ``events`` table has no terminal
  ``task_done`` / ``task_stopped`` / ``task_error`` event.

The combination means neither :func:`_save_task_result` nor
:func:`_save_task_extra` from ``_TaskRunnerMixin._run_task_inner``'s
cleanup ``finally`` ever ran.  That can happen if a ``BaseException``
subclass propagates out of the inner ``try`` (covered by
``test_agent_failed_abruptly.py`` and the outer ``except``), OR if
the host process is killed externally — SIGKILL, a hard daemon
restart, OOM — in which case no Python code runs at all.

Because no Python code runs in the external-kill variant, the only
viable fix is a startup-time recovery sweep:
:func:`_recover_orphaned_tasks` rewrites any surviving sentinel row
to a diagnostic message, and ``AgentServer.__init__`` invokes it on
every fresh server boot (with an empty active set, since at
construction time no task in THIS process is running yet).

The tests here exercise that boot-time wiring with a real
``AgentServer``.  The sweep-level protection tests (active-id set,
owner liveness, creation cut-off), which depend only on ``kiss.core``
and ``kiss.agents.sorcar``, live in
``kiss.tests.agents.sorcar.test_orphan_task_recovery`` together with
the row helpers imported below.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
from typing import Any
from unittest import TestCase

from kiss.agents.sorcar import persistence as _persistence
from kiss.server.json_printer import with_synthesized_events
from kiss.tests.agents.sorcar.test_orphan_task_recovery import (
    _disown,
    _insert_sentinel_row,
    _row_result,
    _set_timestamp,
)
from kiss.tests.server.conftest import redirect_persistence, restore_persistence
from kiss.tests.server.pause import Pause, any_call

KILLED = "Task terminated unexpectedly (process killed)"


def _row_usage(task_id: str) -> tuple[float, int, int]:
    """The ``(cost, tokens, steps)`` the row of *task_id* holds."""
    row = _persistence._get_db().execute(
        "SELECT cost, tokens, steps FROM task_history WHERE id = ?", (task_id,),
    ).fetchone()
    assert row is not None
    return row["cost"], row["tokens"], row["steps"]


def _killed_parent(chat: str) -> str:
    """A killed task of *chat* whose records show $1, 100 tokens and step 3; returns its id."""
    parent = _insert_sentinel_row("killed parent", chat_id=chat)
    _disown(parent)
    # A generation and the keep-alive ping of the same step, then the step's usage.
    for cost, tokens in ((0.75, 60), (0.25, 40)):
        _persistence._append_chat_event(
            {"type": "llm_call", "model": "m", "step": 3, "cost": cost, "input_tokens": tokens},
            task_id=parent,
        )
    _persistence._append_chat_event(
        {"type": "usage_info", "total_steps": 3, "total_tokens": 100, "cost_usd": 1.0,
         "text": "Steps: 3/100, Total tokens: 100, Budget: $1.0000/$5.00, "},
        task_id=parent,
    )
    return parent


def _finished_sub_agent(parent: str, chat: str, cost: float) -> None:
    """A finished sub-agent of *parent* that spent *cost*, 200 tokens and 2 steps."""
    task_id, _ = _persistence._add_task(
        "finished sub-agent", chat, {"subagent": {"parent_task_id": parent}},
    )
    _persistence._save_task_result("done", task_id=task_id)
    _persistence._save_task_extra(
        {"cost": cost, "tokens": 200, "steps": 2, "endTs": 1789130360000}, task_id=task_id,
    )


def _replay_end(task_id: str) -> dict[str, Any]:
    """The last event of the reopened chat of *task_id*."""
    session = _persistence._load_chat_events_by_task_id(task_id)
    assert session is not None
    stored = session["events"]
    assert isinstance(stored, list)
    return with_synthesized_events(stored, session)[-1]


def _make_server() -> Any:
    os.environ.setdefault("KISS_WORKDIR", "/tmp")
    from kiss.server.server import AgentServer

    server = AgentServer()
    thread = server._orphan_sweep_thread
    if thread is not None:
        thread.join(timeout=30)
        assert not thread.is_alive(), "orphan sweep did not finish"
    return server


class TestOrphanTaskRecovery(TestCase):
    """Verify the startup sweep replaces stale sentinels.

    Every test boots against a private database, so a row one test
    leaves for a later sweep never reaches another test's counts.
    """

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="kiss_orphan_boot_")
        self.saved = redirect_persistence(self.tmp)

    def tearDown(self) -> None:
        restore_persistence(self.saved)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_sweep_idempotent_on_repeat_boot(self) -> None:
        """Booting the server twice must not corrupt the recovered
        text — the second sweep sees no rows still carrying the
        sentinel and is a no-op.
        """
        orphan_id = _insert_sentinel_row(
            "double-boot orphan",
            chat_id="recovery-test-chat-2",
        )
        _disown(orphan_id)  # a row of a prior, DEAD daemon (see :func:`_disown`)
        _make_server()
        assert _row_result(orphan_id) == KILLED
        _make_server()
        assert _row_result(orphan_id) == KILLED, (
            "second sweep must not modify already-recovered rows"
        )

    def test_sweep_preserves_non_sentinel_rows(self) -> None:
        """Rows with a real (non-sentinel) result — including
        explicit "Task stopped by user", "Task failed: ...",
        and completed task summaries — must NOT be touched.
        """
        ok_id, _ = _persistence._add_task(
            "completed task",
            chat_id="recovery-test-chat-3",
            extra={"model": "m", "work_dir": "/tmp", "version": "test",
                   "is_parallel": False, "is_worktree": False},
        )
        _persistence._save_task_result(
            "Task completed successfully", task_id=ok_id,
        )
        stopped_id, _ = _persistence._add_task(
            "user-stopped task",
            chat_id="recovery-test-chat-3",
            extra={"model": "m", "work_dir": "/tmp", "version": "test",
                   "is_parallel": False, "is_worktree": False},
        )
        _persistence._save_task_result(
            "Task stopped by user", task_id=stopped_id,
        )

        _make_server()

        assert _row_result(ok_id) == "Task completed successfully"
        assert _row_result(stopped_id) == "Task stopped by user"

    def test_sweep_with_no_orphans_returns_zero(self) -> None:
        """Boot-time call when the table has no sentinel rows must
        be a no-op (rowcount 0) and not raise.
        """
        _make_server()
        n = _persistence._recover_orphaned_tasks(set())
        assert n == 0, f"expected zero updates, got {n}"

    def test_background_sweep_never_clobbers_task_started_after_boot(
        self,
    ) -> None:
        """End-to-end variant of the sweep-vs-new-task race.

        The background sweep is held before its SQL read while a task
        starts right after boot, exactly what ``ChatSorcarAgent.run``
        does.  The fresh row is disowned, so only the boot-time cut-off
        protects it: it must survive with its sentinel intact so the
        worker's cleanup ``finally`` (or the shutdown helper's
        pre-emptive persist) can write the truthful result, while an
        older disowned control row is recovered by the same sweep.
        """
        os.environ.setdefault("KISS_WORKDIR", "/tmp")
        from kiss.server.server import AgentServer

        stale_id = _insert_sentinel_row("task of a dead daemon", chat_id="recovery-test-chat-7")
        _disown(stale_id)
        _set_timestamp(stale_id, time.time() - 600)
        with Pause(_persistence._recover_orphaned_tasks.__code__, any_call) as held:
            server = AgentServer()
            assert held.paused.wait(10), "the boot sweep never started"
            fresh_id = _insert_sentinel_row(
                "task racing the boot sweep",
                chat_id="recovery-test-chat-7",
            )
            _disown(fresh_id)
            _set_timestamp(fresh_id, time.time() + 600)  # strictly after boot
        thread = server._orphan_sweep_thread
        assert thread is not None
        thread.join(timeout=30)
        assert not thread.is_alive(), "orphan sweep did not finish"
        assert not held.expired
        assert _row_result(stale_id) == KILLED
        assert _row_result(fresh_id) == "Agent Failed Abruptly", (
            "regression: the background boot sweep rewrote a task row "
            "created after server construction"
        )

    def test_concurrent_boot_does_not_corrupt(self) -> None:
        """Two ``AgentServer`` constructions on different threads
        must both complete without raising; the orphan row ends up
        with the recovered text exactly once.
        """
        orphan_id = _insert_sentinel_row(
            "concurrent-boot orphan",
            chat_id="recovery-test-chat-5",
        )
        # The row stands in for a task abandoned by a prior, DEAD
        # daemon — the only kind a boot sweep may rewrite — so its
        # live pytest owner token has to go (see :func:`_disown`).
        _disown(orphan_id)

        errors: list[BaseException] = []

        def boot() -> None:
            try:
                _make_server()
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=boot) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20)
            assert not t.is_alive(), "boot thread did not finish"
        assert not errors, f"concurrent boot raised: {errors!r}"
        assert _row_result(orphan_id) != "Agent Failed Abruptly"

    def test_boot_sweep_raises_a_killed_parents_tokens_and_steps_with_its_cost(self) -> None:
        """A parent killed with sub-agents running misses their spend in every column.

        Its row is recovered from its last usage event ($1, 100 tokens, 3
        steps).  The sweep raises its cost, tokens and steps, each on its
        own, to its own records plus its sub-task rows: a finished
        sub-agent, one killed with it (floored first: its steps are the
        highest step its calls reached, its tokens stay above its records')
        and a remote sub-agent's record.  The reopened chat ends on the
        row's totals.
        """
        chat = "recovery-test-chat-8"
        parent = _killed_parent(chat)
        _finished_sub_agent(parent, chat, cost=2.0)
        dead, _ = _persistence._add_task(
            "killed sub-agent", chat, {"subagent": {"parent_task_id": parent}, "tokens": 500},
        )
        _disown(dead)
        _persistence._append_chat_event(
            {"type": "llm_call", "model": "m", "step": 3, "cost": 0.25, "input_tokens": 30},
            task_id=dead,
        )
        _persistence._record_remote_subtask(f"remote-of-{parent}", parent, "box", "m", 0.5, 50, 5)

        _make_server()

        assert _row_usage(parent) == (3.75, 850, 13)
        assert _row_usage(dead) == (0.25, 500, 3)
        assert _replay_end(parent) == _persistence.usage_totals_event(parent, 850, 3.75, 13)

    def test_boot_sweep_shows_the_tokens_and_steps_a_free_sub_agent_added(self) -> None:
        """A sub-agent that cost nothing (a subscription CLI model) raises tokens and steps alone.

        The killed parent's cost stays as it was; the reopened chat still
        ends on the row's totals.
        """
        chat = "recovery-test-chat-9"
        parent = _killed_parent(chat)
        _finished_sub_agent(parent, chat, cost=0.0)

        _make_server()

        assert _row_usage(parent) == (1.0, 300, 5)
        assert _replay_end(parent) == _persistence.usage_totals_event(parent, 300, 1.0, 5)

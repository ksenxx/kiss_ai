# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for parallel ChatSorcarAgent sub-agents with shared chat_id.

Verifies that sub-agents sharing a parent's chat_id correctly
accumulate tasks and results in the same chat session history.  Uses a
real HTTP server (no mocks/patches) that returns ``finish`` tool-call
responses in the OpenAI chat-completion format.

Includes both sequential and concurrent (``ThreadPoolExecutor``) tests.
The persistence module uses per-thread SQLite connections with a
read-write lock, making concurrent access safe.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.persistence import (
    _add_task,
    _allocate_chat_id,
    _load_chat_context,
    _save_task_result,
)
from kiss.tests.agents.sorcar.conftest import TempDbTestBase
from kiss.tests.server.parallel_agent_harness import StandInModelServer, finish_response

# Each worker of a concurrent scenario waits here until all have started, so their
# reads and writes overlap; a worker that never comes breaks the barrier, not the test run.
_BARRIER_SECONDS = 30


def _retry_on_busy[T](op: Callable[[], T], attempts: int = 8) -> T:
    """Retry ``op`` on transient SQLite "database is locked" errors.

    The persistence layer uses WAL + a 5s ``busy_timeout``, but under
    aggressive thread-pool contention with many short-lived writes
    SQLite still occasionally returns ``SQLITE_BUSY`` because the WAL
    writer holds the file lock while committing.  The concurrency
    invariants the tests verify are unaffected by retrying these
    transient errors at the call site.
    """
    last: Exception | None = None
    for i in range(attempts):
        try:
            return op()
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower():
                raise
            last = exc
            time.sleep(0.05 * (i + 1))
    assert last is not None
    raise last


@pytest.fixture
def model_config() -> Iterator[dict[str, Any]]:
    """The ``model_config`` of a local model server that answers every request with ``finish``."""
    server = StandInModelServer(_finish)
    try:
        yield server.model_config
    finally:
        server.stop()


def _finish(request: dict[str, Any]) -> dict[str, Any]:
    """Answer any chat-completions *request* with a ``finish`` tool call."""
    return finish_response()


class TestSequentialSharedChatId(TempDbTestBase):
    """Multiple sequential ChatSorcarAgents with the same chat_id share history."""

    def test_sequential_agents_accumulate_in_same_chat(
        self, model_config: dict[str, Any]
    ) -> None:
        """Three agents run sequentially with the same chat_id.

        All three tasks should appear under one chat session.
        """
        agent1 = ChatSorcarAgent("seq-1")
        agent1.run(
            prompt_template="task alpha",
            model_name="gpt-4o-mini",
            model_config=model_config,
            work_dir=self.tmpdir,
        )
        chat_id = agent1.chat_id
        assert chat_id, "agent1 should have received a chat_id"

        agent2 = ChatSorcarAgent("seq-2")
        agent2.resume_chat_by_id(chat_id)
        agent2.run(
            prompt_template="task bravo",
            model_name="gpt-4o-mini",
            model_config=model_config,
            work_dir=self.tmpdir,
        )
        assert agent2.chat_id == chat_id

        agent3 = ChatSorcarAgent("seq-3")
        agent3.resume_chat_by_id(chat_id)
        agent3.run(
            prompt_template="task charlie",
            model_name="gpt-4o-mini",
            model_config=model_config,
            work_dir=self.tmpdir,
        )
        assert agent3.chat_id == chat_id

        context = _load_chat_context(chat_id)
        assert len(context) == 3
        tasks = [e["task"] for e in context]
        assert tasks == ["task alpha", "task bravo", "task charlie"]

        for entry in context:
            assert entry["result"] == "<p>done</p>"


class TestParallelFlowSimulation(TempDbTestBase):
    """Simulate the run_parallel flow: parent + sequential sub-agents.

    A ``run_parallel`` child is a ``ChatSorcarAgent`` sub-task that
    shares the parent's chat_id.  Here we simulate that flow
    sequentially to verify chat_id propagation without SQLite
    concurrency issues.
    """

    def test_parent_then_sub_agents_share_chat_id(self, model_config: dict[str, Any]) -> None:
        """Parent runs, then sub-agents with same chat_id accumulate in session.

        Replicates the run_parallel flow: parent establishes
        chat_id, sub-agents resume it.
        """
        parent = ChatSorcarAgent("parent")
        parent.run(
            prompt_template="parent task",
            model_name="gpt-4o-mini",
            model_config=model_config,
            work_dir=self.tmpdir,
        )
        chat_id = parent.chat_id
        assert chat_id

        context_before = _load_chat_context(chat_id)
        assert len(context_before) == 1
        assert context_before[0]["task"] == "parent task"

        sub_tasks = ["sub-task-one", "sub-task-two", "sub-task-three"]
        for task_name in sub_tasks:
            agent = ChatSorcarAgent(f"Parallel-{task_name[:40]}")
            agent.resume_chat_by_id(chat_id)
            agent.run(
                prompt_template=task_name,
                model_name="gpt-4o-mini",
                model_config=model_config,
                work_dir=self.tmpdir,
            )

        context_after = _load_chat_context(chat_id)
        assert len(context_after) == 4
        recorded_tasks = {e["task"] for e in context_after}
        assert "parent task" in recorded_tasks
        for st in sub_tasks:
            assert st in recorded_tasks

    def test_no_parent_chat_id_means_separate_sessions(
        self, model_config: dict[str, Any]
    ) -> None:
        """Without a shared chat_id, each agent starts its own session."""
        task_names = ["independent-a", "independent-b"]

        agents = []
        for task in task_names:
            agent = ChatSorcarAgent(f"ind-{task}")
            agent.run(
                prompt_template=task,
                model_name="gpt-4o-mini",
                model_config=model_config,
                work_dir=self.tmpdir,
            )
            agents.append(agent)

        chat_ids = {a.chat_id for a in agents}
        assert len(chat_ids) == 2, (
            f"Expected 2 distinct chat_ids, got {len(chat_ids)}: {chat_ids}"
        )

    def test_sub_agent_sees_parent_context_in_prompt(self, model_config: dict[str, Any]) -> None:
        """Sub-agent's prompt includes parent's task/result from chat history."""
        parent = ChatSorcarAgent("parent")
        parent.run(
            prompt_template="initial setup task",
            model_name="gpt-4o-mini",
            model_config=model_config,
            work_dir=self.tmpdir,
        )
        chat_id = parent.chat_id

        sub = ChatSorcarAgent("sub")
        sub.resume_chat_by_id(chat_id)
        prompt = sub.build_chat_prompt("follow-up task")

        assert "initial setup task" in prompt
        assert "done" in prompt
        assert "follow-up task" in prompt


class TestChatContextVisibleToSubAgents(TempDbTestBase):
    """Sub-agents can see prior chat context when building their prompts."""

    def test_sub_agent_sees_prior_tasks_in_prompt(self) -> None:
        """A sub-agent with a shared chat_id sees prior tasks in build_chat_prompt."""
        chat_id = _allocate_chat_id()
        t1, chat_id = _add_task("first task", chat_id=chat_id)
        _save_task_result(result="first result", task_id=t1)
        t2, chat_id = _add_task("second task", chat_id=chat_id)
        _save_task_result(result="second result", task_id=t2)

        sub_agent = ChatSorcarAgent("sub")
        sub_agent.resume_chat_by_id(chat_id)

        prompt = sub_agent.build_chat_prompt("new task for sub-agent")
        assert "first task" in prompt
        assert "first result" in prompt
        assert "second task" in prompt
        assert "second result" in prompt
        assert "new task for sub-agent" in prompt

    def test_multiple_sub_agents_see_growing_context(self) -> None:
        """Each subsequent sub-agent sees all prior tasks in context."""
        chat_id = _allocate_chat_id()
        t1, chat_id = _add_task("task-a", chat_id=chat_id)
        _save_task_result(result="result-a", task_id=t1)

        sub1 = ChatSorcarAgent("sub1")
        sub1.resume_chat_by_id(chat_id)
        prompt1 = sub1.build_chat_prompt("sub-task-1")
        assert "task-a" in prompt1
        assert "result-a" in prompt1

        t2, chat_id = _add_task("task-b", chat_id=chat_id)
        _save_task_result(result="result-b", task_id=t2)

        sub2 = ChatSorcarAgent("sub2")
        sub2.resume_chat_by_id(chat_id)
        prompt2 = sub2.build_chat_prompt("sub-task-2")
        assert "task-a" in prompt2
        assert "task-b" in prompt2
        assert "result-a" in prompt2
        assert "result-b" in prompt2


# A worker stuck on the read/write lock would also hold the pool's shutdown: the thread
# method ends the whole pytest process after the deadline instead of hanging it.
@pytest.mark.timeout(300, method="thread")
class TestConcurrentThreadPoolExecutor(TempDbTestBase):
    """Concurrent sub-agents via ThreadPoolExecutor with shared chat_id.

    These tests verify that the persistence module's per-thread SQLite
    connections and read-write lock correctly handle concurrent reads
    and writes from multiple agent threads.
    """

    def test_concurrent_agents_accumulate_in_shared_chat(
        self, model_config: dict[str, Any]
    ) -> None:
        """Multiple agents run concurrently via ThreadPoolExecutor.

        All tasks must appear in the shared chat_id's history.
        """
        parent = ChatSorcarAgent("parent")
        parent.run(
            prompt_template="parent task",
            model_name="gpt-4o-mini",
            model_config=model_config,
            work_dir=self.tmpdir,
        )
        chat_id = parent.chat_id
        assert chat_id

        sub_tasks = [f"concurrent-task-{i}" for i in range(5)]
        start = threading.Barrier(len(sub_tasks), timeout=_BARRIER_SECONDS)

        def run_sub(task_name: str) -> str:
            start.wait()
            agent = ChatSorcarAgent(f"P-{task_name}")
            agent.resume_chat_by_id(chat_id)
            return agent.run(
                prompt_template=task_name,
                model_name="gpt-4o-mini",
                model_config=model_config,
                work_dir=self.tmpdir,
            )

        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(run_sub, sub_tasks))

        assert len(results) == 5

        context = _load_chat_context(chat_id)
        assert len(context) == 6
        recorded_tasks = {e["task"] for e in context}
        assert "parent task" in recorded_tasks
        for st in sub_tasks:
            assert st in recorded_tasks
        for entry in context:
            assert entry["result"] == "<p>done</p>"

    def test_concurrent_db_writes_no_errors(self) -> None:
        """Direct concurrent writes to the DB don't raise errors.

        Exercises the write lock under contention by adding tasks and
        saving results from multiple threads simultaneously.
        """
        chat_id = _allocate_chat_id()
        errors: list[str] = []
        start = threading.Barrier(10, timeout=_BARRIER_SECONDS)

        def writer(idx: int) -> None:
            try:
                start.wait()
                task_id, _ = _retry_on_busy(
                    lambda: _add_task(
                        f"concurrent-write-{idx}", chat_id=chat_id,
                    )
                )
                _retry_on_busy(
                    lambda: _save_task_result(
                        result=f"result-{idx}", task_id=task_id,
                    )
                )
            except Exception as exc:
                errors.append(f"writer-{idx}: {exc}")

        with ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(writer, range(10)))

        assert not errors, f"Concurrent write errors: {errors}"

        context = _load_chat_context(chat_id)
        assert len(context) == 10
        results = {e["result"] for e in context}
        assert results == {f"result-{i}" for i in range(10)}

    def test_concurrent_reads_while_writing(self) -> None:
        """Concurrent reads don't fail while writes are happening.

        Spawns writer and reader threads simultaneously to verify the
        read-write lock allows safe concurrent access.
        """
        chat_id = _allocate_chat_id()
        read_errors: list[str] = []
        write_errors: list[str] = []
        start = threading.Barrier(16, timeout=_BARRIER_SECONDS)
        task_added = threading.Event()
        task_seen = threading.Event()

        def writer(idx: int) -> None:
            try:
                start.wait()
                task_id, _ = _retry_on_busy(
                    lambda: _add_task(
                        f"rw-task-{idx}", chat_id=chat_id,
                    )
                )
                task_added.set()
                # No result is saved until a reader has seen a task: reads overlap the writes.
                assert task_seen.wait(_BARRIER_SECONDS), "no reader observed a written task"
                _retry_on_busy(
                    lambda: _save_task_result(
                        result=f"rw-result-{idx}", task_id=task_id,
                    )
                )
            except Exception as exc:
                write_errors.append(f"writer-{idx}: {exc}")

        def reader(idx: int) -> None:
            try:
                start.wait()
                assert task_added.wait(_BARRIER_SECONDS), "no writer added a task"
                ctx = _retry_on_busy(lambda: _load_chat_context(chat_id))
                assert ctx, "a read after a committed task saw an empty chat"
                for entry in ctx:
                    assert entry["task"] is not None
                task_seen.set()
            except Exception as exc:
                read_errors.append(f"reader-{idx}: {exc}")

        with ThreadPoolExecutor(max_workers=16) as pool:
            futures = []
            for i in range(8):
                futures.append(pool.submit(writer, i))
                futures.append(pool.submit(reader, i))
            for f in futures:
                f.result()

        assert not write_errors, f"Write errors: {write_errors}"
        assert not read_errors, f"Read errors: {read_errors}"
        assert task_seen.is_set()

        context = _load_chat_context(chat_id)
        assert len(context) == 8

    def test_concurrent_agents_with_random_sleep(self, model_config: dict[str, Any]) -> None:
        """Stress test: 8 concurrent agents released together.

        All agents start at once to maximize interleaved DB operations.
        """
        chat_id = _allocate_chat_id()
        t0, chat_id = _add_task("seed-task", chat_id=chat_id)
        _save_task_result(result="seed-result", task_id=t0)

        task_names = [f"stress-{i}" for i in range(8)]
        errors: list[str] = []
        start = threading.Barrier(len(task_names), timeout=_BARRIER_SECONDS)

        def run_agent(name: str) -> None:
            try:
                start.wait()
                agent = ChatSorcarAgent(f"S-{name}")
                agent.resume_chat_by_id(chat_id)
                agent.run(
                    prompt_template=name,
                    model_name="gpt-4o-mini",
                    model_config=model_config,
                    work_dir=self.tmpdir,
                )
            except Exception as exc:
                errors.append(f"{name}: {exc}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(run_agent, task_names))

        assert not errors, f"Agent errors: {errors}"

        context = _load_chat_context(chat_id)
        assert len(context) == 9
        recorded = {e["task"] for e in context}
        assert "seed-task" in recorded
        for tn in task_names:
            assert tn in recorded

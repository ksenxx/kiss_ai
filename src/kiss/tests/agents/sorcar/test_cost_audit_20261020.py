# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end tests for the October 20, 2026 cost audit.

- The ``Budget:`` usage line a relentless agent's model sees counts the
  task's whole spend (sub-agent spend folded mid-session included)
  against the task's cap, as the budget check does.
- A finished task's row keeps its exact cost, not a 6-decimal rounding.
- The commit-message model call is charged to the task it commits for.

The budget-line test runs a real parent task on a real local daemon
(``local_daemon`` of ``test_context_digests.py``: an isolated home and
``serve_local_daemon``).  Its model, a ``StandInModelServer`` whose
calls are priced through MODEL_INFO like any other, makes the parent
start one real sub-agent in each of its first two steps; each child's
model call reports a spend the usage line shows, the dispatch that
returns the child charges it to the parent, and the ``Budget:`` line is
read from the parent's next request.
The commit-message tests call the real fast model and skip without an
API key for it.  ``test_interrupted_retirement_still_charges_the_
finished_task`` needs no key: it retires a real pending worktree, its
commit-message call is answered by a loopback Anthropic endpoint and
priced through MODEL_INFO, and a Stop (the daemon's asynchronous
``KeyboardInterrupt``) lands on the retiring thread at the first
function it enters after that call is billed.  Not covered: the
``except`` around ``_add_late_task_usage`` in
``SorcarAgent._charge_last_task``, reached only when the SQLite write
itself fails.
"""

from __future__ import annotations

import functools
import json
import re
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.commit_message import (
    _ensure_task_metadata,
    generate_commit_message_from_diff,
)
from kiss.agents.sorcar.cron_agent import CHAT_TASK_HEADING
from kiss.agents.sorcar.persistence import _add_task, _get_db
from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.agents.sorcar.sorcar_agent import _agent_usage, _attribute_sub_usage
from kiss.core.models.model_info import calculate_cost, get_fast_model
from kiss.core.tool_interrupt import inject_async_exception
from kiss.server import sorcar
from kiss.tests.agents.sorcar.test_context_digests import local_daemon
from kiss.tests.conftest import skip_if_no_api_key_for_model
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    IsolatedKissHome,
    StandInModelServer,
    finish_response,
    join_task_threads,
    request_text,
    tool_call_response,
)

MAX_BUDGET = 10.0
PARENT_MARK = "PARENT-TASK"
#: Prompt tokens a child's model call reports: a spend the usage line shows.
CHILD_PROMPT_TOKENS = 2_000_000


class _ParentOfTwoChildren:
    """The stand-in model of a parent task and its sub-agents.

    The parent starts one sub-agent in each of its first two steps and
    finishes in its third.  A request whose current task (the text after
    the last chat task heading: a child's prompt carries the parent's
    task as chat history) lacks the parent marker is a child's, which
    finishes at once; that call reports ``CHILD_PROMPT_TOKENS``.
    """

    def __init__(self) -> None:
        self.parent_requests: list[dict[str, Any]] = []

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        current_task = request_text(request).rsplit(CHAT_TASK_HEADING, 1)[-1]
        if PARENT_MARK not in current_task:
            reply = finish_response("child done")
            reply["usage"] = {
                "prompt_tokens": CHILD_PROMPT_TOKENS, "completion_tokens": 5,
                "total_tokens": CHILD_PROMPT_TOKENS + 5,
            }
            return reply
        self.parent_requests.append(request)
        if len(self.parent_requests) > 2:
            return finish_response("parent done")
        child = f"KID-{len(self.parent_requests)} say done"
        return tool_call_response("run_agent", {"task": child, "timeout": "120"})


@pytest.fixture
def daemon(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[IsolatedKissHome, str]]:
    """A real local daemon on an isolated home: the home and the daemon's endpoint file."""
    with local_daemon(monkeypatch, "kiss-cost-audit-") as served:
        yield served


def _child_costs(home: IsolatedKissHome) -> list[float]:
    """The persisted cost of every sub-task of the one parent task."""
    with closing(sqlite3.connect(home.kiss_home / "history.db")) as db:
        rows = db.execute("SELECT id, parent_task_id, task, cost FROM task_history").fetchall()
    [parent] = [row[0] for row in rows if PARENT_MARK in str(row[2])]
    return [float(row[3]) for row in rows if row[1] == parent]


def test_budget_line_counts_sub_agent_spend_and_the_task_cap(
    daemon: tuple[IsolatedKissHome, str],
) -> None:
    """After a sub-agent returned mid-session, the parent's next usage line
    shows the task's cumulative spend against the task cap."""
    home, endpoint_file = daemon
    script = _ParentOfTwoChildren()
    model = StandInModelServer(script)
    try:
        result = sorcar.run(
            f"{PARENT_MARK} use two sub-agents for this",
            work_dir=str(home.repo), model=STANDIN_MODEL, model_config=model.model_config,
            max_budget=MAX_BUDGET, endpoint_file=endpoint_file, timeout=300,
        )
    finally:
        model.stop()
    assert result.success is True, result
    assert join_task_threads(30.0) == []  # the children's rows are final
    child, other_child = _child_costs(home)
    assert child == other_child > 0.01  # far above the parent's own calls
    # Each step's sub-agent is charged when it returns: the request right
    # after it already counts it.  The line shows four decimals.
    for call, children in ((1, 1), (2, 2)):
        prompt = json.dumps(script.parent_requests[call])
        spent, cap = map(float, re.findall(r"Budget: \$([\d.]+)/\$([\d.]+)", prompt)[-1])
        assert cap == MAX_BUDGET
        assert spent == pytest.approx(children * child, abs=0.001)
    assert 2 * child < result.cost < 2 * child + 0.001


def test_final_row_keeps_the_exact_cost() -> None:
    """A sub-micro-dollar spend is persisted as is, not rounded to zero."""
    extra: dict[str, Any] = {"cost": 0.0, "tokens": 0, "steps": 0}
    task_id, _ = _add_task("exact cost task", "", extra)
    agent = ChatSorcarAgent("exact-cost")
    exact = 1.234567891e-7
    _attribute_sub_usage(agent, exact, 3, 1)
    payload: dict[str, Any] = {"endTs": int(time.time() * 1000)}
    agent._save_final_usage(payload, task_id)
    assert payload["cost"] == exact
    row = _get_db().execute(
        "SELECT cost FROM task_history WHERE id = ?", (task_id,),
    ).fetchone()
    assert float(row[0]) == pytest.approx(exact, rel=1e-9)


def _skip_unless_fast_model_is_api_billed() -> None:
    """Skip when the fast model has no API key or is a subscription CLI model."""
    fast = get_fast_model()
    if fast.startswith(("cc/", "codex/")):
        pytest.skip(f"fast model {fast} may bill a subscription at $0")
    skip_if_no_api_key_for_model(fast)


@pytest.mark.live_api
def test_commit_message_call_is_charged_to_the_task() -> None:
    """The fast model's commit-message call adds its spend to *bill_to*."""
    _skip_unless_fast_model_is_api_billed()
    agent = RelentlessAgent("commit-billing")
    diff = "diff --git a/x.txt b/x.txt\n+hello\n"
    message = generate_commit_message_from_diff(diff, bill_to=agent)
    assert message
    budget, tokens, steps = _agent_usage(agent)
    assert budget > 0
    assert tokens > 0
    assert steps == 0


def _finished_row(cost: float) -> str:
    """Add a finished task row costing *cost*; return its id."""
    extra: dict[str, Any] = {
        "cost": cost, "tokens": 100, "steps": 2, "endTs": int(time.time() * 1000),
    }
    return _add_task("retired worktree task", "", extra)[0]


def _row_cost(task_id: str) -> float:
    """The persisted ``cost`` of *task_id*."""
    row = _get_db().execute("SELECT cost FROM task_history WHERE id = ?", (task_id,)).fetchone()
    return float(row[0])


@pytest.mark.live_api
@pytest.mark.parametrize("retire", ["new_chat", "retire_for_disposal"])
def test_retiring_a_pending_worktree_charges_the_finished_task(
    tmp_path: Path, retire: str,
) -> None:
    """A worktree left pending by a finished task is committed (with a
    model-written message) when the chat is cleared or the tab disposed;
    that call's spend is added to the finished task's row and transcript."""
    from kiss.agents.sorcar.persistence import _flush_chat_events, _load_chat_events_by_task_id
    from kiss.server.web_server import WebPrinter
    from kiss.tests.agents.sorcar.test_autocommit_notifications import _setup_worktree_agent
    from kiss.tests.server.pause import Pause

    _skip_unless_fast_model_is_api_billed()
    agent, _repo, wt_dir = _setup_worktree_agent(tmp_path, f"retire-{retire.replace('_', '-')}")
    printer = WebPrinter()
    agent.printer = printer
    events: list[dict[str, Any]] = []

    def observe(frame: dict[str, Any]) -> bool:
        if frame["self"] is printer:
            events.append(dict(frame["event"]))
        return False

    task_id = _finished_row(0.5)
    agent._last_task_id = task_id
    (wt_dir / "work.txt").write_text("unmerged work\n")
    before = _agent_usage(agent)[0]

    with Pause(WebPrinter.broadcast.__code__, observe):
        getattr(agent, retire)()

    # Charged straight to the finished row it was made for (side_call_binding),
    # not to the agent's ledger, which no later save of that row reads.
    spent = _row_cost(task_id) - 0.5
    assert spent > 0
    assert _agent_usage(agent)[0] == pytest.approx(before)
    _flush_chat_events(task_id)
    session = _load_chat_events_by_task_id(task_id)
    assert session is not None
    usage = [e for e in session["events"] if e.get("type") == "usage_info"]  # type: ignore[attr-defined]
    assert usage[-1]["cost_usd"] == pytest.approx(0.5 + spent)
    assert {"type": "tasks_updated"} in events


@pytest.mark.live_api
def test_retiring_without_a_task_row_changes_nothing(tmp_path: Path) -> None:
    """An agent that never saved a row keeps the spend on its counters only."""
    from kiss.tests.agents.sorcar.test_autocommit_notifications import _setup_worktree_agent

    _skip_unless_fast_model_is_api_billed()
    agent, _repo, wt_dir = _setup_worktree_agent(tmp_path, "retire-no-row")
    (wt_dir / "work.txt").write_text("unmerged work\n")
    agent.new_chat()
    assert _agent_usage(agent)[0] > 0


@pytest.mark.live_api
def test_retiring_for_a_running_task_leaves_its_row_to_the_final_save(tmp_path: Path) -> None:
    """A row without an end time is still running: its own final save
    reads the live counters, so the row is not charged here."""
    from kiss.tests.agents.sorcar.test_autocommit_notifications import _setup_worktree_agent

    _skip_unless_fast_model_is_api_billed()
    agent, _repo, wt_dir = _setup_worktree_agent(tmp_path, "retire-running")
    task_id = _add_task("running task", "", {"cost": 0.5, "tokens": 100, "steps": 2})[0]
    agent._last_task_id = task_id
    (wt_dir / "work.txt").write_text("unmerged work\n")
    agent.retire_for_disposal()
    assert _agent_usage(agent)[0] > 0
    assert _row_cost(task_id) == pytest.approx(0.5)


def _stop_once(stopped: threading.Event, _frame_locals: dict[str, Any]) -> bool:
    """Land one Stop on the entering thread, as the daemon's watchdog does; never hold it.

    A *matching* of ``Pause``, bound with ``partial``.
    """
    if not stopped.is_set():
        stopped.set()
        inject_async_exception(threading.get_ident(), KeyboardInterrupt)
    return False


def test_interrupted_retirement_still_charges_the_finished_task(tmp_path: Path) -> None:
    """Spend billed before a Stop interrupts the retirement reaches the row.

    The Stop lands as the retirement enters ``_ensure_task_metadata``:
    the commit-message call has returned and is billed, the commit is
    not made yet.
    """
    from kiss.tests.agents.sorcar.conftest import git
    from kiss.tests.agents.sorcar.test_autocommit_notifications import (
        _commit_model_replying,
        _setup_worktree_agent,
    )
    from kiss.tests.server.pause import Pause

    agent, _repo, wt_dir = _setup_worktree_agent(tmp_path, "retire-interrupted")
    task_id = _finished_row(0.5)
    agent._last_task_id = task_id
    (wt_dir / "work.txt").write_text("unmerged work\n")
    stopped = threading.Event()
    with _commit_model_replying("fix: keep the unmerged work") as server:
        fast = get_fast_model()
        with (
            Pause(_ensure_task_metadata.__code__, functools.partial(_stop_once, stopped)),
            pytest.raises(KeyboardInterrupt),
        ):
            agent._retire_after_task_saved()
    assert stopped.is_set()
    assert [request["model"] for request in server.requests] == [fast]
    billed = calculate_cost(fast, 3, 4)  # the endpoint's one turn: 3 tokens in, 4 out
    assert billed > 0
    assert _row_cost(task_id) == pytest.approx(0.5 + billed)
    # The Stop cut the retirement before its commit: the work is still pending.
    assert (wt_dir / "work.txt").read_text() == "unmerged work\n"
    assert "work.txt" in git(wt_dir, "status", "--porcelain")

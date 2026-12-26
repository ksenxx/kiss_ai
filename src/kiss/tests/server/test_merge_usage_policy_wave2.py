# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The merge agent's spend follows the daemon's one late-spend policy.

``_MergeFlowMixin._persist_merge_agent_usage`` charged the merge agent's
spend to the merged task's own row only.  It now goes through
``charge_side_channel_usage`` like every other late spend: a finished
row and its finished ancestors get it, a running ancestor banks it on
its live agent, and the merge tab gets the new totals stamped with the
task's id.
"""

from __future__ import annotations

import contextlib
import time
from functools import partial
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.persistence import _add_task, _get_db
from kiss.agents.sorcar.sorcar_agent import _agent_usage, _attribute_sub_usage
from kiss.server import agent_state, task_update
from kiss.server.agent_state import AgentState
from kiss.server.merge_flow import _MergeFlowMixin
from kiss.tests.server.parallel_agent_harness import CapturePrinter
from kiss.tests.server.pause import Pause

pytestmark = pytest.mark.usefixtures("clean_registry")


class CapturingMergeFlow(_MergeFlowMixin):
    """The merge-flow mixin with the printer its usage method uses (shared by the merge suites)."""

    def __init__(self) -> None:
        self.capture = CapturePrinter()
        self.printer = self.capture


def _task(finished: bool, parent: str = "") -> str:
    """Add a task row costing $0.50 / 100 tokens / 3 steps; return its id."""
    extra: dict[str, Any] = {"tokens": 100, "cost": 0.5, "steps": 3}
    if finished:
        extra["endTs"] = int(time.time() * 1000)
    if parent:
        extra["parent_task_id"] = parent
    task_id, _ = _add_task("merged task", "", extra)
    return task_id


def _row(task_id: str) -> tuple[int, float, int]:
    """The persisted ``(tokens, cost, steps)`` of *task_id*."""
    row = _get_db().execute(
        "SELECT tokens, cost, steps FROM task_history WHERE id = ?", (task_id,),
    ).fetchone()
    return int(row[0]), float(row[1]), int(row[2])


def _merged_agent(task_id: str) -> tuple[ChatSorcarAgent, tuple[float, int, int]]:
    """An agent of *task_id* whose merge agent spent $0.25 / 40 tokens / 2 steps."""
    agent = ChatSorcarAgent("merged")
    agent._last_task_id = task_id
    before = _agent_usage(agent)
    _attribute_sub_usage(agent, 0.25, 40, 2)
    return agent, before


def _merge_tab(agent: ChatSorcarAgent, task_id: str) -> None:
    """Register *agent* as the agent of the tab ``merge-tab``, as a Merge finds it."""
    agent_state.register(AgentState(task_id, agent=agent, tab_id="merge-tab", server_owned=True))


def test_finished_ancestors_get_the_merge_spend() -> None:
    parent = _task(finished=True)
    child = _task(finished=True, parent=parent)
    agent, before = _merged_agent(child)
    _merge_tab(agent, child)
    flow = CapturingMergeFlow()

    flow._persist_merge_agent_usage(agent, before, "merge-tab")

    assert _row(child) == (140, 0.75, 5)
    assert _row(parent) == (140, 0.75, 5)
    by_task = {e["taskId"]: e for e in flow.capture.events_of_type("usage_info")}
    assert by_task[child]["tabId"] == "merge-tab"
    assert by_task[child]["total_tokens"] == 140
    # The ancestor's totals go to the tabs watching it, not the merge tab.
    assert by_task[parent]["tabId"] != "merge-tab"
    assert flow.capture.events_of_type("tasks_updated")


def test_a_running_ancestor_banks_the_merge_spend() -> None:
    parent = _task(finished=False)
    child = _task(finished=True, parent=parent)
    parent_agent = ChatSorcarAgent("parent")
    agent_state.register(AgentState(parent, agent=parent_agent, is_task_active=True))
    agent, before = _merged_agent(child)

    CapturingMergeFlow()._persist_merge_agent_usage(agent, before, "merge-tab")

    assert _row(child) == (140, 0.75, 5)
    assert _row(parent) == (100, 0.5, 3)
    assert _agent_usage(parent_agent) == (0.25, 40, 2)


def _close(state: AgentState, _frame_locals: dict[str, Any]) -> bool:
    """The user closes the tab of *state* as the merge's spend is about to be charged."""
    with agent_state.STATE_LOCK:
        state.frontend_closed = True
    return False


@pytest.mark.parametrize("tab", ["same", "rebound", "closed", "closed as charged"])
def test_the_merge_tab_gets_the_totals_after_its_subscription_lapsed(tab: str) -> None:
    """A Merge pressed minutes after its task ended still updates its tab's status row.

    The task's viewers are retired a few minutes after it ends, and a
    printer that manages subscriptions sent the new totals to none of
    them: the tab that pressed Merge kept the old cost.  A tab that
    runs another agent by then is not sent the old task's totals, nor
    one the user closed while the merge ran (its state is kept until
    the merge ends).
    """
    child = _task(finished=True)
    agent, before = _merged_agent(child)
    _merge_tab(ChatSorcarAgent("newer") if tab == "rebound" else agent, child)
    state = agent_state.find_by_tab("merge-tab")
    assert state is not None
    state.frontend_closed = tab == "closed"
    flow = CapturingMergeFlow()
    flow.capture.subscribe_tab(child, "merge-tab")
    flow.capture.cleanup_task(child, 0)  # the viewers' linger is over

    closing = (
        Pause(task_update.charge_side_channel_usage.__code__, partial(_close, state))
        if tab == "closed as charged" else contextlib.nullcontext()
    )
    with closing:
        flow._persist_merge_agent_usage(agent, before, "merge-tab")

    assert _row(child) == (140, 0.75, 5)
    sent = [(e["tabId"], e["total_tokens"]) for e in flow.capture.events_of_type("usage_info")]
    assert sent == ([("merge-tab", 140)] if tab == "same" else [])

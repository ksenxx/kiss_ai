# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Review fixes #5 and #8: the final history save describes THIS run only.

``ChatSorcarAgent.run`` persists a run twice: an early row from the
resolved kwargs and a final ``UPDATE`` from its ``finally``.

* **#5** When setup fails BEFORE ``super().run`` (a broken printer hook)
  the agent's ``_launch_model_name`` / ``model_name``, ``_is_parallel``,
  ``total_tokens_used``, ``budget_used`` and ``total_steps`` still hold
  the PREVIOUS run's values on a reused agent, and the final save
  copied them into the new, never-run task's row: another task's
  model, parallel mode, tokens and cost were charged to it.
* **#8** The standalone final save persisted ``tokens`` and ``cost`` but
  not ``steps`` although the schema has the column and the server-owned
  completion path fills it.

Real SQLite history in an isolated ``KISS_HOME``; the printer is the
real ``CapturePrinter`` (``JsonPrinter``) whose ``start_recording``
raises; the run whose bookkeeping is checked is a real
``ChatSorcarAgent`` run on the stand-in model server, and its row is
compared with the usage that run counted itself.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    CapturePrinter,
    IsolatedKissHome,
    StandInModelServer,
    finish_response,
)

_COLUMNS = (
    "model", "work_dir", "is_parallel", "tokens", "cost",
    "steps", "max_budget",
)


def _finish_at_once(_request: dict[str, Any]) -> dict[str, Any]:
    """The stand-in model's answer to every request: ``finish``."""
    return finish_response("done")


@pytest.fixture
def model_config() -> Iterator[dict[str, Any]]:
    """The model configuration of a stand-in model server that ends a run in one step."""
    server = StandInModelServer(_finish_at_once)
    try:
        yield server.model_config
    finally:
        server.stop()


class _RecorderDown(CapturePrinter):
    """A real server printer whose recording start fails."""

    def start_recording(self) -> None:
        raise RuntimeError("recording unavailable")


def _row(task_id: str) -> dict[str, Any]:
    db = persistence._get_db()
    with persistence._rw_lock.read_lock():
        row = db.execute(
            f"SELECT {', '.join(_COLUMNS)} FROM task_history WHERE id = ?",
            (task_id,),
        ).fetchone()
    assert row is not None
    return {col: row[col] for col in _COLUMNS}


def _run(
    agent: ChatSorcarAgent, model_config: dict[str, Any], work_dir: Path, max_budget: float,
) -> dict[str, Any]:
    """Run *agent* on the stand-in model; return the row its settings and usage call for."""
    result = agent.run(
        prompt_template="say done",
        model_name=STANDIN_MODEL,
        model_config=model_config,
        work_dir=str(work_dir),
        web_tools=False,
        is_parallel=False,
        max_budget=max_budget,
        verbose=False,
    )
    assert yaml.safe_load(result)["success"] is True, result
    assert agent.total_steps >= 1, "the run took no step"
    assert agent.total_tokens_used > 0 and agent.budget_used > 0, "the run counted no usage"
    return {
        "model": STANDIN_MODEL,
        "work_dir": str(work_dir.resolve()),
        "is_parallel": 0,
        "tokens": agent.total_tokens_used,
        "cost": pytest.approx(agent.budget_used),
        "steps": agent.total_steps,
        "max_budget": pytest.approx(max_budget),
    }


def test_standalone_run_persists_steps_with_tokens_and_cost(
    isolated_home: IsolatedKissHome, model_config: dict[str, Any],
) -> None:
    """#8: a completed standalone run records the steps, tokens and cost it counted."""
    agent = ChatSorcarAgent("audit0902-fix-steps")
    counted = _run(agent, model_config, isolated_home.repo, 2.5)
    assert _row(agent.last_task_id) == counted


@pytest.mark.parametrize("in_repo", [False, True], ids=["plain-dir", "repo"])
@pytest.mark.parametrize("reused", [False, True], ids=["fresh", "reused"])
def test_setup_failure_records_this_runs_settings_and_zero_usage(
    isolated_home: IsolatedKissHome, model_config: dict[str, Any], reused: bool, in_repo: bool,
) -> None:
    """#5: a run that dies before ``super().run`` persists its own model, mode
    and work_dir and no usage, on a never-run agent and on one that ran before."""
    plain = Path(tempfile.mkdtemp(prefix="audit0902-plain-", dir=isolated_home.tmpdir))
    repo = isolated_home.repo
    earlier_dir, work_dir = (plain, repo) if in_repo else (repo, plain)
    agent = ChatSorcarAgent("audit0902-fix-setup-failure")
    earlier_id, earlier = "", {}
    if reused:
        earlier = _run(agent, model_config, earlier_dir, 20.0)
        earlier_id = agent.last_task_id
        assert _row(earlier_id) == earlier
    with pytest.raises(RuntimeError, match="recording unavailable"):
        agent.run(
            prompt_template="never runs",
            model_name="gpt-5.6-sol",
            work_dir=str(work_dir),
            max_budget=1.5,
            printer=_RecorderDown(),
        )
    assert agent.last_task_id and agent.last_task_id != earlier_id
    assert _row(agent.last_task_id) == {
        "model": "gpt-5.6-sol",
        "work_dir": str(work_dir.resolve()),
        "is_parallel": 1,  # the default of this run, not the earlier run's mode
        "tokens": 0,
        "cost": 0.0,
        "steps": 0,
        "max_budget": pytest.approx(1.5),
    }
    if reused:
        assert _row(earlier_id) == earlier, "the earlier run's row was touched"

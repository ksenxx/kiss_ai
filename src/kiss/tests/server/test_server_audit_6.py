# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test of a fix of ``kiss.server`` audit round 6.

B2 fix: ``is_task_active`` is cleared in ``_run_task``'s own cleanup
(``_release_run_state``), not only in ``_run_task_inner``'s finally.  A
failure in the setup between the run's activation and that inner
try/finally used to leave the tab marked active for good.
"""

from __future__ import annotations

import threading
from functools import partial
from pathlib import Path
from typing import Any

from kiss.core.tool_interrupt import inject_async_exception
from kiss.server import agent_state
from kiss.server.task_runner import _TaskRunnerMixin
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve
from kiss.tests.server.conftest import make_capturing_server
from kiss.tests.server.pause import Pause


class _SetupFailedError(Exception):
    """The failure raised in the setup step right after the run's activation."""


def _fail_after_activation(tab_id: str, active: list[bool], _frame_locals: dict[str, Any]) -> bool:
    """Note the tab's ``is_task_active`` and fail the entering step: a *matching* of Pause."""
    if not active:
        state = agent_state.find_by_tab(tab_id)
        active.append(state is not None and state.is_task_active)
        inject_async_exception(threading.get_ident(), _SetupFailedError)
    return False


def test_is_task_active_false_after_a_setup_failure(tmp_path: Path) -> None:
    """A run failing between its activation and its loop ends inactive and failed."""
    server, events = make_capturing_server()
    tab_id = "snap-fail-tab"
    active: list[bool] = []
    with serve([finish_body("never asked")]) as (url, requests):
        cmd: dict[str, Any] = {
            "type": "run",
            "tabId": tab_id,
            "prompt": "test",
            "useWorktree": False,
            "model": MODEL,
            "modelConfig": {"base_url": url, "api_key": "local"},
            "workDir": str(tmp_path),
        }
        try:
            with Pause(
                _TaskRunnerMixin._broadcast_early_prompts.__code__,
                partial(_fail_after_activation, tab_id, active),
            ):
                server._run_task(cmd)
            assert active == [True], "the run never reached the step after its activation"
            state = agent_state.find_by_tab(tab_id)
            assert state is not None, "run never registered an agent state"
            assert state.is_task_active is False
            assert state.task_thread is None
            assert requests == [], "a setup failure asked the model"
            results = [e for e in events if e.get("type") == "result"]
            assert len(results) == 1 and results[0]["success"] is False
            assert "_SetupFailedError" in results[0]["text"]
            ends = [e for e in events if e.get("type") == "status" and e.get("tabId") == tab_id]
            assert ends and ends[-1]["running"] is False
        finally:
            agent_state.agent_states.clear()

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Outer ``BaseException`` path must broadcast a ``type: result`` event.

Symptom: the user runs a long task that completes meaningful work
(e.g. the agent finishes a ``finish(is_continue=True, success=False,
summary="...")`` paused continuation and persists a deliverable
file), but the chat page renders the task outcome as
``"(no result)"`` even though a real result summary was computed and
persisted in ``task_history``.

Reproduction: a ``BaseException`` that is NOT ``Exception`` and NOT
``KeyboardInterrupt`` (e.g. ``SystemExit``, ``GeneratorExit``,
``asyncio.CancelledError`` on 3.11+, or any custom ``BaseException``
subclass propagated from the streaming context manager) escapes
``tab.agent.run``.  The inner per-subtask ``try/except`` handlers in
:meth:`_TaskRunnerMixin._run_task_inner` match only
``KeyboardInterrupt`` and ``Exception``, so the unwind falls through
to the outer ``except BaseException as _outer_exc:`` block.  That
block now correctly recomputes ``result_summary`` and
``task_end_event`` (fixed by ``test_agent_failed_abruptly.py``), but
it never broadcasts a ``type: result`` event — only the cleanup
``finally`` broadcasts ``task_end_event`` (``task_stopped`` /
``task_error`` / ``task_interrupted``), which is NOT a ``result``
event.

Consequence: the chat page (``main.js:1939``) reads the result text
from a ``type: result`` event and falls back to ``"(no result)"``
when none was received, masking the real summary persisted in
``task_history.result``.

This test drives ``_run_task`` end-to-end with a stub agent that
raises a non-``Exception`` ``BaseException`` and asserts that the
broadcast captured includes a single unsuccessful ``type: result``
event naming the exception (NOT the literal ``"(no result)"``
fallback string and NOT empty).  The run names a custom model served
by a local stand-in endpoint, so the admission guard lets it reach the
raising agent without any provider credentials.
"""

from __future__ import annotations

import os
import queue
import threading
from typing import Any
from unittest import TestCase

from kiss.agents.sorcar import persistence as _persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.core.models import model_info
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.tests.server.conftest import make_capturing_server
from kiss.tests.server.parallel_agent_harness import (
    IsolatedKissHome,
    StandInModelServer,
    finish_response,
    restore_env,
)

MODEL = "outer-baseexception-local-model"


class _CustomBaseException(BaseException):
    """A ``BaseException`` subclass that is NOT ``Exception``.

    Mirrors ``SystemExit`` / ``asyncio.CancelledError`` (3.11+) /
    ``GeneratorExit`` semantics for the inner per-subtask handlers
    without aborting the test interpreter or the active asyncio loop.
    """


def _answer_finish(_request: dict[str, Any]) -> dict[str, Any]:
    """The stand-in endpoint's reply; the stub agent never calls it."""
    return finish_response()


def _drive_run_task_with_base_exception(
    exc_to_raise: BaseException,
    *,
    tab_id: str,
    work_dir: str,
) -> list[dict[str, Any]]:
    """Drive ``_run_task`` with a stub agent that raises *exc*; collect events.

    Returns the full ordered list of broadcasts captured by
    :func:`make_capturing_server` so the test can assert on the
    presence (or absence) of a ``type: result`` event for the outer-
    BaseException unwind.
    """
    server, events = make_capturing_server()

    agent = ChatSorcarAgent("Sorcar")
    state = AgentState(
        f"state-{tab_id}",
        agent=agent,
        tab_id=tab_id,
        server_owned=True,
        stop_event=threading.Event(),
    )
    state.user_answer_queue = queue.Queue()
    agent_state.register(state)

    def fake_run(**kwargs: Any) -> None:
        agent.total_tokens_used = 4242
        agent.budget_used = 0.1234
        agent.step_count = 17
        agent._chat_id = agent._chat_id or "test-chat-id"
        task_id, _ = _persistence._add_task(
            kwargs.get("prompt_template", ""),
            chat_id=agent._chat_id,
            extra={
                "model": kwargs.get("model_name", ""),
                "work_dir": kwargs.get("work_dir", ""),
                "version": "test",
                "is_parallel": bool(kwargs.get("is_parallel", False)),
                "is_worktree": bool(kwargs.get("use_worktree", False)),
            },
        )
        agent._last_task_id = task_id
        raise exc_to_raise

    agent.run = fake_run  # type: ignore[assignment]

    task_thread = threading.Thread(
        target=server._run_task,
        args=({
            "type": "run",
            "prompt": "reproduce-no-result-on-outer-baseexception",
            "model": MODEL,
            "tabId": tab_id,
            "workDir": work_dir,
            "isParallel": False,
            "useWorktree": False,
            "autoCommit": False,
            "_state_key": state.task_id,
        },),
        daemon=True,
    )
    state.task_thread = task_thread
    task_thread.start()
    task_thread.join(timeout=15)
    assert not task_thread.is_alive(), "task thread did not finish"
    return list(events)


def _only_result(events: list[dict[str, Any]], exc_name: str) -> dict[str, Any]:
    """The one ``type: result`` event of *events*: unsuccessful and naming *exc_name*."""
    result_events = [e for e in events if e.get("type") == "result"]
    assert len(result_events) == 1, (
        "the outer BaseException path must broadcast exactly one `type: result` "
        "event, or the chat page falls back to `(no result)` in main.js; "
        f"observed types: {[e.get('type') for e in events]!r}"
    )
    result = result_events[0]
    assert result.get("success") is False, result
    assert exc_name in result.get("text", ""), result
    return result


class TestOuterBaseExceptionEmitsResult(TestCase):
    """The outer-BaseException path must surface a ``type: result`` event."""

    def setUp(self) -> None:
        home = IsolatedKissHome("kiss-no-result-")
        self.addCleanup(home.cleanup)
        home.write_config()
        self._work_dir = str(home.repo)
        self.addCleanup(
            restore_env, "KISS_DISABLE_TASK_CLASSIFIER",
            os.environ.get("KISS_DISABLE_TASK_CLASSIFIER"),
        )
        os.environ["KISS_DISABLE_TASK_CLASSIFIER"] = "1"
        self.addCleanup(setattr, model_info, "USER_MY_MODELS_PATH", model_info.USER_MY_MODELS_PATH)
        model_info.USER_MY_MODELS_PATH = home.kiss_home / "MY_MODELS.json"
        endpoint = StandInModelServer(_answer_finish)
        self.addCleanup(endpoint.stop)
        assert model_info.save_custom_model(
            MODEL, endpoint=endpoint.url, api_key="kiss-test-key",
        ) is None
        self.addCleanup(model_info.delete_custom_model, MODEL)

    def tearDown(self) -> None:
        agent_state.agent_states.clear()

    def test_custom_baseexception_emits_result_event(self) -> None:
        """A non-``Exception`` ``BaseException`` must produce a result event.

        Before the fix the outer ``except BaseException`` block
        recomputes ``result_summary`` but never broadcasts
        ``type: result``, so the chat page displays
        ``"(no result)"`` instead of the recovered summary.
        """
        events = _drive_run_task_with_base_exception(
            _CustomBaseException("simulated async cancel"),
            tab_id="no-result-1",
            work_dir=self._work_dir,
        )
        _only_result(events, "_CustomBaseException")

    def test_system_exit_emits_result_event(self) -> None:
        """``SystemExit`` from the agent run is also a ``BaseException``.

        The same broadcast guarantee applies: one unsuccessful result
        that names ``SystemExit``.
        """
        events = _drive_run_task_with_base_exception(
            SystemExit("simulated stray sys.exit"),
            tab_id="no-result-2",
            work_dir=self._work_dir,
        )
        _only_result(events, "SystemExit")

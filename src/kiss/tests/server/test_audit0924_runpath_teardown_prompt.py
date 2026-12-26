# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: a prompt typed while a task tears down is not lost.

``_cmd_run`` / ``_cmd_append_user_message`` queue a typed prompt on
``AgentState.pending_user_messages`` whenever the tab's ``task_thread``
is installed.  Only the agent's pre-step hook drains that list, so a
prompt that lands AFTER the agent's last step — during result
broadcast, persistence and worktree merge, while ``task_thread`` is
still installed — used to be echoed to the user and then cleared by
``_run_task``'s end-of-run cleanup without any agent ever seeing it.

The fix (``TaskRunner._run_task``'s finally) captures the leftover
prompts and re-submits them through ``_cmd_run`` as the tab's next
run — what would have happened had the user typed one second later.
A stopped run does not re-dispatch, and a prompt that arrives once the
agent loop is over (``followup_queue_closed``) is queued WITHOUT the
steering echo because the re-dispatched run echoes it as its own prompt.

Harness (same as ``test_queued_followup_tasks.py``): a real
``AgentServer`` + ``JsonPrinter`` subclass, a real
``ChatSorcarAgent`` subclass whose ``run`` returns a scripted
``finish()`` result, and the first run started through the REAL
``_cmd_run`` so ``task_thread`` is installed exactly as in production.
The re-dispatched second run must not call a model: the run command
names no ``model`` (both runs use the tab's picker), and the scripted
first run switches the tab's picker (the real ``selectModel`` command)
to a name that is not in ``get_available_models()``, so the second
``_run_task`` takes the runner's own "No model available" early exit
after it has registered the run (state, ``clear``/``setTaskText``
broadcasts) — no mocks or patches anywhere.  The follow-up is built
from the command as the user submitted it, so a rewrite of the
finished run's command would not reach it.
"""

from __future__ import annotations

import functools
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.persistence import _add_task
from kiss.core.models.model_info import get_available_models
from kiss.core.utils import finish
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.json_printer import JsonPrinter
from kiss.server.server import AgentServer
from kiss.tests.server.pause import Pause

_UNKNOWN_MODEL = "audit0924-runpath-no-such-model"
_WAIT_S = 60.0
# The ids the page sends the prompts under (``promptId``): the first
# run's, the late prompt's, and a second late message's.
_FIRST_ID = "first-prompt-id"
_LATE_ID = "late-prompt-id"
_ALSO_LATE_ID = "also-late-prompt-id"


def _clear_states(prefix: str) -> None:
    """Remove every agent state whose tab id starts with *prefix*."""
    with agent_state.STATE_LOCK:
        stale = [
            st.task_id
            for st in agent_state.snapshot()
            if st.tab_id.startswith(prefix)
        ]
    for task_id in stale:
        agent_state.unregister(task_id)


class _TeardownAgent(ChatSorcarAgent):
    """Real agent whose first ``run`` submits a prompt right before returning.

    The submission lands after the agent's last (and only) step and
    before ``finish`` is processed by the runner — inside the teardown
    window in which ``task_thread`` is still installed.  ``stop_first``
    additionally sets the run's ``stop_event`` so the runner sees a
    stopped run.  ``also_late`` is a second message typed right after
    the late prompt, and ``update_starts`` arms the self-update gate
    (as the idle poller does, under ``_state_lock``) so the re-run of
    what the run left is refused.
    """

    def __init__(self) -> None:
        super().__init__("Sorcar")
        self.prompts: list[str] = []
        self.server: AgentServer | None = None
        self.tab: str = ""
        self.late_prompt: str = ""
        self.via_run_command: bool = False
        self.stop_first: bool = False
        self.also_late: str = ""
        self.update_starts: bool = False

    def run(self, *args: Any, **kwargs: Any) -> str:
        """Allocate a task row, submit the late prompt once, return."""
        del args
        prompt_template = str(kwargs.get("prompt_template", ""))
        self.prompts.append(prompt_template)
        task_id, self._chat_id = _add_task(
            prompt_template, chat_id=self._chat_id or "",
        )
        with self._task_id_lock:
            self._last_task_id = task_id
        if len(self.prompts) == 1 and self.server is not None:
            # The re-dispatched run must not reach a model: the user
            # changes the tab's picker to a model that does not exist
            # while the first run is still going.
            self.server._cmd_select_model({"tabId": self.tab, "model": _UNKNOWN_MODEL})
            if self.stop_first:
                st = agent_state.find_by_tab(self.tab)
                assert st is not None and st.stop_event is not None
                st.stop_event.set()
            if self.late_prompt:
                late = {"tabId": self.tab, "prompt": self.late_prompt, "promptId": _LATE_ID}
                if self.via_run_command:
                    self.server._cmd_run(late)
                else:
                    self.server._cmd_append_user_message(late)
            if self.also_late:
                self.server._cmd_append_user_message(
                    {"tabId": self.tab, "prompt": self.also_late, "promptId": _ALSO_LATE_ID},
                )
            if self.update_starts:
                with self.server._state_lock:
                    self.server._update_installing = True
        return finish(True, summary_in_html=f"<p>done {prompt_template}</p>")


class _CapturePrinter(JsonPrinter):
    """Real printer recording every broadcast, optionally injecting on ``task_done``.

    ``inject_on_done`` is submitted through ``_cmd_run`` the first time
    a ``task_done`` event is broadcast — the runner emits it after
    ``followup_queue_closed`` is raised and outside ``STATE_LOCK``, so
    the message hits the post-loop branch of ``_cmd_run``.
    ``stop_after_inject`` then sets the run's ``stop_event``: the user
    pressed Stop before the run was torn down.
    """

    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []
        self.server: AgentServer | None = None
        self.tab: str = ""
        self.inject_on_done: str = ""
        self.stop_after_inject: bool = False
        self._injected = False
        self.worker: threading.Thread | None = None  # the first run's, from its start status
        self.started = threading.Event()  # set once ``worker`` is

    def broadcast(self, event: dict[str, Any]) -> None:
        """Record *event*, inject the late prompt on ``task_done``, then broadcast."""
        self.events.append(dict(event))
        if event.get("type") == "status" and event.get("running") is True:
            if not self.started.is_set():
                self.worker = threading.current_thread()
                self.started.set()
        if (
            event.get("type") == "task_done"
            and self.inject_on_done
            and not self._injected
            and self.server is not None
        ):
            self._injected = True
            self.server._cmd_run(
                {"tabId": self.tab, "prompt": self.inject_on_done, "promptId": _LATE_ID},
            )
            if self.stop_after_inject:
                st = agent_state.find_by_tab(self.tab)
                assert st is not None and st.stop_event is not None
                st.stop_event.set()
        super().broadcast(event)


def _wait_idle(printer: _CapturePrinter, tab_id: str) -> None:
    """Join *tab_id*'s first worker (*printer*'s), then each run it re-dispatched, in turn.

    A re-dispatched run is submitted from the FIRST run's worker
    (inside ``_run_task``'s finally), and ``_cmd_run`` starts its
    thread before it returns: once a worker has ended, the tab's
    ``task_thread`` is its started successor or None.
    """
    deadline = time.monotonic() + _WAIT_S
    assert printer.started.wait(_WAIT_S), "the first run never started"
    thread = printer.worker
    while thread is not None:
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
        assert not thread.is_alive(), "worker thread did not finish"
        with agent_state.STATE_LOCK:
            st = agent_state.find_by_tab(tab_id)
            successor = st.task_thread if st is not None else None
        thread = None if successor is thread else successor


def _log_entry(
    entries: list[tuple[str, threading.Thread, bool]], frame_locals: dict[str, Any]
) -> bool:
    """Log a ``_cmd_run``'s prompt, thread and ``STATE_LOCK`` ownership: a *matching* of Pause."""
    entries.append((
        str(frame_locals["cmd"].get("prompt", "")),
        threading.current_thread(),
        agent_state.STATE_LOCK._is_owned(),  # type: ignore[attr-defined]
    ))
    return False


def _start_run(
    tmp_path: Path,
    tab_id: str,
    prompt: str,
    *,
    late_prompt: str = "",
    via_run_command: bool = False,
    stop_first: bool = False,
    inject_on_done: str = "",
    also_late: str = "",
    update_starts: bool = False,
    stop_after_inject: bool = False,
) -> tuple[_TeardownAgent, _CapturePrinter, AgentServer]:
    """Start *prompt* on *tab_id* through the real ``_cmd_run`` and wait for idle."""
    models = get_available_models()
    if not models:
        pytest.skip("no models configured in this environment")
    printer = _CapturePrinter()
    server = AgentServer(printer=printer)
    printer.server = server
    printer.tab = tab_id
    printer.inject_on_done = inject_on_done
    printer.stop_after_inject = stop_after_inject
    agent = _TeardownAgent()
    agent.server = server
    agent.tab = tab_id
    agent.late_prompt = late_prompt
    agent.via_run_command = via_run_command
    agent.stop_first = stop_first
    agent.also_late = also_late
    agent.update_starts = update_starts
    # ``_cmd_run`` carries a previous state's agent over to the new
    # run, which is how the scripted agent reaches ``_run_task_inner``.
    pre = AgentState(
        f"pre-{tab_id}", agent=agent, tab_id=tab_id, server_owned=True,
    )
    agent_state.register(pre)
    cmd: dict[str, Any] = {
        "type": "run",
        "tabId": tab_id,
        "prompt": prompt,
        "promptId": _FIRST_ID,
        "workDir": str(tmp_path),
        "useWorktree": False,
        "autoCommit": False,
        "classifyTasks": False,
        "taskId": "client-token-first-run",
    }
    # No ``model`` on the command: both runs use the tab's picker.
    server._cmd_select_model({"tabId": tab_id, "model": models[0]})
    server._cmd_run(cmd)
    _wait_idle(printer, tab_id)
    return agent, printer, server


def _events_of(printer: _CapturePrinter, kind: str) -> list[dict[str, Any]]:
    return [e for e in printer.events if e.get("type") == kind]


class TestTeardownPromptIsReDispatched:
    """A prompt queued during teardown becomes the tab's next run."""

    PREFIX = "tab-a0924-teardown"

    def setup_method(self) -> None:
        _clear_states(self.PREFIX)

    def teardown_method(self) -> None:
        _clear_states(self.PREFIX)

    def _assert_redispatched(
        self,
        printer: _CapturePrinter,
        tab_id: str,
        late: str,
        late_ids: tuple[str, ...] = (_LATE_ID,),
    ) -> None:
        # A SECOND run was started on the same tab (two ``clear``
        # broadcasts) ...
        clears = _events_of(printer, "clear")
        assert len(clears) == 2, (
            f"expected a re-dispatched second run, got {len(clears)} clear"
            f" event(s): the late prompt was dropped"
        )
        assert all(c.get("tabId") == tab_id for c in clears)
        # ... whose prompt is the late text: ``_cmd_run`` stamps it on
        # the new state and mirrors it into the task panel.
        st = agent_state.find_by_tab(tab_id)
        assert st is not None
        assert st.last_user_prompt == late
        assert st.task_thread is None
        assert st.pending_user_messages == []
        task_texts = [
            e.get("text") for e in _events_of(printer, "setTaskText")
        ]
        assert task_texts[-1] == late
        # The second ``_run_task`` really ran with the rewritten model
        # and took the runner's "No model available" exit.
        results = _events_of(printer, "result")
        assert any(
            "No model available" in str(r.get("text", "")) for r in results
        )
        # The first run's client token must not leak into the second
        # run's status envelope.
        assert st.client_run_token == ""
        # Each run's ``clear`` names the prompts it runs (the second,
        # the messages it stands for and not the finished run's), and
        # so does the tab's transcript from then on.
        assert [c.get("promptIds") for c in clears] == [[_FIRST_ID], list(late_ids)]
        assert _events_of(printer, "setTaskText")[-1].get("promptIds") == list(late_ids)
        assert printer.server is not None
        printer.server._cmd_resume_session({"chatId": st.chat_id, "tabId": tab_id})
        replays = [e for e in _events_of(printer, "task_events") if e.get("tabId") == tab_id]
        assert replays[-1].get("promptsTaken") == [_FIRST_ID, *late_ids]

    def test_prompt_appended_before_finish_is_run_next(self, tmp_path: Path) -> None:
        tab_id = f"{self.PREFIX}-append"
        late = "follow-up typed during teardown"
        agent, printer, _server = _start_run(
            tmp_path, tab_id, "first task", late_prompt=late,
        )
        assert agent.prompts == ["first task"]
        self._assert_redispatched(printer, tab_id, late)
        # Queued while the loop was still open: echoed once as a
        # steering message, never a second time.
        echoes = [
            e for e in _events_of(printer, "prompt") if e.get("text") == late
        ]
        assert len(echoes) == 1

    def test_messages_left_by_a_run_are_one_run_under_all_their_ids(self, tmp_path: Path) -> None:
        tab_id = f"{self.PREFIX}-joined"
        _agent, printer, _server = _start_run(
            tmp_path, tab_id, "first task", late_prompt="one more thing", also_late="and another",
        )
        self._assert_redispatched(
            printer, tab_id, "one more thing\n\nand another", (_LATE_ID, _ALSO_LATE_ID),
        )

    @pytest.mark.parametrize(
        ("echoed", "stopped"), [(True, False), (False, False), (False, True)],
    )
    def test_late_message_no_run_takes_is_refused_by_name(
        self, tmp_path: Path, echoed: bool, stopped: bool,
    ) -> None:
        """The page gets back the very message that will not run.

        The run made of it is turned down (an update began), or none is
        made (Stop was pressed while the message waited for it).  Typed
        while the agent still ran its step, the message was echoed into
        the first task and is among the prompts taken; typed once the
        run was over, it got no answer but the refusal and is not: only
        a prompt the tab was told about is.
        """
        tab_id = f"{self.PREFIX}-refused-{echoed}-{stopped}"
        late = "typed before the update began"
        _agent, printer, server = _start_run(
            tmp_path,
            tab_id,
            "first task",
            late_prompt=late if echoed else "",
            inject_on_done="" if echoed else late,
            update_starts=not stopped,
            stop_after_inject=stopped,
        )
        assert len(_events_of(printer, "clear")) == 1
        refusals = [e for e in _events_of(printer, "error") if e.get("code") == "prompt_refused"]
        assert [(e.get("tabId"), e.get("promptIds")) for e in refusals] == [(tab_id, [_LATE_ID])]
        taken = [_FIRST_ID, _LATE_ID] if echoed else [_FIRST_ID]
        assert server._prompts_taken_from(tab_id) == {"promptsTaken": taken}

    def test_run_command_during_teardown_is_run_next(self, tmp_path: Path) -> None:
        tab_id = f"{self.PREFIX}-run"
        late = "second submit while the first tears down"
        _agent, printer, _server = _start_run(
            tmp_path, tab_id, "first task", late_prompt=late, via_run_command=True,
        )
        self._assert_redispatched(printer, tab_id, late)

    def test_prompt_after_loop_close_is_not_echoed_as_steering(
        self, tmp_path: Path,
    ) -> None:
        tab_id = f"{self.PREFIX}-late"
        late = "typed after the agent loop ended"
        _agent, printer, _server = _start_run(
            tmp_path, tab_id, "first task", inject_on_done=late,
        )
        self._assert_redispatched(printer, tab_id, late)
        # The agent loop was already over when the prompt arrived: no
        # steering echo at all — the re-dispatched run owns the text.
        echoes = [
            e for e in _events_of(printer, "prompt") if e.get("text") == late
        ]
        assert echoes == []

    def test_stopped_run_does_not_redispatch(self, tmp_path: Path) -> None:
        tab_id = f"{self.PREFIX}-stopped"
        late = "typed into a run that was stopped"
        agent, printer, _server = _start_run(
            tmp_path, tab_id, "first task", late_prompt=late, stop_first=True,
        )
        assert agent.prompts == ["first task"]
        assert len(_events_of(printer, "clear")) == 1
        st = agent_state.find_by_tab(tab_id)
        assert st is not None
        assert st.last_user_prompt == "first task"
        assert st.pending_user_messages == []
        assert not any(
            "No model available" in str(r.get("text", ""))
            for r in _events_of(printer, "result")
        )
        # Echoed into the stopped task, the message is not handed back.
        assert [e.get("promptIds") for e in _events_of(printer, "prompt") if e.get("steer")] == [
            [_LATE_ID],
        ]
        assert not [e for e in _events_of(printer, "error") if e.get("code") == "prompt_refused"]

    def test_redispatch_enters_cmd_run_without_state_lock(self, tmp_path: Path) -> None:
        # The re-dispatch happens from the first run's worker: it must
        # have released ``STATE_LOCK`` when it enters the follow-up's
        # ``_cmd_run`` (lock order).
        tab_id = f"{self.PREFIX}-lock"
        late = "lock-order probe"
        entries: list[tuple[str, threading.Thread, bool]] = []
        with Pause(AgentServer._cmd_run.__code__, functools.partial(_log_entry, entries)):
            _agent, printer, _server = _start_run(
                tmp_path, tab_id, "first task", late_prompt=late,
            )
        self._assert_redispatched(printer, tab_id, late)
        assert [(prompt, held) for prompt, _thread, held in entries] == [
            ("first task", False), (late, False),
        ]
        assert entries[1][1] is printer.worker

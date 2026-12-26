# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regression tests for Wave3-Fixer-3 findings (real repos, no mocks).

B2  ``_run_task_inner`` initialised the per-subtask metric baselines to
    0 before the big ``try``.  ``tab.agent`` is REUSED across runs on
    the same tab, so its counters are cumulative — a failure before the
    first loop iteration attributed the agent's entire lifetime
    tokens/cost/steps to the failed task's row.

B3  ``_cmd_save_config`` propagated ``work_dir`` to ``self.work_dir`` /
    ``printer.work_dir`` OUTSIDE its lock (now ``_work_dir_lock``, held
    across the save and the propagation), so two racing
    saves with different folders could leave the live server pointed at
    a folder that does not match the persisted config.

D4  ``print(type="tool_result")`` must stamp ``tool_name`` and the
    Read ``path`` / ``start_line`` on every ``tool_result`` event.  (The
    message-object route this finding originally compared it with was
    dead code and has been removed, V5-2.)

No mocks/patches/fakes: real :class:`JsonPrinter` / :class:`AgentServer`
/ :class:`AgentState` subclasses, a real :class:`ChatSorcarAgent` run
against a loopback stand-in model endpoint (no provider key needed),
real threads, and the real sqlite persistence layer.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.persistence import _add_task
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.json_printer import JsonPrinter
from kiss.server.server import AgentServer
from kiss.tests.server.parallel_agent_harness import STANDIN_MODEL
from kiss.tests.server.test_wave2_runner_bugs import (
    ONE_STEP_COST,
    ONE_STEP_TOKENS,
    model_config,  # noqa: F401  (the shared stand-in model fixture)
)


def _run_command(
    tab_id: str, prompt: str, work_dir: Path, stand_in: dict[str, Any],
) -> dict[str, Any]:
    """A ``run`` command for *prompt* routed at the stand-in model."""
    return {
        "tabId": tab_id,
        "prompt": prompt,
        "workDir": str(work_dir),
        "model": STANDIN_MODEL,
        "modelConfig": stand_in,
        "classifyTasks": False,
        "useWorktree": False,
        "autoCommit": False,
    }


class _RecordingPrinter(JsonPrinter):
    """Real JsonPrinter subclass recording broadcast events in a list."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []
        self._events_lock = threading.Lock()

    def broadcast(self, event: dict[str, Any]) -> None:
        """Record *event* in memory instead of persisting it."""
        with self._events_lock:
            self.events.append(event)

    def event_types(self) -> list[str]:
        """Return the recorded event ``type`` strings in order."""
        with self._events_lock:
            return [e.get("type", "") for e in self.events]


def _register_tab_state(task_id: str, tab_id: str) -> AgentState:
    """Register a server-owned agent state for a test tab."""
    state = AgentState(task_id, tab_id=tab_id, server_owned=True)
    agent_state.register(state)
    return state



class _PreLoopFailTab(AgentState):
    """Real agent state whose armed prompt-recording write fails.

    ``_run_task_inner``'s subtask loop writes ``state.last_user_prompt``
    BEFORE the per-subtask work begins, so an armed failure here lands
    the run in the cleanup ``finally`` exactly as a transport /
    subtask-preparation error would: after the ``try:`` began, before
    the first ``agent.run`` call.
    """

    def __init__(self, task_id: str, tab_id: str) -> None:
        self._prompt_backing = ""
        self.fail_next_prompt_write = False
        super().__init__(task_id, tab_id=tab_id, server_owned=True)

    @property
    def last_user_prompt(self) -> str:  # pyright: ignore[reportIncompatibleVariableOverride]
        """Return the recorded prompt text."""
        return self._prompt_backing

    @last_user_prompt.setter
    def last_user_prompt(self, value: str) -> None:  # pyright: ignore[reportIncompatibleVariableOverride]
        """Record the prompt, or raise once when armed."""
        if self.fail_next_prompt_write:
            self.fail_next_prompt_write = False
            raise RuntimeError("simulated pre-subtask failure")
        self._prompt_backing = value


def _fetch_metrics(task_text: str) -> tuple[Any, ...] | None:
    """Fetch (result, tokens, cost, steps) for the row with *task_text*."""
    conn = sqlite3.connect(str(persistence._DB_PATH))
    try:
        row = conn.execute(
            "SELECT result, tokens, cost, steps FROM task_history "
            "WHERE task = ? ORDER BY timestamp DESC, rowid DESC LIMIT 1",
            (task_text,),
        ).fetchone()
    finally:
        conn.close()
    return tuple(row) if row is not None else None


def test_b2_preloop_failure_does_not_inherit_lifetime_metrics(
    tmp_path: Path, model_config: dict[str, Any],  # noqa: F811
) -> None:
    tab_id = "w3f3-b2-tab"
    warm_prompt = "w3f3-b2 warmup run"
    probe_prompt = "w3f3-b2 preloop-failure probe"
    printer = _RecordingPrinter()
    server = AgentServer(printer)
    tab = _PreLoopFailTab("w3f3-b2-task", tab_id)
    agent_state.register(tab)
    agent = ChatSorcarAgent("Sorcar")
    tab.agent = agent
    try:
        server._run_task(_run_command(tab_id, warm_prompt, tmp_path, model_config))
        assert int(agent.total_tokens_used or 0) > 0
        warm_row = _fetch_metrics(warm_prompt)
        # A row some other writer inserted for the same text: a run
        # that failed before allocating its own row must not adopt it.
        _add_task(probe_prompt)
        foreign_row = _fetch_metrics(probe_prompt)
        tab.agent = agent
        tab.fail_next_prompt_write = True
        printer.events.clear()

        server._run_task(_run_command(tab_id, probe_prompt, tmp_path, model_config))

        # The failure before the first ``agent.run`` has no row:
        # nothing is persisted, neither on the previous run's row nor
        # on a row that merely shares the prompt text ...
        assert _fetch_metrics(warm_prompt) == warm_row
        assert _fetch_metrics(probe_prompt) == foreign_row
        # ... and the failure ``result`` shown on the tab carries the
        # failed run's own (zero) usage, not the reused agent's
        # cumulative lifetime counters.
        results = [e for e in printer.events if e.get("type") == "result"]
        assert len(results) == 1, printer.event_types()
        failure = results[0]
        assert "simulated pre-subtask failure" in failure["text"]
        assert failure["tabId"] == tab_id
        assert failure["total_tokens"] == 0, (
            "pre-loop failure inherited the reused agent's cumulative "
            f"lifetime tokens (got {failure['total_tokens']})"
        )
        assert failure["cost_usd"] == pytest.approx(0.0)
        assert failure["step_count"] == 0
    finally:
        # The runner re-keys the state to its task row: unregister by the current key.
        agent_state.unregister(tab.task_id, tab)


def test_b2_warm_agent_second_run_still_attributes_own_metrics(
    tmp_path: Path, model_config: dict[str, Any],  # noqa: F811
) -> None:
    """Regression guard: a SUCCESSFUL follow-up run keeps its own usage."""
    tab_id = "w3f3-b2b-tab"
    first_prompt = "w3f3-b2b first run"
    second_prompt = "w3f3-b2b second run"
    printer = _RecordingPrinter()
    server = AgentServer(printer)
    tab = _register_tab_state("w3f3-b2b-task", tab_id)
    agent = ChatSorcarAgent("Sorcar")
    try:
        for prompt in (first_prompt, second_prompt):
            tab.agent = agent
            server._run_task(_run_command(tab_id, prompt, tmp_path, model_config))
        # Each one-step run records the stand-in response's own usage:
        # the warm second run neither zero nor the agent's cumulative total.
        for prompt in (first_prompt, second_prompt):
            row = _fetch_metrics(prompt)
            assert row is not None, prompt
            result, tokens, cost, steps = row
            assert (result, tokens, steps) == ("<p>done</p>", ONE_STEP_TOKENS, 1), row
            assert cost == pytest.approx(ONE_STEP_COST), row
    finally:
        agent_state.unregister(tab.task_id, tab)



class _GatedWorkDirPrinter(_RecordingPrinter):
    """Printer (like WebPrinter) exposing ``work_dir`` — with a gate.

    The setter parks the writing thread when the armed value is first
    written, exposing the exact instant at which ``_cmd_save_config``
    propagates a new folder to the printer.  This is the real
    propagation step of the production code path — the gate merely
    freezes it so a second save can be interleaved deterministically.
    """

    def __init__(self) -> None:
        self._wd_backing = ""
        self.gate_value: str | None = None
        self.gate_reached = threading.Event()
        self.gate_release = threading.Event()
        self.gate_expired = False
        super().__init__()
        self.work_dir = ""

    @property
    def work_dir(self) -> str:
        """Return the propagated working directory."""
        return self._wd_backing

    @work_dir.setter
    def work_dir(self, value: str) -> None:
        """Store *value*; park the writer once when it is the armed one."""
        if value and value == self.gate_value:
            self.gate_value = None
            self.gate_reached.set()
            self.gate_expired = not self.gate_release.wait(timeout=10)
        self._wd_backing = value


class _SaveEntryServer(AgentServer):
    """Real server noting when a ``saveConfig`` of a watched folder starts.

    ``_saved_for_guest`` is the first step of ``_cmd_save_config``,
    before it takes ``_work_dir_lock``: its event shows a save is under
    way, so a test can tell a writer parked at the lock from one that
    never started.
    """

    def __init__(self, printer: JsonPrinter, watched: str) -> None:
        super().__init__(printer=printer)
        self.watched = watched
        self.watched_entered = threading.Event()

    def _saved_for_guest(self, cmd: dict[str, Any]) -> bool:
        """Note the start of a save of the watched folder, then decide as the server does."""
        if cmd.get("config", {}).get("work_dir") == self.watched:
            self.watched_entered.set()
        return super()._saved_for_guest(cmd)


def test_b3_racing_save_config_cannot_desync_live_and_persisted_work_dir(
    tmp_path: Path,
) -> None:
    """Two racing saveConfig with different folders must converge.

    Deterministic interleaving: save A is frozen at its
    ``printer.work_dir`` propagation step (the gated setter).  Save B
    is then started and observed entering ``_cmd_save_config`` while A
    is still frozen.  Pre-fix A had already released its lock by then,
    so B ran to completion inside A's frozen window, after which A's
    propagation overwrote the printer with the stale folder.  Post-fix
    A holds ``_work_dir_lock`` across the propagation, so B stays parked
    at the lock until A is released, and the final state is consistent
    everywhere.
    """
    from kiss.core.user_config import load_config

    dirs = []
    for name in ("proj-a", "proj-b"):
        d = tmp_path / name
        d.mkdir()
        dirs.append(str(d))
    printer = _GatedWorkDirPrinter()
    server = _SaveEntryServer(printer, dirs[1])

    errors: list[BaseException] = []
    started: list[threading.Thread] = []

    def save(work_dir: str) -> None:
        try:
            server._cmd_save_config({"config": {"work_dir": work_dir}})
        except BaseException as exc:  # pragma: no cover — fail path
            errors.append(exc)

    try:
        printer.gate_value = dirs[0]
        t_a = threading.Thread(target=save, args=(dirs[0],), daemon=True)
        t_a.start()
        started.append(t_a)
        assert printer.gate_reached.wait(timeout=10), (
            "save A never reached the printer work_dir propagation"
        )
        t_b = threading.Thread(target=save, args=(dirs[1],), daemon=True)
        t_b.start()
        started.append(t_b)
        # B really is inside its save while A is frozen mid-propagation
        # (a run of the two saves one after the other fails here) ...
        assert server.watched_entered.wait(timeout=10), (
            "save B never started while save A was frozen"
        )
        # ... and it is parked at A's lock: pre-fix it ran to completion.
        t_b.join(timeout=1.0)
        assert t_b.is_alive(), "save B finished while save A still held its lock"
        assert t_a.is_alive() and not printer.gate_expired
        printer.gate_release.set()
        t_a.join(timeout=30)
        t_b.join(timeout=30)
        assert not t_a.is_alive() and not t_b.is_alive()
        assert not printer.gate_expired, "save A was released by the gate timeout"
        assert errors == []

        # B was parked behind A, so its folder is what persisted.
        persisted = load_config().get("work_dir")
        assert persisted == dirs[1]
        assert server.work_dir == persisted, (
            f"live work_dir {server.work_dir!r} diverged from the "
            f"persisted config {persisted!r}"
        )
        assert printer.work_dir == persisted, (
            f"printer work_dir {printer.work_dir!r} diverged from the "
            f"persisted config {persisted!r}"
        )
    finally:
        # The autouse config snapshot restores the file on disk.
        printer.gate_value = None
        printer.gate_release.set()
        for thread in started:
            thread.join(timeout=30)
        server._file_index.stop()


def test_d4_tool_result_event_carries_tool_name_and_read_location() -> None:
    printer = _RecordingPrinter()

    printer.print(
        "file body", type="tool_result", tool_name="Read",
        tool_input={"file_path": "src/x.py", "start_line": 3},
    )

    results = [
        e for e in printer.events if e.get("type") == "tool_result"
    ]
    assert len(results) == 1
    assert results[0]["tool_name"] == "Read"
    assert results[0]["path"] == "src/x.py"
    assert results[0]["start_line"] == 3
    assert results[0]["content"] == "file body"

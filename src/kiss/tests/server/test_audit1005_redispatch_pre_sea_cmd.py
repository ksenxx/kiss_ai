# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: a prompt re-dispatched after a ``/xxx`` run is a plain run.

``_run_task`` re-submits the prompts left in ``pending_user_messages``
as the tab's next run (``_redispatch_leftover_prompts``) — "what would
have happened had the user typed one second later".  The follow-up is
built from the finished run's ``run`` command, which ``_apply_sea``
had rewritten IN PLACE: a ``/xxx text`` slash command had become a run
of the SEA ``xxx`` (``seaPath`` set, ``prompt`` replaced by the
trailing text) and the SEA's pinned settings had overwritten the
user's.  A follow-up typed during a ``/sh ls`` run was therefore
re-submitted as another run of the ``sh`` SEA — the SEA executed
again, with the follow-up text as its task — instead of as the plain
prompt the user typed.

The fix snapshots the command before the SEA pipeline touches it and
re-dispatches from that snapshot.

Harness: a real ``AgentServer`` with a real ``JsonPrinter`` subclass
that submits the late prompt through the REAL ``_cmd_run`` the moment
the run's ``status running:true`` is broadcast (the worker thread is
installed, so the prompt is queued and never drained), a user-level
SEA registered through the ``SEAS.md`` of a private ``KISS_HOME``
whose module body appends a line to a marker file every time the SEA
is executed, and a model name that is not available, so both runs
take the runner's "No model available" exit without an LLM.  No mocks
or patches.

The same harness closes the tab between the run's release of it and the
re-dispatch: the follow-up then starts no task in the closed tab.

It also opens another chat in the tab while the run's script is being
executed: what the script changes of its run (chat, title, folder) is
then not written over the chat the tab shows (audit 2026-12-13 V7-2).
"""

from __future__ import annotations

import functools
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

import pytest

from kiss.agents.sorcar import sea_commands
from kiss.server import agent_state
from kiss.server.json_printer import JsonPrinter
from kiss.server.server import AgentServer
from kiss.server.tab_registry import TabRegistry
from kiss.tests.agents.sorcar.conftest import reset_sea_registry
from kiss.tests.lock_injection import inject_stop
from kiss.tests.server.conftest import clear_tab_states
from kiss.tests.server.parallel_agent_harness import IsolatedKissHome
from kiss.tests.server.pause import Pause

_UNKNOWN_MODEL = "audit1005-redispatch-no-such-model"
_WAIT_S = 60.0
_TAB = "tab-a1005-redispatch"
_COMMAND = "a1005marker"

_SEA_BODY = """
from kiss.agents.seas.base.base_sea import BaseSea

# Module level: runs once per execution of the SEA file (one per run
# that names it), however many times the launcher calls ``settings``.
with open({marker!r}, "a", encoding="utf-8") as fh:
    fh.write("executed\\n")


class Sea(BaseSea):
    def description(self):
        return "appends a line to the marker file each time it is executed"

    def settings(self, settings):
        return settings | {{"use_memory": False}}
"""


_OVERRIDE = "a1213override"
_OVERRIDE_SEA_BODY = """
from kiss.agents.seas.base.base_sea import BaseSea


class Sea(BaseSea):
    def description(self):
        return "puts its run on another chat and in another folder"

    def settings(self, settings):
        return settings | {{"chat_id": "a1213-script-chat", "work_dir": {work_dir!r}}}
"""


class _LatePromptPrinter(JsonPrinter):
    """Real printer that submits *late_prompt* once the run has started."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []
        self.server: AgentServer | None = None
        self.late_prompt = ""
        self.worker: threading.Thread | None = None
        self.started = threading.Event()  # set once ``worker`` is

    def broadcast(self, event: dict[str, Any]) -> None:
        """Record *event*; on the first ``status running:true`` note the worker.

        That status is sent on the run's own thread; with a ``server`` set
        the late prompt is queued there too.
        """
        self.events.append(dict(event))
        super().broadcast(event)
        if (
            event.get("type") == "status"
            and event.get("running") is True
            and not self.started.is_set()
        ):
            self.worker = threading.current_thread()
            self.started.set()
            if self.server is not None:
                self.server._cmd_run({"tabId": _TAB, "prompt": self.late_prompt})


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path) -> Iterator[Path]:
    """Register the marker SEA in a private ``KISS_HOME``; drop every state of the tab.

    The ``SEAS.md`` lives in a throwaway home (``IsolatedKissHome``
    redirects ``KISS_HOME``, the config and the history DB there), so
    the suite-wide home's ``SEAS.md`` is never written or removed.
    """
    marker = tmp_path / "executed.txt"
    sea = tmp_path / "seas" / _COMMAND / f"{_COMMAND}_sea.py"
    sea.parent.mkdir(parents=True)
    sea.write_text(_SEA_BODY.format(marker=str(marker)), encoding="utf-8")
    home = IsolatedKissHome("kiss-audit1005-redispatch-")
    try:
        (home.kiss_home / "SEAS.md").write_text(
            str(tmp_path / "seas") + "\n", encoding="utf-8",
        )
        reset_sea_registry()
        sea_commands.refresh_registry()
        assert sea_commands.get_command(_COMMAND) is not None
        clear_tab_states(_TAB)
        yield marker
    finally:
        clear_tab_states(_TAB)
        reset_sea_registry()
        home.cleanup()


def _wait_idle(printer: _LatePromptPrinter) -> None:
    """Join the tab's first worker (*printer*'s), then each run it re-dispatched, in turn.

    A worker re-dispatches what its run left from its own ``finally``, and
    ``_cmd_run`` starts the follow-up's thread before it returns: once a
    worker has ended, the tab's ``task_thread`` is its started successor
    or None.
    """
    deadline = time.monotonic() + _WAIT_S
    assert printer.started.wait(_WAIT_S), "the run never started"
    thread = printer.worker
    while thread is not None:
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
        assert not thread.is_alive(), "worker thread did not finish"
        with agent_state.STATE_LOCK:
            st = agent_state.find_by_tab(_TAB)
            successor = st.task_thread if st is not None else None
        thread = None if successor is thread else successor


def test_followup_after_slash_run_is_a_plain_run(
    tmp_path: Path, _isolate: Path,
) -> None:
    """The re-dispatched follow-up runs the user's prompt, not the SEA again."""
    marker = _isolate
    printer = _LatePromptPrinter()
    server = AgentServer(printer=printer)
    printer.server = server
    late = "and now a plain follow-up"
    printer.late_prompt = late
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    server._cmd_run({
        "type": "run",
        "tabId": _TAB,
        "prompt": f"/{_COMMAND} do the thing",
        "workDir": str(work_dir),
        "model": _UNKNOWN_MODEL,
        "classifyTasks": False,
    })
    _wait_idle(printer)
    # Both runs ended on the runner's no-model exit: the first (the
    # slash command) and the re-dispatched follow-up.
    results = [e for e in printer.events if e.get("type") == "result"]
    assert [("No model available" in str(r.get("text", ""))) for r in results] == [
        True, True,
    ], results
    clears = [e for e in printer.events if e.get("type") == "clear"]
    assert len(clears) == 2, clears
    st = agent_state.find_by_tab(_TAB)
    assert st is not None and st.task_thread is None
    assert st.last_user_prompt == late
    # The SEA was executed by the slash command only; the follow-up is
    # the user's plain prompt (no ``seaPath``), so it did not run the
    # SEA a second time.
    assert marker.read_text(encoding="utf-8").count("executed") == 1


def test_followup_of_a_tab_closed_since_its_run_ended_starts_no_task(tmp_path: Path) -> None:
    """A follow-up a run left starts no task in a tab closed before its re-dispatch.

    The finished run frees its tab, then re-submits what it left.  A
    tab closed in between is gone, as one closed before the run's end
    is: nothing clears it, no task runs there and no state is made for
    it again.
    """
    printer = _LatePromptPrinter()
    server = AgentServer(printer=printer)
    printer.server = server
    printer.late_prompt = "left for the tab's next run"
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    with Pause(
        AgentServer._redispatch_leftover_prompts.__code__, lambda _locals: True,
    ) as redispatch:
        server._cmd_run({
            "type": "run",
            "tabId": _TAB,
            "prompt": "the first task",
            "workDir": str(work_dir),
            "model": _UNKNOWN_MODEL,
            "classifyTasks": False,
        })
        assert redispatch.paused.wait(_WAIT_S), "the run never got to what it left"
        server._cmd_close_tab({"type": "closeTab", "tabId": _TAB})
        assert agent_state.find_by_tab(_TAB) is None, "the idle tab's state outlived its close"
        closed_at = len(printer.events)
        redispatch.release()
        _wait_idle(printer)
    since_close = printer.events[closed_at:]
    started = [e for e in since_close if e.get("type") in ("clear", "result") or e.get("running")]
    assert started == [], started
    assert agent_state.find_by_tab(_TAB) is None
    assert not server.tab_registry.has_tab(_TAB), "the closed tab is listed again"


def _row(server: AgentServer) -> dict[str, str]:
    """The registry's row of the tab."""
    return next(row for row in server.tab_registry.snapshot() if row["tabId"] == _TAB)


def _register_override_sea(tmp_path: Path) -> None:
    """Register the SEA that puts its run on ``a1213-script-chat``, in a folder of its own."""
    script_dir = tmp_path / "script-dir"
    script_dir.mkdir()
    sea = tmp_path / "seas" / _OVERRIDE / f"{_OVERRIDE}_sea.py"
    sea.parent.mkdir(parents=True)
    sea.write_text(_OVERRIDE_SEA_BODY.format(work_dir=str(script_dir)), encoding="utf-8")
    sea_commands.refresh_registry()
    assert sea_commands.get_command(_OVERRIDE) is not None


def _start_override_run(server: AgentServer, tmp_path: Path) -> None:
    """Start a task of that SEA in the tab."""
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    server._cmd_run({
        "type": "run",
        "tabId": _TAB,
        "prompt": f"/{_OVERRIDE} the script's task",
        "workDir": str(work_dir),
        "model": _UNKNOWN_MODEL,
        "classifyTasks": False,
    })


@pytest.mark.parametrize("meanwhile", ["another chat", "reopened", "its chat replayed"])
def test_a_script_leaves_alone_the_tab_published_again_meanwhile(
    tmp_path: Path, meanwhile: str
) -> None:
    """A script's chat, title and folder are its run's, not the tab's once the tab is another's.

    The run is held as its script is about to be executed and the tab
    is published again: another chat is opened in it, or it is closed
    and then opened again empty, or closed and the run's own chat
    replayed into it (V7-R2: the chat a tab shows does not tell whose
    publication it is).  The script then puts the run on a chat and a
    folder of its own: the tab's row, its view and its transcript stay
    as published, and the run goes on unseen on the script's chat.
    The tab opened again empty keeps the view of the run it was closed
    at for as long as that run goes on, and nothing of it afterwards.
    """
    _register_override_sea(tmp_path)
    printer = _LatePromptPrinter()
    server = AgentServer(printer=printer)
    with Pause(AgentServer._apply_sea.__code__, lambda _locals: True) as script:
        _start_override_run(server, tmp_path)
        assert script.paused.wait(_WAIT_S), "the run never got to its script"
        state = agent_state.find_by_tab(_TAB)
        assert state is not None
        shown = "a1213-opened-chat"
        if meanwhile == "another chat":
            server._replay_session(shown, _TAB)
        else:
            run_chat = state.chat_id
            server._cmd_close_tab({"type": "closeTab", "tabId": _TAB})
            if meanwhile == "reopened":
                shown = ""
                server._cmd_open_tab({"type": "openTab", "tabId": _TAB, "title": "new tab"})
            else:
                shown = run_chat
                server._replay_session(run_chat, _TAB)
        opened, opened_at = _row(server), len(printer.events)
        viewed = server._tab_chat_views.get(_TAB)
        script.release()
    _wait_idle(printer)
    assert opened["chatId"] == shown
    assert _row(server) == opened
    assert viewed != "a1213-script-chat"
    assert server._tab_chat_views.get(_TAB) == (None if meanwhile == "reopened" else viewed)
    assert state.chat_id == "a1213-script-chat"
    cleared = [
        e for e in printer.events[opened_at:] if e.get("type") == "clear" and e.get("tabId") == _TAB
    ]
    assert cleared == [], cleared


def _stop_at_return_of(
    code: CodeType, stopped: list[threading.Thread], frame: FrameType, event: str, _arg: object
) -> None:
    """A thread's profile function: the runner's Stop, injected as it returns from *code*.

    The thread it is injected into is appended to *stopped* first: the
    interrupt may be raised on this function's next instruction.
    """
    if event == "return" and frame.f_code is code:
        sys.setprofile(None)
        stopped.append(threading.current_thread())
        inject_stop(threading.current_thread())


@pytest.mark.parametrize(
    "publication",
    [TabRegistry._set_tab_locked, AgentServer._registry_update_tab],
    ids=["as the rows change", "as the tabs were told"],
)
def test_a_run_stopped_as_its_script_s_chat_is_published_is_on_that_chat(
    tmp_path: Path, publication: Any
) -> None:
    """A Stop between the registry's row and the tab's view leaves both on the script's chat.

    The row is written first, on the run's thread, and the view follows
    it.  A Stop raised in between (as the registry's call ends, where
    one injected while the rows change is raised, or on the return from
    the publication) left the row on the script's chat, the run and the
    view on the chat before it, and the tabs untold: a later task of
    that chat took the tab for one of its viewers (V7-RR2).
    """
    _register_override_sea(tmp_path)
    printer = _LatePromptPrinter()
    server = AgentServer(printer=printer)
    stopped: list[threading.Thread] = []
    previous = threading.getprofile()
    threading.setprofile(functools.partial(_stop_at_return_of, publication.__code__, stopped))
    try:
        _start_override_run(server, tmp_path)
    finally:
        threading.setprofile(previous)
    state = agent_state.find_by_tab(_TAB)
    assert state is not None
    _wait_idle(printer)
    # The Stop landed on the run's own thread, once, and stopped the run.
    assert stopped == [printer.worker]
    results = [str(e.get("text", "")) for e in printer.events if e.get("type") == "result"]
    assert results == ["Task stopped by user"], results
    assert _row(server)["chatId"] == "a1213-script-chat"
    assert server._tab_chat_views.get(_TAB) == state.chat_id == "a1213-script-chat"
    told = [e["tabs"] for e in printer.events if e.get("type") == "tabs_state"]
    assert [row["chatId"] for row in told[-1] if row["tabId"] == _TAB] == ["a1213-script-chat"]
    cleared = [e for e in printer.events if e.get("type") == "clear" and e.get("tabId") == _TAB]
    assert cleared[-1]["chat_id"] == "a1213-script-chat"

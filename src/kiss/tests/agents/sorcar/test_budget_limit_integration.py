# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: RelentlessAgent budget enforcement across sub-sessions.

Starts a real ThreadingHTTPServer that speaks the OpenAI chat-completions
protocol, then calls RelentlessAgent.run() with a tiny max_budget.  The
agent makes real HTTP requests, accumulates cost from usage data in the
responses, and _check_limits() raises KISSError when the budget is
exceeded — exactly as in production.

The plain-KISSAgent half of this contract lives in
``kiss.tests.core.test_budget_limit_integration``.

The budget of a running task can be changed
(``RelentlessAgent.set_max_budget``, the Task Info line's Max budget):
the last class changes it from the model server's thread, another one
than the agent's, while the agent waits for an answer.

No mocks, patches, fakes, or test doubles.
"""

from __future__ import annotations

import io
import itertools
import json
import logging
import re
import sqlite3
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast

import pytest
import yaml

from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.core.kiss_error import KISSError
from kiss.core.print_to_console import ConsolePrinter
from kiss.core.printer import Printer
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.persistence_helpers import redirect_db, restore_db
from kiss.tests.server.parallel_agent_harness import IsolatedKissHome
from kiss.tests.server.pause import Pause, Pauses, noted_on, on_thread


def note(text: str) -> str:
    """Record *text*: the tool each scripted session calls before continuing.

    A continuation that only calls ``finish`` is a zero-progress session
    (``relentless_agent.MAX_ZERO_PROGRESS_SESSIONS``); these tests need the
    loop to keep going until the *budget* ends it, so every session first
    makes one real tool call.
    """
    return f"noted: {text}"


def _tool_call_response(name: str, arguments: dict, tokens: int = 40_000) -> dict:
    """Response that calls tool *name* with *arguments* and reports large token usage.

    80k tokens per call (about $0.03 at gpt-4o-mini prices) burns the budget
    within a few sessions yet stays under KISSAgent's context-window limit
    (70% of 128k), which would otherwise end the session before ``finish``.
    """
    return {
        "id": "chatcmpl-cont",
        "object": "chat.completion",
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_{name}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": tokens,
            "completion_tokens": tokens,
            "total_tokens": tokens * 2,
        },
    }


class _ContinueHandler(BaseHTTPRequestHandler):
    """Drives every sub-session as ``note`` then ``finish(is_continue=True)``.

    The reply depends only on the request: a session whose last message is
    not yet a tool result gets the ``note`` call; the request carrying
    ``note``'s result gets a continuation whose summary is numbered, so no
    two sessions look identical to the zero-progress guard.  Each reply
    carries large token usage so the budget, not the session count or the
    guard, ends the run.
    """

    continuations = itertools.count(1)

    def do_POST(self) -> None:  # noqa: N802
        cl = int(self.headers.get("Content-Length", 0))
        messages = json.loads(self.rfile.read(cl)).get("messages", []) if cl else []
        if messages and messages[-1].get("role") == "tool":
            summary = f"did some work (continuation {next(self.continuations)})"
            response = _tool_call_response(
                "finish", {"success": False, "is_continue": True, "summary_in_html": summary}
            )
        else:
            response = _tool_call_response("note", {"text": "working"})
        body = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


@pytest.fixture(scope="module")
def continue_server() -> Generator[str]:
    """HTTP server that drives every sub-session as ``note`` then finish(is_continue=True)."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ContinueHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()
    thread.join(timeout=10)


class TestRelentlessAgentBudgetAcrossSubSessions:
    """RelentlessAgent must enforce total budget across all sub-sessions.

    Before the fix, each sub-session got the full max_budget, allowing
    the total cost to be max_budget * num_sub_sessions. The fix passes
    remaining_budget to each sub-session's KISSAgent.
    """

    def test_total_budget_not_exceeded(self, continue_server: str) -> None:
        """With max_budget=$0.10, each sub-session costs ~$0.06 (two calls
        of 40k input + 40k output at gpt-4o-mini rates). The second
        sub-session's spend pushes the total past $0.10, so RelentlessAgent
        must raise KISSError during it — after ~$0.12, not many sessions later.

        Before the fix, every sub-session would get max_budget=$0.10 of its
        own and happily run, accumulating total cost far above $0.10.
        """
        agent = RelentlessAgent("budget-cross-session")
        with tempfile.TemporaryDirectory() as td:
            with pytest.raises(KISSError, match="budget"):
                agent.run(
                    model_name="gpt-4o-mini",
                    prompt_template="Keep working.",
                    max_steps=5,
                    max_budget=0.10,
                    max_sub_sessions=10,
                    work_dir=td,
                    verbose=False,
                    tools=[note],
                    model_config={
                        "base_url": continue_server,
                        "api_key": "test-key",
                    },
                )

        assert agent.budget_used > 0.0
        assert agent.budget_used < 0.50, (
            f"Total cost ${agent.budget_used:.4f} far exceeds max_budget $0.10 — "
            f"budget was not enforced across sub-sessions"
        )

    def test_remaining_budget_passed_to_subsession(self, continue_server: str) -> None:
        """Each sub-session's KISSAgent should receive the remaining
        budget, not the full max_budget. Verify by checking that with
        a generous budget and cheap calls, multiple sub-sessions can
        run but eventually the budget is exhausted."""
        agent = RelentlessAgent("budget-remaining")
        with tempfile.TemporaryDirectory() as td:
            with pytest.raises(KISSError, match="budget"):
                agent.run(
                    model_name="gpt-4o-mini",
                    prompt_template="Keep going.",
                    max_steps=5,
                    max_budget=0.50,
                    max_sub_sessions=20,
                    work_dir=td,
                    verbose=False,
                    tools=[note],
                    model_config={
                        "base_url": continue_server,
                        "api_key": "test-key",
                    },
                )

        assert agent.total_steps >= 2
        assert agent.budget_used < 1.00, (
            f"Total cost ${agent.budget_used:.4f} greatly exceeded $0.50"
        )


_BUDGET_LINE = re.compile(r"Budget: \$[0-9.]+/\$([0-9.]+)")


def _change_on_another_thread(agent: RelentlessAgent, budget: float) -> None:
    """Change *agent*'s budget from a thread of its own, and wait for that thread."""
    thread = threading.Thread(target=agent.set_max_budget, args=(budget,))
    thread.start()
    thread.join(timeout=60)
    assert not thread.is_alive(), "the budget change never ended"


def _in_call(thread: threading.Thread, function: str) -> bool:
    """Whether the live *thread* has a call of *function* on its stack right now."""
    frame = sys._current_frames().get(cast(int, thread.ident)) if thread.is_alive() else None
    while frame is not None:
        if frame.f_code.co_name == function:
            return True
        frame = frame.f_back
    return False


def _logged(caplog: pytest.LogCaptureFixture, message: str) -> bool:
    """Whether a record captured by *caplog* says *message*."""
    return message in [record.getMessage() for record in caplog.records]


def _wait_until(condition: Callable[[], bool], deadline: float, what: str) -> None:
    """Poll *condition* until it holds; fail when the monotonic *deadline* passes first."""
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.01)


class _GivenADollarAsItsRunBegins(ChatSorcarAgent):
    """A chat agent whose task gets $1.00 once its settings are published, before its reset.

    Where the page's change lands when the amount was typed while the
    task was starting: the page sends it as soon as the task states its
    settings, and the run's thread has its reset still ahead.
    """

    def _reset(self, *args: Any, **kwargs: Any) -> None:
        _change_on_another_thread(self, 1.0)
        super()._reset(*args, **kwargs)


def _run_chat_task(
    agent: ChatSorcarAgent, server: _ScriptedServer, work_dir: str, printer: Printer | None = None,
) -> None:
    """Run *agent* with *printer* on a chat task of its own, under $0.10, against *server*."""
    agent.run(
        printer=printer,
        model_name="gpt-4o-mini",
        prompt_template="Keep working.",
        max_budget=0.10,
        work_dir=work_dir,
        verbose=False,
        tools=[note],
        append_basic_tools=False,
        use_memory=False,
        web_tools=False,
        model_config={
            "base_url": f"http://127.0.0.1:{server.server_port}/v1",
            "api_key": "test-key",
        },
    )


def _run_until_stopped(
    agent: ChatSorcarAgent, server: _ScriptedServer, work_dir: str, stops: list[BaseException],
    errors: list[BaseException],
) -> None:
    """Run *agent*'s chat task on this thread; the Stop that ends it is kept in *stops*."""
    try:
        _run_chat_task(agent, server, work_dir)
    except KeyboardInterrupt as stop:
        stops.append(stop)
    except BaseException as error:
        errors.append(error)


class _Script:
    """What one test's model server answers, and what it does while the agent waits.

    Attributes:
        plan: The answer to each request, in order: ``"note"`` (the tool
            call), ``"continue"`` (``finish(is_continue=True)``, which ends
            the session), ``"finish"`` (``finish(success=True)``) or
            ``"summary"`` (what the summarizer of a failed session says).
        at: What to do during the n-th request (1-based), on the server's
            thread: where a test changes the budget from another thread
            than the agent's.
        budgets: The cap in the ``Budget:`` line the model read last
            before each request (``None``: the request starts a session,
            its last message is the task).
    """

    def __init__(self, plan: list[str], at: dict[int, Callable[[], object]]) -> None:
        self.plan = plan
        self.at = at
        self.budgets: list[str | None] = []

    def answer(self, messages: list[dict[str, Any]]) -> dict:
        """Return the answer to the request that sent *messages*."""
        shown = _BUDGET_LINE.search(str(messages[-1].get("content", "")))
        self.budgets.append(shown.group(1) if shown else None)
        request = len(self.budgets)
        if request in self.at:
            self.at[request]()
        step = self.plan[request - 1]
        if step == "note":
            return _tool_call_response("note", {"text": "working"})
        if step == "summary":
            return _tool_call_response("finish", {"result": "<p>two notes were taken</p>"})
        return _tool_call_response("finish", {
            "success": step == "finish", "is_continue": step == "continue",
            "summary_in_html": f"the work up to request {request}",
        })


class _ScriptedServer(ThreadingHTTPServer):
    """A model server that answers by the :class:`_Script` of one test."""

    script: _Script


class _ScriptedHandler(BaseHTTPRequestHandler):
    """Answers each request with what the server's script says."""

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        messages = json.loads(self.rfile.read(length))["messages"]
        body = json.dumps(cast(_ScriptedServer, self.server).script.answer(messages)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


@pytest.fixture
def scripted_server() -> Generator[_ScriptedServer]:
    """A model server whose test sets its ``script`` before the agent runs."""
    server = _ScriptedServer(("127.0.0.1", 0), _ScriptedHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


class TestBudgetChangedWhileTheTaskRuns:
    """``set_max_budget`` is the task's budget from the next limit check on.

    Every call costs about $0.03 (see ``_tool_call_response``).  The
    budget is changed on the model server's thread while the agent waits
    for the answer to a request, so a limit check follows each change.
    """

    def _run(
        self, agent: RelentlessAgent, server: _ScriptedServer, budget: float, max_steps: int = 20,
    ) -> str:
        """Run *agent* against *server* under *budget* and return its result."""
        with tempfile.TemporaryDirectory() as td:
            return agent.run(
                model_name="gpt-4o-mini",
                prompt_template="Keep working.",
                max_steps=max_steps,
                max_budget=budget,
                work_dir=td,
                verbose=False,
                tools=[note],
                model_config={
                    "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                    "api_key": "test-key",
                },
            )

    def test_a_raised_budget_lets_the_running_session_go_on(
        self, scripted_server: _ScriptedServer,
    ) -> None:
        """Seven calls in one session cost $0.21: over the $0.10 the task started with.

        The session's own cap was $0.10 when it started; raised to $1.00
        during the second call, the task ends on its own ``finish``, and
        the ``Budget:`` line names the new cap from the next step on.
        """
        agent = RelentlessAgent("budget-raised")
        scripted_server.script = _Script(
            ["note"] * 6 + ["finish"], {2: partial(agent.set_max_budget, 1.0)},
        )
        result = yaml.safe_load(self._run(agent, scripted_server, 0.10))
        assert result["success"] is True, result
        assert scripted_server.script.budgets == [None, "0.10"] + ["1.00"] * 5
        assert 0.15 < agent.budget_used < 0.30
        assert agent.max_budget == 1.0

    def test_a_budget_lowered_below_the_spend_ends_the_task(
        self, scripted_server: _ScriptedServer,
    ) -> None:
        """Lowered to $0.05 during the third call, by when $0.06 is spent: no fourth call."""
        agent = RelentlessAgent("budget-lowered")
        scripted_server.script = _Script(["note"] * 9, {3: partial(agent.set_max_budget, 0.05)})
        with pytest.raises(KISSError, match="budget"):
            self._run(agent, scripted_server, 10.0)
        assert len(scripted_server.script.budgets) == 3
        assert agent.budget_used < 0.12

    def test_a_changed_budget_holds_for_the_sessions_that_follow(
        self, scripted_server: _ScriptedServer,
    ) -> None:
        """Three sessions of $0.06 each: the second would have ended the task at $0.10.

        The budget is raised to $0.30 while the first session's last
        call is answered, so each later session starts under it.
        """
        agent = RelentlessAgent("budget-across-sessions")
        scripted_server.script = _Script(
            ["note", "continue", "note", "continue", "note", "finish"],
            {2: partial(agent.set_max_budget, 0.30)},
        )
        result = yaml.safe_load(self._run(agent, scripted_server, 0.10))
        assert result["success"] is True, result
        assert scripted_server.script.budgets == [None, "0.10", None, "0.30", None, "0.30"]
        assert 0.15 < agent.budget_used < 0.30

    def test_a_change_that_races_a_session_start_caps_that_session(
        self, scripted_server: _ScriptedServer,
    ) -> None:
        """The budget changes after the next session's allowance was worked out.

        ``context_reset_hook`` runs at the start of the second session,
        once the agent has read its budget for it and before the
        session's agent starts: the change made there, on another thread,
        is the one the session is capped by.  Under the $0.10 it started
        with the session had $0.04 left and would have ended at its
        second call.
        """
        agent = RelentlessAgent("budget-race")
        change = partial(_change_on_another_thread, agent, 1.0)
        scripted_server.script = _Script(
            ["note", "continue", "note", "note", "note", "finish"],
            {1: partial(setattr, agent, "context_reset_hook", change)},
        )
        result = yaml.safe_load(self._run(agent, scripted_server, 0.10))
        assert result["success"] is True, result
        assert scripted_server.script.budgets == [None, "0.10", None, "1.00", "1.00", "1.00"]
        assert 0.15 < agent.budget_used < 0.30

    def test_a_budget_raised_while_a_failed_session_is_summed_up_lets_the_summary_end(
        self, scripted_server: _ScriptedServer,
    ) -> None:
        """The summarizer of a session that ran out of steps is under the task's budget.

        When it starts, $0.015 is left of $0.075, less than a call costs,
        and it needs two: its first answer calls a tool it does not have.
        """
        agent = RelentlessAgent("budget-summary")
        scripted_server.script = _Script(
            ["note", "note", "note", "summary", "finish"],
            {3: partial(_change_on_another_thread, agent, 1.00)},
        )
        result = yaml.safe_load(self._run(agent, scripted_server, 0.075, max_steps=2))
        assert result["success"] is True, result
        assert "<p>two notes were taken</p>" in result["summary"]

    @pytest.mark.parametrize("printer", [None, ConsolePrinter(io.StringIO())],
                             ids=["headless", "console"])
    def test_a_chat_task_without_a_printer_keeps_its_record(
        self, scripted_server: _ScriptedServer, printer: Printer | None,
    ) -> None:
        """The row and the stored transcript of a headless chat task follow its budget.

        The agent takes a budget for the task it is running only: not
        before its run, not under another task's id, not after its run.
        A printer that records nothing (a channel agent's console) is no
        recording either: audit P152-5, its task's settings were lost.
        """
        home = IsolatedKissHome("kiss-budget-headless-")
        try:
            agent = ChatSorcarAgent("budget-headless")
            changed = [agent.set_max_budget(1.0)]

            def change() -> None:
                changed.append(agent.set_max_budget(1.0, "another-task"))
                changed.append(agent.set_max_budget(1.0, agent.last_task_id))

            scripted_server.script = _Script(["finish"], {1: change})
            _run_chat_task(agent, scripted_server, str(home.repo), printer)
            changed.append(agent.set_max_budget(2.0))
            assert changed == [False, False, True, False]
            task_id = agent.last_task_id
            row = persistence._get_db().execute(
                "SELECT max_budget FROM task_history WHERE id = ?", (task_id,),
            ).fetchone()
            assert row[0] == 1.0
            persistence._flush_chat_events(task_id)
            stored = persistence._load_chat_events_by_task_id(task_id)
            assert stored is not None
            events = cast(list[dict[str, Any]], stored["events"])
            budgets = [e["settings"]["max_budget"] for e in events if e["type"] == "task_settings"]
            assert budgets == [0.10, 1.0]
        finally:
            home.cleanup()

    def test_a_budget_changed_before_the_run_resets_is_the_runs_budget(
        self, scripted_server: _ScriptedServer,
    ) -> None:
        """The reset of a run keeps a budget changed since its task's settings were published."""
        home = IsolatedKissHome("kiss-budget-early-")
        try:
            agent = _GivenADollarAsItsRunBegins("budget-early")
            scripted_server.script = _Script(["note", "finish"], {})
            _run_chat_task(agent, scripted_server, str(home.repo))
            assert scripted_server.script.budgets == [None, "1.00"]
            assert agent.max_budget == 1.0
        finally:
            home.cleanup()

    def test_a_run_stopped_in_its_wait_for_a_change_under_way_ends_the_tasks_budget(
        self, scripted_server: _ScriptedServer, caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Interrupted in both of its waits for a change under way, the cleanup ends the changes.

        Another connection holds the history's write lock, so the change
        stays in ``set_max_budget`` with the agent's budget lock, and the
        run's cleanup waits for that lock: there the interrupts of the
        runner's Stop land, one in each of its two attempts.
        """
        home = IsolatedKissHome("kiss-budget-stop-")
        saved = redirect_db(home.kiss_home)
        busy: list[sqlite3.Connection] = []
        threads: list[threading.Thread] = []
        errors: list[BaseException] = []
        try:
            agent = ChatSorcarAgent("budget-stop")

            def change_budget() -> None:
                try:
                    assert agent.set_max_budget(1.0), "the task ended before its budget changed"
                except BaseException as error:
                    errors.append(error)

            change = threading.Thread(target=change_budget)
            threads.append(change)
            changing = threading.Event()
            reply_threads: list[threading.Thread] = []

            def change_behind_a_busy_history() -> None:
                reply_threads.append(threading.current_thread())
                history = str(persistence._DB_PATH)
                busy.append(sqlite3.connect(history, isolation_level=None, check_same_thread=False))
                busy[0].execute("BEGIN IMMEDIATE")
                change.start()
                # The HTTP reply must not finish the run before the change owns
                # _budget_lock. The monitoring hook observes the real save call.
                if not changing.wait(20):
                    errors.append(AssertionError("the budget change never entered its save"))

            scripted_server.script = _Script(["finish"], {1: change_behind_a_busy_history})
            stops: list[BaseException] = []
            run = threading.Thread(
                target=_run_until_stopped,
                args=(agent, scripted_server, str(home.repo), stops, errors),
            )
            threads.append(run)
            caplog.set_level(logging.WARNING, logger="kiss.agents.sorcar.sorcar_agent")
            before_change = Pause(ChatSorcarAgent.set_max_budget.__code__,
                                  partial(on_thread, change))
            with Pauses(before_change, Pause(persistence._save_task_extra.__code__,
                                             partial(noted_on, change, changing))):
                run.start()
                # Deliberately delay the worker: the HTTP handler must wait too,
                # rather than letting finish race ahead and clear _budget_task.
                assert before_change.paused.wait(60)
                _wait_until(partial(_in_call, reply_threads[0], "wait"),
                            time.monotonic() + 10, "the HTTP reply to wait for the change")
                assert not changing.is_set()
                before_change.release()
                _wait_until(lambda: changing.is_set() or bool(errors), time.monotonic() + 60,
                            "the change to acquire the budget lock")
                assert not errors, errors
                # Within SQLite's 30 s busy wait, after which the change gives up.
                deadline = time.monotonic() + 25
                _wait_until(partial(_in_call, change, "_save_task_extra"), deadline,
                            "the change to wait for the history with the budget lock")
                for attempt in ("end of budget changes", "end of budget changes (retry)"):
                    # The Stop lands in the run's wait for the lock the change holds.
                    _wait_until(partial(_in_call, run, "_end_budget_changes"), deadline,
                                f"the run to wait in its {attempt}")
                    assert inject_async_exception(cast(int, run.ident), KeyboardInterrupt) == 1
                    failed = f"run cleanup step {attempt} raised"
                    _wait_until(partial(_logged, caplog, failed), deadline, failed)
        finally:
            # The write lock goes first: both threads wait for it.
            for connection in busy:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
            for thread in threads:
                if thread.ident is not None:
                    thread.join(timeout=60)
            stuck = [thread.name for thread in threads if thread.is_alive()]
            try:
                assert not stuck, stuck
                assert not errors, errors
            finally:
                for connection in busy:
                    connection.close()
                restore_db(saved)
                home.cleanup()
        assert len(stops) == 1
        assert agent.running_budget(agent.last_task_id) is None
        assert agent.set_max_budget(2.0) is False

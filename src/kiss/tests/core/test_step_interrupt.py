# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Ending the step an agent is in without stopping its task (``kiss.core.step_interrupt``).

A real :class:`KISSAgent` runs the native Anthropic adapter against the
scripted local Messages server (:mod:`local_anthropic_server`).  The
tests play the Force button of a message typed into the run: they ask
the agent's thread to end its step while a model call or a tool call is
in progress, and read what the model is sent next.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from typing import Any

import pytest

from kiss.core import step_interrupt, stop_signal, tool_interrupt
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_agent import STEP_INTERRUPTED_NOTE, KISSAgent
from kiss.core.models.stream_abort import stop_error
from kiss.tests.core import local_anthropic_server as anthropic_server
from kiss.tests.frame_watch import back_off_deadline
from kiss.tests.lock_injection import stop_as_it_takes_its_lock

_FINISH = anthropic_server.tool_use_message("finish", {"result": "<p>done</p>"}, 21_000, "toolu_9")


class _Run:
    """An agent run on a thread of its own, with a queue of messages its steps read first.

    A context manager, entered inside the server's: on the way out a run
    still going is stopped and its thread joined, so a test that failed
    midway leaves no agent calling a closed server; a run that raised
    fails the test there.
    """

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, url: str, stop: threading.Event | None = None,
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
        self.messages: list[str] = []
        self.marks: list[str] = []
        self.waiting = threading.Event()
        self.result: Any = None
        self.error: BaseException | None = None
        self.stop = stop or threading.Event()
        self.agent = KISSAgent("step-interrupt-test")
        self.agent.pre_step_hook = self.read_messages
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def __enter__(self) -> _Run:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, failure: BaseException | None, tb: object,
    ) -> None:
        """Stop a run still going, end the tool call it may be in, and wait for its thread.

        The interrupt names this run's thread: once that ended, its ident
        may be another thread's.  A run that did not end, or that raised,
        fails the test; when the test already failed, as a note on its
        failure.
        """
        if self.thread.is_alive():
            self.stop.set()
            assert self.thread.ident is not None
            tool_interrupt.interrupt_tool_call(self.thread.ident, thread=self.thread)
            self.thread.join(20)
        problem: BaseException | None = None
        if self.thread.is_alive():
            problem = AssertionError("the run did not end once stopped")
        elif self.error is not None:
            problem = self.error
        if problem is None:
            return
        if failure is None:
            raise problem
        failure.add_note(f"and the run: {problem!r}")

    def read_messages(self, model: Any) -> None:
        """The pre-step hook: hand the model what the user typed meanwhile."""
        while self.messages:
            model.add_message_to_conversation("user", f"User says: {self.messages.pop(0)}")

    def wait_tool(self) -> str:
        """Wait for a minute, as a long command does."""
        self.waiting.set()
        try:
            tool_interrupt.wait_interruptible(threading.Event(), 60)
        finally:
            # A Force interrupts this call before it asks the step to end:
            # the call returns once both landed, so that the loop, which
            # looks for the request as the call returns, cannot miss it.
            _until(lambda: step_interrupt.requested() or self.stop.is_set())
        return "waited"

    def mark(self, note: str) -> str:
        """Leave a mark.

        Args:
            note: The mark.
        """
        self.marks.append(note)
        return "marked"

    def run(self) -> None:
        """The thread's body: the run, under :attr:`stop` as the thread's stop event."""
        stop_signal.set_thread_stop_event(self.stop)
        try:
            self.result = self.agent.run(
                model_name=anthropic_server.MODEL,
                prompt_template="Wait, leave a mark, then finish.",
                tools=[self.wait_tool, self.mark],
                max_steps=5,
                max_budget=50.0,
                verbose=False,
            )
        except KeyboardInterrupt as stopped:
            self.result = stopped
        except BaseException as exc:  # noqa: BLE001 — __exit__ reports it
            self.error = exc

    def force(self) -> None:
        """What the Force button does: interrupt the running tool call, end the step.

        And interrupt once more, for a call that began in between.
        """
        assert self.thread.ident is not None
        tool_interrupt.interrupt_tool_call(self.thread.ident)
        assert step_interrupt.request(self.thread.ident)
        tool_interrupt.interrupt_tool_call(self.thread.ident)

    def force_as_the_wait_begins(self, name: str, arguments: dict[str, Any]) -> str | None:
        """A guard of the agent's tool calls: the Force lands as the wait is about to begin."""
        if name == "wait_tool":
            self.messages.append("look at this first")
            self.force()
        return None


def _streamed(requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [request for request in requests if request.get("stream")]


def _until(condition: Any) -> Any:
    """Wait for *condition* to return a true value, and return it."""
    deadline = time.monotonic() + 20
    while not (value := condition()):
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)
    return value


def _call_stop() -> threading.Event:
    """The stop event of the calling thread, which is in a model call."""
    event = stop_signal.get_thread_stop_event()
    assert event is not None
    return event


def _record_wait(event: threading.Event, outcome: list[object]) -> None:
    """Thread body: wait for *event* with no timeout; record what the wait returned or raised."""
    try:
        outcome.append(event.wait())
    except BaseException as exc:  # noqa: BLE001 — the test reports it
        outcome.append(exc)


def _results(request: dict[str, Any]) -> dict[str, str]:
    """The tool results *request* sends, by the id of their call."""
    return {
        block["tool_use_id"]: json.dumps(block["content"])
        for message in request["messages"]
        if isinstance(message["content"], list)
        for block in message["content"]
        if block.get("type") == "tool_result"
    }


def test_request_ends_the_model_call_in_flight(monkeypatch: pytest.MonkeyPatch) -> None:
    hold = threading.Event()
    held = anthropic_server.tool_use_message("mark", {"note": "never made"}, 20_000, "toolu_1")
    with anthropic_server.serve([{**held, "hold": hold}, _FINISH]) as (url, requests):
        with _Run(monkeypatch, url) as run:
            try:
                _until(lambda: len(_streamed(requests)) == 1)
                run.messages.append("look at this first")
                run.force()
                run.thread.join(20)
            finally:
                hold.set()
            assert not run.thread.is_alive()
        sent = _streamed(requests)
    # The call was dropped where it stood and the next step read the message.
    assert "done" in str(run.result)
    assert run.marks == []
    assert len(sent) == 2
    assert "User says: look at this first" in json.dumps(sent[1]["messages"])
    assert "User says" not in json.dumps(sent[0]["messages"])
    assert run.agent.step_count == 2


def test_request_during_a_tool_call_answers_the_calls_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits = anthropic_server.tool_use_message("wait_tool", {}, 20_000, "toolu_1")
    marks = anthropic_server.tool_use_message("mark", {"note": "after the wait"}, 0, "toolu_2")
    with anthropic_server.serve([{**waits, "then": [marks]}, _FINISH]) as (url, requests):
        with _Run(monkeypatch, url) as run:
            _until(run.waiting.is_set)
            run.messages.append("look at this first")
            run.force()
            run.thread.join(20)
            assert not run.thread.is_alive()
        sent = _streamed(requests)
    assert "done" in str(run.result)
    # The wait was interrupted and the call after it was not made: the
    # model reads why, and then the message.
    assert run.marks == []
    assert len(sent) == 2
    results = _results(sent[1])
    assert tool_interrupt.USER_INTERRUPTED_MESSAGE in results["toolu_1"]
    assert STEP_INTERRUPTED_NOTE in results["toolu_2"]
    assert "User says: look at this first" in json.dumps(sent[1]["messages"][-1])
    # The request was for that step: the next one ran its call.
    assert run.agent.step_count == 2


def test_request_made_as_a_tool_call_begins_keeps_it_from_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loop looks for a request before a call's guard runs; one made then still counts."""
    hold = threading.Event()
    waits = anthropic_server.tool_use_message("wait_tool", {}, 20_000, "toolu_1")
    with anthropic_server.serve([{**waits, "hold": hold}, _FINISH]) as (url, requests):
        with _Run(monkeypatch, url) as run:
            run.agent.tool_call_guard = run.force_as_the_wait_begins
            hold.set()
            run.thread.join(20)
            assert not run.thread.is_alive(), "the wait ran although its step was asked to end"
        sent = _streamed(requests)
    assert "done" in str(run.result)
    assert not run.waiting.is_set()
    assert len(sent) == 2
    assert STEP_INTERRUPTED_NOTE in _results(sent[1])["toolu_1"]
    assert "User says: look at this first" in json.dumps(sent[1]["messages"][-1])


def test_stop_of_the_run_still_stops_a_model_call(monkeypatch: pytest.MonkeyPatch) -> None:
    hold, stop = threading.Event(), threading.Event()
    held = anthropic_server.tool_use_message("mark", {"note": "never made"}, 20_000, "toolu_1")
    with anthropic_server.serve([{**held, "hold": hold}, _FINISH]) as (url, requests):
        with _Run(monkeypatch, url, stop) as run:
            try:
                _until(lambda: len(_streamed(requests)) == 1)
                stop.set()
                run.thread.join(20)
            finally:
                hold.set()
            assert not run.thread.is_alive()
        assert len(_streamed(requests)) == 1
    assert isinstance(run.result, KeyboardInterrupt)


def test_request_ends_the_wait_after_a_rate_limit_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each step is answered 429 (twice: the SDK's own retry), and the loop waits
    1, 2 and 4 s before it sends the request again; a Force ends each wait at once."""
    limited = {"error": "Rate-limited upstream, retry shortly", "status": 429}
    with anthropic_server.serve([limited] * 6 + [_FINISH]) as (url, _requests):
        with _Run(monkeypatch, url) as run:
            seen: list[float] = []
            for _ in range(3):
                seen.append(_until(lambda: back_off_deadline(run.thread.ident, seen)))
                run.force()
                _until(lambda: back_off_deadline(run.thread.ident, []) != seen[-1])
                assert time.monotonic() < seen[-1], "the Force did not end the wait"
            run.thread.join(20)
    assert "done" in str(run.result)


def test_model_call_stop_event_reports_the_request_and_the_stop_of_the_run() -> None:
    ident = threading.get_ident()
    # No agent loop runs here: nothing to ask, and a model call is an ordinary block.
    assert not step_interrupt.request(ident)
    assert not step_interrupt.requested()
    assert not step_interrupt.stop_event().is_set()
    step_interrupt.withdraw()
    with step_interrupt.model_call():
        assert stop_signal.get_thread_stop_event() is None
    stop = threading.Event()
    stop_signal.set_thread_stop_event(stop)
    try:
        with step_interrupt.scope():
            with step_interrupt.model_call():
                event = _call_stop()
                assert event is not stop
                assert not event.wait(0.12)
                # A loop run inline in a tool call has a mark of its own.
                with step_interrupt.scope():
                    assert step_interrupt.request(ident)
                    assert step_interrupt.requested()
                    step_interrupt.withdraw()
                    assert not step_interrupt.requested()
                assert step_interrupt.requested() and event.wait(5)
                step_interrupt.withdraw()
                assert not event.is_set()
                # A wait with no timeout, on a thread of its own: it ends on the request.
                waited: list[object] = []
                waiter = threading.Thread(target=_record_wait, args=(event, waited), daemon=True)
                waiter.start()
                try:
                    waiter.join(0.12)
                    assert waiter.is_alive()
                    assert step_interrupt.request(ident)
                    waiter.join(5)
                finally:
                    event.set()  # set by the request already, unless the test failed first
                assert not waiter.is_alive() and waited == [True]
            # The thread's own stop event is back once the call is over.
            assert stop_signal.get_thread_stop_event() is stop
            # A request that stands ends the next call before it is made.
            with pytest.raises(step_interrupt.StepInterrupted):
                with step_interrupt.model_call():
                    raise AssertionError("the call was made")
            # A call its stop event ended: by the request, unless the run was stopped too.
            with pytest.raises(step_interrupt.StepInterrupted):
                step_interrupt.withdraw()
                with step_interrupt.model_call():
                    step_interrupt.request(ident)
                    raise stop_error()
            with pytest.raises(KeyboardInterrupt):
                step_interrupt.withdraw()
                with step_interrupt.model_call():
                    step_interrupt.request(ident)
                    stop.set()
                    assert _call_stop().is_set()
                    raise stop_error()
            stop.clear()
            step_interrupt.withdraw()
            with step_interrupt.model_call():
                # Whoever holds the call's event may set it, as a Stop sets a thread's.
                _call_stop().set()
                assert _call_stop().is_set()
        assert not step_interrupt.request(ident)
    finally:
        stop_signal.set_thread_stop_event(None)


def _withdraw_as_a_stop_lands(outcome: list[object], over: list[bool]) -> None:
    """An agent loop stopped as it withdraws a request, then in its cleanup, the scope open."""
    with step_interrupt.scope():
        sys.setprofile(stop_as_it_takes_its_lock(threading.Event.clear, step_interrupt.withdraw))
        try:
            step_interrupt.withdraw()
            outcome.append(None)
        except KeyboardInterrupt:
            outcome.append(KeyboardInterrupt)
        finally:
            sys.setprofile(None)
        while not over:
            time.sleep(0.01)


def test_a_stop_landing_as_a_request_is_withdrawn_leaves_the_next_request_free() -> None:
    """The agent's thread withdraws a request as each step begins, and a Stop is injected into
    that thread.  One raised where the bare ``clear()`` had taken the mark's lock left it held:
    the next Force blocked in ``request`` for good, under the server's state lock."""
    outcome: list[object] = []
    over: list[bool] = []  # no Event: the injected thread must hold no lock
    loop = threading.Thread(target=_withdraw_as_a_stop_lands, args=(outcome, over), daemon=True)
    loop.start()
    try:
        _until(lambda: outcome)
        assert outcome == [KeyboardInterrupt]
        force = threading.Thread(target=step_interrupt.request, args=(loop.ident,), daemon=True)
        force.start()
        force.join(5)
        assert not force.is_alive(), "the stopped withdrawal left the mark's lock held"
    finally:
        over.append(True)
        loop.join(10)

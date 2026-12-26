# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: the Whisper fee of a transcribed audio attachment is billed to the task.

Anthropic takes no audio, so an audio attachment sent to a Claude model
is transcribed with OpenAI's ``whisper-1`` on the user's OpenAI key
first.  OpenAI bills that call by the minute of audio ("$0.006 / minute",
https://developers.openai.com/api/docs/pricing, read 2026-12-03) for the
``usage.seconds`` of the ``verbose_json`` reply, and the task that caused
it has to show it: in the cost of the model call the
transcript was made for, in the budget, and as ``transcription_cost`` on
that call's ``llm_call`` event.

No mocks: a local server answers ``POST /v1/audio/transcriptions`` to the
real OpenAI SDK (``OPENAI_BASE_URL``), and the scripted Messages stand-ins
answer the real Anthropic SDK under a real ``KISSAgent``.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
import uuid
from collections.abc import Callable, Generator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import FrameType
from typing import Any

import pytest

from kiss.core import stop_signal
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import BudgetExceededError, KISSError, ModelRefusalError
from kiss.core.models import model_families
from kiss.core.models.model import (
    Attachment,
    collect_transcription_fees,
    open_transcription_fees,
    transcribe_audio,
)
from kiss.core.models.model_info import calculate_cost
from kiss.core.models.stream_abort import RequestAbortWatchdog
from kiss.core.prompt_cache_keepalive import PromptCacheKeepAlive
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.core import local_anthropic_server as anthropic_server
from kiss.tests.core.models.anthropic_sse_harness import ScriptedAnthropicServer, sse
from kiss.tests.core.models.test_anthropic_refusal_billing import _refusal, _request
from kiss.tests.core.models.test_bedrock_cost_end_to_end import _RecordingPrinter

_RATE = 0.006 / 60  # USD per second: the page's rate, restated here on purpose
_FEE = 90 * _RATE
_TEXT = "hello from the clip"
# The shape of the API reference's verbose_json example: the billed
# seconds are the duration rounded up to a whole second.
_VERBOSE_REPLY = {
    "task": "transcribe",
    "language": "english",
    "duration": 89.32,
    "text": f"  {_TEXT} \n",
    "usage": {"type": "duration", "seconds": 90},
}
_FINISH = anthropic_server.tool_use_message("finish", {"result": "done"}, 1100, "toolu_2")
_NOTE_THEN_FINISH = [
    anthropic_server.tool_use_message("note", {"text": "heard"}, 1000, "toolu_1"),
    _FINISH,
]


class _Whisper(BaseHTTPRequestHandler):
    """A transcription endpoint answering every request with ``reply``.

    A dict is sent as JSON (the ``verbose_json`` shape), a string as plain text.
    """

    reply: dict[str, Any] | str = _VERBOSE_REPLY
    status = 200
    bodies: list[bytes] = []

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        self.bodies.append(self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)))
        plain = isinstance(self.reply, str)
        body = (self.reply if isinstance(self.reply, str) else json.dumps(self.reply)).encode()
        self.send_response(self.status)
        self.send_header("Content-Type", "text/plain" if plain else "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


@pytest.fixture
def whisper(monkeypatch: pytest.MonkeyPatch) -> Generator[type[_Whisper]]:
    """Serve a local Whisper endpoint for one test; yield its handler (``reply``, ``bodies``)."""
    handler = type("_WhisperOfOneTest", (_Whisper,), {"bodies": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local")
    try:
        yield handler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def _clip() -> bytes:
    """Audio bytes no other test uses (transcripts are remembered per clip)."""
    return b"RIFF\x24\x00\x00\x00WAVE" + uuid.uuid4().bytes


def note(text: str) -> str:
    """Record a note.

    Args:
        text: The note.
    """
    return "noted " + text


def _run(
    monkeypatch: pytest.MonkeyPatch,
    script: list[dict[str, Any]],
    clip: bytes,
    error: type[Exception] | None = None,
    max_budget: float = 1.0,
    task_budget: Callable[[], tuple[float, float]] | None = None,
) -> tuple[KISSAgent, list[dict[str, Any]], list[dict[str, Any]]]:
    """Run a real agent on *script* with *clip* attached to its prompt.

    Args:
        script: The scripted Messages turns; ``{"error": ...}`` is a 400.
        clip: The audio attached to the prompt.
        error: What the run is expected to raise, if anything.
        max_budget: The run's budget (USD).
        task_budget: The agent's ``budget_status_hook``: the run is a session of that task.

    Returns:
        The agent, the ``llm_call`` events it emitted and the Messages requests.
    """
    monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
    # The run stays on its model whatever providers this machine has keys for.
    monkeypatch.setenv(model_families.PIN_TASK_MODEL_ENV, "1")
    printer = _RecordingPrinter()
    agent = KISSAgent("transcription-fee")
    agent.budget_status_hook = task_budget
    with anthropic_server.serve(script) as (url, requests):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        try:
            agent.run(
                model_name=anthropic_server.MODEL,
                prompt_template="What does the recording say?",
                attachments=[Attachment(clip, "audio/wav")],
                tools=[note],
                max_steps=5,
                max_budget=max_budget,
                verbose=False,
                printer=printer,
            )
            assert error is None, "the run was expected to fail"
        except Exception as raised:
            if error is None or not isinstance(raised, error):
                raise
    calls = [event for event in printer.events if event["type"] == "llm_call"]
    return agent, calls, list(requests)


def _check_books(agent: KISSAgent, calls: list[dict[str, Any]], model: str) -> None:
    """The events add up to the agent's totals; each cost is its tokens' price plus its fee."""
    assert agent.budget_used == pytest.approx(sum(call["cost"] for call in calls))
    tokens = ("input_tokens", "output_tokens", "cache_read", "cache_write")
    assert agent.total_tokens_used == sum(call[key] for call in calls for key in tokens)
    for call in calls:
        priced = calculate_cost(model, *(call[key] for key in tokens))
        assert call["cost"] - call.get("transcription_cost", 0.0) == pytest.approx(priced)


def _prompt_blocks(request: dict[str, Any]) -> list[str]:
    """The text blocks of the first message of one Messages request."""
    return [block["text"] for block in request["messages"][0]["content"] if "text" in block]


def test_transcribe_audio_returns_the_text_and_records_the_fee_for_the_open_collector(
    whisper: type[_Whisper],
) -> None:
    """The innermost collector open on the thread gets the fee; without one nothing is kept.

    The seconds billed are the reply's ``usage.seconds``, or its ``duration`` without one.
    """
    with collect_transcription_fees() as outer:
        with collect_transcription_fees() as inner:
            assert transcribe_audio(_clip(), "audio/wav") == _TEXT
        whisper.reply = {"text": _TEXT, "duration": 12.5}
        assert transcribe_audio(_clip(), "audio/wav") == _TEXT
    assert transcribe_audio(_clip(), "audio/wav") == _TEXT

    assert inner == [pytest.approx(_FEE)]
    assert outer == [pytest.approx(12.5 * _RATE)]
    assert len(whisper.bodies) == 3
    assert all(b"verbose_json" in body and b"whisper-1" in body for body in whisper.bodies)


def test_a_stop_as_the_answered_request_is_torn_down_keeps_its_fee(
    whisper: type[_Whisper],
) -> None:
    """A Stop landing once Whisper has answered still records the fee; a refused request has none.

    The fee was recorded after the request's watchdog and client were
    left, so a Stop raised in that teardown dropped a call OpenAI billed.
    """

    def stop_as_the_watchdog_is_left(frame: FrameType, event: str, arg: Any) -> None:
        """Deliver the Stop as the answered request's watchdog has been disarmed."""
        if event == "return" and frame.f_code is RequestAbortWatchdog.__exit__.__code__:
            sys.setprofile(None)
            inject_async_exception(threading.get_ident(), KeyboardInterrupt)

    with collect_transcription_fees() as fees:
        previous = sys.getprofile()
        sys.setprofile(stop_as_the_watchdog_is_left)
        try:
            with pytest.raises(KeyboardInterrupt):
                transcribe_audio(_clip(), "audio/wav")
        finally:
            sys.setprofile(previous)
        assert fees == [pytest.approx(_FEE)]

        whisper.status = 400
        with pytest.raises(RuntimeError, match="Audio transcription failed"):
            transcribe_audio(_clip(), "audio/wav")
    assert fees == [pytest.approx(_FEE)]


def test_a_stop_pressed_before_the_request_sends_no_audio(whisper: type[_Whisper]) -> None:
    """A Stop set while the client was got ready is found before the clip leaves the machine.

    The watchdog first looks 100 ms after it is armed: a fast endpoint
    had answered by then, and the stopped task's audio was sent and paid.
    """
    stop = threading.Event()
    stop.set()
    stop_signal.set_thread_stop_event(stop)
    try:
        with collect_transcription_fees() as fees, pytest.raises(KeyboardInterrupt):
            transcribe_audio(_clip(), "audio/wav")
    finally:
        stop_signal.set_thread_stop_event(None)
    assert whisper.bodies == [] and fees == []


def test_the_fee_joins_the_first_call_once_and_a_remembered_clip_costs_nothing(
    monkeypatch: pytest.MonkeyPatch, whisper: type[_Whisper]
) -> None:
    """Fee = duration x rate on the call the transcript was made for; a cache hit is free."""
    clip = _clip()

    agent, calls, requests = _run(monkeypatch, _NOTE_THEN_FINISH, clip)

    assert f"[Audio transcription]\n{_TEXT}" in _prompt_blocks(requests[0])
    assert [call.get("transcription_cost") for call in calls] == [pytest.approx(_FEE), None]
    assert calls[0]["cost"] == pytest.approx(
        calculate_cost(anthropic_server.MODEL, 1000, 30, 0, 0) + _FEE
    )
    _check_books(agent, calls, anthropic_server.MODEL)

    again, calls, _ = _run(monkeypatch, _NOTE_THEN_FINISH, clip)

    assert len(whisper.bodies) == 1, "the clip was transcribed (and paid for) once"
    assert [call.get("transcription_cost") for call in calls] == [None, None]
    _check_books(again, calls, anthropic_server.MODEL)


@pytest.mark.parametrize(
    "reply",
    [
        {"text": _TEXT},
        {"text": _TEXT, "duration": "soon"},
        {"text": _TEXT, "duration": -1},
        {"text": _TEXT, "duration": float("inf")},
        _TEXT,
    ],
    ids=["missing", "not-a-number", "negative", "infinite", "plain-text-reply"],
)
def test_a_transcription_without_a_usable_duration_bills_nothing_and_the_run_goes_on(
    monkeypatch: pytest.MonkeyPatch,
    whisper: type[_Whisper],
    caplog: pytest.LogCaptureFixture,
    reply: dict[str, Any] | str,
) -> None:
    """Billing never fails a request: the transcript is used, a warning says no fee was counted."""
    whisper.reply = reply
    with caplog.at_level(logging.WARNING, logger="kiss.core.models.model"):
        agent, calls, requests = _run(monkeypatch, [_FINISH], _clip())

    assert f"[Audio transcription]\n{_TEXT}" in _prompt_blocks(requests[0])
    assert len(calls) == 1 and "transcription_cost" not in calls[0]
    _check_books(agent, calls, anthropic_server.MODEL)
    assert "not billed" in caplog.text


def test_a_call_that_failed_unbilled_leaves_the_fee_to_the_next_billed_call(
    monkeypatch: pytest.MonkeyPatch, whisper: type[_Whisper]
) -> None:
    """The first request is rejected (no usage, no event); the retry's call carries the fee."""
    agent, calls, requests = _run(monkeypatch, [{"error": "scripted failure"}, _FINISH], _clip())

    assert len(requests) == 2 and len(whisper.bodies) == 1
    assert [call.get("transcription_cost") for call in calls] == [pytest.approx(_FEE)]
    _check_books(agent, calls, anthropic_server.MODEL)


def _a_task_half_a_fee_from_its_cap() -> tuple[float, float]:
    """The ``(spent, max)`` of a task whose other sessions left half a fee of its budget."""
    return 5.0 - _FEE / 2, 5.0


@pytest.mark.parametrize("spent", ["session", "task"])
def test_a_fee_that_spends_the_budget_admits_no_call(
    monkeypatch: pytest.MonkeyPatch, whisper: type[_Whisper], spent: str
) -> None:
    """The prompt's transcript is paid for before the first request: with the fee the budget
    of the session, or of its task, is spent, and no request is sent, first try or retry."""
    agent, calls, requests = _run(
        monkeypatch,
        [{"error": "scripted failure"}, _FINISH],
        _clip(),
        BudgetExceededError,
        max_budget=_FEE / 2 if spent == "session" else 1.0,
        task_budget=_a_task_half_a_fee_from_its_cap if spent == "task" else None,
    )

    assert requests == [] and len(whisper.bodies) == 1
    assert len(calls) == 1
    assert calls[0]["cost"] == calls[0]["transcription_cost"] == pytest.approx(_FEE)
    assert agent.total_tokens_used == 0
    _check_books(agent, calls, anthropic_server.MODEL)
    # Nor does the keep-alive ping once fees no call is billed for yet have spent a budget:
    # the session's holds one more fee, the task's does not.
    agent.max_budget = _FEE * 2.5
    with collect_transcription_fees() as agent._transcription_fees:
        assert agent._budget_allows_ping([])
        transcribe_audio(_clip(), "audio/wav")
        assert agent._budget_allows_ping([]) is (spent == "session")
        transcribe_audio(_clip(), "audio/wav")
        assert not agent._budget_allows_ping([])


def test_a_run_that_ends_without_a_billed_call_still_pays_the_fee(
    monkeypatch: pytest.MonkeyPatch, whisper: type[_Whisper]
) -> None:
    """Every request fails: the fee is the run's whole cost, on a record of no tokens."""
    agent, calls, _ = _run(monkeypatch, [{"error": "scripted failure"}], _clip(), KISSError)

    assert len(whisper.bodies) == 1
    assert len(calls) == 1
    assert calls[0]["cost"] == calls[0]["transcription_cost"] == pytest.approx(_FEE)
    assert agent.total_tokens_used == 0
    _check_books(agent, calls, anthropic_server.MODEL)


def test_a_refusal_anthropic_does_not_bill_still_pays_the_fee(
    monkeypatch: pytest.MonkeyPatch, whisper: type[_Whisper]
) -> None:
    """The fee is OpenAI's charge: a model call priced at factor 0 costs exactly the fee."""
    model = "claude-fable-5-2"
    monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
    monkeypatch.setenv(model_families.PIN_TASK_MODEL_ENV, "1")
    events = _request(_refusal("cyber"), model=model)
    printer = _RecordingPrinter()
    agent = KISSAgent("transcription-fee-refused")
    with ScriptedAnthropicServer([sse(event["type"], event) for event in events]) as server:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", server.base_url)
        with pytest.raises(ModelRefusalError):
            agent.run(
                model_name=model,
                prompt_template="What does the recording say?",
                attachments=[Attachment(_clip(), "audio/wav")],
                max_steps=5,
                max_budget=1.0,
                verbose=False,
                printer=printer,
            )
    calls = [event for event in printer.events if event["type"] == "llm_call"]

    assert [call["stop_reason"] for call in calls] == ["refusal", "refusal"]
    assert [call["cost"] for call in calls] == [pytest.approx(_FEE), 0.0]
    assert calls[0]["transcription_cost"] == pytest.approx(_FEE)
    assert agent.budget_used == pytest.approx(_FEE)


class _ReTranscribingModel:
    """A model whose keep-alive ping converts audio again, its transcript being forgotten.

    The ping transcribes one clip through the real :func:`transcribe_audio`
    (as ``AnthropicModel.keep_prompt_cache_warm`` does when it rebuilds the
    request) and reports that no further ping is needed.
    """

    def __init__(self) -> None:
        self.pings = 0

    def keep_prompt_cache_warm(self, function_map: Any, tools_schema: Any) -> None:
        self.pings += 1
        transcribe_audio(_clip(), "audio/wav")


def _ping_once(model: _ReTranscribingModel, whisper: type[_Whisper], transcripts: int) -> None:
    """Run a keep-alive whose first ping is due at once; leave when it has paid for a transcript."""
    with PromptCacheKeepAlive(model, {}, None, cache_touched_at=0.0):
        deadline = time.time() + 10
        while len(whisper.bodies) < transcripts and time.time() < deadline:
            time.sleep(0.01)
    # ``__exit__`` has joined the ping thread: the ping is over.


def test_a_transcription_paid_on_the_keep_alive_thread_joins_the_collector_of_its_run(
    whisper: type[_Whisper],
) -> None:
    """The ping thread hands its fee to the collector open where the keep-alive was created.

    The collector is per thread, and the prompt-cache keep-alive pings on
    a thread of its own: a clip it has to transcribe again was paid for
    and counted nowhere.  Without a collector on the creating thread the
    fee is kept nowhere, as for any other transcription.
    """
    model = _ReTranscribingModel()
    with collect_transcription_fees() as fees:
        _ping_once(model, whisper, 1)
        assert fees == [pytest.approx(_FEE)]
        assert open_transcription_fees() is fees
    assert open_transcription_fees() is None

    _ping_once(model, whisper, 2)
    assert model.pings == 2 and len(whisper.bodies) == 2
    assert fees == [pytest.approx(_FEE)]

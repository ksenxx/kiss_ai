# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audio an Anthropic conversation carries raw is transcribed once, not on every request.

Anthropic takes no audio, so audio goes in as a Whisper transcript.  The
conversation keeps the audio raw, as an ``attachments`` entry (the files
a user attaches to a queued follow-up, or a conversation handed over
from Gemini) or as an OpenAI ``input_audio`` part (handed over from an
OpenAI model), and the adapter converts it again for every request.  So
every agent step and every prompt-cache keep-alive ping paid for one
more Whisper call (not stop-aware, up to 120 s per attempt), and a
transcript that came back different changed the prompt bytes and so
missed the prompt cache.

Real local endpoints stand in for both APIs: the Anthropic Messages
endpoint (``ANTHROPIC_BASE_URL``) answers two keep-alive pings, and the
Whisper endpoint (``OPENAI_BASE_URL``) numbers its transcripts, so a
second transcription would show in the second ping's prompt.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Generator
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from kiss.core import prompt_cache_keepalive, stop_signal
from kiss.core.models import anthropic_model
from kiss.core.models.anthropic_model import AnthropicModel
from kiss.core.models.model import (
    WHISPER_USD_PER_SECOND,
    Attachment,
    _record_transcription_fee,
    collect_transcription_fees,
)
from kiss.core.models.openai_compatible_model import OpenAICompatibleModel
from kiss.core.models.stream_abort import make_pool_abortable
from kiss.tests.core import local_anthropic_server as anthropic_server
from kiss.tests.server.pause import Pause

_FIRST_TRANSCRIPT = "[Audio transcription]\ntranscript 1"
_CLIP_SECONDS = 20.0


class _NumberingWhisper(BaseHTTPRequestHandler):
    """A Whisper endpoint answering the n-th transcription with ``transcript n``.

    Each answer is billed for ``_CLIP_SECONDS`` of audio.  It is sent once
    ``gate`` is set, when a test gives it one.
    """

    paths: list[str] = []
    gate: threading.Event | None = None

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
        self.paths.append(self.path)
        text = f"transcript {len(self.paths)}"
        if self.gate is not None:
            self.gate.wait(30)
        body = json.dumps({"text": text, "duration": _CLIP_SECONDS}).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            pass  # the client gave the request up while it waited at the gate

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


@pytest.fixture
def whisper(monkeypatch: pytest.MonkeyPatch) -> Generator[list[str]]:
    """Serve a local Whisper endpoint for one test; yield the paths it was asked for."""
    paths: list[str] = []
    handler = type("_Whisper", (_NumberingWhisper,), {"paths": paths})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local")
    try:
        yield paths
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def _clip() -> bytes:
    """Audio bytes no other test uses (transcripts are remembered per clip)."""
    return b"RIFF\x24\x00\x00\x00WAVE" + uuid.uuid4().bytes


def _transcripts(request: dict[str, Any]) -> list[str]:
    """The audio transcription blocks of one recorded Messages request."""
    return [
        block["text"]
        for message in request["messages"]
        if isinstance(message["content"], list)
        for block in message["content"]
        if block.get("type") == "text" and block["text"].startswith("[Audio transcription]")
    ]


def _ping_twice(
    monkeypatch: pytest.MonkeyPatch, conversation: list[dict[str, Any]] | None, clip: bytes,
) -> list[dict[str, Any]]:
    """Send two keep-alive pings over a conversation carrying *clip*; return the requests.

    With *conversation* ``None`` the clip comes as the files a user attached
    to a queued follow-up message; otherwise *conversation* is handed over
    the way ``KISSAgent`` does on a model switch.
    """
    with anthropic_server.serve([]) as (url, requests):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        model = AnthropicModel(anthropic_server.MODEL, api_key="local")
        model.initialize("Summarize the recording.")
        if conversation is None:
            model.add_message_to_conversation(
                "user",
                "[files the user attached to the message(s) above]",
                attachments=[Attachment(clip, "audio/wav")],
            )
        else:
            model.conversation = conversation
        model.keep_prompt_cache_warm({})
        model.keep_prompt_cache_warm({})
    return list(requests)


def test_audio_a_user_attached_mid_task_is_transcribed_once(
    monkeypatch: pytest.MonkeyPatch, whisper: list[str],
) -> None:
    """An attachment message: one Whisper call, the same transcript in both prompts."""
    requests = _ping_twice(monkeypatch, None, _clip())

    assert whisper == ["/v1/audio/transcriptions"], f"{len(whisper)} Whisper calls for one clip"
    assert [_transcripts(request) for request in requests] == [[_FIRST_TRANSCRIPT]] * 2


def test_audio_handed_over_from_an_openai_model_is_transcribed_once(
    monkeypatch: pytest.MonkeyPatch, whisper: list[str],
) -> None:
    """An OpenAI ``input_audio`` part handed over: one Whisper call, a stable prompt."""
    clip = _clip()
    source = OpenAICompatibleModel("gpt-audio", base_url="http://127.0.0.1:9", api_key="unused")
    source.initialize("What does the recording say?", attachments=[Attachment(clip, "audio/wav")])
    assert any(
        part.get("type") == "input_audio" for part in source.conversation[-1]["content"]
    )

    requests = _ping_twice(monkeypatch, list(source.conversation), clip)

    assert whisper == ["/v1/audio/transcriptions"], f"{len(whisper)} Whisper calls for one clip"
    assert [_transcripts(request) for request in requests] == [[_FIRST_TRANSCRIPT]] * 2


def test_a_ping_given_up_while_its_audio_was_transcribed_is_not_sent(
    monkeypatch: pytest.MonkeyPatch, whisper: list[str]
) -> None:
    """The tool call ends while a ping's request waits for the first of two transcripts.

    The keep-alive's stop cuts that transcription and the ping thread is gone when the
    stop returns: it used to be given up after a minute and to go on alone, paying for
    the second transcript and handing both fees to a run that may have closed its books.
    No ping is sent either (it would go out beside the agent's next request, through the
    same client, with nobody left to bill it), and the task's own stop event stays unset.
    """
    gate = threading.Event()
    monkeypatch.setattr(_NumberingWhisper, "gate", gate)
    task_stop = threading.Event()
    outer_stop = stop_signal.get_thread_stop_event()
    stop_signal.set_thread_stop_event(task_stop)
    try:
        with anthropic_server.serve([]) as (url, requests), collect_transcription_fees() as fees:
            monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
            model = AnthropicModel(anthropic_server.MODEL, api_key="local")
            model.initialize("Summarize the recordings.")
            clips = [Attachment(_clip(), "audio/wav") for _ in range(2)]
            model.add_message_to_conversation("user", "[attached]", attachments=clips)
            keep_alive = prompt_cache_keepalive.PromptCacheKeepAlive(model, {}, None, 0.0)
            try:
                with keep_alive:  # the first ping is due at once; the tool call ends ...
                    deadline = time.monotonic() + 10
                    while not whisper and time.monotonic() < deadline:
                        time.sleep(0.01)  # ... once the first transcription is under way
                keep_alive.stop()  # the caller's own, after the block's
                assert not keep_alive._thread.is_alive()
                assert whisper == ["/v1/audio/transcriptions"] and fees == []
            finally:
                gate.set()
            assert requests == [] and keep_alive.responses == [] and not task_stop.is_set()
            # Both clips are left to the agent: its next request pays for each once.
            assert model.keep_prompt_cache_warm({}) is not None
            assert fees == [pytest.approx(_CLIP_SECONDS * WHISPER_USD_PER_SECOND)] * 2
    finally:
        stop_signal.set_thread_stop_event(outer_stop)
    assert len(whisper) == 3
    assert [_transcripts(request) for request in requests] == [
        [f"[Audio transcription]\ntranscript {n}" for n in (2, 3)]
    ]


def _after_the_first(whisper: list[str], _frame_locals: dict[str, Any]) -> bool:
    """``Pause`` matcher: a call made once the first transcription was requested."""
    return len(whisper) == 1


def test_a_ping_given_up_while_its_next_transcription_is_set_up_starts_none(
    monkeypatch: pytest.MonkeyPatch, whisper: list[str]
) -> None:
    """The tool call ends between a ping's two transcriptions, as the second builds its client.

    The second one read the keep-alive's stop only before that setup, and its watchdog
    first looks 100 ms after it starts: the request was sent, answered and paid within
    that time, after the stop had returned.  The first transcript's fee is the task's.
    """
    with anthropic_server.serve([]) as (url, requests), collect_transcription_fees() as fees:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        model = AnthropicModel(anthropic_server.MODEL, api_key="local")
        model.initialize("Summarize the recordings.")
        clips = [Attachment(_clip(), "audio/wav") for _ in range(2)]
        model.add_message_to_conversation("user", "[attached]", attachments=clips)
        keep_alive = prompt_cache_keepalive.PromptCacheKeepAlive(model, {}, None, 0.0)
        with Pause(make_pool_abortable.__code__, partial(_after_the_first, whisper)) as setup:
            with keep_alive:  # the first ping is due at once
                try:  # released before the block's own join of the ping, on every path
                    assert setup.paused.wait(10), "the second transcription was never set up"
                    keep_alive._stop.set()  # what ``stop()`` does first; its wait follows
                finally:
                    setup.release()
            assert not keep_alive._thread.is_alive()
        assert whisper == ["/v1/audio/transcriptions"]
        assert fees == [pytest.approx(_CLIP_SECONDS * WHISPER_USD_PER_SECOND)]
        assert requests == [] and keep_alive.responses == []


def _stop_the_task(stop: threading.Event, _frame_locals: dict[str, Any]) -> bool:
    """``Pause`` matcher: press Stop as the answered transcription is billed, and go on."""
    stop.set()
    return False


@pytest.mark.parametrize("on_ping", [False, True], ids=["agent request", "keep-alive ping"])
def test_a_task_stopped_as_its_transcript_is_answered_sends_no_request(
    monkeypatch: pytest.MonkeyPatch, whisper: list[str], on_ping: bool
) -> None:
    """A Stop that lands once Whisper has answered keeps the paid transcript and sends nothing.

    The watchdog looks for a Stop every 100 ms, so a fast reply is taken
    under one: the stopped task then sent its request, or its keep-alive
    the ping, with the transcript in it.  Now the transcript is
    remembered and billed once, the agent's request raises the Stop and
    the ping is dropped; once the task goes on, its next request carries
    the transcript without a second Whisper call.
    """
    task_stop = threading.Event()
    outer_stop = stop_signal.get_thread_stop_event()
    stop_signal.set_thread_stop_event(task_stop)
    try:
        with anthropic_server.serve([]) as (url, requests), collect_transcription_fees() as fees:
            monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
            model = AnthropicModel(anthropic_server.MODEL, api_key="local")
            model.initialize("Summarize the recording.")
            model.add_message_to_conversation(
                "user", "[attached]", attachments=[Attachment(_clip(), "audio/wav")]
            )
            with Pause(_record_transcription_fee.__code__, partial(_stop_the_task, task_stop)):
                if on_ping:
                    keep_alive = prompt_cache_keepalive.PromptCacheKeepAlive(
                        model, {}, None, 0.0, max_pings=1
                    )
                    with keep_alive:  # the ping is due at once
                        assert task_stop.wait(10), "the ping transcribed nothing"
                    assert not keep_alive._thread.is_alive() and keep_alive.responses == []
                else:
                    with pytest.raises(KeyboardInterrupt):
                        model.generate_and_process_with_tools({})
            assert requests == [] and len(whisper) == 1
            assert fees == [pytest.approx(_CLIP_SECONDS * WHISPER_USD_PER_SECOND)]
            task_stop.clear()  # the task goes on
            assert model.keep_prompt_cache_warm({}) is not None
        assert len(whisper) == 1 and len(fees) == 1
        assert [_transcripts(request) for request in requests] == [[_FIRST_TRANSCRIPT]]
    finally:
        stop_signal.set_thread_stop_event(outer_stop)


def test_the_transcript_cache_forgets_the_clip_used_longest_ago(whisper: list[str]) -> None:
    """The process-wide cache is bounded: the daemon lives for days, its clips do not.

    Once ``_TRANSCRIPT_CACHE_SIZE`` other clips were transcribed, the
    clip used longest ago is transcribed again; one used since is not.
    """
    size = anthropic_model._TRANSCRIPT_CACHE_SIZE
    first, *rest = [Attachment(_clip(), "audio/wav") for _ in range(size + 1)]
    anthropic_model._transcript(first)
    for clip in rest[:-1]:
        anthropic_model._transcript(clip)
    anthropic_model._transcript(first)  # used again: the newest now
    anthropic_model._transcript(rest[-1])  # one more clip than the cache holds
    calls = len(whisper)
    assert calls == len(rest) + 1

    anthropic_model._transcript(first)
    assert len(whisper) == calls, "a clip used since the others was transcribed again"
    anthropic_model._transcript(rest[0])
    assert len(whisper) == calls + 1, "the clip used longest ago is still remembered"

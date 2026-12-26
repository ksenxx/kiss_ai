# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a dictation in flight does not hold up the same page's next command.

A connection's commands are dispatched one after another, and
``voiceTranscribe`` is a network round-trip to the transcription model
(plus, on first use, the speaker model's download).  Serviced inline,
one dictation held the page's next ``stop`` / ``submit`` /
``activeTasksQuery`` until the transcript came back (V2-6); the reply
now goes out from a background task, like the app probes.

Real daemon over its local WSS endpoint, one real client; the
transcription API is a local HTTP stand-in that holds each request
until the test releases it, so the ordering is observable.
"""

from __future__ import annotations

import asyncio
import base64
import http.server
import json
import threading
from typing import Any, cast

from kiss.core import config as config_module
from kiss.tests.server.conftest import environ
from kiss.tests.server.test_voice_dual_check import _tone_pcm
from kiss.tests.server.two_client_harness import TwoClientHarness


class _HoldingOpenAiServer(http.server.ThreadingHTTPServer):
    """A chat-completions endpoint that answers an empty transcript once released."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _HoldingHandler)
        self.hits = 0
        self.entered = threading.Event()
        self.release = threading.Event()


class _HoldingHandler(http.server.BaseHTTPRequestHandler):
    #: Bounds each socket read and write of a connection.
    timeout = 60

    def do_POST(self) -> None:  # noqa: N802 — http.server API
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        server = cast(_HoldingOpenAiServer, self.server)
        server.hits += 1
        server.entered.set()
        server.release.wait(60)
        body = json.dumps({
            "id": "chatcmpl-held", "object": "chat.completion", "created": 0,
            "model": "gpt-audio",
            "choices": [{
                "index": 0, "finish_reason": "stop",
                # An empty transcript: nothing to submit, and no
                # speaker identification (the speaker model download).
                "message": {
                    "role": "assistant",
                    "content": json.dumps({"language": "en", "text": ""}),
                },
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 — http.server API
        pass


class VoiceTranscribeInBackgroundTest(TwoClientHarness):
    """``activeTasksQuery`` sent right after a dictation is answered first."""

    def setUp(self) -> None:
        super().setUp()
        self.api = _HoldingOpenAiServer()
        self.addCleanup(self.api.server_close)
        thread = threading.Thread(target=self.api.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 10)
        self.addCleanup(self.api.shutdown)
        self.addCleanup(self.api.release.set)
        self.enterContext(environ(
            OPENAI_BASE_URL=f"http://127.0.0.1:{self.api.server_address[1]}/v1",
            OPENAI_API_KEY="sk-kiss-background-voice-test",
        ))
        # No listed language (KISS_VOICE_LANGUAGES): only gpt-audio, on the local server.
        config = config_module.DEFAULT_CONFIG
        self.addCleanup(setattr, config, "voice_languages", config.voice_languages)
        config.voice_languages = ""

    def _pending_voice(self) -> dict[str, Any]:
        """Return a copy of the daemon's pending voice replies, read on its loop."""
        loop = self.server._loop
        assert loop is not None

        async def read() -> dict[str, Any]:
            return dict(self.server._server_api._pending_voice)

        return asyncio.run_coroutine_threadsafe(read(), loop).result(10)

    def test_active_tasks_query_is_answered_before_the_transcript(self) -> None:
        client = self.open_client("a")
        client.ready()
        self.wait_event(client, "models")

        client.send({
            "type": "voiceTranscribe", "tabId": client.tab_id,
            "audio": base64.b64encode(_tone_pcm(1.0)).decode("ascii"),
        })
        client.send({"type": "activeTasksQuery"})
        self.wait_event(client, "activeTasksResponse")
        self.assertTrue(self.api.entered.wait(30), "the transcription API was never asked")
        self.assertEqual(client.of_type("voiceSpeech"), [])

        self.api.release.set()
        speech = self.wait_event(client, "voiceSpeech", timeout=60.0)
        self.assertEqual(speech["text"], "")
        replies = [e for e in client.events if e["type"] in ("activeTasksResponse", "voiceSpeech")]
        self.assertEqual(replies[0]["type"], "activeTasksResponse")

    def test_a_later_dictation_is_answered_after_an_earlier_one(self) -> None:
        """The page's ``voiceSpeech`` replies keep the order of its ``voiceTranscribe`` sends.

        ``voice.js`` pairs each reply with the OLDEST of its outstanding
        rounds, so a second dictation answered first (here one with no
        audio, which needs no transcription) would take the first
        round's conversation and hand its own to the first's transcript.
        """
        client = self.open_client("a")
        client.ready()
        self.wait_event(client, "models")

        client.send({
            "type": "voiceTranscribe", "tabId": client.tab_id, "round": 1,
            "audio": base64.b64encode(_tone_pcm(1.0)).decode("ascii"),
        })
        client.send({"type": "voiceTranscribe", "tabId": client.tab_id, "round": 2, "audio": ""})
        client.send({"type": "activeTasksQuery"})
        self.wait_event(client, "activeTasksResponse")
        self.assertTrue(self.api.entered.wait(30), "the first dictation never reached the API")
        client.send({"type": "ping"})
        self.wait_event(client, "pong")
        self.assertEqual(
            client.of_type("voiceSpeech"), [],
            "the second dictation was answered before the first",
        )
        self.api.release.set()
        self.wait_for(
            lambda: len(client.of_type("voiceSpeech")) == 2, timeout=60.0,
            what="both dictations answered",
        )
        self.assertEqual([e["round"] for e in client.of_type("voiceSpeech")], [1, 2])

    def test_a_dictation_arriving_while_the_daemon_stops_is_dropped_unrun(self) -> None:
        """Once the background replies are cancelled at shutdown, a dictation spawns none.

        ``stop_async`` cancels the background replies before it closes
        the listeners, so a frame can still arrive in between; it must
        not start a transcription the shutdown will not wait for.  The
        same step is taken here on the live daemon, then the dictation
        is sent: the transcription API is never asked and the page's
        later ``ping`` is still answered.
        """
        client = self.open_client("a")
        client.ready()
        self.wait_event(client, "models")
        api = self.server._server_api
        loop = self.server._loop
        assert loop is not None
        asyncio.run_coroutine_threadsafe(api.cancel_background_replies(), loop).result(10)
        client.send({
            "type": "voiceTranscribe", "tabId": client.tab_id,
            "audio": base64.b64encode(_tone_pcm(1.0)).decode("ascii"),
        })
        client.send({"type": "ping"})
        self.wait_event(client, "pong")
        # The pong follows the dictation's dispatch: had it spawned a reply,
        # the reply would be pending on the daemon's loop now.
        self.assertEqual(self._pending_voice(), {})
        self.assertEqual(self.api.hits, 0, "a transcription started during the shutdown")
        self.assertEqual(client.of_type("voiceSpeech"), [])

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""How speech becomes text for the pages: :mod:`kiss.server.dictation`.

The real module talks, over real HTTP and WebSocket connections, to
:class:`SpeechApi`, a local stand-in for the three OpenAI endpoints it
uses, which answers what a test tells it to and keeps what it was
asked.  What the models make of real speech is measured, not tested:
the numbers are in the module's docstring.

Not reachable here: nothing.  The branches that need the network to
fail, a request that cannot be made, are driven by an API that answers
with an error.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import http.server
import io
import json
import os
import re
import socket
import threading
import time
import wave
from collections.abc import Callable
from typing import Any
from unittest import IsolatedAsyncioTestCase

import numpy as np
from websockets.asyncio.server import ServerConnection, serve
from websockets.utils import accept_key

from kiss.core import config as config_module
from kiss.server import dictation
from kiss.server.dictation import (
    DICTATION_CONTEXT,
    MAX_OPEN_UTTERANCES,
    MAX_REQUESTS,
    MAX_UTTERANCE_BYTES,
    DictationStreams,
    Upsampler,
    transcribe,
    transcribe_command,
    transcribe_said,
)
from kiss.server.speech import SAMPLE_RATE, trim_trailing_silence
from kiss.tests.server.test_voice_dual_check import _attached_wav_pcm, _tone_pcm

ENGLISH = [{"code": "en"}]
_DELTA = "conversation.item.input_audio_transcription.delta"


def _form_fields(content_type: str, body: bytes) -> dict[str, list[bytes]]:
    """Return the fields of a ``multipart/form-data`` request body."""
    boundary = content_type.split("boundary=")[1].encode()
    fields: dict[str, list[bytes]] = {}
    for part in body.split(b"--" + boundary)[1:-1]:
        head, _, data = part.partition(b"\r\n\r\n")
        name = re.search(rb'name="([^"]*)"', head)
        assert name is not None, head
        # The line break before the next boundary is not the field's.
        fields.setdefault(name.group(1).decode(), []).append(data[:-2])
    return fields


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Pass on what *reader* receives until its end."""
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except OSError:
        pass
    finally:
        writer.close()


class SpeechApi:
    """A local stand-in for the OpenAI endpoints the composer's mic uses.

    One port, as the API has one address: a request that begins with
    ``POST`` is passed to an HTTP server, anything else (the WebSocket
    handshake of a realtime session) to a WebSocket server.

    Args:
        heard: The JSON reply of ``/audio/transcriptions``.
        status: The HTTP status of that reply.
        delay: Seconds that reply is held back, or until the API is
            closed.
        trickle: Seconds before each of the two halves that reply's
            body comes in; 0 sends it whole.
        written: The audio model's reply (``/chat/completions``);
            ``None`` refuses the request, as a provider does a wrong key.
        written_delay: Seconds that reply is held back, or until the
            API is closed.
        words: What a realtime session makes out, a piece for each
            audio message it is sent; ``None`` refuses the sessions.
        events: Other events a session sends before it is ready.
        ready: Whether a session ever says that it is ready.
        stalls: Whether a session reads no more of what it is sent
            once its audio has begun to come.

    Attributes:
        transcriptions: The ``/audio/transcriptions`` requests so far,
            as ``{"fields": <form fields>, "pcm": <the audio>}``.
        chats: The bodies of the ``/chat/completions`` requests.
        sessions: The realtime sessions, as ``{"path", "authorization",
            "updates", "audio", "closed"}``.
        refused: How many sessions were refused.
        stalled: Set once a session has stalled.
    """

    def __init__(
        self,
        heard: dict[str, Any] | None = None,
        status: int = 200,
        delay: float = 0.0,
        trickle: float = 0.0,
        written: str | None = "",
        written_delay: float = 0.0,
        words: tuple[str, ...] | None = (),
        events: tuple[dict[str, Any], ...] = (),
        ready: bool = True,
        stalls: bool = False,
    ) -> None:
        self.heard = heard or {"text": "", "languages": []}
        self.status = status
        self.delay = delay
        self.trickle = trickle
        self.written = written
        self.written_delay = written_delay
        self.words = words
        self.events = events
        self.ready = ready
        self.stalls = stalls
        self.stalled = threading.Event()
        self._closed = threading.Event()
        self.transcriptions: list[dict[str, Any]] = []
        self.chats: list[bytes] = []
        self.sessions: list[dict[str, Any]] = []
        self.refused = 0
        api = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 — http.server API
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                trickle = 0.0
                if self.path.endswith("/audio/transcriptions"):
                    fields = _form_fields(self.headers["Content-Type"], body)
                    with wave.open(io.BytesIO(fields["file"][0]), "rb") as wav:
                        assert wav.getframerate() == SAMPLE_RATE
                        pcm = wav.readframes(wav.getnframes())
                    api.transcriptions.append({"fields": fields, "pcm": pcm})
                    api._closed.wait(api.delay)
                    status, reply = api.status, api.heard
                    trickle = api.trickle
                else:
                    api.chats.append(body)
                    api._closed.wait(api.written_delay)
                    if api.written is None:
                        self.send_error(401, "Incorrect API key provided")
                        return
                    status, reply = 200, {
                        "id": "chatcmpl-canned", "object": "chat.completion",
                        "created": 0, "model": "gpt-audio",
                        "choices": [{
                            "index": 0, "finish_reason": "stop",
                            "message": {"role": "assistant", "content": api.written},
                        }],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    }
                payload = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if not trickle:
                    self.wfile.write(payload)
                    return
                half = len(payload) // 2
                for piece in (payload[:half], payload[half:]):
                    api._closed.wait(trickle)
                    self.wfile.write(piece)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 — http.server API
                pass

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self.port: int = asyncio.run_coroutine_threadsafe(self._start(), self._loop).result(10)

    async def _start(self) -> int:
        """Open the session server and the front door; return its port."""
        self._sessions = await serve(
            self._session, "127.0.0.1", 0, process_request=self._admit, max_size=None,
            # A client whose event loop has ended does not hold the shutdown up.
            close_timeout=1,
        )
        self._front = await asyncio.start_server(self._front_door, "127.0.0.1", 0)
        return int(self._front.sockets[0].getsockname()[1])

    async def _stop(self) -> None:
        """Close the sessions, then the connections that were passed on."""
        self._sessions.close()
        await self._sessions.wait_closed()
        self._front.close()
        self._front.close_clients()
        await self._front.wait_closed()

    async def _front_door(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
    ) -> None:
        """Pass a connection on to the server that speaks its protocol."""
        head = await reader.read(4)
        if self.stalls and head != b"POST":
            await self._stall(head, reader, writer)
            return
        server = self._httpd.socket if head == b"POST" else next(iter(self._sessions.sockets))
        up_reader, up_writer = await asyncio.open_connection(*server.getsockname()[:2])
        up_writer.write(head)
        await asyncio.gather(_pipe(reader, up_writer), _pipe(up_reader, writer))

    async def _stall(
        self, head: bytes, reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
    ) -> None:
        """Open a realtime session and read no more of it once its audio comes."""
        # Little room for what is not read: the client's audio backs up at once.
        writer.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        request = (head + await reader.readuntil(b"\r\n\r\n")).decode()
        key = re.search(r"(?i)sec-websocket-key: *(\S+)", request)
        assert key is not None, request
        ready = json.dumps({"type": "session.updated"}).encode()
        writer.write(
            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept_key(key.group(1))}\r\n\r\n".encode()
            # A text frame, unmasked as a server's are.
            + bytes([0x81, len(ready)]) + ready,
        )
        # More than the request for the session takes: its audio has begun to come.
        await reader.readexactly(1024)
        self.stalled.set()
        with contextlib.suppress(OSError):
            await writer.wait_closed()

    def _admit(self, connection: ServerConnection, request: Any) -> Any:
        """Refuse the handshake of a session when sessions are refused."""
        if self.words is not None:
            return None
        self.refused += 1
        return connection.respond(http.HTTPStatus.FORBIDDEN, "no sessions\n")

    async def _session(self, connection: ServerConnection) -> None:
        """Serve one realtime transcription session."""
        assert connection.request is not None and self.words is not None
        session: dict[str, Any] = {
            "path": connection.request.path,
            "authorization": connection.request.headers.get("Authorization"),
            "updates": [], "audio": bytearray(), "closed": threading.Event(),
        }
        self.sessions.append(session)
        words = list(self.words)
        try:
            async for frame in connection:
                event = json.loads(frame)
                if event["type"] == "session.update":
                    session["updates"].append(event["session"])
                    for other in self.events:
                        await connection.send(json.dumps(other))
                    if self.ready:
                        await connection.send(json.dumps({"type": "session.updated"}))
                elif event["type"] == "input_audio_buffer.append":
                    session["audio"] += base64.b64decode(event["audio"])
                    if words:
                        await connection.send(json.dumps({"type": _DELTA, "delta": words.pop(0)}))
        finally:
            session["closed"].set()

    def close(self) -> None:
        """Shut the servers down."""
        self._closed.set()
        asyncio.run_coroutine_threadsafe(self._stop(), self._loop).result(10)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
        self._httpd.shutdown()
        self._httpd.server_close()


def _restore_env(key: str, value: str | None) -> None:
    """Put the environment variable *key* back to *value* (``None``: unset)."""
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value


def use_speech_api(test: Any, **script: Any) -> SpeechApi:
    """Start a :class:`SpeechApi` for *test* and send the daemon's requests to it."""
    api = SpeechApi(**script)
    test.addCleanup(api.close)
    for key, value in (
        ("OPENAI_BASE_URL", f"http://127.0.0.1:{api.port}/v1"),
        ("OPENAI_API_KEY", "sk-kiss-dictation-test"),
    ):
        test.addCleanup(_restore_env, key, os.environ.get(key))
        os.environ[key] = value
    return api


class Page:
    """What a page was told: the words so far of its utterances."""

    def __init__(self) -> None:
        self.partials: list[tuple[Any, int, str]] = []

    async def take(self, endpoint: Any, round_id: int, text: str) -> None:
        self.partials.append((endpoint, round_id, text))


def _quiet(seconds: float) -> bytes:
    return bytes(2 * int(seconds * SAMPLE_RATE))


def _feed(streams: DictationStreams, endpoint: Any, round_id: int, pcm: bytes) -> None:
    """Stream *pcm* as a page with a 48 kHz microphone does, 85 ms at a time."""
    for start in range(0, len(pcm), 2730):
        streams.feed(endpoint, round_id, pcm[start:start + 2730])


async def _until(done: Callable[[], Any], what: str) -> None:
    """Wait until *done*, at most ten seconds."""
    deadline = time.monotonic() + 10
    while not done():
        assert time.monotonic() < deadline, what
        await asyncio.sleep(0.01)


async def _grown(items: Any, count: int, what: str) -> None:
    """Wait until *items* has *count* entries, at most ten seconds."""
    deadline = time.monotonic() + 10
    while len(items) < count:
        assert time.monotonic() < deadline, f"{what}: {len(items)} of {count}"
        await asyncio.sleep(0.01)


# Half a second of speech: two of the blocks the daemon judges loudness by.
SPEECH = _tone_pcm(0.5)
# gpt-transcribe hears words in it, the audio model writes them down: the transcript.
FIX = {"text": " Fix the bug. ", "languages": ENGLISH}
WRITTEN = "en\nFix the bug."
FIXED = {"text": "Fix the bug.", "language": "en"}
NO_WORDS: dict[str, Any] = {"text": "", "language": None}


class DictationTest(IsolatedAsyncioTestCase):
    """What the composer's mic gets from the daemon, and when."""

    async def test_the_words_are_typed_as_said_and_noise_types_none(self) -> None:
        spoken = SPEECH + _quiet(1.0)
        said = {"text": "दरवाज़ा बंद करो", "language": "hi"}
        for heard, status, transcript in (
            # Words, whatever gpt-transcribe took them for: the audio model's are typed.
            (FIX, 200, said),
            ({"text": "Darwaza band karo.", "languages": ENGLISH}, 200, said),
            ({"text": "दरवाज़ा बंद करो", "languages": [{"code": "hi"}]}, 200, said),
            # No words in it: nothing is typed, whatever the audio model wrote.
            ({"text": " ", "languages": []}, 200, NO_WORDS),
            # A reply that cannot be read, one that says nothing of the words (another
            # endpoint's), a request that failed: they decide nothing.
            ({"text": "Fix it.", "languages": [None]}, 200, said),
            ({"object": "chat.completion"}, 200, said),
            ({"error": {"message": "overloaded"}}, 500, said),
        ):
            with self.subTest(heard=heard):
                api = use_speech_api(
                    self, heard=heard, status=status, written="hi\nदरवाज़ा बंद करो",
                )
                self.assertEqual(await transcribe(spoken), transcript)
                (asked,) = api.transcriptions
                self.assertEqual(asked["pcm"], spoken)
                self.assertEqual(asked["fields"]["model"], [b"gpt-transcribe"])
                self.assertEqual(asked["fields"]["prompt"], [DICTATION_CONTEXT.encode()])
                self.assertEqual(asked["fields"]["keywords[]"], [b"Sorcar"])
                self.assertEqual(
                    [_attached_wav_pcm(body) for body in api.chats], [spoken],
                    "the audio model writes down the same audio",
                )
        # A first word that sounds like the wake word is the speaker's.
        use_speech_api(self, heard=FIX, written="en\nSoccer practice is at five.")
        self.assertEqual(
            await transcribe(spoken), {"text": "Soccer practice is at five.", "language": "en"},
        )
        api = use_speech_api(self, heard=FIX, written=WRITTEN)
        self.assertEqual(await transcribe(b""), NO_WORDS)
        self.assertEqual((api.transcriptions, api.chats), ([], []), "no audio, no request")

    async def test_an_audio_model_that_does_not_answer_types_nothing(self) -> None:
        use_speech_api(self, heard=FIX, written=None)
        with self.assertLogs("kiss.server.dictation", "WARNING") as logs:
            self.assertEqual(await transcribe(SPEECH), NO_WORDS)
        self.assertIn("dictation transcription failed", logs.records[0].getMessage())
        # Only the error's kind: a provider's message may quote what was said.
        self.assertIsNone(logs.records[0].exc_info)
        self.assertNotIn("Incorrect API key", logs.output[0])
        # The record of a call or a meeting is told: silence is not what was said.
        with self.assertRaisesRegex(Exception, "Incorrect API key provided"):
            transcribe_said(SPEECH)
        # gpt-transcribe is not asked about a recording that the audio model has failed for
        # by the time its turn comes.  Of five recordings at once it hears four; the fifth
        # waits its turn and is not sent.  (The one after them is: five requests, not six.)
        api = use_speech_api(self, heard=FIX, delay=1.0, written=None)
        with self.assertLogs("kiss.server.dictation", "WARNING"):
            failed = await asyncio.gather(*(transcribe(SPEECH) for _ in range(MAX_REQUESTS + 1)))
        self.assertEqual(failed, [NO_WORDS] * (MAX_REQUESTS + 1))
        api.written = WRITTEN
        self.assertEqual(await transcribe(SPEECH), FIXED)
        self.assertEqual(len(api.transcriptions), MAX_REQUESTS + 1)

    async def test_gpt_transcribe_is_waited_for_no_longer_than_its_time(self) -> None:
        # Its time is a second here, not fifteen.  Its answer, that it hears no words, comes
        # in two halves: neither keeps the request standing still for a second, but the
        # second half comes after it.  Such an answer decides nothing: the words are typed.
        bound = dictation.TRANSCRIBE_TIMEOUT_SECONDS
        self.addCleanup(setattr, dictation, "TRANSCRIBE_TIMEOUT_SECONDS", bound)
        dictation.TRANSCRIBE_TIMEOUT_SECONDS = 1.0
        use_speech_api(self, trickle=0.6, written=WRITTEN)
        self.assertEqual(await transcribe(SPEECH), FIXED)

    async def test_a_spoken_command_of_no_listed_language_is_gpt_audios_alone(self) -> None:
        # Nobody listed English, so gpt-transcribe is not asked whether it heard some.
        listed = config_module.DEFAULT_CONFIG.voice_languages
        self.addCleanup(setattr, config_module.DEFAULT_CONFIG, "voice_languages", listed)
        config_module.DEFAULT_CONFIG.voice_languages = ""
        api = use_speech_api(self, heard=FIX, written="fr\nBonjour.")
        self.assertEqual(
            transcribe_command(SPEECH + _quiet(1.0)), {"text": "Bonjour.", "language": "fr"}
        )
        self.assertEqual((len(api.chats), api.transcriptions), (1, []))

    async def test_a_command_in_latin_letters_is_english_when_gpt_transcribe_heard_it_so(
        self,
    ) -> None:
        # The user speaks English and Hindi.  This machine has no key for Gemini, which
        # would write the words and tell which language was spoken: gpt-audio does both.
        for name, value in (("voice_languages", "en,hi"), ("GEMINI_API_KEY", "")):
            self.addCleanup(
                setattr, config_module.DEFAULT_CONFIG, name,
                getattr(config_module.DEFAULT_CONFIG, name),
            )
            setattr(config_module.DEFAULT_CONFIG, name, value)
        for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):  # the SDK would take these
            self.addCleanup(_restore_env, key, os.environ.pop(key, None))
        command = SPEECH + _quiet(1.0)
        four = "Go to Delhi tomorrow."
        for heard, written, language in (
            # Words in another script are not English, whatever gpt-transcribe heard.
            (four, "hi\nकल दिल्ली जाओ", "hi"),
            # Four words of English or more: English, whichever words were written.
            (four, "hi\nGo to Delhi.", "en"),
            # Fewer: English when the very same words were written, else not.
            ("Go to Delhi.", "hi\ngo to Delhi", "en"),
            ("Go to Delhi.", "hi\nGo to Agra.", "hi"),
            ("...", "hi\n...", "hi"),
            # Named English already; and no words written at all.
            (four, "en\nGo to Delhi.", "en"),
            (four, "", None),
        ):
            with self.subTest(heard=heard, written=written):
                api = use_speech_api(
                    self, heard={"text": heard, "languages": ENGLISH}, written=written,
                    # gpt-transcribe has answered by the time the audio model has.
                    written_delay=0.3,
                )
                self.assertEqual(transcribe_command(command)["language"], language)
                self.assertEqual([asked["pcm"] for asked in api.transcriptions], [command])
        # The wake word's audio is not gpt-transcribe's to hear.
        api = use_speech_api(
            self,
            heard={"text": four, "languages": ENGLISH},
            written="hi\nHey Sorcar, go to Delhi.",
            written_delay=0.3,
        )
        self.assertEqual(
            transcribe_command(SPEECH + command, expect_wake_prefix=True, wake_samples=8000),
            {"text": "go to Delhi.", "language": "en"},
        )
        self.assertEqual([asked["pcm"] for asked in api.transcriptions], [command])
        # An answer of gpt-transcribe's that has not come by then is not waited for.
        use_speech_api(
            self, heard={"text": four, "languages": ENGLISH}, delay=5.0, written="hi\nGo to Delhi.",
        )
        self.assertEqual(transcribe_command(command), {"text": "Go to Delhi.", "language": "hi"})

    async def test_the_words_made_out_are_told_while_the_utterance_is_spoken(self) -> None:
        api = use_speech_api(
            self, heard=FIX, written=WRITTEN, words=("Fix", " the", " bug"),
            events=({"type": "error", "error": {"message": "odd"}}, {"type": "session.created"}),
        )
        page = Page()
        streams = DictationStreams(page.take)
        endpoint = object()
        spoken = _tone_pcm(1.0)
        _feed(streams, endpoint, 7, spoken)
        # Half a sample is no audio.
        streams.feed(endpoint, 7, b"\x00")
        await _grown(page.partials, 3, "the words")
        self.assertEqual(
            page.partials,
            [(endpoint, 7, "Fix"), (endpoint, 7, "Fix the"), (endpoint, 7, "Fix the bug")],
        )
        (session,) = api.sessions
        self.assertEqual(session["path"], "/v1/realtime?intent=transcription")
        self.assertEqual(session["authorization"], "Bearer sk-kiss-dictation-test")
        self.assertEqual(session["updates"], [{"type": "transcription", "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": 24000},
            "transcription": {"model": "gpt-live-transcribe"},
            "turn_detection": None,
        }}}])
        # The session hears the same second of the tone, at its 24 kHz:
        # the pieces were joined without a seam.
        await _grown(session["audio"], 2 * 23999, "the audio")
        heard = np.frombuffer(bytes(session["audio"]), dtype="<i2")
        tone = 12000 * np.sin(2 * np.pi * 440 * np.arange(23999) / 24000)
        self.assertLess(np.abs(heard - tone).max(), 60)
        self.assertEqual(bytes(session["audio"]), Upsampler().feed(spoken))

        self.assertEqual(await streams.transcript(endpoint, 7, spoken), FIXED)
        await _until(session["closed"].is_set, "the session ends with the utterance")
        self.assertEqual(len(page.partials), 3)

    async def test_the_transcript_is_asked_for_a_second_after_the_last_word(self) -> None:
        api = use_speech_api(self, heard=FIX, delay=0.3, written=WRITTEN)
        streams = DictationStreams(Page().take)
        endpoint = object()
        # What the page posts: two seconds of quiet end the utterance.
        spoken = SPEECH + _quiet(2.0)
        kept = trim_trailing_silence(spoken)
        self.assertEqual(kept, SPEECH + _quiet(1.0))
        _feed(streams, endpoint, 1, spoken[:len(kept) - 2])
        await asyncio.sleep(0.05)
        self.assertEqual(api.transcriptions, [], "a sample short of a second: may go on")
        _feed(streams, endpoint, 1, spoken[len(kept) - 2:len(kept)])
        await _grown(api.transcriptions, 1, "asked before the utterance is over")
        self.assertEqual(api.transcriptions[0]["pcm"], kept)
        _feed(streams, endpoint, 1, spoken[len(kept):])
        self.assertEqual(await streams.transcript(endpoint, 1, spoken), FIXED)
        self.assertEqual(
            (len(api.transcriptions), len(api.chats)), (1, 1), "the early answer is the transcript",
        )

    async def test_an_early_transcript_of_other_audio_is_not_used(self) -> None:
        api = use_speech_api(self, heard=FIX, written=WRITTEN)
        streams = DictationStreams(Page().take)
        endpoint = object()
        first = SPEECH + _quiet(1.0)
        spoken = first + SPEECH + _quiet(2.0)
        _feed(streams, endpoint, 1, first)
        await _grown(api.transcriptions, 1, "asked at the pause")
        # The speaker goes on: that was half the utterance.
        _feed(streams, endpoint, 1, spoken[len(first):])
        await _grown(api.transcriptions, 2, "asked again at the end")
        self.assertEqual(api.transcriptions[1]["pcm"], trim_trailing_silence(spoken))
        self.assertEqual(await streams.transcript(endpoint, 1, spoken), FIXED)
        self.assertEqual(len(api.transcriptions), 2)

        # Audio that did not all arrive, none that did, an utterance
        # without a tag: each is transcribed when it has arrived whole.
        _feed(streams, endpoint, 2, first)
        await _grown(api.transcriptions, 3, "asked early")
        whole = _tone_pcm(0.25) + spoken
        for round_id in (2, 3, None):
            self.assertEqual(await streams.transcript(endpoint, round_id, whole), FIXED)
            self.assertEqual(api.transcriptions[-1]["pcm"], trim_trailing_silence(whole))
        self.assertEqual(len(api.transcriptions), 6)

    async def test_utterances_are_bounded_and_end_with_their_connection(self) -> None:
        api = use_speech_api(self, heard=FIX, written=WRITTEN)
        streams = DictationStreams(Page().take)
        here, there = object(), object()
        for round_id in range(MAX_OPEN_UTTERANCES + 1):
            streams.feed(here, round_id, SPEECH)
            await _grown(api.sessions, round_id + 1, "a session for each utterance")
        await _until(api.sessions[0]["closed"].is_set, "the oldest gives way")
        self.assertFalse(api.sessions[1]["closed"].is_set())
        streams.feed(there, 0, SPEECH + _quiet(1.0))
        await _grown(api.transcriptions, 1, "asked early")
        streams.forget(here)
        for session in api.sessions[1:MAX_OPEN_UTTERANCES + 1]:
            await _until(session["closed"].is_set, "gone with the connection")
        self.assertFalse(api.sessions[-1]["closed"].is_set(), "another connection's")
        streams.forget(there)
        await _until(api.sessions[-1]["closed"].is_set, "gone with the connection")
        self.assertEqual(await streams.transcript(there, 0, SPEECH), FIXED)
        self.assertEqual(len(api.transcriptions), 2, "what was asked early is forgotten")

        # An utterance is kept up to a minute and a half; a piece that
        # is more than that does not begin one.
        streams.feed(here, 8, bytes(MAX_UTTERANCE_BYTES + 2))
        streams.feed(here, 9, bytes(MAX_UTTERANCE_BYTES))
        streams.feed(here, 9, SPEECH)
        await _grown(api.sessions, MAX_OPEN_UTTERANCES + 3, "its session")
        session = api.sessions[-1]
        await _grown(session["audio"], 3 * MAX_UTTERANCE_BYTES // 2 - 2, "the audio")
        await asyncio.sleep(0.1)
        self.assertEqual(len(session["audio"]), 3 * MAX_UTTERANCE_BYTES // 2 - 2)
        self.assertEqual(len(api.sessions), MAX_OPEN_UTTERANCES + 3, "none for the piece")
        streams.forget(here)
        await _until(session["closed"].is_set, "gone with the connection")

    async def test_nothing_runs_on_for_an_utterance_nobody_waits_for(self) -> None:
        api = use_speech_api(self, heard=FIX, delay=0.2, written=WRITTEN)
        streams = DictationStreams(Page().take)
        endpoint = object()
        spoken = SPEECH + _quiet(2.0)
        _feed(streams, endpoint, 1, spoken)
        await _grown(api.transcriptions, 1, "asked early")
        # The daemon gives the answer up (it is shutting down) while it
        # trims the utterance.
        answer = asyncio.ensure_future(streams.transcript(endpoint, 1, spoken))
        await asyncio.sleep(0)
        answer.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await answer

        # Another utterance is being spoken when the daemon stops.
        _feed(streams, endpoint, 2, spoken)
        await _grown(api.transcriptions, 2, "asked early")
        await _grown(api.sessions, 2, "its session")
        await streams.close()
        self.assertEqual(asyncio.all_tasks(), {asyncio.current_task()})
        for session in api.sessions:
            await _until(session["closed"].is_set, "the sessions are closed")
        # Audio that comes after that (a connection outlived the daemon's
        # wait for it) begins nothing.
        _feed(streams, endpoint, 3, spoken)
        self.assertEqual(asyncio.all_tasks(), {asyncio.current_task()})
        await asyncio.sleep(0.5)
        self.assertEqual((len(api.sessions), len(api.transcriptions), len(api.chats)), (2, 2, 2))

    async def test_few_requests_are_under_way_at_once_and_none_for_what_is_given_up(self) -> None:
        api = use_speech_api(self, heard=FIX, delay=1.0)
        streams = DictationStreams(Page().take)
        # More pages reach the pause of an utterance than requests may
        # be under way, and the API takes its time over each.
        for _page in range(MAX_REQUESTS + 2):
            _feed(streams, object(), 1, SPEECH + _quiet(1.0))
        await _grown(api.transcriptions, MAX_REQUESTS, "asked early")
        await asyncio.sleep(0.3)
        self.assertEqual(len(api.transcriptions), MAX_REQUESTS, "the others wait their turn")
        # Given up before their turn, they are not asked for at all.
        await streams.close()
        await asyncio.sleep(1.3)
        self.assertEqual(len(api.transcriptions), MAX_REQUESTS)

    async def test_a_session_the_api_reads_no_more_of_holds_nothing_up(self) -> None:
        api = use_speech_api(self, stalls=True)
        # The daemon's shutdown is given up after so many steps of the
        # event loop (none: before it began), which tells the session to
        # end a second time wherever its goodbye stands, and run again.
        # Left to itself the session's connection would end with its
        # next keep-alive, twenty seconds on.
        for given_up_after in range(6):
            with self.subTest(given_up_after=given_up_after):
                api.stalled.clear()
                streams = DictationStreams(Page().take)
                # As long an utterance as is kept, said in one breath (no
                # pause, so no transcript is asked for): more than a
                # connection holds.
                _feed(streams, object(), 1, SPEECH * (MAX_UTTERANCE_BYTES // len(SPEECH)))
                # The session sends all it has until the connection takes
                # no more, so that is where it stands when this test runs
                # again.
                await _until(api.stalled.is_set, "its session")
                closing = asyncio.ensure_future(streams.close())
                for _step in range(given_up_after):
                    await asyncio.sleep(0)
                closing.cancel()
                await asyncio.wait_for(
                    asyncio.gather(closing, streams.close(), return_exceptions=True), 5,
                )
                self.assertEqual(asyncio.all_tasks(), {asyncio.current_task()})

    async def test_a_preview_that_cannot_be_had_costs_nothing(self) -> None:
        api = use_speech_api(self, heard=FIX, written=WRITTEN, words=None)
        page = Page()
        streams = DictationStreams(page.take)
        endpoint = object()
        spoken = SPEECH + _quiet(2.0)
        with self.assertLogs("kiss.server.dictation", "DEBUG") as logs:
            _feed(streams, endpoint, 1, spoken)
            await _grown(logs.records, 1, "the session is refused")
        self.assertIn("session failed", logs.records[0].getMessage())
        self.assertEqual(api.refused, 1)
        self.assertEqual(await streams.transcript(endpoint, 1, spoken), FIXED)
        self.assertEqual(page.partials, [])

        # A session that never gets ready is sent no audio, and is
        # given up with its utterance.
        api = use_speech_api(self, ready=False)
        streams.feed(endpoint, 2, SPEECH)
        await _grown(api.sessions, 1, "a session")
        await _grown(api.sessions[0]["updates"], 1, "asked for")
        streams.forget(endpoint)
        await _until(api.sessions[0]["closed"].is_set, "given up")
        self.assertEqual(len(api.sessions[0]["audio"]), 0)

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The fast path of the composer's mic (``media/voice.js``, "Dictation").

The mic below the text box types what the user says.  Its audio used to
reach the daemon only when the utterance was over, two seconds after the
last word, and one gpt-audio request
(:func:`kiss.server.speech.transcribe_pcm`) then took another 1.2 s
(median; 2 s at the 90th percentile, and three of 460 requests took 8,
63 and 120 s).  This module removes the second wait and shows the words
during the first:

- The page now also sends the audio of an utterance WHILE it is recorded
  (``voiceStream``).  :class:`Utterance` collects it and tells, block by
  block, how much of it
  :func:`~kiss.server.speech.trim_trailing_silence` would keep if the
  speaker said nothing more.  :class:`DictationStreams` transcribes that
  audio as soon as it is known, one second after the last word, and uses
  the result only when the finished utterance trims to the very same
  bytes; otherwise the utterance is transcribed when it arrives, as
  before.  Where an utterance ends is still the page's decision and has
  not changed.
- :func:`transcribe` asks gpt-transcribe first and keeps the gpt-audio
  request for speech that is not English, which gpt-audio translates,
  and for a sentence that may name the product, which gpt-audio is told
  how to write.
- :class:`LivePreview` passes the audio on to a gpt-live-transcribe
  session and reports the words it has made out so far
  (``voicePartial``), which the page shows dimmed until the transcript
  replaces them.  Nothing of the transcript depends on it.

Measured on 2026-11-27 over 266 English clips (read and conversational
speech, Indian and other accents, developer sentences, one-to-five-word
commands; each system run two to four times): word error rate 5.7 to
6.2 % for gpt-audio, 4.1 to 4.3 % for gpt-transcribe (paired bootstrap
95 % interval of the difference: -3.5 to -0.8 points), 5.3 % for
gpt-live-transcribe (6.0 % against 1.3 % on Indian accents, hence
preview only).  A gpt-transcribe request took 0.7 s (median; 1.1 s at
the 90th percentile, 3.3 s at worst).  Of 55 recordings of keyboards,
coughs and other room noise gpt-audio "transcribed" 55, gpt-transcribe
none.  gpt-transcribe named the language of all 266 English clips
``en`` and of 131 to 133 of 134 foreign ones something else.

The product's name is the one thing gpt-audio writes better.  In 18
recordings of sentences that say it (four synthetic voices and the
user's own, each transcribed twice) gpt-audio wrote "Sorcar" 34 times
of 36, gpt-transcribe 22 times with the keyword and never without, and
no wording of the context or the keywords brought it past 30 without
turning "soccer" into "Sorcar" elsewhere.  Every one of its other
spellings is one :data:`_NAME_RE` matches, as are 2 of the 269 English
transcripts above (the two that say the name) and none of their
reference texts.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextlib
import functools
import json
import logging
import os
import re
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import numpy as np
import websockets

from kiss.core import config as config_module
from kiss.core.models.model import import_provider_module
from kiss.server.speech import (
    BLOCK_SIZE,
    DEFAULT_AUDIO_MODEL,
    SAMPLE_RATE,
    SPEECH_RMS_THRESHOLD,
    TRAILING_SILENCE_KEEP_SECONDS,
    block_rms,
    pcm_to_wav_bytes,
    transcribe_pcm,
    trim_trailing_silence,
)

logger = logging.getLogger(__name__)

DICTATION_MODEL = "gpt-transcribe"
PREVIEW_MODEL = "gpt-live-transcribe"
#: What gpt-transcribe is told about the speech.  With this context and
#: the keyword the product's name came back as "Sorcar" in the user's own
#: recordings (as "Sarkar", "Saurkar" or "ChatGPT" without them) at the
#: same word error rate (4.13 to 4.17 % in three runs; 4.06 to 4.33 % in
#: four runs without).  The keyword alone was no better for the name and
#: misheard two short commands ("Rebaison Maine", "Restart the demon").
DICTATION_CONTEXT = "The speaker dictates a request to a software coding assistant."
DICTATION_KEYWORDS = ["Sorcar"]
#: The product's name as gpt-transcribe writes it: "Sorcar" when it takes
#: the keyword, else "Sorcer", "Sorcerer", "Sarkar", "Sorker", "Zorka"
#: or "Sircar", and "KISS or car" for the full name.
_NAME_RE = re.compile(r"[sz][aeiou]r+[ck]|\bkiss or ?[ck]", re.IGNORECASE)
#: Bound of one gpt-transcribe request.  A request that fails or runs
#: into it is not retried: gpt-audio is asked instead.
TRANSCRIBE_TIMEOUT_SECONDS = 15.0
#: How many requests for transcripts are under way at once, of all the
#: pages together; more wait their turn, and one that is given up
#: before its turn is not made.  An API that does not answer keeps each
#: for up to two minutes (gpt-audio's two attempts), utterance after
#: utterance: on these few threads of their own they hold up nothing
#: else of the daemon.
MAX_REQUESTS = 4
_REQUESTS = concurrent.futures.ThreadPoolExecutor(
    MAX_REQUESTS, thread_name_prefix="kiss-dictation",
)
#: The sample rate a realtime transcription session takes PCM at (it
#: refuses the 16 kHz the page records).
PREVIEW_SAMPLE_RATE = 24000
#: Bound of the preview session's opening handshake.
PREVIEW_OPEN_TIMEOUT_SECONDS = 5.0
#: How long a session that is given up may take over its goodbye; its
#: connection is dropped then (the API hangs up two seconds after the
#: closing frames).  Nothing more is expected of the session by then,
#: and the daemon's shutdown waits for it.
PREVIEW_CLOSE_TIMEOUT_SECONDS = 0.5
#: An utterance's audio beyond this is not kept: the page ends an
#: utterance at 30 s, which is a third of it.
MAX_UTTERANCE_BYTES = 90 * 2 * SAMPLE_RATE
#: Utterances of one connection that may be open at a time: the one
#: being spoken and the ones whose transcript the page still waits for.
MAX_OPEN_UTTERANCES = 4

_BLOCK_BYTES = 2 * BLOCK_SIZE
_TAIL_BYTES = 2 * int(TRAILING_SILENCE_KEEP_SECONDS * SAMPLE_RATE)
_PREVIEW_DELTA = "conversation.item.input_audio_transcription.delta"


def _openai_endpoint() -> tuple[str, str]:
    """Return the base URL and the key of the OpenAI API.

    ``OPENAI_BASE_URL`` redirects the requests of this module, as it
    does those of :func:`kiss.server.speech.transcribe_pcm`.
    """
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    api_key = os.environ.get("OPENAI_API_KEY", "")
    return (
        base_url or "https://api.openai.com/v1",
        api_key or config_module.DEFAULT_CONFIG.OPENAI_API_KEY,
    )


def _is_latin(text: str) -> bool:
    """Return whether every letter of *text* is a Latin one."""
    return all(ord(char) < 0x250 for char in text if char.isalpha())


def transcribe_english(pcm: bytes) -> dict[str, Any] | None:
    """Transcribe an utterance with gpt-transcribe, if it is English.

    gpt-transcribe writes speech down in the language it is spoken in
    and names that language.  Its text is the transcript only when it
    names English alone and the text is in Latin script: a two-word
    Hindi phrase came back in Devanagari under the label ``en``.

    Args:
        pcm: The utterance as 16 kHz mono s16le PCM, trimmed
            (:func:`~kiss.server.speech.trim_trailing_silence`).

    Returns:
        ``{"text": <the words>, "language": "en"}`` for English
        speech; ``{"text": "", "language": None}`` when *pcm* is empty
        or no words were made out in it; ``None`` when the speech is
        in another language or the request failed, so that gpt-audio
        is asked.
    """
    if not pcm:
        return {"text": "", "language": None}
    base_url, api_key = _openai_endpoint()
    try:
        openai = import_provider_module("openai")
        # ``client.audio`` imports this lazily; done here, under the lock.
        import_provider_module("openai.resources.audio")
        # The SDK takes an ``httpx2`` that another thread is still
        # importing for a whole one (see ``openai_compatible_model``).
        import_provider_module("httpx2")
        with openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=httpx.Timeout(TRANSCRIBE_TIMEOUT_SECONDS, connect=5.0),
            max_retries=0,
        ) as client:
            reply = client.audio.transcriptions.create(
                model=DICTATION_MODEL,
                file=("speech.wav", pcm_to_wav_bytes(pcm), "audio/wav"),
                prompt=DICTATION_CONTEXT,
                keywords=DICTATION_KEYWORDS,
            )
    except Exception:
        logger.warning("%s request failed", DICTATION_MODEL, exc_info=True)
        return None
    text = (reply.text or "").strip()
    if not text:
        return {"text": "", "language": None}
    languages = [language.code for language in reply.languages or []]
    if languages == ["en"] and _is_latin(text):
        return {"text": text, "language": "en"}
    return None


async def transcribe(pcm: bytes) -> dict[str, Any]:
    """Return the English text of an utterance of the composer's mic.

    Args:
        pcm: The utterance as 16 kHz mono s16le PCM, trimmed.

    Returns:
        ``{"text": <english str>, "language": <tag str or None>}``:
        the words gpt-transcribe heard when they are English and none
        of them may be the product's name (or that it heard none),
        else what :func:`~kiss.server.speech.transcribe_pcm` makes of
        the utterance: its translation into English, with the name as
        gpt-audio is told to write it.
    """
    loop = asyncio.get_running_loop()
    heard = await loop.run_in_executor(_REQUESTS, transcribe_english, pcm)
    if heard is None or _NAME_RE.search(heard["text"]):
        heard = await loop.run_in_executor(
            _REQUESTS, transcribe_pcm, pcm, DEFAULT_AUDIO_MODEL, False, False, True,
        )
    return heard


class Upsampler:
    """Linear-interpolation 16 kHz to 24 kHz resampler of chunked s16le PCM.

    Output sample ``j`` sits at input position ``2 * j / 3``.  The last
    input sample of a chunk is kept, so the samples that fall between
    two chunks are interpolated across the boundary: feeding a clip in
    chunks gives the same samples as feeding it whole.
    """

    def __init__(self) -> None:
        self._last = np.zeros(1, dtype=np.float64)
        self._fed = 0
        self._made = 0

    def feed(self, pcm: bytes) -> bytes:
        """Return the 24 kHz samples that *pcm* completes.

        Args:
            pcm: The next 16 kHz mono s16le PCM of the stream.

        Returns:
            The 24 kHz s16le PCM up to the last sample of *pcm*.
        """
        chunk = np.frombuffer(pcm[: 2 * (len(pcm) // 2)], dtype="<i2").astype(np.float64)
        if not len(chunk):
            return b""
        fed = self._fed + len(chunk)
        # The outputs whose position is at most ``fed - 1``.
        end = (3 * (fed - 1)) // 2 + 1
        # ``window[0]`` is input sample ``self._fed - 1``.
        window = np.concatenate([self._last, chunk])
        at = np.arange(self._made, end) * (2.0 / 3.0) - (self._fed - 1)
        out = np.interp(at, np.arange(len(window)), window)
        self._last = chunk[-1:]
        self._fed = fed
        self._made = end
        samples: bytes = out.round().astype("<i2").tobytes()
        return samples


async def _hang_up(session: Any) -> None:
    """End a realtime session within :data:`PREVIEW_CLOSE_TIMEOUT_SECONDS`.

    ``websockets`` bounds its wait for the API's goodbye but not the
    sending of its own, which an API that reads no more holds up
    without end: when the time is up the connection is dropped.
    """
    try:
        async with asyncio.timeout(PREVIEW_CLOSE_TIMEOUT_SECONDS):
            await session.close()
    except TimeoutError:
        pass
    finally:
        session.transport.abort()
        await session.wait_closed()


class LivePreview:
    """The words of an utterance while it is spoken, from gpt-live-transcribe.

    One realtime transcription session per utterance: the audio fed in
    is passed on at 24 kHz and each piece of text the model sends back
    is added to the words so far, which are reported.  The model adds
    words and never takes one back (its pieces joined were its final
    transcript in 460 of 460 clips).  The session is never committed:
    the utterance's transcript comes from :func:`transcribe`.  A
    session that cannot be opened or breaks reports nothing more, and
    nothing else depends on it.

    Args:
        on_text: Called with the words so far each time they grow.

    Attributes:
        task: The session; done once it is closed for good.
    """

    def __init__(self, on_text: Callable[[str], Awaitable[None]]) -> None:
        self._audio: asyncio.Queue[bytes] = asyncio.Queue()
        self.task = asyncio.ensure_future(self._run(on_text))

    def feed(self, pcm: bytes) -> None:
        """Pass the next 16 kHz mono s16le PCM of the utterance on."""
        self._audio.put_nowait(pcm)

    def close(self) -> None:
        """End the session; no more words are reported."""
        self.task.cancel()

    async def _run(self, on_text: Callable[[str], Awaitable[None]]) -> None:
        """Hold the session: send the audio fed in, report the words."""
        base_url, api_key = _openai_endpoint()
        try:
            async with websockets.connect(
                "ws" + base_url.removeprefix("http") + "/realtime?intent=transcription",
                additional_headers={"Authorization": f"Bearer {api_key}"},
                open_timeout=PREVIEW_OPEN_TIMEOUT_SECONDS,
            ) as session:
                sender: asyncio.Task[None] | None = None
                words = ""
                try:
                    await session.send(json.dumps({
                        "type": "session.update",
                        "session": {"type": "transcription", "audio": {"input": {
                            "format": {"type": "audio/pcm", "rate": PREVIEW_SAMPLE_RATE},
                            "transcription": {"model": PREVIEW_MODEL},
                            # The model takes no turn detection of the server's.
                            "turn_detection": None,
                        }}},
                    }))
                    async for frame in session:
                        event = json.loads(frame)
                        kind = event.get("type")
                        if kind == "session.updated" and sender is None:
                            # Audio sent before the session knows its
                            # model would be refused.
                            sender = asyncio.ensure_future(self._send_audio(session))
                        elif kind == _PREVIEW_DELTA:
                            words += event.get("delta", "")
                            await on_text(words.strip())
                        elif kind == "error":
                            logger.debug("%s: %s", PREVIEW_MODEL, event.get("error"))
                finally:
                    try:
                        if sender is not None:
                            sender.cancel()
                            await asyncio.wait({sender})
                    finally:
                        # Also when that wait is given up in its turn
                        # (the daemon's shutdown was): leaving the
                        # session would say the unbounded goodbye.
                        await _hang_up(session)
        except Exception:
            logger.debug("%s session failed", PREVIEW_MODEL, exc_info=True)

    async def _send_audio(self, session: Any) -> None:
        """Send the audio fed in, as it comes, until the session closes."""
        upsampler = Upsampler()
        with contextlib.suppress(websockets.exceptions.ConnectionClosed):
            while True:
                audio = upsampler.feed(await self._audio.get())
                await session.send(json.dumps({
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(audio).decode(),
                }))


class Utterance:
    """One utterance of the composer's mic, as far as the page has sent it.

    Attributes:
        pcm: The 16 kHz mono s16le PCM received so far.
        preview: The session that reports the words while they are spoken.
        early: The transcription of the first ``early_len`` bytes of
            ``pcm``, started when they settled; ``None`` while the
            audio is not settled.
        early_len: How much of ``pcm`` ``early`` transcribes.
    """

    def __init__(self, preview: LivePreview) -> None:
        self.pcm = bytearray()
        self.preview = preview
        self.early: asyncio.Task[dict[str, Any]] | None = None
        self.early_len = 0
        # ``pcm`` up to here is whole blocks whose loudness is known ...
        self._scanned = 0
        # ... the last loud one of which ends here (0: none was loud).
        self._last_loud_end = 0

    def add(self, chunk: bytes) -> int:
        """Append *chunk* and tell how much of the audio is settled.

        The settled audio is what
        :func:`~kiss.server.speech.trim_trailing_silence` keeps of the
        utterance if the speaker says nothing more: everything up to
        the last loud block and the quiet tail after it.  It is known
        once that tail has arrived in full.

        Args:
            chunk: The next audio of the utterance.

        Returns:
            The length in bytes of the settled audio, a prefix of
            ``pcm``; 0 while the tail is incomplete (the speaker may
            be in mid-sentence) or nothing was loud yet.
        """
        self.pcm += chunk
        while len(self.pcm) - self._scanned >= _BLOCK_BYTES:
            end = self._scanned + _BLOCK_BYTES
            if block_rms(bytes(self.pcm[self._scanned:end])) >= SPEECH_RMS_THRESHOLD:
                self._last_loud_end = end
            self._scanned = end
        settled = self._last_loud_end + _TAIL_BYTES
        return settled if self._last_loud_end and self._scanned >= settled else 0

    def close(self) -> None:
        """Give the utterance up: its preview ends, its transcription is dropped."""
        self.preview.close()
        if self.early is not None:
            self.early.cancel()


class DictationStreams:
    """The utterances the pages are recording, by connection and round.

    Args:
        send_partial: Sends the words so far of an utterance to its
            page; called with the connection, the round and the words.
    """

    def __init__(
        self, send_partial: Callable[[Any, int, str], Awaitable[None]],
    ) -> None:
        self._send_partial = send_partial
        self._open: dict[tuple[Any, int], Utterance] = {}
        # The sessions and transcriptions of the utterances, given up
        # or not, that have not ended: what :meth:`close` waits for.
        self._tasks: set[asyncio.Task[Any]] = set()
        self._closed = False

    def _track[T](self, task: asyncio.Task[T]) -> asyncio.Task[T]:
        """Have :meth:`close` wait for *task*, which is returned."""
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def feed(self, endpoint: Any, round_id: int, chunk: bytes) -> None:
        """Take the next audio of an utterance that is being recorded.

        The first audio of a round opens its utterance and its preview.
        Once the audio is settled (:meth:`Utterance.add`) its
        transcription starts; audio that unsettles it again (the
        speaker went on) drops that transcription.  Audio that comes
        after :meth:`close` is not taken.

        Args:
            endpoint: The connection of the page that records.
            round_id: The page's tag of the utterance.
            chunk: The next 16 kHz mono s16le PCM of the utterance.
        """
        key = (endpoint, round_id)
        utterance = self._open.get(key)
        kept = 0 if utterance is None else len(utterance.pcm)
        if self._closed or len(chunk) + kept > MAX_UTTERANCE_BYTES:
            return
        if utterance is None:
            mine = [other for other in self._open if other[0] is endpoint]
            if len(mine) >= MAX_OPEN_UTTERANCES:
                self._open.pop(mine[0]).close()
            utterance = self._open[key] = Utterance(LivePreview(
                functools.partial(self._send_partial, endpoint, round_id),
            ))
            self._track(utterance.preview.task)
        settled = utterance.add(chunk)
        utterance.preview.feed(chunk)
        if settled != utterance.early_len:
            if utterance.early is not None:
                utterance.early.cancel()
            utterance.early_len = settled
            utterance.early = (
                self._track(asyncio.ensure_future(transcribe(bytes(utterance.pcm[:settled]))))
                if settled else None
            )

    async def transcript(
        self, endpoint: Any, round_id: int | None, pcm: bytes,
    ) -> dict[str, Any]:
        """Return the transcript of a finished utterance.

        The transcription that :meth:`feed` started is the answer when
        it was given the very audio that is transcribed now, the
        trimmed utterance; any difference (audio that never arrived, a
        page that streams none) and the utterance is transcribed here.

        Args:
            endpoint: The connection of the page that recorded it.
            round_id: The page's tag of the utterance, if it has one.
            pcm: The whole utterance as 16 kHz mono s16le PCM.

        Returns:
            What :func:`transcribe` returns for the trimmed utterance.
        """
        utterance = None if round_id is None else self._open.pop((endpoint, round_id), None)
        try:
            trimmed = await asyncio.get_running_loop().run_in_executor(
                None, trim_trailing_silence, pcm,
            )
            if (
                utterance is not None
                and utterance.early is not None
                and trimmed == utterance.pcm[:utterance.early_len]
            ):
                return await utterance.early
            return await transcribe(trimmed)
        finally:
            # Answered or given up (the daemon is shutting down): either
            # way nothing of the utterance is to run on.
            if utterance is not None:
                utterance.close()

    def forget(self, endpoint: Any) -> None:
        """Give up the utterances of a connection that has gone."""
        for key in [key for key in self._open if key[0] is endpoint]:
            self._open.pop(key).close()

    async def close(self) -> None:
        """Give every utterance up and wait until nothing of them runs.

        For the daemon's shutdown: a session that is given up still
        says its goodbye, which takes
        :data:`PREVIEW_CLOSE_TIMEOUT_SECONDS` at most, and audio that a
        connection still sends afterwards begins nothing.
        """
        self._closed = True
        for utterance in self._open.values():
            utterance.close()
        self._open.clear()
        await asyncio.gather(*self._tasks, return_exceptions=True)

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""How speech becomes text for the pages: the two ways in, and the head start of the composer's mic.

Every voice input of the product is written down by one transcription,
:func:`kiss.server.speech.transcribe_pcm`: the words in the language and
the script they were said in, never translated.  It is asked in one of
two ways:

- :func:`transcribe_said` is for speech that follows no wake word: the
  composer's mic (``media/voice.js``, "Dictation") and the user chat's,
  the call Scribe of the user chat, the red button of Baby TV, the notes
  of an SDLC meeting, the captions and the typed words of an Office
  slide show.  gpt-transcribe hears the recording meanwhile and tells
  speech from noise: a recording it makes out no words in holds none.
- :func:`transcribe_command` is for a command spoken after the wake
  word, whose transcript also confirms the wake.  For a user who listed
  English among their languages, gpt-transcribe hears it as well; when
  it has answered by the time the audio model has, English of four
  words or more, or of the very words the audio model wrote, makes a
  command that is written in Latin letters English.

The mic below the text box types what the user says.  Its audio used to
reach the daemon only when the utterance was over, two seconds after the
last word, and the transcription then took its own time on top (1.2 s at
the median for gpt-audio, 2 s at the 90th percentile, and three of 460
requests took 8, 63 and 120 s).  The rest of this module spends the
first wait on the second and shows the words meanwhile:

- The page also sends the audio of an utterance WHILE it is recorded
  (``voiceStream``).  :class:`Utterance` collects it and tells, block by
  block, how much of it
  :func:`~kiss.server.speech.trim_trailing_silence` would keep if the
  speaker said nothing more.  :class:`DictationStreams` transcribes that
  audio as soon as it is known, one second after the last word, and uses
  the result only when the finished utterance trims to the very same
  bytes; otherwise the utterance is transcribed when it arrives, as
  before.  Where an utterance ends is still the page's decision and has
  not changed.
- :class:`LivePreview` passes the audio on to a gpt-live-transcribe
  session and reports the words it has made out so far
  (``voicePartial``), which the page shows dimmed until the transcript
  replaces them.  Nothing of the transcript depends on it.

gpt-transcribe wrote the mic's English until 2026-12-20: it was asked
first and its English taken as it was, any other speech went to the
audio model for an English translation.  Over 266 English clips
(2026-11-27; read and conversational speech, Indian and other accents,
developer sentences, one-to-five-word commands) its word error rate was
4.1 to 4.3 % against gpt-audio's 5.7 to 6.2 %, and a request took 0.7 s
at the median (1.1 s at the 90th percentile, 3.3 s at worst).  But it
hears quiet or noisy Hindi and Bengali as English words ("a folder e
shob file dekhao" for "এই ফোল্ডারের সব ফাইল দেখাও"), and the product
now writes every language down as it is said, which is the audio
model's work.

What gpt-transcribe is still asked is what the audio models cannot
tell.  Of 55 recordings of keyboards, coughs and other room noise
gpt-audio "transcribed" 55 and gpt-transcribe none (2026-11-27).  Of
six more (2026-12-20) gpt-audio wrote words of its own for five ("I
think we should meet at 3 p.m. tomorrow.") and gemini-4-hydrogen-low
"en" for all six; gpt-transcribe made out no words in any of them, and
some in every one of 85 recordings of English, Hindi and Bengali
speech, down to speech under noise as loud as itself.  It named the
language of all 266 English clips ``en`` and of 131 to 133 of 134
foreign ones something else.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextlib
import functools
import json
import logging
import re
import time
import weakref
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np
import websockets

from kiss.core import config as config_module
from kiss.core import model_access, user_context
from kiss.core.models.model import import_provider_module
from kiss.server import language_id
from kiss.server.speech import (
    BLOCK_SIZE,
    SAMPLE_RATE,
    SPEECH_RMS_THRESHOLD,
    TRAILING_SILENCE_KEEP_SECONDS,
    block_rms,
    pcm_to_wav_bytes,
    strip_leading_wake_word,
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
#: A word of a transcript, punctuation apart.
_WORD_RE = re.compile(r"\w+")
#: The fewest words gpt-transcribe must hear as English for a command
#: in Latin letters to be English whichever words the audio model wrote
#: (:func:`transcribe_command`).  Of 430 clips of English, Hindi and
#: Bengali (2026-12-18) gpt-transcribe heard 159 as English in four
#: words or more, all of them English; of the 41 it heard as English in
#: one to three, 7 were Hindi or Bengali ("Obose.", "Hummel.").
FAST_PATH_WORDS = 4
#: How long gpt-transcribe's answer is waited for from the moment it is
#: asked, its turn among the requests included, and how long its
#: request may stand still.  An answer that has not come by then
#: decides nothing, like a request that fails; it is not asked again.
TRANSCRIBE_TIMEOUT_SECONDS = 15.0
#: How many transcriptions of the composer's mic are under way at once,
#: of all the pages together; more wait their turn, and one that is
#: given up before its turn is not made.  An API that does not answer
#: keeps each for up to two minutes (gpt-audio's two attempts),
#: utterance after utterance: on these few threads of their own they
#: hold up nothing else of the daemon.
MAX_REQUESTS = 4
_REQUESTS = concurrent.futures.ThreadPoolExecutor(
    MAX_REQUESTS, thread_name_prefix="kiss-dictation",
)
#: The threads of gpt-transcribe's requests, which are made beside the
#: audio model's: of their own, so that none waits for its turn behind
#: a transcription that waits for it.
_HEARD = concurrent.futures.ThreadPoolExecutor(
    MAX_REQUESTS, thread_name_prefix="kiss-dictation-heard",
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
#: How long the transcript of a dictated utterance is waited for from
#: its last audio, when the page starts its own wait of 60 s
#: (``DICTATION_REPLY_TIMEOUT_MS`` in ``voice.js``).  The page's
#: transcripts are answered one after the other, so one that comes too
#: late for the page is given up as no words in time for the page to
#: take the answers queued behind it.
REPLY_DEADLINE_SECONDS = 50.0
_NO_WORDS: dict[str, Any] = {"text": "", "language": None}


async def by_deadline[T](work: asyncio.Future[T], deadline: float) -> T | None:
    """Return the result of *work*, or ``None`` once *deadline* has passed.

    Args:
        work: An executor job's future; given up (cancelled) at
            *deadline*, while its thread runs to its end unheard.
        deadline: When to give up, on the event loop's clock.

    Returns:
        What *work* returned, or ``None`` when it was given up.
    """
    left = deadline - asyncio.get_running_loop().time()
    done, _ = await asyncio.wait({work}, timeout=max(0.0, left))
    if not done:
        work.cancel()
        return None
    return work.result()


_BLOCK_BYTES = 2 * BLOCK_SIZE
_TAIL_BYTES = 2 * int(TRAILING_SILENCE_KEEP_SECONDS * SAMPLE_RATE)
_PREVIEW_DELTA = "conversation.item.input_audio_transcription.delta"


def _openai_endpoint() -> tuple[str, str]:
    """Return the base URL and the key of the OpenAI API.

    ``OPENAI_BASE_URL`` redirects the requests of this module, as it
    does those of :func:`kiss.server.speech.transcribe_pcm`.  The key is
    the one whoever is current may use
    (:func:`kiss.core.model_access.environment_key`), and the redirect
    holds for the machine's key alone
    (:func:`kiss.core.model_access.environment_redirect`).
    """
    base_url = model_access.environment_redirect("openai", "OPENAI_BASE_URL")
    api_key = model_access.environment_key("OPENAI_API_KEY")
    return (
        base_url or "https://api.openai.com/v1",
        api_key or config_module.DEFAULT_CONFIG.OPENAI_API_KEY,
    )


def _is_latin(text: str) -> bool:
    """Return whether every letter of *text* is a Latin one.

    Latin is a code point below U+0250 (ASCII, Latin-1 and Latin
    Extended).
    """
    return all(ord(char) < 0x250 for char in text if char.isalpha())


def _is_mostly_latin(text: str) -> bool:
    """Return whether most words of *text*, :data:`FAST_PATH_WORDS` or more, are Latin."""
    words = text.split()
    latin = sum(any(map(str.isalpha, word)) and _is_latin(word) for word in words)
    return latin >= FAST_PATH_WORDS and 2 * latin > len(words)


def transcribe_english(pcm: bytes) -> dict[str, Any] | None:
    """Transcribe an utterance with gpt-transcribe, if it is English.

    gpt-transcribe writes speech down in the language it is spoken in
    and names that language.  The speech is English only when it names
    English alone and the text is in Latin script, or most of its
    words are and at least :data:`FAST_PATH_WORDS` of them: the
    owner's English with a Hindi word here and there comes back with
    those words in Devanagari (two of 73 English recordings,
    2026-12-18), and a two-word Hindi phrase came back in Devanagari
    under the label ``en`` too.

    Args:
        pcm: The utterance as 16 kHz mono s16le PCM, trimmed
            (:func:`~kiss.server.speech.trim_trailing_silence`).

    Returns:
        ``{"text": <the words>, "language": "en"}`` for English
        speech, in which a word said in another language may be in
        that language's script; ``{"text": "", "language": None}``
        when *pcm* is empty or no words were made out in it; ``None``
        when the speech is in another language or the request failed.
    """
    # Imported here: ``office_ai`` imports this module for the speech of the Office.
    from kiss.server import office_ai

    if not pcm:
        return {"text": "", "language": None}
    if model_access.model_refusal(DICTATION_MODEL, None):
        # A guest of the machine without a key for it: no request is sent,
        # and the audio model, asked as well, says why.
        return None
    base_url, api_key = _openai_endpoint()
    try:
        openai = import_provider_module("openai")
        # ``client.audio`` imports this lazily; done here, under the lock.
        import_provider_module("openai.resources.audio")
        httpx2 = import_provider_module("httpx2")
        with openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=httpx2.Timeout(TRANSCRIBE_TIMEOUT_SECONDS, connect=5.0),
            max_retries=0,
        ) as client:
            reply = client.audio.transcriptions.create(
                model=DICTATION_MODEL,
                file=("speech.wav", pcm_to_wav_bytes(pcm), "audio/wav"),
                prompt=DICTATION_CONTEXT,
                keywords=DICTATION_KEYWORDS,
            )
            # A guest's request is the guest's spend: the tokens the reply counts, at
            # no cost, as the catalog of the models has no price for this one.  A
            # reply that counts none (one billed by the second) is no less a reply,
            # and one that cannot be read was paid for as one that can.  They are
            # booked as soon as the reply is there, before the client is closed:
            # what was counted is not lost where the closing fails.
            counted = getattr(getattr(reply, "usage", None), "total_tokens", 0)
            tokens = counted if isinstance(counted, int) else 0
            office_ai.account_guest_call(language_id.VOICE, DICTATION_MODEL, tokens, 0.0)
        # A reply that cannot be read is a request that failed.  No
        # words is an answer too (``"text": ""``), which a body
        # without the field, the reply of another endpoint, is not.
        text = reply.text.strip()
        languages = [language.code for language in reply.languages or []]
    except Exception:
        user_context.log_failure(logger, "%s request failed", DICTATION_MODEL)
        return None
    if not text:
        return {"text": "", "language": None}
    if languages == ["en"] and (_is_latin(text) or _is_mostly_latin(text)):
        return {"text": text, "language": "en"}
    return None


def _same_words(heard: str, written: str) -> bool:
    """Return whether two transcripts hold the same words, case and punctuation apart.

    Punctuation alone ("...") holds no word to agree on.
    """
    words = _WORD_RE.findall(heard.casefold())
    return bool(words) and words == _WORD_RE.findall(written.casefold())


def transcribe_said(pcm: bytes, trimmed: bool = False) -> dict[str, Any]:
    """Write down the words of speech that follows no wake word, as they were said.

    The one transcription of every voice input without a wake word
    (the module's notes list them).  The audio model writes the words
    (:func:`~kiss.server.speech.transcribe_pcm`): in the language and
    the script they were said in, never translated, and a first word
    that sounds like the wake word stays, since it is the speaker's.
    gpt-transcribe hears the recording meanwhile, and a recording it
    makes out no words in holds none: the audio model writes words
    for a keyboard or a cough as well.  Its answer is waited for until
    :data:`TRANSCRIBE_TIMEOUT_SECONDS` after it was asked, or until the
    audio model's answer when that comes later; one that is not there
    by then decides nothing, like a request of it that fails.

    Args:
        pcm: 16 kHz mono s16le PCM of the utterance.
        trimmed: Whether the trailing silence of *pcm* was trimmed
            already (:func:`~kiss.server.speech.trim_trailing_silence`);
            otherwise it is trimmed here.

    Returns:
        ``{"text": <the words as said>, "language": <tag str or
        None>}``; ``{"text": "", "language": None}`` when *pcm* is
        silent or holds no words.

    Raises:
        Exception: The audio model's request failed: silence is not
            what was said then.
    """
    speech = pcm if trimmed else trim_trailing_silence(pcm)
    if not speech:
        return {"text": "", "language": None}
    asked = time.monotonic()
    heard = _HEARD.submit(transcribe_english, speech)
    try:
        result = transcribe_pcm(speech, keep_wake_word=True, raise_failure=True, trimmed=True)
        concurrent.futures.wait(
            [heard], max(0.0, asked + TRANSCRIBE_TIMEOUT_SECONDS - time.monotonic()),
        )
        words = heard.result() if heard.done() else None
    finally:
        heard.cancel()  # not made at all when its turn has not come
    if words is not None and not words["text"]:
        return {"text": "", "language": None}
    return result


async def transcribe(pcm: bytes, trimmed: bool = False) -> dict[str, Any]:
    """Return the words of an utterance of the composer's mic, as they were said.

    :func:`transcribe_said` on one of the few threads the mic's
    transcriptions share (:data:`MAX_REQUESTS`).  A transcription that
    fails types nothing: it is logged and comes back as no words.

    Args:
        pcm: The utterance as 16 kHz mono s16le PCM.
        trimmed: Whether its trailing silence was trimmed already.

    Returns:
        What :func:`transcribe_said` returns; ``{"text": "",
        "language": None}`` when it failed.
    """
    try:
        return await asyncio.get_running_loop().run_in_executor(
            _REQUESTS, transcribe_said, pcm, trimmed,
        )
    except Exception as error:
        # Only the error's kind is logged: a provider's message may quote what was said.
        logger.warning("dictation transcription failed (%s)", type(error).__name__)
        return {"text": "", "language": None}


def transcribe_command(
    pcm: bytes,
    expect_wake_prefix: bool = False,
    wake_agreed: bool = False,
    wake_samples: int | None = None,
) -> dict[str, Any]:
    """Return the words and the language of a command spoken hands-free.

    The audio model writes the words as they were said and confirms
    the wake word (:func:`~kiss.server.speech.transcribe_pcm`).  When
    English is one of the languages the user listed, gpt-transcribe
    hears the speech after the wake word meanwhile, and what it heard
    as English is English when the audio model wrote it in Latin
    letters: in at least :data:`FAST_PATH_WORDS` words, or in fewer
    when the audio model wrote the very same words.  Without it the
    model that names the language called 11 to 14 of 306 commands of
    one to three English words Hindi or Bengali ("Pause", "Wait",
    "Run it" in two Indian-English voices; 3 or 4 with it,
    2026-12-18), and two of the owner's English recordings Hindi in 3
    of 10 requests.  Words in another script are not English, whatever
    gpt-transcribe heard: it heard a quiet Bengali command as "a
    folder e shob file dekhao" (2026-12-20).  The
    command is not held up for it: gpt-transcribe had answered by the
    time the audio model had in 580 of 582 commands (after 0.5 s
    against 2.1 s at the median), and an answer that has not come by
    then is not waited for.

    Args:
        pcm: Raw 16kHz mono s16le PCM of the utterance.
        expect_wake_prefix: Whether *pcm* begins with the wake-word
            audio whose transcript must confirm the wake.
        wake_agreed: Whether both of the page's recognizers heard the
            wake word.
        wake_samples: How many samples at the start of *pcm* precede
            the speech, which gpt-transcribe hears without them.

    Returns:
        What :func:`~kiss.server.speech.transcribe_pcm` returns for
        the utterance, its ``language`` ``"en"`` when gpt-transcribe
        heard it as English by then.
    """
    speech = trim_trailing_silence(pcm)
    command = functools.partial(
        transcribe_pcm,
        speech,
        expect_wake_prefix=expect_wake_prefix,
        wake_agreed=wake_agreed,
        wake_samples=wake_samples,
        trimmed=True,
    )
    if "en" not in language_id.voice_languages():
        return command()
    heard = _HEARD.submit(transcribe_english, speech[2 * (wake_samples or 0) :] or speech)
    result = command()
    english = heard.result() if heard.done() else None
    heard.cancel()  # not made at all when its turn has not come
    written = result["text"]
    if (
        english is not None
        and written
        and result["language"] != "en"
        and (_is_latin(written) or _is_mostly_latin(written))
    ):
        words = strip_leading_wake_word(english["text"])
        if len(words.split()) >= FAST_PATH_WORDS or _same_words(words, written):
            result["language"] = "en"
    return result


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
        """Hold the session: send the audio fed in, report the words.

        None is opened for a guest of the machine without a key for it
        (:func:`kiss.core.model_access.model_refusal`).
        """
        if model_access.model_refusal(PREVIEW_MODEL, None):
            return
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
                            logger.debug(
                                "%s: %s", PREVIEW_MODEL, user_context.log_error(event.get("error")),
                            )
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
            user_context.log_failure(
                logger, "%s session failed", PREVIEW_MODEL, level=logging.DEBUG,
            )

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
        submitted: Whether its ``voiceTranscribe`` has arrived: the
            utterance is over, and is never given up to make room for
            another (:meth:`DictationStreams.feed`).
    """

    def __init__(self, preview: LivePreview) -> None:
        self.pcm = bytearray()
        self.preview = preview
        self.early: asyncio.Task[dict[str, Any]] | None = None
        self.early_len = 0
        self.submitted = False
        # When the last audio came (:meth:`add`): what the page's wait counts from.
        self.heard_at = 0.0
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
        self.heard_at = asyncio.get_running_loop().time()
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
        # The answers :meth:`transcript` waits for, by their connection;
        # and the connections that have gone, whose transcripts are
        # no words (:meth:`gone`).
        self._answers: dict[asyncio.Task[dict[str, Any]], Any] = {}
        self._gone: weakref.WeakSet[Any] = weakref.WeakSet()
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
        speaker went on) drops that transcription.  A connection with
        :data:`MAX_OPEN_UTTERANCES` utterances open gives up the oldest
        that is not :meth:`submit`-ted to open another, and opens none
        when all are: that round is transcribed when it arrives whole.
        Audio that comes after :meth:`close` is not taken.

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
                spoken = [other for other in mine if not self._open[other].submitted]
                if not spoken:
                    return
                self._open.pop(spoken[0]).close()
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
                self._track(asyncio.ensure_future(
                    transcribe(bytes(utterance.pcm[:settled]), trimmed=True),
                ))
                if settled else None
            )

    def submit(self, endpoint: Any, round_id: int | None) -> float:
        """Note that an utterance is over, as its ``voiceTranscribe`` arrives.

        Its transcript may then wait its turn behind the connection's
        earlier ones, meanwhile its utterance is kept (:meth:`feed`)
        and its time to be answered runs.  Speech that is not dictated
        (a wake command) is submitted with no round: it is given its
        time alone.

        Args:
            endpoint: The connection of the page that recorded it.
            round_id: The page's tag of the utterance, if it has one.

        Returns:
            When, on the event loop's clock, the transcript is due:
            :data:`REPLY_DEADLINE_SECONDS` after the utterance's last
            audio (after now, for one that streamed none).
        """
        heard_at = asyncio.get_running_loop().time()
        utterance = None if round_id is None else self._open.get((endpoint, round_id))
        if utterance is not None:
            utterance.submitted = True
            heard_at = utterance.heard_at
        return heard_at + REPLY_DEADLINE_SECONDS

    def gone(self, endpoint: Any) -> bool:
        """Tell whether the connection *endpoint* has gone (:meth:`forget`)."""
        return endpoint in self._gone

    async def transcript(
        self, endpoint: Any, round_id: int | None, pcm: bytes, deadline: float | None = None,
    ) -> dict[str, Any]:
        """Return the transcript of a finished utterance.

        The transcription that :meth:`feed` started is the answer when
        it was given the very audio that is transcribed now, the
        trimmed utterance; any difference (audio that never arrived, a
        page that streams none) and the utterance is transcribed here,
        unless it is due already.  An answer is waited for until
        *deadline*, and only while its connection is there
        (:meth:`forget`); a connection that has gone is answered no
        words at once.

        Args:
            endpoint: The connection of the page that recorded it.
            round_id: The page's tag of the utterance, if it has one.
            pcm: The whole utterance as 16 kHz mono s16le PCM.
            deadline: When the transcript is due, as :meth:`submit`
                told when the utterance arrived; ``None`` submits it
                now.

        Returns:
            What :func:`transcribe` returns for the trimmed utterance;
            ``{"text": "", "language": None}`` when it was given up.
        """
        if deadline is None:
            deadline = self.submit(endpoint, round_id)
        if self.gone(endpoint):
            return dict(_NO_WORDS)
        loop = asyncio.get_running_loop()
        # The utterance stays open during the trim, where :meth:`forget`
        # and :meth:`close` give it up should its page or the daemon go.
        trimmed = await by_deadline(
            loop.run_in_executor(None, trim_trailing_silence, pcm), deadline,
        )
        utterance = None if round_id is None else self._open.pop((endpoint, round_id), None)
        answer = None
        try:
            left = deadline - loop.time()
            if trimmed is None or self.gone(endpoint):
                return dict(_NO_WORDS)
            if (
                utterance is not None
                and utterance.early is not None
                and trimmed == utterance.pcm[:utterance.early_len]
            ):
                answer = utterance.early
            elif left <= 0:
                return dict(_NO_WORDS)
            else:
                answer = self._track(asyncio.ensure_future(transcribe(trimmed, trimmed=True)))
            self._answers[answer] = endpoint
            await asyncio.wait({answer}, timeout=max(0.0, left))
            return answer.result() if answer.done() and not answer.cancelled() else dict(_NO_WORDS)
        finally:
            # Answered or given up (the daemon is shutting down, the
            # page has gone): either way nothing of it is to run on.
            if answer is not None:
                self._answers.pop(answer, None)
                answer.cancel()
            if utterance is not None:
                utterance.close()

    def forget(self, endpoint: Any) -> None:
        """Give up the utterances and the transcripts of a connection that has gone."""
        self._gone.add(endpoint)
        for key in [key for key in self._open if key[0] is endpoint]:
            self._open.pop(key).close()
        for answer in [answer for answer, of in self._answers.items() if of is endpoint]:
            answer.cancel()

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

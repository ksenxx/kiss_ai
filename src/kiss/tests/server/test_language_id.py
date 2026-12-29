# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The languages the user speaks (:mod:`kiss.server.language_id`) in the voice paths.

The owner speaks English, Hindi and Bengali only, and the voice input
named that speech Urdu, Russian, Spanish, Italian and more.  With the
languages listed (``voice_languages``), every utterance is one of
them, and it is written down as it was said, in its own script.  The
live tests speak real sentences with macOS voices (Samantha for
English, Lekha for Hindi, Piya for Bengali) to the real models: Gemini
for the language and the words, gpt-transcribe for what it hears of
them.

Not reachable at will: the branch of ``speech._spoken_language`` that
drops a language the transcription agent named outside the user's
list.  It needs a model to misjudge real speech, which it does for a
fragment or a lone word only now and then (5 clips in 430; 13 of 306
commands of under a second, and other ones when the same recording is
resampled another way), so
``test_a_short_english_command_is_english`` holds whether or not
``dictation.transcribe_command`` has such a command to make English.
What it makes of each answer of gpt-transcribe's, in time or late, is
tested with stand-ins for both models in ``test_dictation``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import pytest

from kiss.core import config as config_module
from kiss.core.user_config import DEFAULTS, apply_config_to_env
from kiss.server import dictation, language_id
from kiss.server.speech import (
    _spoken_language,
    pcm_to_wav_bytes,
    transcribe_pcm,
    trim_trailing_silence,
)
from kiss.tests.conftest import IS_WINDOWS, has_gemini_api_key, has_openai_api_key
from kiss.tests.core.models import gemini_sse_harness
from kiss.tests.core.models.gemini_sse_harness import GeminiScript, chunk, text_part
from kiss.tests.server.pause import Pause, logged
from kiss.tests.server.test_voice_dual_check import _tone_pcm

ENGLISH = "Please open the settings page and change the theme to dark."
HINDI = "मुझे कल सुबह दिल्ली जाना है।"
BENGALI = "আমি আজ বিকেলে কলকাতায় যাব।"
#: English as the owner dictates it at times, a Hindi word here and there.
MIXED = (
    "Just say something and whatever you want. आपको, you have to think "
    "in your mind कि, yeah, that is fine."
)
#: The fields ``apply_config_to_env`` sets, put back after each test.
_APPLIED = (
    "max_budget",
    "claude_code_use_subscription",
    "codex_use_subscription",
    "tool_output_compaction",
    "summaries",
    "refusal_fallback_model",
    "voice_languages",
)
#: How much earlier than its timeout a timed wait may end: on Windows the
#: kernel expires a wait on its 15.6 ms timer tick while ``time.monotonic()``
#: reads the high-resolution counter, so a 10 s wait can measure 9.99984 s.
#: Elsewhere a wait ends no earlier than its time; the millisecond is for
#: the clock a wait is timed by where that is not the monotonic one.
WAIT_SLACK = 0.02 if IS_WINDOWS else 0.001

live = pytest.mark.skipif(
    not (shutil.which("say") and shutil.which("afconvert"))
    or not has_gemini_api_key()
    or not has_openai_api_key(),
    reason="needs macOS TTS, GEMINI_API_KEY and OPENAI_API_KEY",
)


def _say(text: str, voice: str) -> bytes:
    """Return *text* spoken by the macOS *voice* as 16 kHz mono s16le PCM."""
    with tempfile.TemporaryDirectory() as folder:
        aiff = Path(folder) / "speech.aiff"
        wav = Path(folder) / "speech.wav"
        _run_tool(["say", "-v", voice, text, "-o", str(aiff)], voice)
        _run_tool(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)],
            voice,
        )
        with wave.open(str(wav), "rb") as audio:
            return audio.readframes(audio.getnframes())


def _run_tool(command: list[str], voice: str) -> None:
    """Run one audio tool of :func:`_say`, failing the test if it stalls for two minutes."""
    try:
        subprocess.run(command, check=True, timeout=120)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{command[0]} stalled making the {voice} clip: {command}")


def _held(entered: threading.Semaphore, gate: threading.Event, _locals: object) -> bool:
    """Note a language request's thread, then hold it at its entry until *gate* is set.

    A *matching* of :class:`Pause` bound with ``partial``: it holds
    every entering thread itself (a Pause holds one only) and returns
    False, so the thread then runs on unchanged.
    """
    entered.release()
    gate.wait(60)
    return False


@pytest.fixture
def languages(monkeypatch: pytest.MonkeyPatch) -> None:
    """The user speaks English, Hindi and Bengali."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "voice_languages", "en,hi,bn")


def test_the_setting_lists_the_languages(monkeypatch: pytest.MonkeyPatch) -> None:
    """``config.json``'s ``voice_languages`` reaches the voice paths as
    tags, each once; a junk value is no list; one language needs no
    request and none gives no answer."""
    for name in _APPLIED:
        monkeypatch.setattr(
            config_module.DEFAULT_CONFIG, name, getattr(config_module.DEFAULT_CONFIG, name)
        )
    apply_config_to_env({"voice_languages": " EN, hi ,,bn,en"})
    assert language_id.voice_languages() == ["en", "hi", "bn"]
    apply_config_to_env({"voice_languages": 7})
    assert config_module.DEFAULT_CONFIG.voice_languages == DEFAULTS["voice_languages"]
    apply_config_to_env({"voice_languages": ""})
    assert language_id.voice_languages() == []
    assert language_id.identify_language(b"", ["hi"]) == "hi"
    assert language_id.identify_language(b"", []) is None


@pytest.mark.usefixtures("languages")
def test_a_language_is_not_asked_for_behind_the_requests_under_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Of more utterances at once than there are requests, the rest are the transcriber's to name.

    A local Gemini endpoint answers every request, the transcriptions
    too, with a Hindi sentence.  The language requests of the first
    :data:`~kiss.server.language_id.MAX_REQUESTS` utterances are held
    at their start until one more utterance has been transcribed: that
    one found every request under way and asked none.  A request that
    waited for its turn behind those was made, and paid for, after the
    others were answered.
    """
    speech = _tone_pcm(0.5)
    said = {"text": "कल दिल्ली जाओ", "language": "hi"}
    more = language_id.MAX_REQUESTS + 1
    for url, gemini in gemini_sse_harness.serve():
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, "GEMINI_API_KEY", "test-key")
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", url)
        gemini.play([chunk([text_part("hi\n" + said["text"])], finish_reason="STOP")], delay=0.2)
        entered = threading.Semaphore(0)
        gate = threading.Event()
        with (
            Pause(language_id._answer.__code__, functools.partial(_held, entered, gate)),
            concurrent.futures.ThreadPoolExecutor(more) as callers,
        ):
            try:
                held = [
                    callers.submit(transcribe_pcm, speech)
                    for _ in range(language_id.MAX_REQUESTS)
                ]
                for _ in range(language_id.MAX_REQUESTS):
                    assert entered.acquire(timeout=30), "a language request never started"
                assert callers.submit(transcribe_pcm, speech).result(timeout=60) == said
            finally:
                gate.set()
            assert [future.result(timeout=60) for future in held] == [said] * (more - 1)
        assert _language_requests(gemini) == language_id.MAX_REQUESTS
        # The only language a user speaks is not asked for: the one
        # WAV made of the speech is the transcription's.
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, "voice_languages", "bn")
        encoded: list[dict[str, object]] = []
        with Pause(pcm_to_wav_bytes.__code__, functools.partial(logged, encoded)):
            assert transcribe_pcm(speech) == {**said, "language": "bn"}
        assert len(encoded) == 1
        assert (_language_requests(gemini), len(gemini.requests)) == (more - 1, 2 * more)
        # A request that has ended makes room for the next one.
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, "voice_languages", "en,hi")
        assert transcribe_pcm(speech) == said
        assert _language_requests(gemini) == more


def _language_requests(gemini: GeminiScript) -> int:
    """Return how many of the requests *gemini* got ask which language an utterance is in."""
    return sum("Reply with exactly one tag" in json.dumps(asked) for asked in gemini.requests)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no limit of threads to lower")
def test_a_request_that_cannot_be_started_holds_no_thread() -> None:
    """With no thread to be had, a request is not made, then or later, and holds no permit.

    A process that may start no thread (its user's process limit) is
    asked for more languages than there are requests; each one is
    ``None``.  A pool queued each of them before it failed to start a
    thread, and made every one, and paid for it, once a thread could
    be had.  A user whose threads the limit does not count (root,
    macOS) prints that and is skipped.
    """
    child = (
        "import functools, resource, threading\n"
        "from kiss.core import config\n"
        "from kiss.server import language_id\n"
        "config.DEFAULT_CONFIG.GEMINI_API_KEY = ''  # each request fails at once, unpaid\n"
        "from kiss.tests.server.pause import Pause, logged\n"
        "asked = []\n"
        "with Pause(language_id.identify_language.__code__, functools.partial(logged, asked)):\n"
        "    limits = resource.getrlimit(resource.RLIMIT_NPROC)\n"
        "    resource.setrlimit(resource.RLIMIT_NPROC, (1, limits[1]))\n"
        "    try:\n"
        "        threading.Thread(target=int).start()\n"
        "    except RuntimeError:\n"
        "        pass\n"
        "    else:\n"
        "        print('unlimited')\n"
        "        raise SystemExit(0)\n"
        "    refused = [language_id.request_language(b'', ['en', 'hi'])\n"
        "               for _ in range(language_id.MAX_REQUESTS + 2)]\n"
        "    resource.setrlimit(resource.RLIMIT_NPROC, limits)\n"
        "    assert refused == [None] * len(refused), refused\n"
        "    for _ in range(language_id.MAX_REQUESTS + 1):\n"
        "        request = language_id.request_language(b'', ['en', 'hi'])\n"
        "        assert request is not None, 'a request that was not started holds a permit'\n"
        "        request.result(timeout=60)\n"
        "assert len(asked) == language_id.MAX_REQUESTS + 1, len(asked)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", child], capture_output=True, text=True, timeout=180,
    )
    assert done.returncode == 0, done.stderr
    if done.stdout.strip() == "unlimited":
        pytest.skip("this user's threads are not limited")


@live
@pytest.mark.live_api
def test_each_utterance_is_one_of_the_listed_languages() -> None:
    """English, Hindi and Bengali are told apart, also without English
    on the list; a request that fails gives no answer."""
    english = pcm_to_wav_bytes(_say(ENGLISH, "Samantha"))
    hindi = pcm_to_wav_bytes(_say(HINDI, "Lekha"))
    bengali = pcm_to_wav_bytes(_say(BENGALI, "Piya"))
    listed = ["en", "hi", "bn"]
    assert language_id.identify_language(english, listed) == "en"
    assert language_id.identify_language(hindi, listed) == "hi"
    assert language_id.identify_language(bengali, listed) == "bn"
    assert language_id.identify_language(hindi, ["hi", "bn"]) == "hi"
    assert language_id.identify_language(b"not audio", listed) is None


@live
@pytest.mark.live_api
@pytest.mark.usefixtures("languages")
def test_spoken_commands_come_back_as_said_with_their_language() -> None:
    """The wake path writes Hindi and Bengali down in their own script
    and names their language, also after the English wake word, which
    is cut and which the language is not told from."""
    result = dictation.transcribe_command(_say(HINDI, "Lekha"))
    assert result["language"] == "hi"
    assert "दिल्ली" in result["text"]
    result = dictation.transcribe_command(_say(BENGALI, "Piya"))
    assert result["language"] == "bn"
    assert "কলকাতা" in result["text"]
    wake = _say("Hey Sorcar.", "Samantha")
    result = dictation.transcribe_command(
        wake + _say(HINDI, "Lekha"),
        expect_wake_prefix=True,
        wake_agreed=True,
        wake_samples=len(wake) // 2,
    )
    assert result["language"] == "hi"
    assert "दिल्ली" in result["text"]
    assert "sorcar" not in result["text"].lower()


def test_a_language_that_does_not_come_is_the_transcribers() -> None:
    """When the request for the language never answers, the one the
    transcription agent named is taken, after the request's bound."""
    start = time.monotonic()
    assert _spoken_language(concurrent.futures.Future(), "en", ["en", "hi", "bn"]) == "en"
    assert time.monotonic() - start >= language_id.LANGUAGE_ID_TIMEOUT_SECONDS - WAIT_SLACK


@live
@pytest.mark.live_api
@pytest.mark.usefixtures("languages")
def test_the_composers_mic_types_each_utterance_as_it_was_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """English is typed in English and Hindi in Hindi, each with its
    language found; a user who speaks no English is never told they
    did."""
    english = trim_trailing_silence(_say(ENGLISH, "Samantha"))
    result = asyncio.run(dictation.transcribe(english))
    assert result["language"] == "en"
    assert "settings page" in result["text"].lower()
    short = trim_trailing_silence(_say("Open settings.", "Samantha"))
    assert "settings" in asyncio.run(dictation.transcribe(short))["text"].lower()
    result = asyncio.run(dictation.transcribe(trim_trailing_silence(_say(HINDI, "Lekha"))))
    assert result["language"] == "hi"
    assert "दिल्ली" in result["text"]
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "voice_languages", "hi,bn")
    # One of theirs, or unknown when the language request gave no answer in
    # time: never a language they did not list.
    assert asyncio.run(dictation.transcribe(english))["language"] in ("hi", "bn", None)


@live
@pytest.mark.live_api
@pytest.mark.usefixtures("languages")
def test_a_short_english_command_is_english() -> None:
    """The model that names the language took each of these commands
    for Hindi or Bengali at least twice in four (2026-12-18), in one
    resampling of the recording or the other.  What the audio model
    then writes is word for word what gpt-transcribe heard as English,
    so the command spoken hands-free is English, after the wake word
    too; the composer's mic, which tells nobody the language, types
    the same words.  A Bengali command that gpt-transcribe mishears as
    English ("Please chalao.") is not English: the audio model writes
    other words, in Bengali."""
    for words, voice in (("Pause", "Samantha"), ("Run it", "Aman"), ("Do it", "Rishi")):
        command = _say(words, voice)
        result = asyncio.run(dictation.transcribe(trim_trailing_silence(command)))
        assert result["text"].strip(".!").lower() == words.lower()
        result = dictation.transcribe_command(command)
        assert result["language"] == "en", (words, voice, result)
        assert result["text"].strip(".!").lower() == words.lower()
    wake = _say("Hey Sorcar.", "Samantha")
    result = dictation.transcribe_command(
        wake + command, expect_wake_prefix=True, wake_samples=len(wake) // 2
    )
    assert result["language"] == "en", result
    assert result["text"].strip(".!").lower() == "do it"
    assert dictation.transcribe_command(_say("টেস্ট চালাও", "Piya"))["language"] in ("hi", "bn")


@live
@pytest.mark.live_api
@pytest.mark.usefixtures("languages")
def test_english_with_a_few_hindi_words_is_english() -> None:
    """gpt-transcribe names this dictation English, and the audio model
    writes most of its words in Latin letters, so a command of it is
    English.  The model that names the language called the recording
    Hindi in 2 of 6 requests, and a 17-second recording of the owner's
    like it in 2 of 8 (2026-12-18): what gpt-transcribe heard as
    English in four words or more is English.  Spoken hands-free the
    recording was Hindi in 2 of 12 requests before gpt-transcribe was
    asked there too.  The composer's mic types the same words, also
    the product's name."""
    mixed = trim_trailing_silence(_say(MIXED, "Aman"))
    with concurrent.futures.ThreadPoolExecutor(4) as callers:
        for result in callers.map(dictation.transcribe_command, [mixed] * 6):
            assert result["language"] == "en", result
            assert "think" in result["text"].lower()
    assert "think" in asyncio.run(dictation.transcribe(mixed))["text"].lower()
    named = trim_trailing_silence(_say("Sorcar, please run all of the tests again.", "Samantha"))
    result = asyncio.run(dictation.transcribe(named))
    assert "sorcar" in result["text"].lower()
    assert "run all of the tests" in result["text"].lower()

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
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import pytest

from kiss.core import config as config_module
from kiss.core.user_config import DEFAULTS, apply_config_to_env
from kiss.server import dictation, language_id
from kiss.server.speech import pcm_to_wav_bytes, transcribe_pcm, trim_trailing_silence
from kiss.tests.conftest import has_gemini_api_key, has_openai_api_key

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
        subprocess.run(["say", "-v", voice, text, "-o", str(aiff)], check=True)
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)],
            check=True,
        )
        with wave.open(str(wav), "rb") as audio:
            return audio.readframes(audio.getnframes())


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


@live
@pytest.mark.live_api
@pytest.mark.usefixtures("languages")
def test_a_language_that_does_not_come_is_the_transcribers() -> None:
    """When the request for the language never answers, the one the
    transcription agent named is taken, after the request's bound."""
    start = time.monotonic()
    result = transcribe_pcm(_say(ENGLISH, "Samantha"), spoken=concurrent.futures.Future())
    assert time.monotonic() - start >= language_id.LANGUAGE_ID_TIMEOUT_SECONDS
    assert result["language"] == "en"
    assert "settings" in result["text"].lower()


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

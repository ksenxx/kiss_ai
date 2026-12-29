"""Tests for the DUAL "Hey Sorcar" wake check of ``transcribe_pcm``.

The wake word is verified twice: locally in the browser (Vosk grammar
decoding in ``media/voice.js``) and again from the transcript.  The
browser prepends the wake word's own audio to the captured utterance
(``wakePrefixed``), so a genuine wake's transcript begins with
something that sounds like "Hey Sorcar";
:func:`kiss.server.speech.split_wake_prefix` confirms and cuts that
prefix, and an unconfirmed transcript is rejected as a false wake
(empty ``text``).

The end-to-end tests call the REAL :func:`transcribe_pcm` — real
:class:`KISSAgent`, real OpenAI client, real HTTP — against a local
stand-in for the chat-completions endpoint with a fixed reply
(``test_dictation.SpeechApi``), so the tests can steer the transcript
exactly:

- a transcript that starts with the wake word yields the text with
  the wake word cut;
- a transcript WITHOUT the wake word is rejected: empty ``text`` (before
  the dual check, whatever the STT hallucinated was submitted as the
  user's command);
- a non-English transcript without the wake word is accepted only when
  both browser recognizers heard it (``wakeAgreed``), because the
  audio model may leave the wake word out of speech in another
  language, or write it in that language's script;
- the audio attached to the API request is the WAV of the PCM handed
  in, proving the capture itself is what gets transcribed.

The model, told that a recording may begin with the wake word, also
writes the word where nobody said it.  A wake its transcript confirms
is therefore held against a second transcript of the recording, asked
for at the same time as of any other recording: English words that do
not begin with the word take the wake back, and nothing else does.
The second transcript is optional: one that cannot be asked for, fails
or is late decides nothing, and the model is asked nothing more for it
once its recording is decided (:class:`TestSecondTranscript`).

The prefix-gate functions themselves are exercised directly with the
transcript shapes gpt-audio produces for "Hey Sorcar" ("Hey Sorcar,",
"Hey Sarkar.", "Hey soccer") plus the spellings it could fall back to.
"""

from __future__ import annotations

import base64
import contextlib
import functools
import io
import json
import math
import struct
import subprocess
import sys
import threading
import time
import unittest
import wave
from concurrent.futures import Future
from typing import Any

from kiss.core import config as config_module
from kiss.server import language_id, speech
from kiss.server.speech import (
    SAMPLE_RATE,
    levenshtein,
    sounds_like_wake_word,
    split_wake_prefix,
    transcribe_pcm,
)
from kiss.tests.agents.sorcar.local_model_server import ScriptedHandler, serve, text_body
from kiss.tests.conftest import refused_port
from kiss.tests.server.conftest import environ
from kiss.tests.server.pause import Pause, any_call, logged


class TestLevenshtein(unittest.TestCase):
    """The edit-distance helper of the fuzzy wake-prefix match."""

    def test_identical(self) -> None:
        self.assertEqual(levenshtein("sorcar", "sorcar"), 0)

    def test_empty_vs_word(self) -> None:
        self.assertEqual(levenshtein("", "abc"), 3)
        self.assertEqual(levenshtein("abc", ""), 3)

    def test_substitutions_insertions_deletions(self) -> None:
        self.assertEqual(levenshtein("sorcar", "sorkar"), 1)
        self.assertEqual(levenshtein("sorcar", "sorca"), 1)
        self.assertEqual(levenshtein("sorcar", "sorrcar"), 1)
        self.assertEqual(levenshtein("kitten", "sitting"), 3)


class TestSoundsLikeWakeWord(unittest.TestCase):
    """Transcribed words that must (not) count as the wake word."""

    def test_known_transcription_aliases(self) -> None:
        for word in ["sorcar", "Sorcar", "SORCAR,", "Sarkar", "sorkar!",
                     "sarcar", "Soccer"]:
            self.assertTrue(sounds_like_wake_word(word), word)

    def test_joined_two_word_aliases(self) -> None:
        # Any split whose letters collapse to a listed spelling counts.
        for words in ["sir car", "Sore car", "sar car,", "Sor car"]:
            self.assertTrue(sounds_like_wake_word(words), words)

    def test_fuzzy_near_misses_match(self) -> None:
        # Plausible one-off STT spellings within edit distance 1.
        for word in ["sorcer", "sorcars", "sorca", "zorcar", "sourcar"]:
            self.assertTrue(sounds_like_wake_word(word), word)

    def test_ordinary_words_do_not_match(self) -> None:
        # Two edits from "sorcar" already reach everyday words.
        for word in ["", "the", "hey", "sorry", "solar", "sonar", "oscar",
                     "sugar", "saucer", "car", "abracadabra", "please",
                     "!!!", "42"]:
            self.assertFalse(sounds_like_wake_word(word), word)

    def test_ordinary_word_pairs_never_fuzzy_match(self) -> None:
        # The fuzzy branch must not apply to joined pairs, only the
        # alias list may: "so car" is one edit from the wake word.
        for words in ["so car", "our car", "sorry car", "the car"]:
            self.assertFalse(sounds_like_wake_word(words), words)


class TestSplitWakePrefix(unittest.TestCase):
    """Confirming and cutting the wake word at the transcript's start."""

    def test_plain_prefix_is_cut(self) -> None:
        self.assertEqual(
            split_wake_prefix("Hey Sorcar open the door"),
            (True, "open the door"),
        )

    def test_punctuated_prefix_is_cut(self) -> None:
        self.assertEqual(
            split_wake_prefix("Hey Sorcar, what is the weather like today?"),
            (True, "what is the weather like today?"),
        )
        self.assertEqual(
            split_wake_prefix("Hey, Sorcar. Run the tests, please."),
            (True, "Run the tests, please."),
        )
        self.assertEqual(
            split_wake_prefix("Hey Sorcar! open the door"),
            (True, "open the door"),
        )

    def test_unspaced_dash_does_not_join_the_command_word(self) -> None:
        # Punctuation separates words: "Sorcar—run" must not be
        # matched as one token that swallows the verb.
        self.assertEqual(
            split_wake_prefix("Hey Sorcar—run the tests"),
            (True, "run the tests"),
        )
        self.assertEqual(
            split_wake_prefix("Hey Sorcar-open the door"),
            (True, "open the door"),
        )

    def test_alias_prefixes_are_cut(self) -> None:
        for prefix in ["Hey Sarkar", "Hey soccer,", "Hey Sorkar.", "Hey Sorcer"]:
            confirmed, rest = split_wake_prefix(f"{prefix} run the tests")
            self.assertTrue(confirmed, prefix)
            self.assertEqual(rest, "run the tests", prefix)

    def test_two_word_alias_prefix_is_cut(self) -> None:
        self.assertEqual(
            split_wake_prefix("Hey sir car, run the tests"),
            (True, "run the tests"),
        )

    def test_noise_before_the_wake_word_is_cut_too(self) -> None:
        # The pre-wake ring can pick up a breath or a stray word before
        # the wake phrase; gpt-audio may also drop the "Hey".
        self.assertEqual(
            split_wake_prefix("Okay, hey Sorcar, do it"),
            (True, "do it"),
        )
        self.assertEqual(split_wake_prefix("Sorcar, do it"), (True, "do it"))

    def test_single_word_match_does_not_eat_the_next_word(self) -> None:
        # Span 1 is tried before span 2 at every position.
        self.assertEqual(
            split_wake_prefix("Hey Sorcar car wash hours"),
            (True, "car wash hours"),
        )

    def test_wake_word_only_yields_empty_rest(self) -> None:
        self.assertEqual(split_wake_prefix("Hey Sorcar."), (True, ""))
        self.assertEqual(split_wake_prefix("Hey Sorcar"), (True, ""))

    def test_content_after_the_cut_is_preserved_verbatim(self) -> None:
        # Exactly ONE wake prefix is cut: a genuine command mentioning
        # the name right after the wake phrase keeps its words.
        self.assertEqual(
            split_wake_prefix("Hey Sorcar, Sorcar is the name of the app"),
            (True, "Sorcar is the name of the app"),
        )

    def test_transcript_without_wake_word_is_rejected(self) -> None:
        for text in [
            "open the door",
            "the weather is nice today",
            "please provide the audio",
            "I bought a candelabra for the abstract algebra lecture",
            "",
        ]:
            confirmed, rest = split_wake_prefix(text)
            self.assertFalse(confirmed, text)
            self.assertEqual(rest, text.strip(), text)

    def test_everyday_hey_phrases_and_the_old_wake_word_are_rejected(self) -> None:
        # Sound-alikes the browser's grammar force-fits onto the phrase,
        # and "Abracadabra", must not confirm a wake.
        for text in [
            # A paused "Hey, so the car." wakes the browser (grammar
            # "hey sir car", free "hey so the car"); this check drops it.
            "Hey, so the car.",
            "Hey so, the car broke down again",
            "Hey Sarah, can you call me",
            "Hey sir, the car is here",
            "Sorry, car trouble today",
            "Abracadabra, open the door",
        ]:
            confirmed, _rest = split_wake_prefix(text)
            self.assertFalse(confirmed, text)

    def test_trailing_alias_wake_within_the_window_is_cut(self) -> None:
        # A trailing-alias wake ("... hey Sorcar") can carry several
        # ring words before the wake word; the 8-word window must reach
        # it.
        self.assertEqual(
            split_wake_prefix(
                "Could you please help me now hey Sorcar, open the door"
            ),
            (True, "open the door"),
        )

    def test_wake_word_beyond_the_scan_window_is_rejected(self) -> None:
        confirmed, _rest = split_wake_prefix(
            "one two three four five six seven eight Sorcar said nothing"
        )
        self.assertFalse(confirmed)

    def test_earlier_sound_alike_words_do_not_shadow_the_wake_word(self) -> None:
        # Words sharing sounds with the name come first, but none of
        # them is within one edit of it, so the cut happens at the name.
        self.assertEqual(
            split_wake_prefix("Sorry, solar car, hey Sorcar, open the door"),
            (True, "open the door"),
        )


def _attached_wav_pcm(request_body: str | bytes) -> bytes:
    """Return the s16le PCM of the ``input_audio`` WAV in a JSON request body."""
    payload = json.loads(request_body)
    datas: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            audio = node.get("input_audio")
            if isinstance(audio, dict) and isinstance(
                audio.get("data"), str
            ):
                datas.append(audio["data"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(payload)
    assert len(datas) == 1, f"expected one audio part, got {len(datas)}"
    wav_bytes = base64.b64decode(datas[0])
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getframerate() == SAMPLE_RATE
        assert wf.getnchannels() == 1
        return wf.readframes(wf.getnframes())


def _tone_pcm(seconds: float, amplitude: int = 12000) -> bytes:
    """Return *seconds* of a clearly audible 440Hz tone of peak *amplitude* (s16le PCM)."""
    count = int(seconds * SAMPLE_RATE)
    frames = [
        int(amplitude * math.sin(2 * math.pi * 440 * i / SAMPLE_RATE))
        for i in range(count)
    ]
    return struct.pack(f"<{count}h", *frames)


def _asked(request: dict[str, Any]) -> str:
    """Return what the model was asked to do with the sound of *request*."""
    sound, words = next(m for m in request["messages"] if m["role"] == "user")["content"]
    assert sound["type"] == "input_audio"
    return str(words["text"])


def _second_transcripts_ended() -> None:
    """Wait until every second transcript asked for so far has ended.

    One job for each thread of their pool, which meet at a barrier: they
    all run at once only when nothing submitted before them still runs.
    A test waits while its model is up: a second transcript left under
    way would be asked of whatever the environment names afterwards.
    """
    threads = speech.MAX_SECOND_TRANSCRIPTS
    barrier = threading.Barrier(threads)
    for job in [speech._SECOND_TRANSCRIPTS.submit(barrier.wait, 30) for _ in range(threads)]:
        job.result(40)


class TestDualCheckEndToEnd(unittest.TestCase):
    """The real transcription agent against a canned transcription API."""

    def setUp(self) -> None:
        # No listed language (KISS_VOICE_LANGUAGES): only gpt-audio, on the local API.
        config = config_module.DEFAULT_CONFIG
        self.addCleanup(setattr, config, "voice_languages", config.voice_languages)
        config.voice_languages = ""

    def _transcribe(
        self,
        reply_text: str,
        pcm: bytes,
        expect_wake_prefix: bool = True,
        wake_agreed: bool = False,
        keep_wake_word: bool = False,
    ) -> tuple[dict[str, Any], list[bytes]]:
        """Run ``transcribe_pcm`` on *pcm* with the API answering *reply_text*.

        A failed API call is raised (``raise_failure``), so an empty
        result is the dual check's verdict, not a lost request.  Of a
        recording after the wake word the requests returned are those
        for the transcript that decides: its second transcript, which
        the API answers the same, is :class:`TestSecondTranscript`'s.
        """
        # Imported here: test_dictation imports this module's helpers.
        from kiss.tests.server.test_dictation import SpeechApi

        api = SpeechApi(written=reply_text)
        try:
            with environ(
                OPENAI_BASE_URL=f"http://127.0.0.1:{api.port}/v1",
                OPENAI_API_KEY="sk-kiss-dual-check-test",
            ):
                try:
                    result = transcribe_pcm(
                        pcm,
                        expect_wake_prefix=expect_wake_prefix,
                        wake_agreed=wake_agreed,
                        keep_wake_word=keep_wake_word,
                        raise_failure=True,
                    )
                finally:
                    # Also when the call fails: its second transcript ends while
                    # the API and the environment are still this test's.
                    _second_transcripts_ended()
        finally:
            api.close()
        if not expect_wake_prefix:
            return result, api.chats
        return result, [
            chat for chat in api.chats if speech.WAKE_WORD_PROMPT in _asked(json.loads(chat))
        ]

    def test_confirmed_wake_prefix_is_cut_from_the_speech(self) -> None:
        result, bodies = self._transcribe(
            "en\nHey Sorcar, please open the editor.", _tone_pcm(1.0),
        )
        self.assertEqual(result, {"text": "please open the editor.", "language": "en"})
        self.assertEqual(len(bodies), 1)

    def test_unconfirmed_transcript_is_rejected_as_false_wake(self) -> None:
        result, bodies = self._transcribe(
            "en\nplease open the editor.", _tone_pcm(1.0),
        )
        self.assertEqual(result, {"text": "", "language": None})
        self.assertEqual(len(bodies), 1)

    def test_without_the_flag_the_transcript_is_kept_verbatim(self) -> None:
        result, _bodies = self._transcribe(
            "en\nplease open the editor.", _tone_pcm(1.0),
            expect_wake_prefix=False,
        )
        self.assertEqual(result, {"text": "please open the editor.", "language": "en"})

    def test_dictation_keeps_a_first_word_that_sounds_like_the_wake_word(self) -> None:
        # Speech typed with the composer's mic follows no wake word, so
        # its first word is the user's even when it is an alias of the
        # name ("soccer", "Sarkar").  It used to be cut like a wake word.
        for spoken in ("Soccer practice is at five.", "Sarkar's proof is in section 3."):
            result, _bodies = self._transcribe(
                f"en\n{spoken}", _tone_pcm(1.0),
                expect_wake_prefix=False, keep_wake_word=True,
            )
            self.assertEqual(result, {"text": spoken, "language": "en"})
        # A message of an older page, which may still carry the word, loses it.
        result, _bodies = self._transcribe(
            "en\nSoccer practice is at five.", _tone_pcm(1.0), expect_wake_prefix=False,
        )
        self.assertEqual(result, {"text": "practice is at five.", "language": "en"})

    def test_non_english_speech_needs_both_browser_recognizers(self) -> None:
        # The audio model may leave the wake word out of speech in
        # another language, so an unconfirmed transcript
        # with a non-English language tag is still reported when both
        # browser recognizers heard the word (wakeAgreed).
        result, _bodies = self._transcribe(
            "fr\nHello everyone.", _tone_pcm(1.0), wake_agreed=True,
        )
        self.assertEqual(result, {"text": "Hello everyone.", "language": "fr"})
        # Without that agreement it is a false wake, like the Russian
        # and Bengali background talk accepted on 2026-11-08.
        result, bodies = self._transcribe("ru\nOh, my toy fell down.", _tone_pcm(1.0))
        self.assertEqual(result, {"text": "", "language": None})
        self.assertEqual(len(bodies), 1)
        # Agreement never rescues an English transcript without the word.
        result, bodies = self._transcribe(
            "en\nPlease open the editor.", _tone_pcm(1.0), wake_agreed=True,
        )
        self.assertEqual(result, {"text": "", "language": None})
        self.assertEqual(len(bodies), 1)

    def test_the_handed_in_audio_is_what_gets_transcribed(self) -> None:
        pcm = _tone_pcm(1.0)
        _result, bodies = self._transcribe("en\nHey Sorcar, open it.", pcm)
        self.assertEqual(_attached_wav_pcm(bodies[0]), pcm)

    def test_silent_audio_never_reaches_the_api(self) -> None:
        result, bodies = self._transcribe(
            "en\nHey Sorcar, open it.", b"\x00\x00" * SAMPLE_RATE,
        )
        self.assertEqual(result, {"text": "", "language": None})
        self.assertEqual(bodies, [])

    def test_the_one_user_of_a_machine_is_told_the_words_that_were_not_used(self) -> None:
        # The log of a machine with one user is that user's own: a transcript that
        # is retried or dropped is named on stderr word for word, as it always was.
        # (What a guest of a machine said is not: singularity's test_guest_voice.)
        refusal = "Please provide the audio, and I will transcribe and translate it accordingly."
        for reply, expect_wake_prefix, told in (
            (
                refusal, False,
                f"transcription attempt 1 returned a refusal-shaped hallucination: {refusal!r}\n"
                f"transcription attempt 2 returned a refusal-shaped hallucination: {refusal!r}\n",
            ),
            (
                "en\nplease open the editor.", True,
                "wake word not confirmed by the transcript; rejecting the utterance: "
                "'please open the editor.'\n",
            ),
        ):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                _result, bodies = self._transcribe(
                    reply, _tone_pcm(1.0), expect_wake_prefix=expect_wake_prefix,
                )
            self.assertEqual(len(bodies), 2 if reply == refusal else 1)
            self.assertIn(told, stderr.getvalue())


class WakeModel(ScriptedHandler):
    """The transcription model, answering by what it is asked instead of in order.

    The first scripted body answers a request that tells of the wake word, the
    second a request asked as of any other recording (the second transcript),
    which is recorded as it arrives and answered once ``second_answers`` is set.
    While ``second_asked`` is clear a request of the first kind is answered only
    once one of the second kind has arrived, which sets it: the recording is
    decided with its second transcript under way.  ``second_answered`` is set
    once a second transcript has got its answer.
    """

    second_answers = threading.Event()
    second_asked = threading.Event()
    second_answered = threading.Event()
    told_status = 200
    """The HTTP status of the answer to a request that tells of the wake word."""

    def do_POST(self) -> None:  # noqa: N802
        """Record the request and answer it by its prompt."""
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        cls = type(self)
        second = speech.WAKE_WORD_PROMPT not in _asked(request)
        with cls.lock:
            cls.requests.append(request)
        if second:
            cls.second_asked.set()
            cls.second_answers.wait(30)
        else:
            cls.second_asked.wait(30)
            if cls.told_status != 200:
                self.send_error(cls.told_status, "The model turned the request down")
                return
        body = cls.script[int(second)]
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        if second:
            cls.second_answered.set()


class TurnedDown(WakeModel):
    """The model when it turns down every request that tells of the wake word."""

    told_status = 400


TOLD_OF_THE_WAKE_WORD = speech.TRANSCRIPTION_USER_PROMPT + speech.WAKE_WORD_PROMPT
"""What the transcript that decides about a recording after the wake word is asked for with."""
AS_ANY_RECORDING = speech.TRANSCRIPTION_USER_PROMPT + speech.PRODUCT_NAME_PROMPT
"""What the words of dictation are asked for with, and the second transcript."""


class TestSecondTranscript(unittest.TestCase):
    """A wake its transcript confirms, held against the recording's second transcript."""

    def setUp(self) -> None:
        # No listed language (KISS_VOICE_LANGUAGES): only gpt-audio, on the local server.
        config = config_module.DEFAULT_CONFIG
        for name in ("voice_languages", "GEMINI_API_KEY"):
            self.addCleanup(setattr, config, name, getattr(config, name))
        config.voice_languages = ""
        self.addCleanup(
            setattr, speech, "SECOND_TRANSCRIPT_WAIT_SECONDS",
            speech.SECOND_TRANSCRIPT_WAIT_SECONDS,
        )
        for event in (WakeModel.second_answers, WakeModel.second_asked):
            event.set()
            self.addCleanup(event.set)

    def _transcribe(
        self, told: str, as_said: str, recordings: int = 1,
        model: type[WakeModel] = WakeModel,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Transcribe *recordings* recordings that begin with the wake word's audio.

        The *model* writes *told* when it is told of the wake word and *as_said*
        when it is not.  Returns what ``transcribe_pcm`` returned for each
        recording, and every request the model got.  A second transcript the
        model holds back is answered once the recordings are decided, also when
        one of them fails, and has ended before the model stops.
        """
        with (
            serve([text_body(told), text_body(as_said)], model) as (url, requests),
            environ(
                OPENAI_BASE_URL=url,
                OPENAI_API_KEY="sk-kiss-second-transcript-test",
                KISS_VOICE_AUDIO_TIMEOUT="20",
            ),
        ):
            try:
                results = [
                    transcribe_pcm(_tone_pcm(1.0), expect_wake_prefix=True, raise_failure=True)
                    for _ in range(recordings)
                ]
            finally:
                WakeModel.second_answers.set()
                _second_transcripts_ended()
        return results, requests

    def test_a_wake_word_only_the_told_transcript_wrote_is_no_wake(self) -> None:
        # A recording of "Hey, so the car broke down again" that the browser took for
        # one after the wake word ran as the command "the car broke down again.":
        # gpt-audio, told that the recording may begin with the wake word, wrote the
        # word (in 20 of 39 synthesized recordings of such sentences, 2026-12-28).
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            results, requests = self._transcribe(
                "en\nHey Sorcar, the car broke down again.",
                "en\nHey, so the car broke down again.",
            )
        self.assertEqual(results, [{"text": "", "language": None}])
        self.assertIn(
            "wake word not confirmed by the second transcript; rejecting the utterance: "
            "'Hey Sorcar, the car broke down again.'\n",
            stderr.getvalue(),
        )
        # One request of each kind, both with the recording as it was handed in.
        self.assertEqual(
            sorted(_asked(request) for request in requests),
            sorted([TOLD_OF_THE_WAKE_WORD, AS_ANY_RECORDING]),
        )
        for request in requests:
            self.assertEqual(_attached_wav_pcm(json.dumps(request)), _tone_pcm(1.0))

    def test_a_second_transcript_that_cannot_tell_takes_no_wake_back(self) -> None:
        refusal = "Please provide the audio, and I will transcribe and translate it accordingly."
        for told, as_said, command, language in (
            # It begins with the word too, in a spelling the model falls back to.
            ("en\nHey Sorcar, open the editor.", "en\nHey Sarkar. Open the editor.", None, "en"),
            # Speech of another language: asked as of any other recording, the model
            # writes the wake word in that language's letters, or leaves it out.
            ("hi\nHey Sorcar, दरवाज़ा बंद करो", "hi\nहे सरकार, दरवाज़ा बंद करो", "दरवाज़ा बंद करो", "hi"),
            ("bn\nHey Sorcar, দরজা বন্ধ করো", "bn\nদরজা বন্ধ করো", "দরজা বন্ধ করো", "bn"),
            # No transcript at all: the model refused both of its attempts.
            ("en\nHey Sorcar, open the editor.", refusal, None, "en"),
        ):
            with self.subTest(as_said=as_said):
                results, _requests = self._transcribe(told, as_said)
                self.assertEqual(
                    results, [{"text": command or "open the editor.", "language": language}],
                )

    def test_a_second_transcript_that_is_late_or_has_no_turn_decides_nothing(self) -> None:
        # The model holds every second transcript back until all recordings are
        # decided: each wake waits its bound and stands.  The pool's threads are
        # taken by the first recordings' requests; the last one's has no turn by
        # the time its recording is decided, and is never made.
        speech.SECOND_TRANSCRIPT_WAIT_SECONDS = 0.2
        WakeModel.second_answers.clear()
        recordings = speech.MAX_SECOND_TRANSCRIPTS + 1
        results, requests = self._transcribe(
            "en\nHey Sorcar, open it.", "en\nOpen it.", recordings,
        )
        self.assertEqual(results, [{"text": "open it.", "language": "en"}] * recordings)
        asked = [_asked(request) for request in requests]
        self.assertEqual(asked.count(TOLD_OF_THE_WAKE_WORD), recordings)
        self.assertEqual(asked.count(AS_ANY_RECORDING), speech.MAX_SECOND_TRANSCRIPTS)

    def test_a_wake_word_with_nothing_after_it_waits_for_no_second_transcript(self) -> None:
        speech.SECOND_TRANSCRIPT_WAIT_SECONDS = 20.0  # what waiting would take
        WakeModel.second_answers.clear()
        start = time.monotonic()
        results, _requests = self._transcribe("en\nHey Sorcar.", "en\nOpen it.")
        self.assertLess(time.monotonic() - start, 10.0)
        self.assertEqual(results, [{"text": "", "language": "en"}])

    def test_a_user_who_listed_languages_is_asked_once(self) -> None:
        # Gemini is asked first then (its endpoint refuses every connect here) and
        # gpt-audio on the retry: an arrangement the second transcript was not
        # measured in, so none is asked for and the transcript decides alone.
        config = config_module.DEFAULT_CONFIG
        config.voice_languages, config.GEMINI_API_KEY = "en", "test-key"
        with refused_port() as port, environ(GOOGLE_GEMINI_BASE_URL=f"http://127.0.0.1:{port}"):
            results, requests = self._transcribe("en\nHey Sorcar, open it.", "en\nOpen it.")
        self.assertEqual(results, [{"text": "open it.", "language": "en"}])
        self.assertEqual(
            [_asked(request) for request in requests],
            [TOLD_OF_THE_WAKE_WORD + " The speech is in English."],
        )

    def test_a_second_transcript_without_a_word_takes_no_wake_back(self) -> None:
        # English with no word in it tells nothing of what was said.  The model
        # answers the first request once the second has come, and the second at
        # once: the second transcript is waited for and read, and decides nothing.
        speech.SECOND_TRANSCRIPT_WAIT_SECONDS = 20.0
        for as_said in ('en\n""', '{"language": "en", "text": ""}', "en\n.", "en\n…"):
            with self.subTest(as_said=as_said):
                WakeModel.second_asked.clear()
                results, requests = self._transcribe("en\nHey Sorcar, open it.", as_said)
                self.assertEqual(results, [{"text": "open it.", "language": "en"}])
                self.assertEqual(len(requests), 2)

    def test_only_english_words_without_the_wake_word_take_a_wake_back(self) -> None:
        for written, added in (
            ({"text": "Open it.", "language": "en"}, True),
            ({"text": "Open it.", "language": "en-US"}, True),
            ({"text": "Hey Sarkar. Open it.", "language": "en"}, False),
            ({"text": "", "language": "en"}, False),
            ({"text": "?!", "language": "en"}, False),
            ({"text": "দরজা বন্ধ করো", "language": "bn"}, False),
            ({"text": "", "language": None}, False),
        ):
            with self.subTest(written=written):
                second: Future[dict[str, Any]] = Future()
                second.set_result(written)
                self.assertIs(speech._wake_word_was_added(second), added)
        # One that failed is none, as one that was not asked for.
        failed: Future[dict[str, Any]] = Future()
        failed.set_exception(RuntimeError("the second transcript failed"))
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertFalse(speech._wake_word_was_added(failed))
        self.assertIn("second transcript failed: ", stderr.getvalue())
        self.assertFalse(speech._wake_word_was_added(None))

    def test_a_second_transcript_that_cannot_be_asked_for_fails_no_command(self) -> None:
        # The pool takes no job once it is shut down, as it is when the interpreter
        # exits, and raises as it does when no thread can be started.  In a process
        # of its own: the pool of this one serves the other tests.
        child = (
            "import json, os, struct\n"
            "from kiss.core import config\n"
            "from kiss.server import speech\n"
            "from kiss.tests.agents.sorcar.local_model_server import serve, text_body\n"
            "config.DEFAULT_CONFIG.voice_languages = ''\n"
            "speech._SECOND_TRANSCRIPTS.shutdown()\n"
            "sound = struct.pack('<2h', 12000, -12000) * 8000\n"
            "with serve([text_body('en\\nHey Sorcar, open it.')]) as (url, requests):\n"
            "    os.environ.update(OPENAI_BASE_URL=url, OPENAI_API_KEY='sk-kiss-no-pool-test')\n"
            "    results = [\n"
            "        speech.transcribe_pcm(sound, expect_wake_prefix=True, raise_failure=raised)\n"
            "        for raised in (False, True)\n"
            "    ]\n"
            "print(json.dumps({'results': results, 'requests': len(requests)}))\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", child], capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(
            json.loads(done.stdout.splitlines()[-1]),
            {"results": [{"text": "open it.", "language": "en"}] * 2, "requests": 2},
        )
        self.assertEqual(done.stderr.count("no second transcript: "), 2)

    def test_a_second_transcript_of_a_decided_recording_asks_nothing(self) -> None:
        # What the pool still holds of a recording that is decided, the job of a
        # thread that could not be started among them, runs once a thread is free.
        # It asks no model: not for the words, nor for the language, which is asked
        # of another model for a user who lists two languages by then.
        config = config_module.DEFAULT_CONFIG
        decided = threading.Event()
        decided.set()
        for listed in ("", "en,hi"):
            with self.subTest(listed=listed):
                config.voice_languages, config.GEMINI_API_KEY = listed, "test-key"
                asked: list[dict[str, Any]] = []
                with (
                    serve([text_body("en\nOpen it.")]) as (url, requests),
                    refused_port() as port,
                    environ(
                        OPENAI_BASE_URL=url,
                        OPENAI_API_KEY="sk-kiss-second-transcript-test",
                        GOOGLE_GEMINI_BASE_URL=f"http://127.0.0.1:{port}",
                    ),
                    Pause(language_id.request_language.__code__, functools.partial(logged, asked)),
                ):
                    result = transcribe_pcm(
                        _tone_pcm(1.0), keep_wake_word=True, trimmed=True, raise_failure=True,
                        unwanted=decided,
                    )
                self.assertEqual(
                    (result, requests, asked), ({"text": "", "language": None}, [], []),
                )

    def test_a_recording_decided_while_an_attempt_is_made_ready_asks_nothing(self) -> None:
        # The second transcript has its turn, and its recording is decided while the
        # attempt's settings and sound are made.  The look at ``unwanted`` is the
        # last thing before the request, so the model is not asked.  (Looked at
        # before the attempt was made ready, the request went out after the
        # decision: paid for, and read by nobody.)
        decided = threading.Event()
        results: list[dict[str, Any]] = []
        with (
            serve([text_body("en\nOpen it.")]) as (url, requests),
            environ(OPENAI_BASE_URL=url, OPENAI_API_KEY="sk-kiss-second-transcript-test"),
            Pause(speech._transcription_config.__code__, any_call) as made_ready,
        ):
            transcript = threading.Thread(
                target=lambda: results.append(
                    transcribe_pcm(
                        _tone_pcm(1.0), keep_wake_word=True, trimmed=True, raise_failure=True,
                        unwanted=decided,
                    )
                ),
            )
            transcript.start()
            try:
                self.assertTrue(made_ready.paused.wait(30), "no attempt was made ready")
                decided.set()
            finally:
                made_ready.release()
                transcript.join(60)
        self.assertEqual((results, requests), ([{"text": "", "language": None}], []))

    def test_a_refusal_that_comes_once_the_recording_is_decided_is_not_asked_again(self) -> None:
        # The transcript that decides holds no wake word and comes while the second
        # one is under way: the recording is turned down.  The model then refuses
        # the second transcript.  Asking again, as for a transcript somebody waits
        # for, would be a request nobody reads, on the user's bill.
        refusal = "Please provide the audio, and I will transcribe and translate it accordingly."
        WakeModel.second_answers.clear()
        WakeModel.second_asked.clear()
        results, requests = self._transcribe("en\nDo not send this.", refusal)
        self.assertEqual(results, [{"text": "", "language": None}])
        self.assertEqual(
            sorted(_asked(request) for request in requests),
            sorted([TOLD_OF_THE_WAKE_WORD, AS_ANY_RECORDING]),
        )

    def test_a_recording_that_fails_leaves_no_second_transcript_under_way(self) -> None:
        # The model turns down the request that decides while the second transcript
        # waits for its answer.  That one gets its answer and has ended before the
        # model and the environment go: left under way, it would lose its answer to
        # the stopping model and ask whatever the environment names next.
        for event in (WakeModel.second_answers, WakeModel.second_asked, WakeModel.second_answered):
            event.clear()
        # Imported here, not with the module: the helpers of this module are imported by a
        # test that needs the HTTP client of openai not loaded yet (test_model_import_lock).
        from openai import BadRequestError

        with self.assertRaises(BadRequestError):
            self._transcribe("en\nHey Sorcar, open it.", "en\nOpen it.", model=TurnedDown)
        self.assertTrue(WakeModel.second_answered.wait(10))


if __name__ == "__main__":
    unittest.main()

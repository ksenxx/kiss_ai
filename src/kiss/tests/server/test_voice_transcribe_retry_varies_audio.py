# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""E2E: a refused transcription is retried with DIFFERENT audio bytes.

Reproduces the 2026-10-01 failure of
``test_web_voice_transcribe.py::test_actual_voice_is_transcribed``:
gpt-audio answered real speech with "Please provide the audio, and I
will transcribe and translate it accordingly." on BOTH attempts.  The
API routes identical requests to the same replica, which at
temperature 0 repeats the identical refusal, so a byte-identical
retry could never recover.  ``transcribe_pcm`` now appends
:data:`RETRY_EXTRA_TAIL_SECONDS` of silence on the retry.

The same test failed again on 2026-12-28: the first attempt was
answered "Please provide the audio that you would like transcribed.",
which was not taken for a refusal (only "transcribe" after the request
for the audio was), so it was not retried and came back as the words
that were said (:data:`LATER_REFUSALS`).

The tests drive the real ``transcribe_pcm`` against the scripted local
chat-completions server of the agent tests, which records every request
body and scripts its replies (refusal first, transcript second); the
attached WAVs prove what audio each attempt carried.
"""

from __future__ import annotations

import json
import unittest
from typing import Any

from kiss.core import config as config_module
from kiss.server.speech import (
    RETRY_EXTRA_TAIL_SECONDS,
    SAMPLE_RATE,
    TRAILING_SILENCE_KEEP_SECONDS,
    transcribe_pcm,
)
from kiss.tests.agents.sorcar.local_model_server import serve, text_body
from kiss.tests.conftest import refused_port
from kiss.tests.server.conftest import environ
from kiss.tests.server.test_voice_dual_check import (
    _attached_wav_pcm,
    _second_transcripts_ended,
    _tone_pcm,
)

_GEMINI_URL = "GOOGLE_GEMINI_BASE_URL"

REFUSAL = (
    "Please provide the audio, and I will transcribe and translate it "
    "accordingly."
)
LATER_REFUSALS = (
    "Please provide the audio, and I will transcribe it exactly as spoken.",
    "Please provide the audio that you would like transcribed.",
    "I'm sorry, but I can't identify the language or transcribe the audio without hearing it. "
    "Please provide the audio, and I'll be able to assist you.",
)
"""What gpt-audio answered spoken commands with on 2026-12-28, asked for no translation."""
TRANSCRIPT = "en\nOpen the readme file."
SPEECH = _tone_pcm(1.0, 20000)
"""A second of a loud tone: sound that counts as speech."""


def _attached_pcm(request: dict[str, Any]) -> bytes:
    """Return the s16le PCM of the single ``input_audio`` WAV in a recorded request."""
    return _attached_wav_pcm(json.dumps(request))


def _silence(seconds: float) -> bytes:
    return b"\x00\x00" * int(SAMPLE_RATE * seconds)


class TestRetryVariesAudio(unittest.TestCase):
    """``transcribe_pcm`` against a scripted local API."""

    def setUp(self) -> None:
        # No listed language (KISS_VOICE_LANGUAGES): only gpt-audio, on the local server.
        config = config_module.DEFAULT_CONFIG
        self.addCleanup(setattr, config, "voice_languages", config.voice_languages)
        config.voice_languages = ""

    def _transcribe(
        self, replies: list[str], pcm: bytes, **kwargs: Any,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Transcribe *pcm* against a server answering *replies* (the last repeats)."""
        with (
            serve([text_body(reply) for reply in replies]) as (url, requests),
            environ(
                OPENAI_BASE_URL=url,
                OPENAI_API_KEY="sk-kiss-retry-test",
                KISS_VOICE_AUDIO_TIMEOUT="20",
            ),
        ):
            result = transcribe_pcm(pcm, **kwargs)
            _second_transcripts_ended()
            return result, requests

    def test_refused_first_attempt_is_retried_with_longer_audio(self) -> None:
        """The retry carries the utterance plus a second of silence, and wins.

        However the refusal is worded.
        """
        for refusal in (REFUSAL, *LATER_REFUSALS):
            with self.subTest(refusal=refusal):
                result, requests = self._transcribe(
                    [refusal, TRANSCRIPT], SPEECH + _silence(2.0),
                )
                self.assertEqual(result, {"text": "Open the readme file.", "language": "en"})
                self.assertEqual(len(requests), 2)
                first = _attached_pcm(requests[0])
                second = _attached_pcm(requests[1])
                self.assertEqual(first, SPEECH + _silence(TRAILING_SILENCE_KEEP_SECONDS))
                self.assertEqual(second, first + _silence(RETRY_EXTRA_TAIL_SECONDS))

    def test_two_refusals_report_no_speech(self) -> None:
        """Both attempts refused: no hallucinated command is forwarded."""
        result, requests = self._transcribe([REFUSAL, REFUSAL], SPEECH)
        self.assertEqual(result, {"text": "", "language": None})
        self.assertEqual(len(requests), 2)

    def test_accepted_first_attempt_makes_one_request(self) -> None:
        """A transcript on the first attempt is returned without a retry."""
        result, requests = self._transcribe([TRANSCRIPT, REFUSAL], SPEECH)
        self.assertEqual(result["text"], "Open the readme file.")
        self.assertEqual(len(requests), 1)

    def test_words_in_their_own_script_are_not_asked_for_again(self) -> None:
        """Speech is written down as it was said, so a reply in another
        script is the answer: one request, and no line of it is dropped."""
        said = "दरवाज़ा बंद करो"
        result, requests = self._transcribe([f"hi\n{said}", REFUSAL], SPEECH)
        self.assertEqual(result, {"text": said, "language": "hi"})
        self.assertEqual(len(requests), 1)
        result, requests = self._transcribe(
            [f"hi\n{said}\nClose the door.", REFUSAL], SPEECH,
        )
        self.assertEqual(result, {"text": f"{said}\nClose the door.", "language": "hi"})
        self.assertEqual(len(requests), 1)
        # After the wake word too: the word is cut, the command stays Hindi.  Its
        # two requests are the transcript and the second transcript, asked for at
        # the same time: neither is asked for again.
        result, requests = self._transcribe(
            [f"hi\nHey Sorcar, {said}"], SPEECH, expect_wake_prefix=True,
        )
        self.assertEqual(result, {"text": said, "language": "hi"})
        self.assertEqual(len(requests), 2)

    def test_labeled_reply_lines_lose_their_labels(self) -> None:
        """gpt-audio's "The language tag is: hi" reply about Hindi parses as
        the two-line shape; a label naming no tag is the user's text."""
        result, _requests = self._transcribe(
            ["The language tag is: hi\nThe English text is: Close the door."],
            SPEECH,
        )
        self.assertEqual(result, {"text": "Close the door.", "language": "hi"})
        result, _requests = self._transcribe(
            ["The language tag is: hi\nPlease write the English translation: Open."],
            SPEECH,
        )
        self.assertEqual(
            result, {"text": "Please write the English translation: Open.", "language": "hi"}
        )
        # The numbered wording, and the labeled lines under a plain tag
        # line, which they at times follow, in either wording.
        for labeled in (
            "line 1: hi\nline 2: Close the door.",
            "hi\nThe language tag is: hi\nThe English text is: Close the door.",
            "hi\nline 1: hi\nline 2: Close the door.",
        ):
            result, _requests = self._transcribe([labeled], SPEECH)
            self.assertEqual(result, {"text": "Close the door.", "language": "hi"})
        result, _requests = self._transcribe(["en\nLine 1: Python is fun"], SPEECH)
        self.assertEqual(result, {"text": "Line 1: Python is fun", "language": "en"})
        # Under a tag line, labeled lines that name another tag are the
        # user's words, however much like a tag the first of them ends.
        for dictated in ("Line 1: foo\nLine 2: bar", "Language: Go\nis nice"):
            result, _requests = self._transcribe([f"en\n{dictated}"], SPEECH)
            self.assertEqual(result, {"text": dictated, "language": "en"})
        result, _requests = self._transcribe(["Language: Python\nis my pick"], SPEECH)
        self.assertEqual(result, {"text": "Language: Python\nis my pick", "language": None})

    def test_a_failing_first_model_is_retried_on_gpt_audio(self) -> None:
        """A model other than gpt-audio that fails (Gemini blocks some
        harmless speech outright) leaves the retry to gpt-audio.

        The user listed a language, so Gemini is asked first; its
        endpoint is a port that refuses every connect.
        """
        config = config_module.DEFAULT_CONFIG
        self.addCleanup(setattr, config, "GEMINI_API_KEY", config.GEMINI_API_KEY)
        config.voice_languages, config.GEMINI_API_KEY = "en", "test-key"
        with refused_port() as port, environ(**{_GEMINI_URL: f"http://127.0.0.1:{port}"}):
            result, requests = self._transcribe([TRANSCRIPT], SPEECH)
        self.assertEqual(result, {"text": "Open the readme file.", "language": "en"})
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["model"], "gpt-audio")


if __name__ == "__main__":
    unittest.main()

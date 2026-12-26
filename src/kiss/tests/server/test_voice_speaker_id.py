"""End-to-end tests for speaker identification of dictated speech.

Real audio, real speech models — no mocks.  The daemon identifies the
speaker of every ``voiceTranscribe`` utterance with the Vosk
speaker-identification model (x-vector embeddings compared by cosine
distance; :class:`kiss.server.speech.SpeakerIdentifier`).  Each
distinct voice gets a unique number starting from 1; the same voice
keeps its number across utterances.

- ``TestSpeakerRegistry`` drives the real embedding registry with raw
  vectors, covering every assignment branch (first speaker, distinct
  speaker, repeat speaker, degenerate zero vector).
- ``TestSpeakerIdFromWav`` synthesizes three utterances with two
  different macOS TTS voices (A, B, A), feeds them to the real
  identifier and asserts the speakers are numbered [1, 2, 1].
- ``TestOneUserAlone`` feeds the real identifier a recorded sentence
  at three speeds (:func:`voice`), on every machine: one user's voices
  are numbered as they always were, and no guest's voices to drop
  (:meth:`SpeakerIdentifier.forget`) changes them.  How several users
  are numbered apart is in ``singularity/tests/server/test_guest_voice.py``.
"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from kiss.server.speech import SpeakerIdentifier, SpeakerRegistry, default_models_dir
from kiss.tests.server.test_voice_agent_transcribe import HAVE_MAC_TTS, _tts_pcm

SLOW, PLAIN, FAST = 0.75, 1.0, 1.33
"""Three speeds of :func:`voice` that the speaker model takes for three people."""


def voice(speed: float) -> bytes:
    """Return a spoken sentence played *speed* times as fast: 16 kHz mono s16le PCM.

    ``spoken_sentence.wav`` is "Open the settings page" in a
    text-to-speech voice (OpenAI ``gpt-4o-mini-tts``, voice ``coral``),
    1.6 seconds.  Played slower or faster, the pitch and the formants
    of the voice move with it, and to the speaker model the result is
    another person: over 25 runs each (2026-12-19) the embeddings of
    :data:`SLOW`, :data:`PLAIN` and :data:`FAST` were 0.79 to 1.0 apart
    in cosine distance and those of one speed at most 0.012, with
    0.6 as what tells two voices apart.  Two different voices of that
    text-to-speech model are 0.6 apart at best, and a voice made of
    formants alone is seldom given an embedding at all.
    """
    with wave.open(str(Path(__file__).with_name("spoken_sentence.wav")), "rb") as clip:
        samples = np.frombuffer(clip.readframes(clip.getnframes()), dtype="<i2")
    at = np.arange(0, len(samples) - 1, speed)
    played: bytes = np.interp(at, np.arange(len(samples)), samples).round().astype("<i2").tobytes()
    return played


def _two_english_voices() -> tuple[str, str] | None:
    """Pick two clearly different installed English macOS voices."""
    voices = subprocess.run(
        ["say", "-v", "?"], capture_output=True, text=True, check=True, timeout=60,
    ).stdout
    preferred = ["Samantha", "Daniel", "Karen", "Moira", "Rishi", "Alex",
                 "Fred", "Tessa"]
    installed = []
    for line in voices.splitlines():
        if "en_" in line or "en-" in line:
            installed.append(line.split()[0])
    chosen = [v for v in preferred if v in installed]
    if len(chosen) >= 2:
        return chosen[0], chosen[1]
    if len(installed) >= 2:
        return installed[0], installed[1]
    return None


class TestSpeakerRegistry(unittest.TestCase):
    """The real embedding registry, driven with raw x-vector shapes."""

    def test_first_speaker_gets_number_one(self) -> None:
        registry = SpeakerRegistry()
        self.assertEqual(registry.identify([1.0, 0.0, 0.0]), 1)

    def test_distinct_voice_gets_next_number(self) -> None:
        registry = SpeakerRegistry()
        self.assertEqual(registry.identify([1.0, 0.0, 0.0]), 1)
        self.assertEqual(registry.identify([0.0, 1.0, 0.0]), 2)
        self.assertEqual(registry.identify([0.0, 0.0, 1.0]), 3)

    def test_same_voice_keeps_its_number(self) -> None:
        registry = SpeakerRegistry()
        self.assertEqual(registry.identify([1.0, 0.0, 0.0]), 1)
        self.assertEqual(registry.identify([0.0, 1.0, 0.0]), 2)
        self.assertEqual(registry.identify([0.99, 0.01, 0.0]), 1)
        self.assertEqual(registry.identify([0.01, 0.99, 0.0]), 2)

    def test_exact_repeat_embedding_matches(self) -> None:
        registry = SpeakerRegistry()
        vec = [0.3, -0.5, 0.8, 0.1]
        self.assertEqual(registry.identify(vec), 1)
        self.assertEqual(registry.identify(list(vec)), 1)

    def test_zero_vector_is_a_new_speaker_not_a_crash(self) -> None:
        registry = SpeakerRegistry()
        self.assertEqual(registry.identify([1.0, 0.0]), 1)
        self.assertEqual(registry.identify([0.0, 0.0]), 2)
        self.assertEqual(registry.identify([1.0, 0.0]), 1)

    def test_empty_vector_is_a_new_speaker_not_a_crash(self) -> None:
        registry = SpeakerRegistry()
        self.assertEqual(registry.identify([]), 1)
        self.assertEqual(registry.identify([1.0, 0.0]), 2)


@unittest.skipUnless(HAVE_MAC_TTS, "requires macOS `say` and `afconvert`")
class TestSpeakerIdFromWav(unittest.TestCase):
    """Distinct voices get distinct numbers; repeats keep theirs."""

    def test_two_voices_numbered_in_order_and_repeat_matches(self) -> None:
        pair = _two_english_voices()
        if not pair:
            self.skipTest("fewer than two English macOS TTS voices installed")
        voice_a, voice_b = pair
        identifier = SpeakerIdentifier(default_models_dir())
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            speakers = [
                identifier.speaker_of(_tts_pcm(tmpdir, f"speech{i}", text, voice))
                for i, (voice, text) in enumerate([
                    (voice_a, "fix the parser bug"),
                    (voice_b, "run all the tests"),
                    (voice_a, "update the documentation"),
                ])
            ]
        self.assertEqual(speakers, [1, 2, 1])


class TestOneUserAlone(unittest.TestCase):
    """One user's voices, from real audio: numbered in the order they are first heard."""

    def test_each_voice_keeps_its_number_whatever_is_forgotten(self) -> None:
        identifier = SpeakerIdentifier(default_models_dir())
        heard = [identifier.speaker_of(voice(speed)) for speed in (SLOW, FAST, SLOW, PLAIN, FAST)]
        self.assertEqual(heard, [1, 2, 1, 3, 2])
        # The voices of a guest are dropped when the guest's store is sealed; there is no
        # guest here, and the one user's voices stay, also for a guest without an address.
        identifier.forget("guest@example.org")
        identifier.forget("")
        self.assertEqual([identifier.speaker_of(voice(speed)) for speed in (PLAIN, SLOW)], [3, 1])


class TestSpeakerIdentifierLocal(unittest.TestCase):
    """The real x-vector extractor, driven directly (local models only)."""

    def test_empty_pcm_yields_no_speaker(self) -> None:
        identifier = SpeakerIdentifier(default_models_dir())
        self.assertIsNone(identifier.speaker_of(b""))


    def test_broken_speaker_model_raises(self) -> None:
        # The daemon latches speaker identification off on the first
        # failure (``_identify_voice_speaker``); the identifier itself
        # must surface the broken model rather than hide it.
        from kiss.server.speech import MODEL_NAME, SPK_MODEL_NAME, ensure_model

        ensure_model(default_models_dir())
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"
            models_dir.mkdir()
            (models_dir / MODEL_NAME).symlink_to(default_models_dir() / MODEL_NAME)
            (models_dir / SPK_MODEL_NAME).mkdir()
            with self.assertRaises(Exception):
                SpeakerIdentifier(models_dir)


if __name__ == "__main__":
    unittest.main()

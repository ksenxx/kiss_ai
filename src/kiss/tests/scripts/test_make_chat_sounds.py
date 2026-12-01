# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The chat sound renderer (``kiss.scripts.make_chat_sounds``).

``render_send()`` and ``render_receive()`` are checked on the signals
they produce; ``main()``'s encoding branch needs the ``lameenc``
extension, which is a one-off tool of the script and not installed in
the project environment, so only its refusal is exercised here (a stub
module in ``sys.modules`` would be a test double).  The clips the page
ships, ``media/chat-send.mp3`` and ``media/chat-receive.mp3``, are
checked by ``test_media_cache_bust``.
"""

from __future__ import annotations

import importlib.util
import math

import pytest

from kiss.scripts import make_chat_sounds as sounds


def _rms(samples: list[float]) -> float:
    return math.sqrt(sum(x * x for x in samples) / len(samples))


def _crossings(samples: list[float]) -> int:
    return sum(1 for a, b in zip(samples, samples[1:]) if a < 0 <= b)


def test_send_is_one_short_tone_gliding_up() -> None:
    """The "sent" clip is under a quarter second of finite audio peaking
    at PEAK, silent at both ends, whose pitch more than doubles."""
    samples = sounds.render_send()
    assert len(samples) == int(sounds.RATE * sounds.SEND_LENGTH)
    assert len(samples) / sounds.RATE < 0.25
    assert all(math.isfinite(x) for x in samples)
    assert max(abs(x) for x in samples) == pytest.approx(sounds.PEAK, abs=1e-9)
    assert samples[0] == 0.0
    assert abs(samples[-1]) < 0.01
    quarter = len(samples) // 4
    assert _crossings(samples[-quarter:]) > 2 * _crossings(samples[:quarter])


def test_receive_is_two_bell_notes_the_second_ringing_out() -> None:
    """The "received" clip is ~0.5 s of finite audio peaking at PEAK: a
    note, a real gap, a second note, and a tail that decays to nothing."""
    samples = sounds.render_receive()
    sec = sounds.RATE
    assert len(samples) / sec < 0.6
    assert all(math.isfinite(x) for x in samples)
    assert max(abs(x) for x in samples) == pytest.approx(sounds.PEAK, abs=1e-9)
    assert samples[0] == 0.0
    second_at = sounds.RECEIVE_NOTES[1][1]
    first = _rms(samples[int(0.005 * sec) : int(0.03 * sec)])
    # The 15 ms before the second note are at least 9 dB quieter than
    # the first note's body, so two notes are heard.
    gap = _rms(samples[int((second_at - 0.015) * sec) : int(second_at * sec)])
    second = _rms(samples[int((second_at + 0.005) * sec) : int((second_at + 0.05) * sec)])
    tail = _rms(samples[-int(0.05 * sec) :])
    assert first > 0.1
    assert gap < first / 3
    assert second > 0.1
    assert tail < second / 20


def test_tones_start_from_silence_and_a_bell_dies_away() -> None:
    """The glide is silent at both ends, a bell attacks from zero and is
    gone five decay times later, and at_peak scales to the peak level."""
    assert sounds.glide(0.0) == 0.0
    assert abs(sounds.glide(sounds.SEND_LENGTH)) < 1e-9
    assert sounds.bell(440.0, 0.0, 0.05) == 0.0
    body = _rms([sounds.bell(440.0, 0.01 + i / sounds.RATE, 0.05) for i in range(441)])
    late = _rms([sounds.bell(440.0, 0.25 + i / sounds.RATE, 0.05) for i in range(441)])
    assert body > 0.3
    assert late < body / 50
    assert sounds.at_peak([0.5, -2.0]) == pytest.approx([0.15, -0.6])


@pytest.mark.skipif(
    importlib.util.find_spec("lameenc") is not None,
    reason="lameenc is installed here: the refusal branch cannot be reached",
)
def test_main_refuses_without_the_encoder(capsys: pytest.CaptureFixture[str]) -> None:
    """Without lameenc the script names the command to run and writes nothing."""
    before = [out.read_bytes() for out in (sounds.SEND_OUT, sounds.RECEIVE_OUT)]
    assert sounds.main() == 1
    assert "uv run --with lameenc" in capsys.readouterr().err
    assert [out.read_bytes() for out in (sounds.SEND_OUT, sounds.RECEIVE_OUT)] == before

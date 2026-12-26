# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The chat sound renderer (``kiss.scripts.make_chat_sounds``).

``render_send()``, ``render_receive()`` and ``render()`` of every clip
of ``CLIPS`` are checked on the signals they produce; ``main()``'s
encoding branch needs the ``lameenc`` extension, which is a one-off
tool of the script and not installed in the project environment, so
only its refusal is exercised here (a stub module in ``sys.modules``
would be a test double).  The clips the page ships,
``media/chat-send.mp3``, ``media/chat-receive.mp3`` and the
``media/sound-*.mp3`` of ``CLIPS``, are checked by
``test_media_cache_bust`` (each clip of ``CLIPS`` has its file, served
as audio) and by ``test_chat_sounds_live`` (their level, decoded by the
browser).
"""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys

import pytest

from kiss.scripts import make_chat_sounds as sounds
from kiss.tests.conftest import source_pinned_env


def _rms(samples: list[float]) -> float:
    return math.sqrt(sum(x * x for x in samples) / len(samples))


def _crossings(samples: list[float]) -> int:
    return sum(1 for a, b in zip(samples, samples[1:]) if a < 0 <= b)


@pytest.fixture(scope="module")
def clips() -> dict[str, list[float]]:
    """Every clip of ``CLIPS``, rendered once."""
    return {name: sounds.render(name) for name in sounds.CLIPS}


def _ids(kind: str) -> list[str]:
    """The sounds of *kind* in ``CLIPS``: ``pop`` for the clip ``send-pop``."""
    return [name.split("-", 1)[1] for name in sounds.CLIPS if name.split("-", 1)[0] == kind]


# The RMS level each clip rendered at before the clips were made softer
# (2026-12-08), when both peaked at 0.6 of full scale.
LOUD_RMS = {"send": 0.2433, "receive": 0.1190}


def test_the_clips_are_soft() -> None:
    """Both clips stay under a stated ceiling, and no tone starts with an edge.

    The ceiling: a peak of a quarter of full scale (-12 dBFS) and an RMS
    level under half (-6 dB) of what the clip had before it was made
    softer.  The "sent" tone is still under an eighth of its peak 20 ms
    in, and a chime note, which was at full level 4 ms in, is then
    under a quarter of the level it swells to.
    """
    send, receive = sounds.render_send(), sounds.render_receive()
    for name, samples in (("send", send), ("receive", receive)):
        assert max(abs(x) for x in samples) <= 0.25, name
        assert _rms(samples) < LOUD_RMS[name] / 2, name
    assert max(abs(x) for x in send[: int(0.02 * sounds.RATE)]) < sounds.PEAK / 8
    note = [sounds.bell(440.0, i / sounds.RATE, 0.05) for i in range(int(0.05 * sounds.RATE))]
    onset = note[: int(0.004 * sounds.RATE)]
    assert max(abs(x) for x in onset) < max(abs(x) for x in note) / 4


def test_send_is_one_short_tone_gliding_up() -> None:
    """The "sent" clip is under a quarter second of finite audio peaking
    at PEAK, silent at both ends, whose pitch rises by more than half."""
    samples = sounds.render_send()
    assert len(samples) == int(sounds.RATE * sounds.SEND_LENGTH)
    assert len(samples) / sounds.RATE < 0.25
    assert all(math.isfinite(x) for x in samples)
    assert max(abs(x) for x in samples) == pytest.approx(sounds.PEAK, abs=1e-9)
    assert samples[0] == 0.0
    assert abs(samples[-1]) < 0.01
    quarter = len(samples) // 4
    assert _crossings(samples[-quarter:]) > 1.5 * _crossings(samples[:quarter])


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
    assert first > 0.4 * sounds.PEAK
    assert gap < first / 3
    assert second > 0.4 * sounds.PEAK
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
    assert sounds.at_peak([0.5, -2.0]) == pytest.approx([0.25 * sounds.PEAK, -sounds.PEAK])


def test_there_is_a_choice_of_each_kind_of_sound() -> None:
    """With the classic one, five sounds for a message sent and five for a chat
    that finished."""
    assert len(_ids("send")) >= 4
    assert len(_ids("receive")) >= 4
    assert {"send", "receive"} <= {name.split("-", 1)[0] for name in sounds.CLIPS}
    assert sounds.clip_path("send-pop") == sounds.MEDIA / "sound-send-pop.mp3"


def test_every_clip_is_soft_starts_without_an_edge_and_ends_in_silence(
    clips: dict[str, list[float]],
) -> None:
    """Each clip is finite audio peaking at PEAK that starts at zero, is still
    under half its peak a millisecond in, and has died away at its end."""
    for name, samples in clips.items():
        assert all(math.isfinite(x) for x in samples), name
        assert max(abs(x) for x in samples) == pytest.approx(sounds.PEAK, abs=1e-9), name
        assert samples[0] == 0.0, name
        assert max(abs(x) for x in samples[: sounds.RATE // 1000]) < sounds.PEAK / 2, name
        assert abs(samples[-1]) < sounds.PEAK / 50, name


def test_a_chat_sound_is_short(clips: dict[str, list[float]]) -> None:
    """A "sent" clip is under 0.3 s and a "received" one under a second."""
    for kind, limit in (("send", 0.3), ("receive", 1.0)):
        for sound in _ids(kind):
            assert len(clips[f"{kind}-{sound}"]) / sounds.RATE < limit, (kind, sound)


def test_no_two_clips_sound_alike(clips: dict[str, list[float]]) -> None:
    """No two clips have the same length and the same number of cycles, the
    two classics included."""
    every = dict(clips, send=sounds.render_send(), receive=sounds.render_receive())
    prints = {name: (len(samples), _crossings(samples)) for name, samples in every.items()}
    assert len(set(prints.values())) == len(prints), prints


def test_a_blip_slides_and_a_mix_adds_up() -> None:
    """The voices the clips are made of: a blip is struck from silence and its
    pitch slides the way it is told; a sweep is the glide; a chime follows its
    partials; a mix places each voice at its start, pads the clip to its
    length and scales it to PEAK."""
    sec = sounds.RATE
    window = int(0.01 * sec)
    down = sounds.blip(620.0, 310.0, 0.022)
    up = sounds.blip(380.0, 1140.0, 0.035)
    assert down[0] == 0.0 and up[0] == 0.0
    assert len(down) == int(6 * 0.022 * sec)
    assert _crossings(down[:window]) > _crossings(down[-window:])
    assert _crossings(up[:window]) < _crossings(up[-window:])
    assert _rms(down[-window:]) < _rms(down[:window]) / 50

    assert sounds.sweep(520.0, 1040.0, 0.2) == [sounds.glide(i / sec) for i in range(8820)]
    assert sounds.chime(880.0, 0.05) == [sounds.bell(880.0, i / sec, 0.05) for i in range(11025)]
    assert sounds.chime(880.0, 0.05, sounds.GLASS) != sounds.chime(880.0, 0.05)

    mixed = sounds.mix([(0.0, [1.0, 0.0]), (1 / sec, [1.0])], 4 / sec)
    assert mixed == pytest.approx([sounds.PEAK, sounds.PEAK, 0.0, 0.0])
    assert sounds.mix([(0.0, [0.5]), (0.0, [0.5])]) == pytest.approx([sounds.PEAK])


@pytest.mark.skipif(
    importlib.util.find_spec("lameenc") is not None,
    reason="lameenc is installed here: the refusal branch cannot be reached",
)
def test_main_refuses_without_the_encoder(capsys: pytest.CaptureFixture[str]) -> None:
    """Without lameenc the script names the command to run and writes nothing."""
    outs = [sounds.SEND_OUT, sounds.RECEIVE_OUT, *map(sounds.clip_path, sounds.CLIPS)]
    before = [out.read_bytes() for out in outs]
    assert sounds.main() == 1
    assert "uv run --with lameenc" in capsys.readouterr().err
    # Run as a script, it is the module of this name that refuses.
    script = subprocess.run(
        [sys.executable, "-m", "kiss.scripts.make_chat_sounds"],
        capture_output=True, text=True, timeout=120, env=source_pinned_env(),
    )
    assert script.returncode == 1 and "uv run --with lameenc" in script.stderr
    assert [out.read_bytes() for out in outs] == before

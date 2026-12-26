# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Render the webapp's sounds: the clips of ``media/`` that ``media/kissSounds.js`` plays.

The chat page sounds a message sent from the composer and a task that
finishes or asks a question, the way a phone does, and Settings >
Sounds lets the user pick the sound of each.  The two there were
before there was a choice, ``media/chat-send.mp3`` and
``media/chat-receive.mp3`` ("Classic"), are one tone gliding up an
octave and two chime notes a fourth apart; the others,
``media/sound-<name>.mp3``, are listed in :data:`CLIPS`, with those of
the private features where an installation has them
(:mod:`kiss.core.singularity`).  All
are synthesized here rather than recorded, so they carry no licence and
can be re-rendered with other pitches by editing the constants below.
All are soft: a fifth of full scale at their loudest (:data:`PEAK`),
each tone swelling in and dying away rather than struck hard.  Run from
the repo root::

    uv run --with lameenc python -m kiss.scripts.make_chat_sounds

``lameenc`` (the LAME mp3 encoder) is a one-off tool of this script,
not a project dependency.  The renders are deterministic, so the same
source gives the same bytes.
"""

from __future__ import annotations

import array
import importlib
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kiss.core import singularity
from kiss.core.utils import atomic_write_bytes

if __name__ == "__main__":
    # Run as the module of this name, which the private sounds import
    # while it loads: run as __main__ as well, it would be loaded twice,
    # and their clips made twice.
    import kiss.scripts.make_chat_sounds

    sys.exit(kiss.scripts.make_chat_sounds.main())

RATE = 44100
MEDIA = Path(__file__).resolve().parents[1] / "webapp" / "media"
SEND_OUT = MEDIA / "chat-send.mp3"
RECEIVE_OUT = MEDIA / "chat-receive.mp3"

# Peak level of the written clips: a soft notification, a third of the
# 0.6 the first clips peaked at and well under the "working on it" ack
# (0.55).
PEAK = 0.2

# The "sent" clip: one tone gliding from SEND_FROM to SEND_TO Hz (C5 up
# to C6) in SEND_LENGTH seconds.
SEND_FROM, SEND_TO, SEND_LENGTH = 520.0, 1040.0, 0.2

# The "received" clip, as (frequency, start, decay) in Hz and seconds:
# E5 then A5, the second ringing longer.
RECEIVE_NOTES: list[tuple[float, float, float]] = [
    (659.25, 0.00, 0.055),
    (880.0, 0.13, 0.085),
]

# Seconds a chime note takes to swell to its level.
ATTACK = 0.015

# Seconds a struck tone (blip) takes to reach its level: short enough
# to sound struck, long enough to start without a click.
BLIP_ATTACK = 0.003

# The partials of a chime note, as (ratio to the fundamental, level,
# share of the note's decay): the upper ones are faint and die away
# first, which keeps the note mellow.
PARTIALS: list[tuple[float, float, float]] = [
    (1.0, 1.0, 1.0),
    (2.0, 0.2, 0.6),
    (3.0, 0.05, 0.4),
]

# The partials of a struck glass: not multiples of the fundamental,
# which is what makes the note glint.
GLASS: list[tuple[float, float, float]] = [
    (1.0, 1.0, 1.0),
    (2.76, 0.3, 0.5),
    (5.4, 0.1, 0.25),
]

# The partials of a marimba bar, tuned two and more octaves up and gone
# almost at once: the knock of the mallet on the wood.
WOOD: list[tuple[float, float, float]] = [
    (1.0, 1.0, 1.0),
    (4.0, 0.25, 0.25),
    (10.0, 0.06, 0.1),
]


def glide(
    t: float,
    start: float = SEND_FROM,
    end: float = SEND_TO,
    length: float = SEND_LENGTH,
) -> float:
    """Return one sample of a gliding tone, *t* seconds in.

    The pitch moves exponentially from *start* to *end* (equal musical
    steps in equal times) under a raised cosine that starts and ends at
    zero, so the tone swells for half its length and fades for the
    other half, with a tenth of the second harmonic for body.  Without
    the three pitches and times it is the "sent" tone of
    :func:`render_send`.

    Args:
        t: Seconds since the tone started, at most *length*.
        start: The pitch it starts at, in Hz.
        end: The pitch it ends at, in Hz; not *start*.
        length: Seconds the tone lasts.
    """
    span = math.log(end / start)
    phase = 2 * math.pi * start * length / span * math.expm1(span * t / length)
    level = math.sin(math.pi * t / length) ** 2
    return level * (math.sin(phase) + 0.1 * math.sin(2 * phase))


def bell(
    freq: float,
    t: float,
    decay: float,
    partials: list[tuple[float, float, float]] = PARTIALS,
) -> float:
    """Return one sample of a chime note at *freq*, *t* seconds in.

    The *partials*, each dying away exponentially, behind a
    raised-cosine attack of :data:`ATTACK` seconds: the note swells in,
    with no edge at its onset.

    Args:
        freq: The fundamental in Hz.
        t: Seconds since the note started.
        decay: Seconds in which the fundamental falls to 1/e.
        partials: What the note is made of, as :data:`PARTIALS`.
    """
    attack = math.sin(0.5 * math.pi * min(1.0, t / ATTACK)) ** 2
    return attack * sum(
        level * math.exp(-t / (decay * share)) * math.sin(2 * math.pi * ratio * freq * t)
        for ratio, level, share in partials
    )


def at_peak(samples: list[float]) -> list[float]:
    """Return *samples* scaled so that the loudest one is at :data:`PEAK`."""
    peak = max(abs(x) for x in samples)
    return [PEAK * x / peak for x in samples]


def sweep(start: float, end: float, length: float) -> list[float]:
    """Return a tone gliding from *start* to *end* Hz in *length* seconds (:func:`glide`)."""
    return [glide(i / RATE, start, end, length) for i in range(int(RATE * length))]


def chime(
    freq: float,
    decay: float,
    partials: list[tuple[float, float, float]] = PARTIALS,
) -> list[float]:
    """Return a chime note at *freq* Hz (:func:`bell`), rung for five of its decay times.

    Five decay times in, the note is under a hundredth of its level:
    silent.
    """
    return [bell(freq, i / RATE, decay, partials) for i in range(int(5 * decay * RATE))]


def blip(start: float, end: float, decay: float) -> list[float]:
    """Return a struck tone whose pitch slides from *start* to *end* Hz as it dies away.

    The level is at its height :data:`BLIP_ATTACK` seconds in and falls
    to 1/e every *decay* seconds, for six of them; the pitch nears *end*
    twice as fast, so most of the slide is heard: down for a pop or a
    knock, up for a drop of water.

    Args:
        start: The pitch it is struck at, in Hz.
        end: The pitch it settles on, in Hz.
        decay: Seconds in which the level falls to 1/e.
    """
    slide = decay / 2
    out = []
    for i in range(int(6 * decay * RATE)):
        t = i / RATE
        # The integral of the pitch, which is `end` plus what is left
        # of the slide.
        turns = end * t - (start - end) * slide * math.expm1(-t / slide)
        attack = math.sin(0.5 * math.pi * min(1.0, t / BLIP_ATTACK)) ** 2
        out.append(attack * math.exp(-t / decay) * math.sin(2 * math.pi * turns))
    return out


def mix(events: list[tuple[float, list[float]]], length: float = 0.0) -> list[float]:
    """Return *events* added up as one clip peaking at :data:`PEAK`, at :data:`RATE`.

    Args:
        events: What sounds, as (start in seconds, samples).
        length: Seconds the clip lasts at least: the silence after the
            last event up to it.  Without it the clip ends with its
            last event.
    """
    total = max(
        int(length * RATE),
        max(int(start * RATE) + len(samples) for start, samples in events),
    )
    out = [0.0] * total
    for start, samples in events:
        first = int(start * RATE)
        for i, x in enumerate(samples):
            out[first + i] += x
    return at_peak(out)


# One voice of a clip: when it starts (seconds), what renders it
# (sweep, chime or blip here) and with what.
Voice = tuple[float, Callable[..., list[float]], tuple[Any, ...]]

# The pitches the clips are written in, in Hz.
G4, C5, E5, G5 = 392.0, 523.25, 659.25, 783.99
C6, E6, G6 = 1046.5, 1318.51, 1567.98

# The clips besides the two classics, by name: its length in seconds
# (0: it ends with its last voice) and its voices.  The page knows a
# clip by this name (media/kissSounds.js: the sound `pop` of the kind
# `send` is "send-pop"), and the file is media/sound-<name>.mp3.
CLIPS: dict[str, tuple[float, list[Voice]]] = {
    # A message sent: under a quarter of a second.
    "send-pop": (0.0, [(0.0, blip, (620.0, 310.0, 0.022))]),
    "send-drop": (0.0, [(0.0, blip, (380.0, 1140.0, 0.035))]),
    "send-tap": (0.0, [(0.0, chime, (C6, 0.02, WOOD))]),
    "send-step": (0.0, [(0.0, chime, (G5, 0.03)), (0.07, chime, (C6, 0.045))]),
    # A chat that finished, or asks a question.
    "receive-chime": (
        0.0,
        [(0.0, chime, (C5, 0.05)), (0.11, chime, (E5, 0.05)), (0.22, chime, (G5, 0.11))],
    ),
    "receive-bell": (0.0, [(0.0, chime, (880.0, 0.16, GLASS))]),
    "receive-marimba": (0.0, [(0.0, chime, (G4, 0.06, WOOD)), (0.12, chime, (C5, 0.09, WOOD))]),
    "receive-glass": (0.0, [(0.0, chime, (E6, 0.07, GLASS)), (0.1, chime, (G6, 0.12, GLASS))]),
}

private_sounds = singularity.module("webapp.sounds")
"""The sounds of the private features (:mod:`kiss.core.singularity`); None in a release."""

if private_sounds is not None:
    CLIPS.update(private_sounds.clips())


def render_send() -> list[float]:
    """Return the "sent" clip as float samples peaking at :data:`PEAK`, at :data:`RATE`."""
    return at_peak(sweep(SEND_FROM, SEND_TO, SEND_LENGTH))


def render_receive() -> list[float]:
    """Return the "received" clip as float samples peaking at :data:`PEAK`, at :data:`RATE`.

    Each note rings for five of its decay times, by when it is silent.
    """
    return mix([(start, chime(freq, decay)) for freq, start, decay in RECEIVE_NOTES])


def render(name: str) -> list[float]:
    """Return the clip *name* of :data:`CLIPS` as float samples peaking at :data:`PEAK`."""
    length, voices = CLIPS[name]
    return mix([(start, voice(*args)) for start, voice, args in voices], length)


@singularity.takes_over("webapp.sounds")
def clip_path(name: str) -> Path:
    """Return the file the clip *name* of :data:`CLIPS` is written to."""
    return MEDIA / f"sound-{name}.mp3"


def main() -> int:
    """Render every clip and write it as a 64 kbps mono mp3 file."""
    try:
        lameenc = importlib.import_module("lameenc")
    except ImportError:
        print("lameenc is not installed: run with `uv run --with lameenc`", file=sys.stderr)
        return 1
    clips = {SEND_OUT: render_send(), RECEIVE_OUT: render_receive()}
    clips.update((clip_path(name), render(name)) for name in CLIPS)
    for out, samples in clips.items():
        pcm = array.array("h", (int(round(x * 32000)) for x in samples))
        encoder = lameenc.Encoder()
        encoder.set_bit_rate(64)
        encoder.set_in_sample_rate(RATE)
        encoder.set_channels(1)
        encoder.set_quality(2)
        data = bytes(encoder.encode(pcm.tobytes())) + bytes(encoder.flush())
        # Not truncated in place: the web server may be serving this clip now.
        atomic_write_bytes(out, data, create_mode=0o666)
        print(f"wrote {out} ({len(data)} bytes, {len(pcm) / RATE:.2f} s)")
    return 0

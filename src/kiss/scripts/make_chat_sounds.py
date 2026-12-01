# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Render the webapp's chat sounds, ``media/chat-send.mp3`` and ``media/chat-receive.mp3``.

The chat page plays the first when the user sends a message from the
composer and the second when a task finishes or asks a question
(``playSendSound`` and ``playReceiveSound`` in ``media/main.js``), the
way a phone sounds a text message sent and one received.  Both are
synthesized here rather than recorded, so they carry no licence and
can be re-rendered with other pitches by editing the constants below:
the "sent" clip is one tone gliding up, the "received" clip two
bell-like notes a fourth apart.  Run from the repo root::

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
from pathlib import Path

RATE = 44100
MEDIA = Path(__file__).resolve().parents[1] / "webapp" / "media"
SEND_OUT = MEDIA / "chat-send.mp3"
RECEIVE_OUT = MEDIA / "chat-receive.mp3"

# Peak level of the written clips: a notification (the "working on it"
# ack peaks at 0.55).
PEAK = 0.6

# The "sent" clip: one tone gliding from SEND_FROM to SEND_TO Hz in
# SEND_LENGTH seconds.
SEND_FROM, SEND_TO, SEND_LENGTH = 520.0, 1480.0, 0.16

# The "received" clip, as (frequency, start, decay) in Hz and seconds:
# G5 then C6, the second ringing longer.
RECEIVE_NOTES: list[tuple[float, float, float]] = [
    (783.99, 0.00, 0.045),
    (1046.5, 0.11, 0.085),
]

# The partials of a bell-like tone, as (ratio to the fundamental, level,
# share of the note's decay): the upper ones die away first.
PARTIALS: list[tuple[float, float, float]] = [
    (1.0, 1.0, 1.0),
    (2.0, 0.4, 0.6),
    (3.0, 0.15, 0.4),
    (4.2, 0.08, 0.25),
]


def glide(t: float) -> float:
    """Return one sample of the "sent" tone, *t* seconds in.

    The pitch rises exponentially from :data:`SEND_FROM` to
    :data:`SEND_TO` (equal musical steps in equal times) under a raised
    cosine that starts and ends at zero, with a quarter of the second
    harmonic for body.

    Args:
        t: Seconds since the clip started, at most :data:`SEND_LENGTH`.
    """
    span = math.log(SEND_TO / SEND_FROM)
    phase = 2 * math.pi * SEND_FROM * SEND_LENGTH / span * math.expm1(span * t / SEND_LENGTH)
    level = math.sin(math.pi * t / SEND_LENGTH) ** 2
    return level * (math.sin(phase) + 0.25 * math.sin(2 * phase))


def bell(freq: float, t: float, decay: float) -> float:
    """Return one sample of a bell-like note at *freq*, *t* seconds in.

    The partials of :data:`PARTIALS`, each dying away exponentially,
    behind a 4 ms attack that keeps the onset from clicking.

    Args:
        freq: The fundamental in Hz.
        t: Seconds since the note started.
        decay: Seconds in which the fundamental falls to 1/e.
    """
    attack = min(1.0, t / 0.004)
    return attack * sum(
        level * math.exp(-t / (decay * share)) * math.sin(2 * math.pi * ratio * freq * t)
        for ratio, level, share in PARTIALS
    )


def at_peak(samples: list[float]) -> list[float]:
    """Return *samples* scaled so that the loudest one is at :data:`PEAK`."""
    peak = max(abs(x) for x in samples)
    return [PEAK * x / peak for x in samples]


def render_send() -> list[float]:
    """Return the "sent" clip as float samples peaking at :data:`PEAK`, at :data:`RATE`."""
    return at_peak([glide(i / RATE) for i in range(int(RATE * SEND_LENGTH))])


def render_receive() -> list[float]:
    """Return the "received" clip as float samples peaking at :data:`PEAK`, at :data:`RATE`.

    Each note rings for five of its decay times, by when it is silent.
    """
    total = int(RATE * max(start + 5 * decay for _, start, decay in RECEIVE_NOTES))
    out = [0.0] * total
    for freq, start, decay in RECEIVE_NOTES:
        first = int(start * RATE)
        for i in range(first, min(total, first + int(5 * decay * RATE))):
            out[i] += bell(freq, (i - first) / RATE, decay)
    return at_peak(out)


def main() -> int:
    """Render both clips and write them as 64 kbps mono mp3 files."""
    try:
        lameenc = importlib.import_module("lameenc")
    except ImportError:
        print("lameenc is not installed: run with `uv run --with lameenc`", file=sys.stderr)
        return 1
    for out, samples in ((SEND_OUT, render_send()), (RECEIVE_OUT, render_receive())):
        pcm = array.array("h", (int(round(x * 32000)) for x in samples))
        encoder = lameenc.Encoder()
        encoder.set_bit_rate(64)
        encoder.set_in_sample_rate(RATE)
        encoder.set_channels(1)
        encoder.set_quality(2)
        data = bytes(encoder.encode(pcm.tobytes())) + bytes(encoder.flush())
        out.write_bytes(data)
        print(f"wrote {out} ({len(data)} bytes, {len(pcm) / RATE:.2f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

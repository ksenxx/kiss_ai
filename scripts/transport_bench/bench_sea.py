# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The agent of a benchmark run: it streams the workload's events, then lets the model finish.

A ``run`` command naming this file as its ``seaPath`` starts a real task
in the benchmark daemon (:mod:`bench_daemon`).  Before the task's first
model call the SEA streams the events the workload asks for through the
task's own printer, on the task's own thread: every event is recorded,
persisted and fanned out exactly as a model's streamed token is
(``token_callback``), to the daemon's pages and local clients and, for a
tab bound from another daemon, over that daemon's machine link.

The driver (:mod:`run_bench`) and the SEA meet in the directory of this
file's copy:

``params.json``   the task's streams, a list streamed one after the
                  other: ``id``, ``n`` events, ``size`` (bytes of an
                  event on the wire, about), ``rate`` (events per
                  second; 0 floods).  After a stream marked ``single``
                  the task ends: the next task takes the next stream.
``<id>.armed``    written by the SEA when it is about to stream ``id``
                  (created exclusively: of several tasks that run at
                  once, one streams it); the driver then reads the
                  daemons' CPU time and socket counters.
``<id>.go``       written by the driver: the SEA starts streaming.
``<id>.emitted``  written by the SEA after the last event (the stamps of
                  the first and the last one).
``<id>.release``  written by the driver once every viewer has the last
                  event and the counters were read again: the SEA
                  goes on to the next stream; after the last one it
                  returns and the stand-in model ends the task.

An event is a ``text_delta`` whose text starts with
``<id>:<seq>:<monotonic ns>:<wall ns>:``, the stamps taken right before
it is handed to the printer, followed by pseudo-English filler (which
deflates about as prose does).
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

from kiss.agents.seas.base.base_sea import BaseSea

WAIT_SECONDS = 180.0
"""How long the SEA waits for the driver's ``go`` and ``release``."""

_ENVELOPE_BYTES = 110
"""About what a streamed event adds to its text on the wire (type, ts, task and tab ids)."""


def filler(chars: int, seed: int = 7) -> str:
    """Return *chars* characters of pseudo-English: words drawn from a fixed vocabulary."""
    rng = random.Random(seed)
    letters = "etaoinshrdlucmfwypvbgkqjxz"
    vocabulary = [
        "".join(rng.choice(letters[: 6 + rng.randrange(20)]) for _ in range(rng.randint(2, 9)))
        for _ in range(1500)
    ]
    words: list[str] = []
    size = 0
    while size < chars:
        word = vocabulary[int(rng.random() ** 2 * len(vocabulary))]
        words.append(word)
        size += len(word) + 1
    return " ".join(words)[:chars]


_FILLER = filler(1 << 18)


def _wait_for(path: Path) -> None:
    """Block until the driver has written *path*."""
    deadline = time.monotonic() + WAIT_SECONDS
    while not path.exists():
        if time.monotonic() > deadline:
            raise RuntimeError(f"benchmark driver never wrote {path.name}")
        time.sleep(0.001)


def stream(printer: Any, run_id: str, n: int, size: int, rate: float) -> tuple[int, int]:
    """Stream *n* stamped events of about *size* bytes; return the first and last stamps.

    Args:
        printer: The task's printer (the daemon's ``WebPrinter``).
        run_id: The marker every event's text starts with.
        n: The number of events.
        size: About the bytes of one event on the wire.
        rate: Events per second; 0 streams them as fast as the printer takes them.
    """
    text_chars = max(64, size - _ENVELOPE_BYTES)
    span = len(_FILLER) - text_chars
    gap = 1.0 / rate if rate else 0.0
    start = time.monotonic()
    first = stamp = 0
    for seq in range(n):
        if gap:
            delay = start + seq * gap - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        stamp = time.monotonic_ns()
        head = f"{run_id}:{seq}:{stamp}:{time.time_ns()}:"
        at = (seq * 7919) % span
        printer.token_callback(head + _FILLER[at: at + text_chars - len(head)])
        first = first or stamp
    return first, stamp


class Sea(BaseSea):
    """Streams the task's workloads before its first model call."""

    def llm_call_hook(self, new_messages: list[Any]) -> list[Any]:
        """Stream every stream of ``params.json`` not streamed yet, each between go and release."""
        here = Path(__file__).parent
        printer = sys.modules["__main__"].SERVER._printer
        for params in json.loads((here / "params.json").read_text(encoding="utf-8")):
            run_id = str(params["id"])
            armed = here / f"{run_id}.armed"
            try:
                armed.open("x", encoding="utf-8").close()
            except FileExistsError:
                continue
            _wait_for(here / f"{run_id}.go")
            first, last = stream(
                printer, run_id, int(params["n"]), int(params["size"]), float(params["rate"]),
            )
            (here / f"{run_id}.emitted").write_text(
                json.dumps({"first_ns": first, "last_ns": last}), encoding="utf-8",
            )
            _wait_for(here / f"{run_id}.release")
            if params.get("single"):
                break
        return new_messages

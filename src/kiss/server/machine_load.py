# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The load of this machine over the last minutes: CPU, memory and disk I/O.

The Machines pane of a page draws, under a machine's row, how busy
that machine has been.  The daemon of every machine therefore samples
its own load every :data:`PERIOD` seconds from its start on
(:func:`start`), keeps as many samples as it takes in :data:`WINDOW`
seconds and hands them out on request (:func:`load_reply`, the
``getMachineLoad`` command; a daemon forwards the command to a
registered machine as it does every command of the side panels).

A sample is ``[time, cpu, memory, io]``:

* ``time``: seconds since the epoch, on this machine's clock;
* ``cpu``: percent of the time of all cores that was not idle since
  the previous sample;
* ``memory``: percent of the physical memory that is in use (the
  total less what a program could still get without swapping);
* ``io``: percent of the time since the previous sample in which the
  busiest disk had work to do (the ``%util`` of ``iostat``), ``None``
  on a machine that lists no disk or does not count the work of its
  disks.  Linux counts that time itself;
  macOS and Windows count the time the requests took, which is the
  same for a disk that serves one request at a time and more for one
  that serves several at once, hence the cap at 100.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

import psutil

PERIOD = 3.0
"""Seconds between two samples."""

WINDOW = 300.0
"""Seconds a graph of the load spans; as many samples are kept as are taken in them."""

_samples: deque[list[float | None]] = deque(maxlen=round(WINDOW / PERIOD))
_lock = threading.Lock()
"""Guards ``_samples``, ``_error`` and the start of the sampler."""

_thread: threading.Thread | None = None
_error = ""
"""Why this machine's load is not measured: the sampler gave up, or is not started yet."""


def disk_busy_ms() -> dict[str, float]:
    """Return, for every disk of this machine, the milliseconds it has been busy since boot.

    A machine that does not count the work of its disks (a sandbox
    whose ``/proc`` has no ``diskstats``), or counts it in a way
    psutil does not read (a ``ValueError`` on a record of
    ``diskstats`` it does not know), lists none: its load is its
    processors' and its memory's.
    """
    try:
        disks = psutil.disk_io_counters(perdisk=True)
    except (OSError, RuntimeError, ValueError):
        return {}
    return {
        name: getattr(disk, "busy_time", disk.read_time + disk.write_time)
        for name, disk in disks.items()
    }


def busiest_share(
    before: dict[str, float], after: dict[str, float], elapsed_ms: float,
) -> float | None:
    """Return the percent of the time between two readings in which the busiest disk was busy.

    Args:
        before: The earlier reading of :func:`disk_busy_ms`.
        after: The later one.  A disk it lists that *before* does not
            (plugged in between the two) counts as idle.
        elapsed_ms: The milliseconds between the two readings, more
            than none (the sampler reads every :data:`PERIOD` seconds).

    Returns:
        The largest share of *elapsed_ms* any disk was busy, in
        percent, at most 100; ``None`` when *after* lists no disk.
    """
    shares = [(busy - before.get(name, busy)) / elapsed_ms for name, busy in after.items()]
    return round(min(100.0, 100 * max(shares)), 1) if shares else None


def _sample_forever() -> None:
    """Add a sample to the kept ones every :data:`PERIOD` seconds; the sampler thread's body."""
    global _error
    try:
        # psutil measures the processors against the caller's previous
        # call: the first one of this thread is its base and says nothing.
        psutil.cpu_percent()
        busy, at = disk_busy_ms(), time.monotonic()
        while True:
            time.sleep(PERIOD)
            busy_now, now = disk_busy_ms(), time.monotonic()
            sample = [
                round(time.time(), 1),
                psutil.cpu_percent(),
                psutil.virtual_memory().percent,
                busiest_share(busy, busy_now, 1000 * (now - at)),
            ]
            busy, at = busy_now, now
            with _lock:
                _samples.append(sample)
    except Exception as exc:
        # Whatever ends the sampling (a platform that does not tell its
        # processors' or its memory's figure makes psutil raise an
        # OSError, a NotImplementedError or a RuntimeError) is what the
        # page says in the graph's place, instead of waiting for a
        # sample that never comes.
        with _lock:
            _samples.clear()
            _error = f"This machine does not report its load ({type(exc).__name__}: {exc})"


def start() -> None:
    """Start sampling this machine's load, unless it is being sampled already.

    A machine that has no thread to give the sampler now says so in
    its replies until a later call gets one: its daemon starts without
    the graph of its load rather than not at all.
    """
    global _thread, _error
    with _lock:
        if _thread is not None:
            return
        thread = threading.Thread(target=_sample_forever, name="machine-load", daemon=True)
        try:
            thread.start()
        except RuntimeError as exc:
            _error = f"This machine's load is not sampled yet ({exc})"
            return
        _thread, _error = thread, ""


def load_reply() -> dict[str, Any]:
    """Return the ``machineLoad`` reply of this machine: its load over the last minutes.

    Returns:
        ``samples`` (``[time, cpu, memory, io]`` each, oldest first,
        see the module's text; none yet in the first :data:`PERIOD`
        seconds of a daemon), ``window`` (the seconds a graph of them
        spans: the page leaves out a sample that is older than that
        before the newest, which a period that took longer makes of the
        oldest) and ``error`` (why there is no sample: none will come,
        or the sampler is not started yet, else ``""``).
    """
    start()
    with _lock:
        return {
            "type": "machineLoad", "samples": list(_samples), "window": WINDOW, "error": _error,
        }

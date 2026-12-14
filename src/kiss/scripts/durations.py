# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The per-file test durations store: written by the test suite, read by ``impacted-tests``.

``src/kiss/tests/conftest.py`` records, at the end of every pytest
session, the seconds each test file took (:func:`record_durations`);
``uv run impacted-tests --splits N`` balances its splits by those
figures (:func:`load_durations`) instead of by file size alone.  The
file is one per machine (:func:`durations_path`), shared by the main
checkout and its worktrees, so every run feeds the next balance.  It
is in the agents' temp directory, never in a checkout, and starts
anew after a reboot.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from kiss.core.file_lock import exclusive_file_lock
from kiss.core.kiss_tmp import kiss_tmp_dir
from kiss.core.utils import atomic_write_text, read_bytes_waiting_for_writer

LOCK_TIMEOUT = 5.0
"""Seconds :func:`record_durations` waits for another session's merge (milliseconds of work)."""


def durations_path() -> Path:
    """Return the file of per-test-file durations the splits are balanced by.

    ``$KISS_TEST_DURATIONS`` when set, else ``test-durations.json`` in
    the agents' temp directory (:func:`~kiss.core.kiss_tmp.kiss_tmp_dir`,
    ``<OS temp dir>/kiss-tmp``): the main checkout and every worktree
    name the same file, so a task's splits are balanced by every earlier
    run on the machine since its last reboot.
    """
    env = os.environ.get("KISS_TEST_DURATIONS")
    if env:
        return Path(env)
    return kiss_tmp_dir() / "test-durations.json"


def load_durations(path: Path) -> dict[str, float]:
    """Return the recorded seconds by test path (relative, POSIX) in *path*; ``{}`` without.

    The file is shared by every checkout on the machine, so what is not a
    duration there is left out rather than raised: a file that is no JSON
    object, and a value that is no finite, non-negative number (every JSON
    number is read as a float).  Nor is it waited for: a named pipe at
    *path*, which a plain ``open`` never returns from, reads as no file.
    """
    try:
        text = read_bytes_waiting_for_writer(path, regular_only=True).decode("utf-8")
        data = json.loads(text, parse_int=float)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        key: value
        for key, value in data.items()
        if isinstance(value, float) and 0 <= value < math.inf
    }


def record_durations(path: Path, durations: dict[str, float]) -> None:
    """Merge *durations* (seconds by test path relative to the repo root) into *path*.

    Read, merged and rewritten under an exclusive lock on its ``.lock`` sibling
    (:func:`~kiss.core.file_lock.exclusive_file_lock`, which works on
    every platform), since the splits of one ``run_commands_parallel``
    call finish together; the latest run of a file replaces its earlier
    figure.  The figures only balance later splits, so a lock that a
    stalled session still holds after :data:`LOCK_TIMEOUT` seconds is
    not waited for any longer.

    Args:
        path: The JSON file (:func:`durations_path`); created with its directory.
        durations: What a session measured, by ``src/kiss/tests/...`` path.

    Raises:
        TimeoutError: Another session held the lock for :data:`LOCK_TIMEOUT`
            seconds; nothing was written.
    """
    if not durations:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_file_lock(path.with_suffix(".lock"), timeout=LOCK_TIMEOUT):
        known = load_durations(path)
        known.update({key: round(seconds, 3) for key, seconds in durations.items()})
        atomic_write_text(path, json.dumps(known, sort_keys=True, indent=0), create_mode=0o666)

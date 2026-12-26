# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A capped command is reported as capped, never as timed out as well.

``processes.run_capped`` (behind ``fs_actions``) kills the child once its stdout passes the
cap (``truncated``) or the deadline passes (``timed_out``); its callers
report ``timed_out`` first.  The two decisions race on the timer
thread: the capped verdict must be taken under ``guard`` together with
``finished``, or a timer firing in between relabels a capped search as
a timeout.  The test runs a real child once in each order: a profile
hook holds the first side inside its decision until the other side has
come for the guard, then lets it go.

``fs_actions.find_in_folder`` lists the capped output one row per line
git printed: only git's own terminator ends a row.
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any

from kiss.core.locked import locked_call
from kiss.core.processes import (
    CappedOutput,
    _capped_timeout,
    _mark_capped,
    _time_out_unless_finished,
    run_capped,
)
from kiss.server.fs_actions import compare_files, find_in_folder

# A child that writes 300 kB to stdout: the same interpreter (bare, no
# site), so the test needs no ``sh``, ``head`` or ``/dev/zero``.
_EMIT_BYTES = [
    sys.executable, "-I", "-S", "-c", "import sys; sys.stdout.buffer.write(b'0' * 300000)",
]


def _threads_in_locked_call(fn: Callable[..., Any]) -> set[int]:
    """The idents of the threads inside ``locked_call(lock, fn, ...)``, taking or holding it."""
    found = set()
    for ident, top in sys._current_frames().items():
        frame: FrameType | None = top
        while frame is not None:
            if frame.f_code is locked_call.__code__ and frame.f_locals.get("fn") is fn:
                found.add(ident)
                break
            frame = frame.f_back
    return found


def _until(predicate: Callable[[], bool]) -> bool:
    """Poll *predicate* for up to 30 s; return whether it held."""
    deadline = time.monotonic() + 30
    while not predicate():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.005)
    return True


class _Order:
    """Profile hook that makes the reader's capped verdict and the timer meet in one order.

    *reader_first*: the reader (the thread that built the hook) is held
    inside :func:`_mark_capped`, the guard held, until the timer is in
    ``locked_call`` for the guard; the timer is held at its entry until
    the reader got there.  Otherwise the timer is held inside
    :func:`_time_out_unless_finished` until the reader is in
    ``locked_call`` for its verdict, which waits for the timer to hold
    the guard first.  A wait that runs out is recorded in ``stalls``.
    """

    def __init__(self, reader_first: bool) -> None:
        self.reader_first = reader_first
        self.reader = threading.get_ident()
        self.first_in_place = threading.Event()
        self.stalls: list[str] = []

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if event != "call":
            return
        code, on_reader = frame.f_code, threading.get_ident() == self.reader
        if self.reader_first and code is _capped_timeout.__code__ and not on_reader:
            self._wait(self.first_in_place.wait(30), "the reader never took its verdict")
        elif self.reader_first and code is _mark_capped.__code__ and on_reader:
            self.first_in_place.set()
            self._wait(_until(self._timer_waits), "the timer never came for the guard")
        elif not self.reader_first and code is _time_out_unless_finished.__code__:
            if not on_reader:
                self.first_in_place.set()
                self._wait(_until(self._reader_waits), "the reader never came for its verdict")
        elif (
            not self.reader_first and on_reader and code is locked_call.__code__
            and frame.f_locals.get("fn") is _mark_capped
        ):
            self._wait(self.first_in_place.wait(30), "the timer never fired")

    def _timer_waits(self) -> bool:
        return bool(_threads_in_locked_call(_time_out_unless_finished) - {self.reader})

    def _reader_waits(self) -> bool:
        return self.reader in _threads_in_locked_call(_mark_capped)

    def _wait(self, held: bool, stall: str) -> None:
        if not held:
            self.stalls.append(stall)


def _run_in_order(order: _Order) -> CappedOutput:
    """Run the capped child with *order* hooked into this thread and the timer thread."""
    saved, saved_threads = sys.getprofile(), threading.getprofile()
    threading.setprofile(order)
    sys.setprofile(order)
    try:
        return run_capped(_EMIT_BYTES, limit=1000, timeout=0.3)
    finally:
        sys.setprofile(saved)
        threading.setprofile(saved_threads)


class TestCapVersusTimeout(unittest.TestCase):
    """``truncated`` and ``timed_out`` are mutually exclusive."""

    def test_capped_run_is_never_also_timed_out(self) -> None:
        """The side that takes the guard first decides: capped or timed out, never both."""
        for reader_first, verdict in ((True, (True, False)), (False, (False, True))):
            with self.subTest(reader_first=reader_first):
                order = _Order(reader_first)
                out = _run_in_order(order)
                self.assertEqual(order.stalls, [])
                self.assertEqual((out.truncated, out.timed_out), verdict)

    def test_controls_without_a_race(self) -> None:
        """A fast child is capped and a silent one times out."""
        capped = run_capped(_EMIT_BYTES, limit=1000, timeout=30.0)
        self.assertEqual((capped.truncated, capped.timed_out), (True, False))
        silent = [sys.executable, "-I", "-S", "-c", "import time; time.sleep(30)"]
        hung = run_capped(silent, limit=1000, timeout=0.5)
        self.assertEqual((hung.truncated, hung.timed_out), (False, True))


class TestFindInFolderRows(unittest.TestCase):
    """``find_in_folder`` counts and lists the lines git printed."""

    def test_a_line_break_character_inside_a_match_stays_in_its_row(self) -> None:
        """A form feed, U+2028 or a lone CR in a matched line starts no second row."""
        with tempfile.TemporaryDirectory() as root:
            Path(root, "a.txt").write_bytes(b"one needle\x0cafter\r\nneedle\rtwo\n")
            Path(root, "b.js").write_text('s = "needle\u2028tail";\n', encoding="utf-8")
            reply = find_in_folder(root, "needle")
        self.assertEqual(reply["count"], 3)
        self.assertEqual(
            reply["text"],
            'a.txt:1:one needle\x0cafter\na.txt:2:needle\rtwo\nb.js:1:s = "needle\u2028tail";\n',
        )

    def test_a_non_ascii_file_name_is_shown_as_it_is_spelled(self) -> None:
        """Not as git quotes it by default (``"h\\303\\251llo.txt"``), in a search or a diff."""
        with tempfile.TemporaryDirectory() as root:
            one, other = Path(root, "héllo.txt"), Path(root, "日本語.txt")
            one.write_text("needle\n", encoding="utf-8")
            other.write_text("other\n", encoding="utf-8")
            found = find_in_folder(root, "needle")
            diff = compare_files(str(one), str(other))
        self.assertEqual(found["text"], "héllo.txt:1:needle\n")
        self.assertIn("héllo.txt", diff["text"])
        self.assertIn("日本語.txt", diff["text"])


if __name__ == "__main__":
    unittest.main()

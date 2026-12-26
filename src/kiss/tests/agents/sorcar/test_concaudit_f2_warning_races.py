# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Pending-warning races in ``ChatSorcarAgent`` (F2 findings 1 and 4).

Finding 1 — ``add_warning`` must combine with the pending warning
under ONE hold of ``_warning_lock``.  The old inline code in
``task_runner._release_worktree_without_merging`` read the slot under
the lock, released it, and wrote ``reason + old`` back through a
locked setter.  A ``_flush_warnings`` landing in the gap took and
broadcast ``old``; the write then put it back, so ``old`` reached the
user twice.  A write landing in the gap was overwritten.

Finding 4 — ``_flush_warnings`` clears the slot, then broadcasts outside
the lock.  When the broadcast raised, it restored the taken warning
only if the slot was still empty, so a warning set concurrently while
the broadcast was failing made the taken one vanish: neither delivered
nor retained.

A Stop is a failed broadcast too: the daemon injects ``KeyboardInterrupt``
into the task thread, which a flush waiting for the printer's delivery
lock receives there, after it took the warning.

These tests use real threads.  The finding-4 tests force the exact
interleaving with a printer that blocks inside ``broadcast`` until the
concurrent write has landed, then raises.  The finding-1 tests hammer
the fixed read-modify-write with concurrent flushes and writers.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.core.tool_interrupt import inject_async_exception
from kiss.server.json_printer import JsonPrinter


class _RecordingPrinter(JsonPrinter):
    """A real :class:`JsonPrinter` that collects every warning message it sends.

    Warnings reach it through the server path, ``broadcast_transient``
    under the printer's ``delivery_lock``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []
        self._messages_lock = threading.Lock()

    def broadcast(self, event: dict[str, Any]) -> None:
        """Record the event's message."""
        with self._messages_lock:
            self.messages.append(str(event.get("message", "")))


def _lines(messages: list[str]) -> list[str]:
    """Split every broadcast message into its newline-joined parts."""
    return [line for msg in messages for line in msg.split("\n")]


class _BlockingBrokenPrinter(JsonPrinter):
    """A real :class:`JsonPrinter` whose send blocks until released, then raises.

    The send runs inside ``broadcast_transient``, holding ``delivery_lock``.
    ``_flush_warnings`` swallows what ``broadcast`` raises, so a release
    that never came is recorded in ``expired`` for the test to assert.
    """

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.expired = False

    def broadcast(self, event: dict[str, Any]) -> None:
        """Block until released (at most 30 s), then fail."""
        self.entered.set()
        self.expired = not self.release.wait(30)
        raise RuntimeError("printer is broken")


def test_add_warning_prepend_under_concurrent_flush_delivers_old_once() -> None:
    """The pending warning is broadcast exactly once around a prepend."""
    agent = ChatSorcarAgent("f2-add-warning-race")
    printer = _RecordingPrinter()
    stop = threading.Event()
    errors: list[BaseException] = []

    def flusher() -> None:
        try:
            while not stop.is_set():
                agent._flush_warnings(printer)
        except BaseException as exc:  # noqa: BLE001 — raised by the test below
            errors.append(exc)

    flushers = [threading.Thread(target=flusher, daemon=True) for _ in range(4)]
    deadline = time.monotonic() + 60
    try:
        for t in flushers:
            t.start()
        for i in range(300):
            # Store the round's "old" warning only once the previous
            # round was flushed, so each broadcast holds one round.
            while agent._merge_conflict_warning is not None:
                assert time.monotonic() < deadline, "flushers stopped draining"
                assert all(t.is_alive() for t in flushers), "a flusher died"
            agent.add_warning(f"OLD-{i}")
            agent.add_warning(f"REASON-{i}", prepend=True)
    finally:
        stop.set()
        for t in flushers:
            if t.ident is not None:
                t.join(timeout=30)
        assert not any(t.is_alive() for t in flushers)
    assert errors == [], errors
    agent._flush_warnings(printer)

    lines = _lines(printer.messages)
    for i in range(300):
        assert lines.count(f"OLD-{i}") == 1, (i, printer.messages)
        assert lines.count(f"REASON-{i}") == 1, (i, printer.messages)
    # Whenever both parts of one round were flushed together, the
    # reason came first.
    for msg in printer.messages:
        if "\n" in msg:
            first, second = msg.split("\n", 1)
            assert first.startswith("REASON-"), msg
            assert second.startswith("OLD-"), msg


def test_add_warning_never_loses_a_concurrent_set() -> None:
    """A prepend racing an append is never overwritten."""
    agent = ChatSorcarAgent("f2-add-warning-vs-set")
    printer = _RecordingPrinter()
    n = 500
    go = threading.Barrier(2, timeout=30)

    def adder() -> None:
        go.wait()
        for i in range(n):
            agent.add_warning(f"ADD-{i}")

    def setter() -> None:
        go.wait()
        for i in range(n):
            agent.add_warning(f"SET-{i}", prepend=True)

    threads = [threading.Thread(target=f, daemon=True) for f in (adder, setter)]
    try:
        for t in threads:
            t.start()
    finally:
        if threads[1].ident is None:
            go.abort()  # the started peer leaves its wait with BrokenBarrierError
        for t in threads:
            if t.ident is not None:
                t.join(timeout=60)
    assert not any(t.is_alive() for t in threads)
    agent._flush_warnings(printer)
    lines = _lines(printer.messages)
    for i in range(n):
        assert lines.count(f"ADD-{i}") == 1, i
        assert lines.count(f"SET-{i}") == 1, i


def test_add_warning_on_empty_slot_sets_text() -> None:
    """With nothing pending, both orders store *text* alone."""
    agent = ChatSorcarAgent("f2-add-warning-empty")
    agent.add_warning("A")
    assert agent._merge_conflict_warning == "A"
    agent._merge_conflict_warning = None
    agent.add_warning("B", prepend=True)
    assert agent._merge_conflict_warning == "B"
    agent.add_warning("C")
    assert agent._merge_conflict_warning == "B\nC"


def _flush_fails_while_slot_is_rewritten(
    agent: ChatSorcarAgent, taken: str, concurrent: str,
) -> None:
    """Run a failing flush of *taken* while *concurrent* lands in the slot."""
    agent.add_warning(taken)
    printer = _BlockingBrokenPrinter()
    flusher = threading.Thread(target=agent._flush_warnings, args=(printer,))
    flusher.start()
    try:
        assert printer.entered.wait(30)
        # The flush has taken *taken* and is stuck in the broadcast.
        agent.add_warning(concurrent)
    finally:
        printer.release.set()
        flusher.join(timeout=30)
    assert not flusher.is_alive()
    # The concurrent write did not wait for the broadcast to end.
    assert not printer.expired


def test_failed_broadcast_keeps_both_old_and_concurrent_warning() -> None:
    """Finding 4: the taken warning is prepended, not dropped."""
    agent = ChatSorcarAgent("f2-flush-restore-merge")
    _flush_fails_while_slot_is_rewritten(agent, "OLD-MERGE", "NEW-MERGE")
    assert agent._merge_conflict_warning == "OLD-MERGE\nNEW-MERGE"
    good = _RecordingPrinter()
    agent._flush_warnings(good)
    assert good.messages == ["OLD-MERGE\nNEW-MERGE"]


def test_failed_broadcast_with_empty_slot_restores_plain_warning() -> None:
    """Without a concurrent write, the failed warning is put back as is."""
    agent = ChatSorcarAgent("f2-flush-restore-plain")
    agent.add_warning("M")
    printer = _BlockingBrokenPrinter()
    printer.release.set()
    agent._flush_warnings(printer)
    assert agent._merge_conflict_warning == "M"


def test_a_stop_while_the_broadcast_waits_for_the_printer_keeps_the_warning() -> None:
    """The Stop ends the flush; the warning it took is pending again, ahead of a later one."""
    agent = ChatSorcarAgent("f2-flush-stopped")
    agent.add_warning("OLD")
    printer = JsonPrinter()
    raised: list[BaseException] = []

    def flush() -> None:
        try:
            agent._flush_warnings(printer)
        except BaseException as exc:  # noqa: BLE001 — the Stop, asserted below
            raised.append(exc)

    flusher = threading.Thread(target=flush, daemon=True)
    printer.delivery_lock.acquire()
    try:
        flusher.start()
        patience = time.monotonic() + 30
        while agent._merge_conflict_warning is not None:  # until the flush took it
            assert flusher.is_alive() and time.monotonic() < patience, raised
            time.sleep(0.001)
        agent.add_warning("NEW")
        assert flusher.ident is not None
        assert inject_async_exception(flusher.ident, KeyboardInterrupt) == 1
        flusher.join(timeout=30)
        # The Stop ended the flush while it still waited for the printer.
        assert not flusher.is_alive(), raised
    finally:
        printer.delivery_lock.release()
        flusher.join(timeout=30)
    assert [type(exc) for exc in raised] == [KeyboardInterrupt]
    good = _RecordingPrinter()
    agent._flush_warnings(good)
    assert good.messages == ["OLD\nNEW"]

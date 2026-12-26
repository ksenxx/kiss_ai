# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A stale fan-out copy must not record an old task's worktree for a rebound tab.

Concurrency audit (F3, reviewer R3 finding 13): ``_fanout_stamped``
snapshots a task's subscriber tabs and then, per tab, records the
worktree directory carried by a ``worktree_created`` /
``worktree_done`` event in ``_tab_worktree_dirs`` — the fallback that
remote ``openFile`` / ``checkPaths`` resolve relative paths against.
A concurrent rebind of the same tab (``cleanup_tab`` followed by a
subscription to another task) could land between the snapshot and the
write, so the OLD task's worktree ended up recorded for the rebound
tab.  The write now re-checks the subscription under the printer lock,
and ``cleanup_tab`` drops the entry under that same lock after
unsubscribing; ``cleanup_tab`` also takes ``delivery_lock``, the lock
the fan-out holds from its snapshot to the write, so it waits for a
fan-out in flight.

The real interleaving holds a broadcast at its per-tab tracking step
(:class:`~kiss.tests.server.pause.Pause`) while a second thread rebinds
the tab.  The stale-id re-check is also asserted on its own by calling
the tracking step after the rebind, as a fan-out that lost
``delivery_lock`` would.
"""

from __future__ import annotations

import threading
import unittest
from functools import partial

from kiss.core.locked import locked_call
from kiss.server.web_server import WebPrinter
from kiss.tests.server.conftest import run_recording
from kiss.tests.server.pause import Pause, Pauses, noted_taking, on_thread


class TestTabWorktreeDirRebind(unittest.TestCase):
    """The per-tab worktree fallback follows the tab's CURRENT task only."""

    def setUp(self) -> None:
        self.printer = WebPrinter()
        self.printer.subscribe_tab("task-old", "tab-1")

    def _created(self, wt_dir: str) -> dict[str, object]:
        return {
            "type": "worktree_created", "taskId": "task-old",
            "worktreeDir": wt_dir, "worktreeWorkDir": wt_dir + "/sub",
        }

    def test_subscribed_fanout_copy_is_recorded(self) -> None:
        self.printer.broadcast(self._created("/repo/.kiss-worktrees/old"))
        self.assertEqual(
            self.printer.worktree_dir_for_tab("tab-1"),
            "/repo/.kiss-worktrees/old/sub",
        )

    def test_cleanup_drops_entry_and_stale_copy_is_rejected(self) -> None:
        self.printer.broadcast(self._created("/repo/.kiss-worktrees/old"))
        # Rebind: the replay path drops the tab's state and subscribes
        # it to another task.
        self.printer.cleanup_tab("tab-1")
        self.assertEqual(self.printer.worktree_dir_for_tab("tab-1"), "")
        self.printer.subscribe_tab("task-new", "tab-1")
        # The stale fan-out copy of the OLD task, whose subscriber
        # snapshot still named tab-1, reaches its per-tab tracking step
        # only now: it must not resurrect the old worktree.
        self.printer._track_worktree_event(
            self._created("/repo/.kiss-worktrees/old"), "tab-1", "task-old",
        )
        self.assertEqual(self.printer.worktree_dir_for_tab("tab-1"), "")
        # A copy from the task the tab is NOW subscribed to is recorded.
        self.printer.broadcast({
            "type": "worktree_created", "taskId": "task-new",
            "worktreeDir": "/repo/.kiss-worktrees/new",
        })
        self.assertEqual(
            self.printer.worktree_dir_for_tab("tab-1"),
            "/repo/.kiss-worktrees/new",
        )

    def _rebind(self) -> None:
        self.printer.cleanup_tab("tab-1")
        self.printer.subscribe_tab("task-new", "tab-1")

    def test_rebind_waits_for_fanout_in_flight(self) -> None:
        errors: list[BaseException] = []
        old = self._created("/repo/.kiss-worktrees/old")
        broadcaster = threading.Thread(
            target=run_recording,
            args=(partial(self.printer.broadcast, old), errors),
            daemon=True,
        )
        rebinder = threading.Thread(
            target=run_recording, args=(self._rebind, errors), daemon=True,
        )
        tracking = Pause(
            WebPrinter._track_worktree_event.__code__, partial(on_thread, broadcaster),
        )
        taking = threading.Event()
        delivery = self.printer.delivery_lock
        asks = Pause(locked_call.__code__, partial(noted_taking, rebinder, delivery, taking))
        with Pauses(tracking, asks):
            try:
                broadcaster.start()
                self.assertTrue(tracking.paused.wait(10), "fan-out never reached tracking")
                rebinder.start()
                # The rebind asks for delivery_lock while the fan-out holds it.
                self.assertTrue(taking.wait(10), "rebind never asked for delivery_lock")
                self.assertFalse(delivery.acquire(blocking=False))
                self.assertEqual(self.printer.worktree_dir_for_tab("tab-1"), "")
            finally:
                tracking.release()
                for thread in (broadcaster, rebinder):
                    if thread.ident is not None:
                        thread.join(10)
        self.assertFalse(broadcaster.is_alive() or rebinder.is_alive())
        self.assertFalse(tracking.expired)
        self.assertEqual(errors, [])
        # The old copy was recorded first, then the rebind retired it.
        self.assertEqual(self.printer.worktree_dir_for_tab("tab-1"), "")
        self.printer.broadcast({
            "type": "worktree_created", "taskId": "task-new",
            "worktreeDir": "/repo/.kiss-worktrees/new",
        })
        self.assertEqual(
            self.printer.worktree_dir_for_tab("tab-1"), "/repo/.kiss-worktrees/new",
        )

    def test_directly_addressed_events_always_record(self) -> None:
        # worktree_done is stamped with the tab id by the server and
        # takes the direct path, as does the worktree_created a replay
        # re-sends for a running task.
        self.printer.broadcast({
            "type": "worktree_done", "tabId": "tab-9",
            "worktreeDir": "/repo/.kiss-worktrees/done",
        })
        self.assertEqual(
            self.printer.worktree_dir_for_tab("tab-9"),
            "/repo/.kiss-worktrees/done",
        )
        self.printer.broadcast({
            "type": "worktree_created", "tabId": "tab-8",
            "worktreeDir": "/repo/.kiss-worktrees/replayed",
        })
        self.assertEqual(
            self.printer.worktree_dir_for_tab("tab-8"),
            "/repo/.kiss-worktrees/replayed",
        )
        self.printer.broadcast({
            "type": "worktree_result", "tabId": "tab-8", "success": True,
        })
        self.assertEqual(self.printer.worktree_dir_for_tab("tab-8"), "")


if __name__ == "__main__":
    unittest.main()

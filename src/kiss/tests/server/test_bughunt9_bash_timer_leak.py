# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 9: straggler bash-flush resurrects per-task state after cleanup.

``JsonPrinter.cleanup_task`` pops the task's ``_BashState`` and cancels
any pending flush timer — but ``threading.Timer.cancel()`` cannot stop a
callback that has already fired.  A straggler
``flush_bash_output(task_id)`` (the exact function the timer thread
runs) then called ``_flush_bash``, whose ``_bash_state`` property
RE-CREATED the just-popped entry in ``_bash_states``.  Every task that
ended while a flush timer was in flight therefore leaked a permanent
``_BashState`` keyed by a dead task id, and could broadcast stale
``system_output`` attributed to the finished task.

No mocks, patches, fakes, or test doubles: a real :class:`JsonPrinter`
(via the shared :class:`MemoryPrinter` transport used by the server
tests) and the real production timer callback.
"""

from __future__ import annotations

import threading
import unittest

from kiss.tests.server._memory_printer import MemoryPrinter


class TestBashTimerStateResurrection(unittest.TestCase):
    """A straggler flush after ``cleanup_task`` must not resurrect state."""

    def test_straggler_timer_flush_does_not_recreate_state(self) -> None:
        p = MemoryPrinter()
        p._thread_local.task_id = "task-9"
        p.subscribe_tab("task-9", "tab-9")
        p.print("first chunk\n", type="bash_stream")
        p.print("second chunk\n", type="bash_stream")
        self.assertIn("task-9", p._bash_states)
        p.cleanup_task("task-9")
        self.assertNotIn("task-9", p._bash_states)
        emitted_before = len(p.emitted)
        worker = threading.Thread(target=p.flush_bash_output, args=("task-9",))
        worker.start()
        worker.join(timeout=5)
        self.assertFalse(worker.is_alive())
        self.assertNotIn("task-9", p._bash_states)
        self.assertEqual(len(p.emitted), emitted_before)


if __name__ == "__main__":
    unittest.main()

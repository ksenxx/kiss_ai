# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""An unreadable ``MY_INJECTION.md`` is a user-facing refusal, not an exception.

The add/delete/edit helpers of :mod:`kiss.server.tricks` read the file
through ``_read_my_injection``; a read the OS refuses (a
permission-less file) must come back as the "Could not read" message
like the other refusals, instead of escaping as ``OSError``.  Real
files under a temp ``KISS_HOME``; no mocks.
"""

from __future__ import annotations

import os
import stat
import threading
import unittest
from functools import partial
from typing import Any

from kiss.server import tricks
from kiss.tests.conftest import is_root, posix_only
from kiss.tests.server.promptlet_harness import TricksHome


@posix_only("file permission bits")
@unittest.skipIf(is_root(), "root reads a permission-less file")
class TestUnreadableMyInjection(TricksHome):
    """Every editing helper refuses an unreadable file with the same message."""

    def setUp(self) -> None:
        super().setUp()
        self.user_file.write_text("## Trick\n\nMine.\n", encoding="utf-8")
        self.user_file.chmod(0)
        # Runs before the home is removed.
        self.addCleanup(self.user_file.chmod, stat.S_IRUSR | stat.S_IWUSR)

    def test_add_delete_edit_report_unreadable_file(self) -> None:
        """Each helper answers with the read refusal and leaves the file alone."""
        message = "Could not read ~/.kiss/MY_INJECTION.md"
        self.assertEqual(tricks.append_my_injection_trick("New."), message)
        self.assertEqual(tricks.delete_my_injection_trick("Mine."), message)
        self.assertEqual(tricks.edit_my_injection_trick("Mine.", "Yours."), message)
        self.user_file.chmod(stat.S_IRUSR | stat.S_IWUSR)
        self.assertEqual(self.user_file.read_text(encoding="utf-8"), "## Trick\n\nMine.\n")


def _call_into(results: dict[str, Any], name: str, call: Any) -> None:
    results[name] = call()


@posix_only("named pipes")
class TestPipeAsMyInjection(TricksHome):
    """A named pipe at ``MY_INJECTION.md`` is refused, not waited on forever."""

    def setUp(self) -> None:
        super().setUp()
        self.pipe = self.user_file
        os.mkfifo(self.pipe)

    def _release_blocked_reader(self) -> None:
        # An unfixed read waits in ``open`` for a writer: be that writer.
        try:
            os.close(os.open(self.pipe, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            pass

    def test_reader_and_editor_refuse_a_pipe(self) -> None:
        """The trick list skips the pipe and an add reports it unreadable, both at once."""
        results: dict[str, Any] = {}
        calls = {
            "read": tricks.read_tricks_data,
            "add": partial(tricks.append_my_injection_trick, "New."),
        }
        for name, call in calls.items():
            worker = threading.Thread(target=_call_into, args=(results, name, call), daemon=True)
            worker.start()
            worker.join(5)
            if worker.is_alive():
                self._release_blocked_reader()
                worker.join(5)
                self.fail(f"{name} blocked on the pipe")
        self.assertEqual(results["read"]["userCount"], 0)
        self.assertEqual(results["add"], "Could not read ~/.kiss/MY_INJECTION.md")


if __name__ == "__main__":
    unittest.main()

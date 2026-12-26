# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The ``@``-mention picker must never end up showing the placeholder.

R09-3.  On the first ``getFiles`` for a work_dir the cache is cold, so
``_AutocompleteMixin._get_files`` starts a background scan and answers
immediately with an empty ``loading=true`` list; the scan emits the
real list when it finishes.  The two calls were in the wrong order —
the scan thread was started *first* and the placeholder emitted
afterwards — so whenever the scan won the race its populated reply was
overwritten by the empty placeholder that followed it.

The client cannot defend itself: both events carry the same ``prefix``
and belong to the same request, so neither the prefix guard nor the
per-connection request token in ``media/main.js`` can tell them apart.
The picker flashes the file list and then goes empty, and stays empty
until the next keystroke.

Making the check deterministic
------------------------------

Nothing here is mocked: a real ``AgentServer``, a real work_dir on
disk and the real scan thread are used.  The printer looks at the
server's real :class:`FileIndexRegistry` when the placeholder is
delivered: the build of the work_dir must not have been requested yet
(not queued, not running, not published).  That holds by construction
with the placeholder emitted first and fails whatever the timing with
the scan requested first, without any delay.  (The warm-cache case is
``test_file_index.py::TestServerWiring::test_warm_request_is_answered_synchronously``.)
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from kiss.server.file_index import FileIndexRegistry
from kiss.server.server import AgentServer
from kiss.tests.server._memory_printer import MemoryPrinter


def _texts(event: dict[str, Any]) -> list[str]:
    """Return the suggestion texts carried by a ``files`` event."""
    return [str(entry.get("text", "")) for entry in event.get("files", [])]


def _build_requested(registry: FileIndexRegistry, root: str) -> bool:
    """Whether a build of *root* was requested: queued, running or published."""
    with registry._lock:
        return (
            root in registry._pending
            or registry._building == root
            or root in registry._indexes
        )


class OrderCheckingPrinter(MemoryPrinter):
    """A recorder that notes, at the placeholder, whether the build was requested."""

    def __init__(self) -> None:
        """Initialise the recorder and its populated-reply signal."""
        super().__init__()
        self.registry: FileIndexRegistry | None = None
        self.root = ""
        self.build_requested_at_placeholder: bool | None = None
        self.populated_delivered = threading.Event()

    def broadcast(self, event: dict[str, Any]) -> None:
        """Record *event*, and the registry's state at a ``loading`` reply.

        Args:
            event: The event dictionary to emit.
        """
        is_files = event.get("type") == "files"
        if is_files and event.get("loading") and self.registry is not None:
            self.build_requested_at_placeholder = _build_requested(self.registry, self.root)
        super().broadcast(event)
        if is_files and not event.get("loading"):
            self.populated_delivered.set()


class TestGetFilesLoadingPlaceholderOrdering(unittest.TestCase):
    """A cold-cache ``getFiles`` must not answer with an empty list."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-getfiles-order-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.printer = OrderCheckingPrinter()
        self.server = AgentServer(self.printer)
        # Cleanups run last-in first-out: the worker stops before its tree goes.
        self.addCleanup(self.server._file_index.stop)
        self.server.work_dir = self.tmpdir

    def test_placeholder_is_never_emitted_after_the_real_list(self) -> None:
        """The placeholder goes out before the build is requested; the real list is last."""
        work_dir = Path(self.tmpdir) / "cold"
        work_dir.mkdir()
        (work_dir / "alpha.py").write_text("x\n")
        registry = self.server._file_index
        self.printer.registry = registry
        self.printer.root = registry.root_for(str(work_dir))[0]

        self.server._get_files("", work_dir=str(work_dir), conn_id="conn1", tab_id="tab1")

        assert self.printer.build_requested_at_placeholder is False, (
            "the scan was requested before the loading placeholder was "
            "emitted, so a quick scan's populated list can be overwritten "
            "by the empty placeholder"
        )
        assert self.printer.populated_delivered.wait(15), "no populated reply arrived"
        events = [
            ev for ev in list(self.printer.emitted)
            if ev.get("type") == "files" and ev.get("connId") == "conn1"
        ]
        assert [ev.get("loading") for ev in events] == [True, None], events
        assert _texts(events[1]) == ["./alpha.py"], f"the scan reply lost its files: {events}"


if __name__ == "__main__":
    unittest.main()

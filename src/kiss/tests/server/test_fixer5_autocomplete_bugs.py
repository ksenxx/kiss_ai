# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Fixer-5 autocomplete bugs (findings F5-01, F5-02, F5-03).

F5-01 — an explicitly EMPTY live editor snapshot (``""``) used to be
treated as "no snapshot supplied", falling back to the older on-disk
file and resurrecting identifiers the user had deleted from the
unsaved buffer.  The disk fallback must only trigger when the snapshot
is genuinely unavailable (``None``).

F5-02 — request-sequence freshness was checked only BEFORE the
(potentially slow) completion computation, so a request that was
superseded mid-computation still broadcast its stale result.

F5-03 — a pending ``@``-mention index build for one work_dir could
complete after a newer ``getFiles`` on the same connection (different
tab / work_dir) and overwrite the newer picker contents with files
from the wrong workspace.
"""

from __future__ import annotations

import threading
import time
import unittest
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from kiss.server import agent_state
from kiss.server.file_index import FileIndexRegistry
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import run_recording
from kiss.tests.server.pause import Pause, on_thread


class _AutocompleteHarness(unittest.TestCase):
    """Shared AgentServer + broadcast-capture setup."""

    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.server = AgentServer()
        self.events: list[dict[str, Any]] = []
        self.server.printer.broadcast = self.events.append  # type: ignore[assignment]

    def tearDown(self) -> None:
        agent_state.agent_states.clear()
        self._tmp.cleanup()


class TestEmptySnapshotIsNotDiskFallback(_AutocompleteHarness):
    """F5-01: ``snapshot_content=""`` means an empty editor, not "unknown"."""

    def _write_stale_file(self) -> str:
        path = self.root / "stale.py"
        path.write_text("staleIdentifier = 1\nstaleIdentifier2 = 2\n")
        return str(path)

    def test_empty_editor_buffer_yields_no_disk_identifiers(self) -> None:
        """An empty live buffer must not harvest deleted identifiers."""
        path = self._write_stale_file()
        matches = self.server._active_file_identifier_matches(
            "stale", snapshot_file=path, snapshot_content="",
        )
        self.assertEqual(
            matches, [],
            "identifiers were harvested from the on-disk file although "
            "the live editor buffer is explicitly empty",
        )

    def test_missing_snapshot_still_falls_back_to_disk(self) -> None:
        """``None`` (snapshot unavailable) keeps the on-disk fallback."""
        path = self._write_stale_file()
        matches = self.server._active_file_identifier_matches(
            "stale", snapshot_file=path, snapshot_content=None,
        )
        self.assertIn("staleIdentifier", matches)

    def test_live_buffer_wins_over_disk(self) -> None:
        """A non-empty live buffer is used verbatim, never the disk copy.

        Both copies hold an identifier with the typed prefix, so a
        harvest of the disk copy would show in the matches.
        """
        path = self.root / "shared.py"
        path.write_text("commonStale = 1\n")
        matches = self.server._active_file_identifier_matches(
            "common", snapshot_file=str(path),
            snapshot_content="commonFresh = 3\n",
        )
        self.assertEqual(matches, ["commonFresh"])


class TestStaleCompleteDropped(_AutocompleteHarness):
    """F5-02: a request superseded mid-computation must not emit."""

    def test_superseded_request_emits_nothing(self) -> None:
        """Freshness is re-checked after the slow computation.

        The request is held at the entry of ``_complete_many`` (past
        its entry freshness check) while a newer request's sequence
        number is recorded for the same connection.
        """
        conn_id = "conn-A"
        with self.server._state_lock:
            self.server._complete_seq_latest[conn_id] = 1
        errors: list[BaseException] = []
        complete = partial(
            self.server._complete, "stale", 1, "", "staleIdent = 1\n", "", conn_id,
        )
        worker = threading.Thread(target=run_recording, args=(complete, errors), daemon=True)
        held = Pause(AgentServer._complete_many.__code__, partial(on_thread, worker))
        with held:
            worker.start()
            try:
                self.assertTrue(held.paused.wait(30), "the request never reached the harvest")
                # A newer request arrives on the same connection.
                with self.server._state_lock:
                    self.server._complete_seq_latest[conn_id] = 2
            finally:
                held.release()
                worker.join(timeout=30)
        self.assertFalse(worker.is_alive())
        self.assertFalse(held.expired, "the hold ended on its own, not on the release")
        self.assertEqual(errors, [])
        emitted_types = [e.get("type") for e in self.events]
        self.assertNotIn(
            "ghost", emitted_types,
            f"stale request broadcast a ghost suggestion: {self.events!r}",
        )
        self.assertNotIn(
            "completions", emitted_types,
            f"stale request broadcast completions: {self.events!r}",
        )

    def test_fresh_request_still_emits(self) -> None:
        """The post-computation check lets an un-superseded request emit."""
        path = self.root / "live.py"
        path.write_text("liveIdentifier = 1\n")
        conn_id = "conn-B"
        with self.server._state_lock:
            self.server._complete_seq_latest[conn_id] = 7
        self.server._complete("live", 7, str(path), None, "", conn_id)
        emitted_types = [e.get("type") for e in self.events]
        self.assertIn("ghost", emitted_types)
        self.assertIn("completions", emitted_types)


class TestStaleFilePickerReplyDropped(_AutocompleteHarness):
    """F5-03: a superseded cold ``getFiles`` must not emit its reply.

    Cold requests are answered by ``_emit_indexed_files`` once the
    registry's single worker has built the work_dir's index; the reply
    is dropped when the connection's request token has moved on.
    """

    def setUp(self) -> None:
        super().setUp()
        self.server._file_index.stop()
        self.registry = FileIndexRegistry(
            home=str(self.root / "home"), cache_dir=self.root / "cache",
        )
        self.server._file_index = self.registry

    def tearDown(self) -> None:
        self.registry.stop()
        super().tearDown()

    def _wait(self, predicate: Any, timeout: float = 15.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.02)
        raise AssertionError(f"timed out; events: {self.events[-5:]!r}")

    def test_superseded_cold_request_does_not_overwrite_newer_workdir(self) -> None:
        """Same prefix, same connection, two work_dirs: old reply dropped.

        A gate job parks the worker before either request's index is
        built, so the second request deterministically supersedes the
        first while the first is still pending.
        """
        slow_dir = self.root / "slow"
        slow_dir.mkdir()
        (slow_dir / "marker_slow.py").write_text("x = 1\n")
        fast_dir = self.root / "fast"
        fast_dir.mkdir()
        (fast_dir / "marker_fast.py").write_text("y = 2\n")

        conn_id = "conn-C"
        gate = threading.Event()
        self.assertTrue(self.registry.ensure(str(self.root / "gate"), partial(gate.wait, 30)))
        try:
            self.server._get_files("marker", work_dir=str(slow_dir), conn_id=conn_id)
            self.server._get_files("marker", work_dir=str(fast_dir), conn_id=conn_id)
        finally:
            gate.set()

        def _both_replies_decided() -> bool:
            with self.registry._lock:
                built = (
                    str(slow_dir) in self.registry._indexes
                    and str(fast_dir) in self.registry._indexes
                )
            with self.server._state_lock:
                return built and conn_id not in self.server._files_latest_request

        # The worker is FIFO: once the newer reply has released the
        # token, the older reply has already run (and stood down).
        self._wait(_both_replies_decided)
        populated = [
            e for e in self.events
            if e.get("type") == "files" and e.get("files")
        ]
        self.assertTrue(populated, f"no populated files reply: {self.events!r}")
        for ev in populated:
            texts = [f.get("text", "") for f in ev["files"]]
            self.assertFalse(
                any("marker_slow" in t for t in texts),
                "a stale scan for the superseded work_dir was emitted "
                f"and would overwrite the newer picker: {texts[:3]!r}",
            )
        final_texts = [f.get("text", "") for f in populated[-1]["files"]]
        self.assertTrue(
            any("marker_fast" in t for t in final_texts), final_texts,
        )


if __name__ == "__main__":
    unittest.main()

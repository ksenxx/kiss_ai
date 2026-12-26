# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-09-03 (server, fix round): stale old-workspace file replies.

The ``@``-mention picker's cold path used to verify AND REMOVE its
per-connection request token under ``_state_lock``, release the lock,
and only then load usage, rank, and emit the ``files`` event.  A newer
``getFiles`` from the SAME connection — same typed prefix, different
tab/work directory — arriving in that window emitted first, and the
superseded old-workspace reply then emitted LAST with no further token
check.  The frontend validates replies only by active tab and prefix
(not by work dir), so the picker ended up showing — and letting the
user insert — paths from the wrong repository (review Finding 5).

Today a cold request has the :class:`~kiss.server.file_index.FileIndexRegistry`
worker build the work_dir's index and then run ``_emit_indexed_files``,
which ranks outside the lock, reacquires ``_state_lock``, re-verifies
that the captured token is still the connection's current request,
emits while it is, and removes the token only after the emission.

The superseded interleaving is made deterministic with a real
:class:`AgentServer` subclass whose ``_emit_files`` parks the OLD
workspace's populated reply on its way out (park-then-delegate, the
same production-boundary technique as the parking printers); the newer
request runs on its own thread through the production ``_get_files``.
While the old reply is parked the test asserts that it holds the real
``_state_lock`` (a nonblocking acquire from the test thread fails): the
newer request's emission then cannot land before the old one, whatever
the scheduling, and the old code (emitting outside the lock) fails the
assertion.

Every server gets a private registry rooted in the test's temp dir so
the real home directory is never scanned.
"""

from __future__ import annotations

import functools
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any
from unittest import TestCase

from kiss.server import agent_state, autocomplete
from kiss.server.file_index import FileIndexRegistry
from kiss.server.server import AgentServer
from kiss.tests.conftest import wait_for
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.conftest import local_view
from kiss.tests.server.pause import Pause

_CONN = "conn-stale"
_PREFIX = "marker"


def _off_thread(caller: threading.Thread, _frame_locals: dict[str, Any]) -> bool:
    """Match any thread but *caller*: a *matching* of :class:`Pause`, bound with ``partial``."""
    return threading.current_thread() is not caller


class _ParkingEmitServer(AgentServer):
    """Real server whose ``_emit_files`` parks one designated reply."""

    def __init__(self, printer: MemoryPrinter) -> None:
        super().__init__(printer=printer)
        self.park_marker = ""
        self.parked = threading.Event()
        self.parked_done = threading.Event()  # the parked reply was emitted
        self.release = threading.Event()

    def _emit_files(
        self,
        ranked: list[dict[str, Any]],
        conn_id: str,
        loading: bool = False,
        prefix: str = "",
        tab_id: str = "",
        work_dir: str = "",
    ) -> None:
        """Park the populated reply naming ``park_marker``, then delegate."""
        park = (
            self.park_marker
            and not loading
            and not self.parked.is_set()
            and any(self.park_marker in str(f) for f in ranked)
        )
        if park:
            self.parked.set()
            if not self.release.wait(timeout=60):
                raise TimeoutError("parked too long in _emit_files")
        super()._emit_files(
            ranked, conn_id, loading=loading, prefix=prefix, tab_id=tab_id,
            work_dir=work_dir,
        )
        if park:
            self.parked_done.set()


class TestAutocompleteStaleReply(TestCase):
    """The last ``files`` reply for a connection must be the newest request's."""

    def setUp(self) -> None:
        os.environ.setdefault("KISS_WORKDIR", "/tmp")
        agent_state.agent_states.clear()
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss-audit0903-files-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.wd_old = self.tmp / "repo-old"
        self.wd_old.mkdir()
        (self.wd_old / "marker-old.py").write_text("old\n", encoding="utf-8")
        self.wd_new = self.tmp / "repo-new"
        self.wd_new.mkdir()
        (self.wd_new / "marker-new.py").write_text("new\n", encoding="utf-8")
        self.printer = MemoryPrinter()
        self.server = _ParkingEmitServer(self.printer)
        self.server.work_dir = str(self.tmp)
        self.server._file_index.stop()
        self.registry = FileIndexRegistry(
            home=str(self.tmp / "home"), cache_dir=self.tmp / "cache",
        )
        self.server._file_index = self.registry

    def tearDown(self) -> None:
        self.server.release.set()
        self.registry.stop()
        agent_state.agent_states.clear()

    def _indexed(self, work_dir: Path) -> bool:
        """Whether the registry has published an index covering *work_dir*."""
        return local_view(self.registry, str(work_dir)) is not None

    def _files_events(self, conn_id: str) -> list[dict[str, Any]]:
        return [
            ev
            for ev in list(self.printer.emitted)
            if ev.get("type") == "files" and ev.get("connId") == conn_id
        ]

    def _populated(self, ev: dict[str, Any]) -> bool:
        return not ev.get("loading") and bool(ev.get("files"))

    def _names(self, ev: dict[str, Any]) -> str:
        return " ".join(str(f) for f in ev.get("files", []))

    def _warm_index(self, work_dir: Path) -> None:
        """Build the index for *work_dir* through a production cold request."""
        self.server._get_files(_PREFIX, str(work_dir), "warm-conn", "warm-tab")
        self.assertTrue(
            wait_for(
                lambda: any(
                    self._populated(ev)
                    for ev in self._files_events("warm-conn")
                ),
                30.0,
            ),
            "warming the new workspace's file index never completed",
        )

    def _newer_reply_arrived(self) -> bool:
        return any(
            self._populated(ev) and "marker-new" in self._names(ev)
            for ev in self._files_events(_CONN)
        )

    def test_superseded_old_workspace_reply_never_lands_last(self) -> None:
        self._warm_index(self.wd_new)

        # Request 1: same prefix, OLD workspace — no index yet, so the
        # populated reply comes from the worker's
        # ``_emit_indexed_files``, which is parked on its way out.
        self.server.park_marker = "marker-old"
        self.server._get_files(_PREFIX, str(self.wd_old), _CONN, "tab-1")
        # Request 2: SAME connection and prefix, NEW workspace (warm
        # index) — the exact supersession the frontend cannot detect.
        req2 = threading.Thread(
            target=self.server._get_files,
            args=(_PREFIX, str(self.wd_new), _CONN, "tab-2"),
            daemon=True,
        )
        try:
            self.assertTrue(
                self.server.parked.wait(timeout=30),
                "the old workspace's populated reply never reached emission",
            )
            acquired = self.server._state_lock.acquire(blocking=False)
            if acquired:
                self.server._state_lock.release()
            self.assertFalse(
                acquired,
                "BUG: the old reply is emitted outside _state_lock, so a newer "
                "reply can land before it and the stale one land last",
            )
            req2.start()
        finally:
            self.server.release.set()
        self.assertTrue(
            self.server.parked_done.wait(timeout=30),
            "the parked old reply never finished its emission",
        )
        req2.join(timeout=30)
        self.assertFalse(req2.is_alive(), "the newer getFiles never finished")
        self.assertTrue(
            wait_for(self._newer_reply_arrived, 30.0),
            "the newer workspace's reply was never emitted at all",
        )
        populated = [
            ev for ev in self._files_events(_CONN) if self._populated(ev)
        ]
        self.assertTrue(populated)
        self.assertIn(
            "marker-new",
            self._names(populated[-1]),
            "BUG: the superseded OLD workspace's file list was emitted "
            "LAST and would repopulate the picker with paths from the "
            f"wrong repository: {[self._names(e) for e in populated]}",
        )

    def test_reply_superseded_during_ranking_is_dropped(self) -> None:
        """A token replaced while the old reply ranks is never emitted.

        Covers the fixed re-verification branch: the old request's
        index is already published when the newer request lands, so
        its reply is superseded between the build and the emission
        (inside the usage-ranking step).  The interleaving is made
        deterministic by holding the registry worker at its entry into
        the ranking step's usage read (``_file_usage``), past both early
        token checks: the test then installs the newer token (the newer
        build queues behind the held reply) and releases — the old
        reply must be dropped by the emit-time token check, and only
        the newer workspace's reply reaches the connection.  Because
        the single worker runs the two replies in order, the newer
        reply releasing the token proves the old reply has already
        run: no grace sleep is needed for the verdict.
        """
        caller = threading.current_thread()
        with Pause(
            autocomplete._file_usage.__code__, functools.partial(_off_thread, caller),
        ) as ranking:
            # Request 1 (OLD workspace): the cold path emits only the
            # loading placeholder on this thread; the worker builds
            # the index, publishes it, and is held in ranking.
            self.server._get_files(_PREFIX, str(self.wd_old), _CONN, "tab-1")
            self.assertTrue(
                ranking.paused.wait(timeout=30),
                "the old workspace's reply never reached ranking",
            )
            # Request 2 (NEW workspace, same connection): replaces the
            # token BEFORE the old reply can reach its emit-time check.
            self.server._get_files(_PREFIX, str(self.wd_new), _CONN, "tab-2")
            self.assertFalse(
                self._indexed(self.wd_new),
                "the newer build must queue behind the held old reply",
            )
        self.assertFalse(ranking.expired, "the old reply was held past its release")
        self.assertTrue(
            wait_for(self._newer_reply_arrived, 30.0),
            "the newer workspace's reply never arrived",
        )
        # The answered request's token is gone, and with it the
        # old reply has provably already run (FIFO worker).
        self.assertTrue(
            wait_for(lambda: _CONN not in self.server._files_latest_request, 30.0),
        )
        self.assertFalse(
            any(
                self._populated(ev) and "marker-old" in self._names(ev)
                for ev in self._files_events(_CONN)
            ),
            "the superseded old-workspace reply was emitted despite "
            "the emit-time token check",
        )

    def test_unsuperseded_refresh_still_answers(self) -> None:
        """A cold request with no competing request must reply."""
        self.server._get_files(_PREFIX, str(self.wd_old), "conn-solo", "tab")
        self.assertTrue(
            wait_for(
                lambda: any(
                    self._populated(ev) and "marker-old" in self._names(ev)
                    for ev in self._files_events("conn-solo")
                ),
                30.0,
            ),
            "the lone refresh's populated reply never arrived",
        )
        # Its token was removed after the answer: the map stays empty
        # for idle connections.
        with self.server._state_lock:
            self.assertNotIn(
                "conn-solo", self.server._files_latest_request,
            )

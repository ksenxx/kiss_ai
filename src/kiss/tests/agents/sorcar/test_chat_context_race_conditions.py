# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for races of the chat-context cache of ``kiss.agents.sorcar.persistence``.

The concurrent reader is held at a real point of the product (the
return of its SQL read) by a trace on its own thread, so each
interleaving happens on every run.
"""

from __future__ import annotations

import subprocess
import sys
import threading
from types import FrameType
from typing import Any

import kiss.agents.sorcar.persistence as th
from kiss.tests.agents.sorcar.conftest import TempDbTestBase
from kiss.tests.conftest import source_pinned_env

_PEER_SCRIPT = """
import sys

from kiss.agents.sorcar import persistence

persistence._save_task_result(sys.argv[2], task_id=sys.argv[1])
"""


class _ParkAtReturn:
    """A trace that holds the thread it follows as *code* returns, until ``release``."""

    def __init__(self, code: Any) -> None:
        self.code = code
        self.reached = threading.Event()
        self.release = threading.Event()
        self.expired = False

    def __call__(self, frame: FrameType, event: str, arg: object) -> Any:
        if frame.f_code is not self.code:
            return None
        if event == "return":
            self.reached.set()
            self.expired = not self.release.wait(30)
        return self


def _read_parked(chat_id: str, park: _ParkAtReturn, errors: list[BaseException]) -> None:
    """Read *chat_id*'s context text with *park* tracing this thread; failures go to *errors*."""
    sys.settrace(park)
    try:
        th._load_chat_context_text(chat_id)
        if park.expired:
            raise AssertionError("the parked read resumed on its 30 s expiry, not on release")
    except BaseException as exc:  # noqa: BLE001 - re-raised by the test thread
        errors.append(exc)
    finally:
        sys.settrace(None)


class TestChatContextCacheStaleWrite(TempDbTestBase):
    """Race 1: ``_load_chat_context_text`` writes stale data into cache.

    Reader R1 misses the cache and runs the SQL read, getting snapshot
    ``D1``.  Before R1 stores the result, the main thread commits a new
    task (invalidating the cache) and caches the fresh ``D2``.  R1 then
    stores ``D1``: without the cache generation check that store
    evicts the main thread's fresh entry, and its next read queries again.
    """

    def test_stale_cache_write(self) -> None:
        chat_id = "race-chat"
        th._add_task("task-zero", chat_id=chat_id)
        park = _ParkAtReturn(th._load_chat_context.__code__)
        errors: list[BaseException] = []
        r1 = threading.Thread(target=_read_parked, args=(chat_id, park, errors), daemon=True)
        r1.start()
        try:
            assert park.reached.wait(30)
            th._add_task("task-one", chat_id=chat_id)
            assert "task-one" in th._load_chat_context_text(chat_id)
        finally:
            park.release.set()
            r1.join(30)
        assert not r1.is_alive() and not errors, errors

        statements: list[str] = []
        db = th._get_db()
        db.set_trace_callback(statements.append)
        try:
            assert "task-one" in th._load_chat_context_text(chat_id)
        finally:
            db.set_trace_callback(None)
        assert not [s for s in statements if s.lstrip().upper().startswith("SELECT")], (
            "the stale reader's store evicted the fresh chat-context cache entry", statements
        )


class TestChatContextCachePeerCommit(TempDbTestBase):
    """Race 2 (A11-5 astra / A11-4 fable): a peer process's commit left the cached text stale.

    The invalidation of :func:`_invalidate_chat_context_cache` reaches
    this process only; a result another process committed (a CLI run,
    a database sync) was served from the cache for ever after.
    """

    def test_a_peer_process_commit_refreshes_the_cached_text(self) -> None:
        chat_id = "peer-chat"
        task_id, _ = th._add_task("peer task", chat_id=chat_id)
        th._save_task_result("old result", task_id=task_id)
        assert th._load_chat_context_text(chat_id) == "peer task\nold result"

        peer = subprocess.run(
            [sys.executable, "-c", _PEER_SCRIPT, task_id, "new result from peer"],
            env=source_pinned_env(KISS_HOME=str(th._KISS_DIR)),
            capture_output=True, text=True, timeout=120, check=False,
        )
        assert peer.returncode == 0, peer.stderr
        assert th._load_chat_context(chat_id)[0]["result"] == "new result from peer"
        assert th._load_chat_context_text(chat_id) == "peer task\nnew result from peer"

        # Nothing committed since: the text comes from the cache, no query.
        statements: list[str] = []
        db = th._get_db()
        db.set_trace_callback(statements.append)
        try:
            assert th._load_chat_context_text(chat_id) == "peer task\nnew result from peer"
        finally:
            db.set_trace_callback(None)
        assert not [s for s in statements if s.lstrip().upper().startswith("SELECT")], statements

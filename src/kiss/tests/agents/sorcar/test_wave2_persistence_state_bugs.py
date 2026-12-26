# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regression tests for wave-2 findings A4, A10, B1.

A4  ``_get_db()`` read the global ``_db_generation`` twice — once for
    the staleness check and again (after connection creation) when
    stamping ``tl.gen``.  A concurrent ``close_db()`` between the two
    reads made the thread stamp the *new* generation onto a connection
    created under the *old* one, so the connection survived an
    invalidation it should not have.

A10 The save of the model picked last (``_save_last_model``, gone with
    the rule that a pick is the default) did ``load_config() -> mutate
    -> save_config`` with the full config dict.  ``save_config``
    overlays every DEFAULTS key present in its argument onto a fresh
    re-read of the file, so the stale full-dict snapshot clobbered
    concurrent updates to *other* keys (e.g. ``work_dir``) made between
    the load and the save.  The save of the default model that took
    its place passes the changed key alone.

B1  The baseline commit SHA persisted to git config
    (``branch.<b>.kiss-baseline``) by ``save_baseline_commit`` must
    actually be persisted.  (The ``load_baseline_commit`` companion
    reader was later removed as production-dead API; the test reads
    the git config value directly.)

The interleavings are pinned with a profile hook on the worker thread
(:class:`_CallSeen`): it observes the product's own calls and changes
nothing, so each test waits for the exact point it needs instead of
sleeping and hoping the worker got there.

WAL ``_get_db()`` executed ``PRAGMA journal_mode=WAL`` on a fresh
    connection before arming ``busy_timeout`` and outside
    ``_init_tables_lock``.  The rollback→WAL transition needs an
    exclusive lock, and when a peer connection holds a RESERVED
    (write-transaction) lock SQLite reports ``SQLITE_BUSY``
    *immediately* — the busy handler is never consulted — so a peer
    mid-write on a brand-new ``history.db`` (e.g. a parallel sub-agent
    running ``_init_tables``, or the kiss-web daemon initialising) made
    ``_get_db()`` die instantly with ``database is locked``.  The
    pragma now sits inside the init lock with a bounded busy/locked
    retry loop.

All tests drive real SQLite databases, real JSON config files, real git
repositories and real threads — no mocks, patches, or fakes.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import CodeType, FrameType

import pytest

import kiss.agents.sorcar.persistence as th
import kiss.core.user_config as vc
from kiss.agents.sorcar import db_files
from kiss.agents.sorcar.git_worktree import GitWorktreeOps
from kiss.tests.agents.sorcar.conftest import TempDbTestBase, git, make_repo
from kiss.tests.conftest import source_pinned_env
from kiss.tests.persistence_helpers import close_db


class _CallSeen:
    """A ``sys.setprofile`` hook that sets :attr:`seen` on one call of the profiled thread.

    The call is *event* (``"call"`` or ``"c_call"``) in a frame running
    *code*; for a ``"c_call"`` the builtin called must be *target* too.
    """

    def __init__(self, event: str, code: CodeType, target: object = None) -> None:
        self.event = event
        self.code = code
        self.target = target
        self.seen = threading.Event()

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        """Set :attr:`seen` when *frame*, *event* and *arg* are the awaited call."""
        if event == self.event and frame.f_code is self.code and arg is self.target:
            self.seen.set()

    def run[T](self, function: Callable[[], T]) -> T:
        """Call *function* with this hook profiling the calling thread."""
        sys.setprofile(self)
        try:
            return function()
        finally:
            sys.setprofile(None)


class TestA4GetDbGenerationRace(TempDbTestBase):
    """A4: a connection created concurrently with ``close_db`` must not survive it."""

    def test_connection_created_during_close_is_invalidated(self) -> None:
        """Deterministic interleaving via the real ``_init_tables_lock``.

        The worker's first ``_get_db()`` reads the generation for its
        staleness check, opens the SQLite connection, then blocks on
        ``_init_tables_lock`` (held by the test).  ``close_db()`` runs
        while the worker is blocked, bumping the generation.  Once
        released, the worker finishes and stamps ``tl.gen``.  Its
        *second* ``_get_db()`` must detect the connection as stale and
        reconnect — the buggy code stamped the post-bump generation and
        returned the same (retired) connection object.
        """
        results: dict[str, object] = {}
        # The generation is read before ``_connect_thread_db`` is called.
        connecting = _CallSeen("call", th._connect_thread_db.__code__)

        def worker() -> None:
            conn1 = connecting.run(th._get_db)
            conn2 = th._get_db()
            results["same"] = conn1 is conn2

        t = threading.Thread(target=worker, daemon=True)
        try:
            with th._init_tables_lock:
                t.start()
                assert connecting.seen.wait(10), "worker never began its connect"
                close_db()
        finally:
            if t.ident is not None:  # started: a failed start must not hide its error
                t.join(10)
        assert not t.is_alive()
        assert results["same"] is False, (
            "connection created concurrently with close_db() survived the "
            "generation bump — _get_db stamped the post-bump generation"
        )


@pytest.fixture
def config_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ``config.json`` at *tmp_path* for one test; return its path."""
    monkeypatch.setattr(vc, "CONFIG_DIR", tmp_path / ".kiss")
    monkeypatch.setattr(vc, "CONFIG_PATH", tmp_path / ".kiss" / "config.json")
    vc.CONFIG_DIR.mkdir()
    return vc.CONFIG_PATH


# Two threads of one process, each saving its own key 100 times (values
# ``<key>-0`` ...) and reading it back after every save.  A writer that
# raises ends the process with its traceback and a non-zero status.
_TWO_WRITERS = """
from concurrent.futures import ThreadPoolExecutor

import kiss.core.user_config as vc


def save_each(key):
    for i in range(100):
        vc.save_config({key: f"{key}-{i}"})
        assert vc.load_config()[key] == f"{key}-{i}", "a save of the other key reverted this one"


with ThreadPoolExecutor(2) as pool:
    list(pool.map(save_each, ("default_model", "work_dir")))
"""


class TestA10SaveDefaultModelLostUpdate:
    """A10: a save of the default model must not clobber concurrent writes to other keys.

    The settings panel sends the changed keys alone (``saveConfig``), so
    what keeps a ``work_dir`` write is ``save_config`` merging *its
    argument* into the file as it is at the write, under the config lock.
    """

    def test_partial_save_keeps_a_key_written_after_the_caller_read(
        self, config_home: Path
    ) -> None:
        """A model save after another writer changed ``work_dir`` keeps that change."""
        vc.save_config({"work_dir": "/before"})
        assert vc.load_config()["work_dir"] == "/before"
        vc.save_config({"work_dir": "/after"})  # the other writer
        vc.save_config({"default_model": "model-x"})
        stored = json.loads(config_home.read_text())
        assert (stored["work_dir"], stored["default_model"]) == ("/after", "model-x")

    def test_concurrent_saves_of_different_keys_keep_both_last_values(
        self, tmp_path: Path
    ) -> None:
        """Two threads saving one key each: neither read-modify-write loses the other's.

        The writers run in a child process whose ``KISS_HOME`` is under
        *tmp_path*: a save that hung is killed with the child at the
        timeout, and no writer can reach this process's configuration.
        """
        home = tmp_path / ".kiss"
        home.mkdir()
        config = home / "config.json"
        config.write_text(json.dumps({"padding": "x" * 100_000}))
        writers = subprocess.run(
            [sys.executable, "-c", _TWO_WRITERS],
            env=source_pinned_env(KISS_HOME=str(home)),
            capture_output=True, text=True, timeout=120,
        )
        assert writers.returncode == 0, writers.stderr
        stored = json.loads(config.read_text())
        assert (stored["default_model"], stored["work_dir"]) == ("default_model-99", "work_dir-99")
        assert len(stored["padding"]) == 100_000


class TestB1BaselineCommitRoundtrip:
    """B1: the baseline SHA must actually be persisted to git config."""

    def test_save_persists_to_git_config(self, tmp_path: Path) -> None:
        """``branch.<b>.kiss-baseline`` holds exactly what was saved."""
        repo = make_repo(tmp_path / "repo")
        git(repo, "branch", "kiss-wt-b1")
        sha = git(repo, "rev-parse", "HEAD").strip()
        assert GitWorktreeOps.save_baseline_commit(repo, "kiss-wt-b1", sha) is True
        assert git(repo, "config", "branch.kiss-wt-b1.kiss-baseline").strip() == sha


class TestWalSwitchLockRace(TempDbTestBase):
    """WAL: first-time ``_get_db()`` must survive a concurrent peer writer.

    Regression for the ``PRAGMA journal_mode=WAL`` race: two parallel
    sub-agents opening their first connections against a fresh
    ``history.db`` made one die instantly with ``sqlite3.OperationalError:
    database is locked`` because the WAL switch ran outside
    ``_init_tables_lock`` with no retry — and when a peer connection
    holds a RESERVED (write-transaction) lock, the rollback→WAL
    transition reports ``SQLITE_BUSY`` *immediately*, without consulting
    the busy handler, so no ``busy_timeout``/``connect(timeout=...)``
    can save it.  This test recreates that collision deterministically
    with a real peer connection holding an uncommitted write transaction
    (``BEGIN IMMEDIATE`` + DDL — the same RESERVED lock a parallel
    sub-agent mid-``_init_tables`` holds) on the brand-new database file
    while a real thread performs its first ``_get_db()``.  The pre-fix
    code raises instantly here; the fixed code retries the WAL switch
    until the peer releases the lock.  The events file (``events.db``,
    attached to every connection) is switched after the history file
    and refused the same way when the peer writes that file.
    """

    @pytest.mark.parametrize("locked", ["history", "events"])
    def test_wal_pragma_survives_concurrent_reserved_writer(self, locked: str) -> None:
        """``_get_db()`` retries the WAL switch of either file instead of raising."""
        history = str(th._DB_PATH)
        Path(history).touch()  # an events file beside no history file is set aside as stale
        path = history if locked == "history" else db_files.events_db_path(history)
        peer = sqlite3.connect(path, check_same_thread=False)
        peer.execute("BEGIN IMMEDIATE")
        peer.execute("CREATE TABLE _peer_probe (x INTEGER)")

        errors: list[BaseException] = []
        results: dict[str, str] = {}
        # The WAL switch's retry sleeps only after a busy/locked refusal.
        refused = _CallSeen("c_call", th._enter_wal.__code__, time.sleep)

        def worker() -> None:
            try:
                conn = refused.run(th._get_db)
                results["journal"] = str(
                    conn.execute("PRAGMA journal_mode").fetchone()[0]
                )
                results["events_journal"] = str(
                    conn.execute(f"PRAGMA {db_files.EVENTS_SCHEMA}.journal_mode").fetchone()[0]
                )
                conn.execute("SELECT COUNT(*) FROM task_history").fetchone()
            except BaseException as exc:  # noqa: BLE001 — recorded for assert
                errors.append(exc)

        thread = threading.Thread(target=worker, daemon=True)
        try:
            thread.start()
            assert refused.seen.wait(15), f"the WAL switch was never refused: {errors!r}"
        finally:
            peer.execute("ROLLBACK")
            peer.close()
            if thread.ident is not None:
                thread.join(15)

        assert not thread.is_alive(), "worker thread hung in _get_db()"
        assert errors == [], f"_get_db() raised under lock contention: {errors!r}"
        assert results["journal"] == "wal"
        assert results["events_journal"] == "wal"

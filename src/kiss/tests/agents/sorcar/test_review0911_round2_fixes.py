# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression tests for the 2026-09-11 round-2 sorcar review.

A read-only re-review of the round-1 concurrency fixes found three
remaining issues (see ``tmp/review2-sorcar.md``):

1. ``persistence._RWLock`` was still vulnerable to a REAL
   ``PyThreadState_SetAsyncExc``-injected exception: delivery between
   the C-level ``Condition.acquire()`` returning and the next bytecode
   (``STORE_FAST locked``) left the condition's underlying mutex
   permanently locked (read path) or self-deadlocked the victim in its
   own ``finally`` (write path, non-reentrant mutex).  The round-1
   line-tracing sweep can not reach these call/store windows.
2. Journal snapshot replay ordered snapshots by ``st_mtime_ns``, which
   is wrong once a claimed snapshot is RESTORED to the live sidecar
   after a failed replay and then receives later appends (replay order
   became middle, old, new), and undefined when mtimes tie (random
   ``<pid>-<uuid>`` pathname order).
3. ``ChatSorcarAgent._try_setup_worktree`` captured the main
   tree's branch and dirty state WITHOUT the cross-process
   ``kiss-reclaim.lock`` flock, so a peer's merge could mutate the
   shared main tree mid-capture.

Everything here is real: real threads receiving real
``PyThreadState_SetAsyncExc`` injections, real journal files and a
real SQLite database (made to refuse writes by really replacing the
database path with a directory), real git repos, and a real second OS
process holding a real ``flock``.
Nothing is mocked or patched.
"""

from __future__ import annotations

import dis
import functools
import inspect
import json
import os
import random
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import CodeType, FrameType

import pytest

import kiss.agents.sorcar.persistence as persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.core.file_lock import lock_exclusive
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.agents.sorcar import rwlock_probe
from kiss.tests.agents.sorcar.conftest import (
    event_texts,
    flock_held_by_peer,
    make_repo,
    reclaim_lock_path,
    wait_for_frame,
)
from kiss.tests.conftest import posix_only

# ---------------------------------------------------------------------------
# Finding 1: _RWLock vs. a REAL PyThreadState_SetAsyncExc injection
# ---------------------------------------------------------------------------

_ACQUIRE_TIMEOUT_S = 5.0


def _blocked_in_acquire(code: CodeType, line: int | None, frame: FrameType) -> bool:
    """Whether *frame* runs *code* inside the mutex-acquire call on *line*."""
    return (
        frame.f_code is code
        and frame.f_lineno == line
        and dis.opname[code.co_code[frame.f_lasti]].startswith("CALL")
    )


def _inject_between_c_acquire_and_next_bytecode(
    lock: persistence._RWLock,
    acquire_name: str,
) -> tuple[threading.Thread, threading.Event]:
    """Deliver a real injected stop in the exact call/store window.

    Reproduction from the round-2 review, on the real lock with the
    real injection mechanism (no tracing, no overridden setters):

    1. This thread holds the condition's underlying mutex, so the
       victim blocks inside its first C-level ``Condition.acquire()``.
    2. A real ``PyThreadState_SetAsyncExc`` queues KeyboardInterrupt
       while the victim is still blocked in C (async exceptions are
       only delivered by the eval loop, never inside the C call).
    3. The mutex is released: the victim's C acquire succeeds, and the
       pending exception is delivered BEFORE the next bytecode — the
       same-line boundary no ``sys.settrace`` line event can reach.

    Returns:
        The victim thread, already asked to stop (caller joins it), and
        the event it sets when the injected stop reached it.
    """
    mutex = lock._cond._lock  # type: ignore[attr-defined] # the condition's underlying mutex
    gen_code = inspect.unwrap(getattr(persistence._RWLock, f"_{acquire_name}_gen")).__code__
    acquire_line = next(
        ins.positions.lineno
        for ins in dis.get_instructions(gen_code)
        if ins.argval == "acquire" and ins.positions is not None
    )
    interrupted = threading.Event()

    def victim() -> None:
        try:
            with getattr(lock, acquire_name)():
                pass
        except KeyboardInterrupt:
            interrupted.set()

    mutex.acquire()
    try:
        thread = threading.Thread(target=victim, daemon=True)
        thread.start()
        # The victim's innermost frame is the generator, inside the CALL
        # of the mutex acquire we hold: it is blocked in C right there.
        assert wait_for_frame(
            thread, functools.partial(_blocked_in_acquire, gen_code, acquire_line)
        ), "the victim ended before blocking in the mutex acquire"
        assert inject_async_exception(thread.ident or -1, KeyboardInterrupt) == 1
    finally:
        mutex.release()
    return thread, interrupted


def _started_worker(
    worker: Callable[[int], None], idx: int, started: list[threading.Thread]
) -> threading.Thread:
    """Start *worker(idx)* on a daemon thread; record it in *started* once it runs."""
    thread = threading.Thread(target=worker, args=(idx,), daemon=True)
    thread.start()
    started.append(thread)
    return thread


class TestRWLockRealAsyncInjection:
    """Finding 1: the real injection window must not wedge the lock."""

    def test_read_lock_survives_injection_after_c_acquire(self) -> None:
        """A reader stopped between ``Condition.acquire`` returning and
        the next bytecode must not exit with the raw mutex locked."""
        lock = persistence._RWLock()
        thread, interrupted = _inject_between_c_acquire_and_next_bytecode(lock, "read_lock")
        thread.join(timeout=_ACQUIRE_TIMEOUT_S)
        assert not thread.is_alive(), "read victim wedged in its own teardown"
        assert interrupted.is_set(), "the injected stop never reached the victim"
        assert rwlock_probe.usable(lock), (
            "the injected stop stranded the condition's underlying mutex: "
            "every subsequent persistence operation would deadlock"
        )
        assert rwlock_probe.readers(lock) == 0 and not rwlock_probe.writer(lock)
        assert rwlock_probe.pending_writers(lock) == 0

    def test_write_lock_survives_injection_after_c_acquire(self) -> None:
        """A writer stopped in the same window must neither strand the
        mutex nor self-deadlock reacquiring it in its ``finally``."""
        lock = persistence._RWLock()
        thread, interrupted = _inject_between_c_acquire_and_next_bytecode(lock, "write_lock")
        thread.join(timeout=_ACQUIRE_TIMEOUT_S)
        assert not thread.is_alive(), (
            "write victim self-deadlocked reacquiring the non-reentrant "
            "condition mutex in its own finally"
        )
        assert interrupted.is_set(), "the injected stop never reached the victim"
        assert rwlock_probe.usable(lock), "injected stop wedged the write path"
        assert rwlock_probe.readers(lock) == 0 and not rwlock_probe.writer(lock)
        assert rwlock_probe.pending_writers(lock) == 0

    def test_stress_random_time_injections_never_deadlock(self) -> None:
        """Thousands of real acquisitions under hundreds of real
        ``PyThreadState_SetAsyncExc`` injections at random times: the
        lock must stay fully usable with no stranded state.  This is
        the generalization check for the documented residual windows
        (they require multiple injections landing on consecutive
        single-bytecode boundaries).

        Skipped under a trace function.  Seen with coverage.py's
        tracer: after the injections every traced thread waits in
        ``Collector.lock_data`` for a lock no live thread holds, which
        an injection landing between the tracer's lock and unlock
        explains.  The wait is in the tracer, not in ``_RWLock``.
        """
        if sys.gettrace() is not None:
            pytest.skip("under a trace function the injections leave coverage.py's data lock held")
        lock = persistence._RWLock()
        stop = threading.Event()
        counts = [0, 0]
        errors: list[BaseException] = []
        unraisable: list[str] = []
        thread_errors: list[str] = []
        saved_hook = sys.unraisablehook
        saved_thread_hook = threading.excepthook

        def tolerant_thread_hook(args: threading.ExceptHookArgs) -> None:
            """Tolerate a worker killed by an injection at an unguarded
            loop boundary (outside its ``try``); the lock must still be
            healthy afterwards, which the assertions below verify.  Any
            OTHER escaping exception is a real bug and recorded.
            """
            if not (args.exc_type and issubclass(args.exc_type, KeyboardInterrupt)):
                thread_errors.append(repr(args))

        def tolerant_hook(args: sys.UnraisableHookArgs) -> None:
            """Tolerate injected stops landing in dealloc-time code.

            An injection can be delivered inside a weakref callback or
            other dealloc-time code, where CPython routes it to the
            unraisable hook instead of raising — precisely the
            lost-callback case the lock's liveness predicates and
            bounded wait timeout must absorb.  Anything OTHER than the
            injected KeyboardInterrupt is a real bug and recorded.
            """
            if not (args.exc_type and issubclass(args.exc_type, KeyboardInterrupt)):
                unraisable.append(repr(args))

        def worker(idx: int) -> None:
            while True:
                try:
                    if stop.is_set():
                        return
                    with lock.read_lock():
                        counts[idx] += 1
                    with lock.write_lock():
                        counts[idx] += 1
                except KeyboardInterrupt:
                    pass
                except BaseException as exc:  # noqa: BLE001 — must record
                    errors.append(exc)
                    return

        workers: list[threading.Thread] = []
        started: list[threading.Thread] = []
        sys.unraisablehook = tolerant_hook
        threading.excepthook = tolerant_thread_hook
        try:
            for idx in (0, 1):
                workers.append(_started_worker(worker, idx, started))
            rng = random.Random(20260911)
            injections = 0
            deadline = time.monotonic() + 10.0
            while injections < 400 and time.monotonic() < deadline:
                time.sleep(rng.uniform(0.0, 0.003))
                idx = rng.randrange(2)
                if not workers[idx].is_alive():
                    # Killed at its unguarded loop edge: keep two workers
                    # contending on the lock that worker left behind.
                    workers[idx] = _started_worker(worker, idx, started)
                # Counts only deliveries: 0 when the worker ended meanwhile.
                injections += inject_async_exception(workers[idx].ident or -1, KeyboardInterrupt)
        finally:
            stop.set()
            try:
                for thread in started:
                    thread.join(timeout=15.0)
            finally:
                sys.unraisablehook = saved_hook
                threading.excepthook = saved_thread_hook
        assert not any(thread.is_alive() for thread in started), (
            f"worker wedged after {injections} injections and {sum(counts)} acquisitions"
        )
        assert injections == 400, f"only {injections} injections were delivered"
        assert not errors, f"lock raised under injection: {errors!r}"
        assert not unraisable, f"unexpected unraisable errors: {unraisable!r}"
        assert not thread_errors, f"unexpected thread errors: {thread_errors!r}"
        assert rwlock_probe.usable(lock), "lock unusable after random injections"
        assert rwlock_probe.readers(lock) == 0 and not rwlock_probe.writer(lock)
        assert rwlock_probe.pending_writers(lock) == 0
        assert sum(counts) > 1000, "stress made too little progress"


# ---------------------------------------------------------------------------
# Finding 2: journal replay order after a failed replay + later appends
# ---------------------------------------------------------------------------


def _journal(task_id: str, text: str, timestamp: float) -> None:
    """Append one event for *task_id* to the live journal sidecar."""
    persistence._journal_failed_events(
        [
            (
                task_id,
                json.dumps({"type": "text", "text": text}),
                timestamp,
                str(persistence._DB_PATH),
            )
        ],
        1,
    )


def _claim_all() -> list[str]:
    """Claim the live sidecar exactly as a real replayer does."""
    live = persistence._failed_events_path(str(persistence._DB_PATH))
    with persistence._journal_lock, persistence._journal_file_lock(live):
        return persistence._claim_journal_snapshots(live)


@contextmanager
def _database_refusing_writes() -> Iterator[None]:
    """Make the real database genuinely unopenable for the duration.

    The database file is moved aside and a DIRECTORY is created at its
    path: every fresh ``sqlite3.connect`` then really fails ("unable
    to open database file"), which is exactly how a replay attempt
    fails while the database refuses writes.  No mocking: real files,
    real sqlite errors.
    """
    db_path = Path(str(persistence._DB_PATH))
    backup = db_path.with_name(db_path.name + ".moved-aside")
    os.replace(db_path, backup)
    db_path.mkdir()
    try:
        yield
    finally:
        db_path.rmdir()
        os.replace(backup, db_path)


class TestJournalOrderAcrossFailedReplays:
    """Finding 2: chronology must survive failed replays + appends."""

    @posix_only("replacing a SQLite file another connection holds open")
    def test_failed_replay_then_later_appends_keep_chronology(
        self,
        redirected_kiss_dir: Path,
    ) -> None:
        """The review's reproduction: snapshot A (oldest rows) fails
        replay while snapshot B (middle rows) stays claimed; later rows
        are then journalled and everything replays once the database
        recovers.  Replay produced ``middle, old, new`` — because the
        failed snapshot was RESTORED to the live sidecar, received the
        later append, and its last-append mtime then postdated B's.
        The order must be ``old, middle, new``."""
        task_id, _chat = persistence._add_task("round2 ordering task")

        _journal(task_id, "old", 1.0)
        _claim_all()  # snapshot A — a replayer claimed it, then failed
        _journal(task_id, "middle", 2.0)
        snapshots = _claim_all()  # snapshot B joins A
        assert len(snapshots) == 2
        # Deterministic, strictly ordered mtimes (A older than B), so
        # the pre-fix (mtime, path) sort is reproducible rather than
        # dependent on filesystem timestamp granularity.
        now = time.time()
        for index, snap in enumerate(sorted(snapshots, key=os.path.getmtime)):
            os.utime(snap, (now - 10 + index, now - 10 + index))

        with _database_refusing_writes():
            persistence._replay_failed_events()  # every replay fails

        _journal(task_id, "new", 3.0)  # later rows, after the failure

        persistence._replay_failed_events()

        assert event_texts(task_id) == ["old", "middle", "new"], (
            "journal snapshots replayed out of order after a failed "
            "replay followed by later appends: newer events got lower "
            "seqs than older ones"
        )

    def test_equal_mtime_snapshots_replay_in_claim_order(
        self,
        redirected_kiss_dir: Path,
    ) -> None:
        """Eight snapshots whose mtimes all TIE (coarse-resolution or
        network filesystems) must still replay in the order they were
        claimed — the pre-fix ``(mtime, path)`` key degenerated to
        random ``<pid>-<uuid>`` pathname order."""
        task_id, _chat = persistence._add_task("round2 tie ordering task")
        texts = [f"evt-{index}" for index in range(8)]
        claimed: list[str] = []
        for index, text in enumerate(texts):
            _journal(task_id, text, float(index))
            new_claims = set(_claim_all()) - set(claimed)
            assert len(new_claims) == 1
            claimed.append(new_claims.pop())
        stamp = time.time()
        for snap in claimed:
            os.utime(snap, (stamp, stamp))

        persistence._replay_failed_events()

        assert event_texts(task_id) == texts, (
            "equal-mtime snapshots replayed in random pathname order instead of claim order"
        )

    def test_claim_keys_stay_monotonic_past_a_clock_step(
        self,
        redirected_kiss_dir: Path,
    ) -> None:
        """A snapshot claimed under a wall clock that then stepped
        BACKWARDS carries a claim key in the future; later claims must
        still receive larger keys, or the older snapshot would replay
        after them."""
        task_id, _chat = persistence._add_task("round2 clock step task")
        sidecar = Path(
            persistence._failed_events_path(str(persistence._DB_PATH)),
        )
        future_key = time.time_ns() + 10**14  # ~28 hours ahead
        older = sidecar.with_name(
            f"{sidecar.name}.consumed-{future_key:020d}-77-abcd",
        )
        older.write_text(
            json.dumps(
                {
                    "task_id": task_id,
                    "event_json": json.dumps({"type": "text", "text": "first"}),
                    "timestamp": 1.0,
                    "origin_db_path": str(persistence._DB_PATH),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        _journal(task_id, "second", 2.0)

        persistence._replay_failed_events()

        assert event_texts(task_id) == ["first", "second"], (
            "a claim key taken from the stepped-back wall clock sorted "
            "the newer snapshot before the older one"
        )


# ---------------------------------------------------------------------------
# Finding 3: worktree setup's baseline capture vs. the cross-process flock
# ---------------------------------------------------------------------------


_RECLAIM_LOCK_PLUMBING = {"_lock_across_processes", "_reclaim_process_lock", "__enter__"}


def _setup_waiting_on_flock(frame: FrameType) -> bool:
    """Whether *frame* is the flock wait of the setup's OWN outer reclaim lock.

    Only lock plumbing may stand between ``lock_exclusive`` and
    ``_setup_worktree_locked``: a nested take (reclaim, sweep, create)
    after an unlocked baseline read has its own frame in between.
    """
    if frame.f_code is not lock_exclusive.__code__:
        return False
    caller = frame.f_back
    while caller is not None and caller.f_code.co_name in _RECLAIM_LOCK_PLUMBING:
        caller = caller.f_back
    return caller is not None and caller.f_code is ChatSorcarAgent._setup_worktree_locked.__code__


def _setup_worktree(agent: ChatSorcarAgent, repo: Path, outcome: list[object]) -> None:
    """Run the real worktree setup; append its result or the exception it raised."""
    try:
        outcome.append(agent._try_setup_worktree(repo, str(repo)))
    except BaseException as exc:  # reported by the asserting test
        outcome.append(exc)


class TestSetupWorktreeHoldsCrossProcessLock:
    """Finding 3: baseline capture must hold ``kiss-reclaim.lock``."""

    def test_setup_blocks_while_flock_held(self) -> None:
        """``_try_setup_worktree`` must block while a second OS process
        holds ``kiss-reclaim.lock`` — that peer may be mid
        stash/checkout/merge on the shared main tree, and capturing the
        branch tip and dirty state meanwhile reads a torn snapshot."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp) / "repo", {"f.txt": "f0\n"})
            agent = ChatSorcarAgent("review0911r2-setup-lock")
            try:
                (repo / "dirty.txt").write_text("uncommitted user edit\n")
                outcome: list[object] = []
                runner = threading.Thread(
                    target=_setup_worktree, args=(agent, repo, outcome), daemon=True
                )
                try:
                    with flock_held_by_peer(reclaim_lock_path(repo)):
                        runner.start()
                        # Observed, not guessed: the setup waits for the flock
                        # before its baseline read, and has captured nothing yet.
                        assert wait_for_frame(runner, _setup_waiting_on_flock, timeout=60), (
                            f"setup ended without waiting for the held flock: {outcome!r}"
                        )
                        assert not outcome, (
                            "_try_setup_worktree finished while another process "
                            "held the cross-process kiss-reclaim.lock"
                        )
                finally:
                    if runner.ident is not None:  # started
                        runner.join(timeout=120)
                assert not runner.is_alive(), "setup never finished after the release"
                assert len(outcome) == 1 and isinstance(outcome[0], Path), outcome
                assert agent._wt is not None
                assert (agent._wt.wt_dir / "dirty.txt").exists(), (
                    "dirty state was not captured into the worktree"
                )
            finally:
                agent.discard()

    def test_uncontended_setup_does_not_self_deadlock(self) -> None:
        """The setup calls reclaim / sweep / create, which each take the
        flock themselves; with the capture now wrapping them in the
        same flock, the nested takes must re-enter, not deadlock on a
        second file descriptor."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp) / "repo", {"f.txt": "f0\n"})
            agent = ChatSorcarAgent("review0911r2-setup-reentry")
            try:
                (repo / "dirty.txt").write_text("uncommitted user edit\n")
                outcome: list[object] = []
                runner = threading.Thread(
                    target=_setup_worktree, args=(agent, repo, outcome), daemon=True
                )
                runner.start()
                runner.join(timeout=120)
                assert not runner.is_alive(), (
                    "_try_setup_worktree deadlocked taking the "
                    "kiss-reclaim.lock flock it already holds"
                )
                assert len(outcome) == 1 and isinstance(outcome[0], Path), outcome
                assert agent._wt is not None
                assert (agent._wt.wt_dir / "dirty.txt").exists()
            finally:
                agent.discard()

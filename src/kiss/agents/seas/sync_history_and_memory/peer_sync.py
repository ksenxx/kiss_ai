# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bring the task history and the memory of this machine and its peers to the same state.

Two stores travel.  The task history (``history.db``: ``task_history``,
``events`` and the deletion records) is append-only with a global key
``(task_id, seq)``, so syncing it is a set union handled by
``kiss.scripts.sync_db`` -- only the rows the other side lacks travel,
compressed, and a deleted task stays deleted everywhere.  The memory
(``memories/``) is a directory of pages where the newest ``updated`` stamp
wins and deletions travel as tombstones (``merge_memory_pages``); only the
pages whose content hash differs travel (:mod:`memory_delta`), and a
peer's copy of a page another peer holds in another version
(:func:`memory_delta.contested`).

Every machine is reached over one multiplexed ssh connection
(:class:`SshPeer`) and the machines are worked on at once, in three
waves: every peer is connected, its KISS home found (a stock install
uses ``~/.kiss``, a branded one its brand's directory; :func:`home_probe`)
and asked for its clock and memory fingerprints; then everything is
pulled from every peer into this machine; then this machine -- now
holding the union -- is pushed to every peer, so one run leaves all
machines equal (a star; the barrier between pulling and pushing is what
makes it converge in one run).  Merges into this machine's stores are
serialised by a lock: two merges into the same memory could otherwise
each compare against the same old page and the older copy win the race
of renames.  Every memory merge, here and on the
peers, also holds the memory's own mutation lock so no agent's write is
lost under it (``merge_memory_pages.memory_locks``).

Only development installs take part (``install.sh --dev``, which writes
the file :data:`~kiss.core.config.DEV_INSTALL_MARK` into the KISS home):
the history and the memory of a development machine must never reach a
customer's.  The probe that finds a peer's home says in the same answer
whether that home holds the file, and a peer that answers anything else
-- a customer's machine, one installed before the file existed, one the
check could not be made on -- is reported as skipped after that one
command: nothing is pulled from it, pushed to it or shipped to it.  This
machine's own install is checked by the tool, before a run is made
(``sync_history_and_memory_sea``).

Page stamps come from the clock of whichever machine wrote them, and
after the pull wave this machine holds pages from every peer's clock, so
one tolerance serves every merge of a run: the spread of all the clocks
measured in the first wave.  Two writes closer together than that are
reported as a conflict and kept on both sides rather than ordered.

Tasks still running are held back on the side they run on, and travel
once they finish: a task whose newest event is younger than
:data:`RUNNING_WINDOW` seconds (by the clock of the machine it runs on),
or one still carrying the placeholder result the web app writes at a
task's start whose newest event is younger than :data:`ABANDONED_AFTER`.
A placeholder older than that marks a task whose agent died; its rows
are history like any other and travel.  Only a task whose row is about
to travel is judged: new events of a task the other side already has
always travel, since events are append-only and the row they belong to
is already in place.  Nothing else is held back and no row is ever
updated or dropped by the sync, so a sync run while tasks run on every
machine loses nothing: it only postpones the tasks in flight to the next
run.

A run can be stopped, by the Stop of its task or of the tool call it
runs in: the ssh commands in flight are killed, no further one starts,
and each machine not finished by then is reported as stopped.  A merge
into this machine's stores that is under way is not cut (it is this
process's own work, and whole or not at all); it ends on its own, on a
thread the stopped run no longer waits for.
"""

from __future__ import annotations

import copy
import io
import json
import shlex
import shutil
import sqlite3
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from kiss.agents.seas.sync_history_and_memory import memory_delta
from kiss.agents.seas.sync_history_and_memory.ssh_peer import (
    POLL_SECONDS,
    REAP_SECONDS,
    PeerError,
    PeerRunner,
    SshPeer,
    control_directory,
)
from kiss.agents.sorcar.local_endpoint import LOCAL_ENDPOINT_FILE
from kiss.agents.sorcar.machines import Machine, note_host
from kiss.core import stop_signal, tool_interrupt
from kiss.core.brand import DEFAULT_BRAND, HOME_DIR
from kiss.core.config import DEV_INSTALL_MARK, kiss_home
from kiss.scripts import sync_db
from kiss.scripts.sync_db import PHASE_MANIFEST, PHASE_MERGE, Location, Runner, SyncError

RUNNING_WINDOW = 300.0
"""A task with an event younger than this many seconds is running and is held back."""

ABANDONED_AFTER = 24 * 3600.0
"""A task still showing the start placeholder this long after its last event is dead."""

UNFINISHED_RESULT = sync_db.UNFINISHED_RESULT
HISTORY_DB = "history.db"
MEMORIES_DIR = "memories"
HOME_CANDIDATES = tuple(dict.fromkeys((HOME_DIR, DEFAULT_BRAND["home_dir"])))
"""Names a peer's KISS home may have under ``$HOME``: this install's brand, then the stock one."""
MEMORY_DELTA_PATH = Path(memory_delta.__file__)
HOST_PROBE = "import socket; print(socket.gethostname())"
"""Prints a peer's host name, which ``sync_db`` stamps on the history rows it ran."""
MERGE_PAGES_PATH = Path(sync_db.__file__).with_name("merge_memory_pages.py")


@dataclass
class PeerReport:
    """What one run did with one machine.

    Attributes:
        name: The machine's registered name.
        ssh: Its login.
        home: Its KISS home as a remote path (``~/.kiss``), found when it was connected.
        skew: The machine's clock minus this machine's, in seconds.
        pulled: ``sync_db`` statistics of the history pulled from it.
        pushed: ``sync_db`` statistics of the history pushed to it.
        held_back_there: Ids of its running tasks, left for the next run.
        held_back_here: Ids of this machine's running tasks, left for the next run.
        memory_pulled: Memory entries received from it and the merge counts.
        memory_pushed: Memory entries sent to it and its merge counts.
        conflicts: Pages edited at the same moment on both sides, kept as they were.
        seconds: Wall-clock time spent on the machine over both waves.
        error: Why the machine was skipped or left half-synced, or empty.
    """

    name: str
    ssh: str
    home: str = ""
    skew: float = 0.0
    pulled: dict[str, Any] = field(default_factory=dict)
    pushed: dict[str, Any] = field(default_factory=dict)
    held_back_there: list[str] = field(default_factory=list)
    held_back_here: list[str] = field(default_factory=list)
    memory_pulled: dict[str, Any] = field(default_factory=dict)
    memory_pushed: dict[str, Any] = field(default_factory=dict)
    conflicts: list[str] = field(default_factory=list)
    seconds: float = 0.0
    error: str = ""


class UnfinishedFilter:
    """A ``sync_db`` delta edit that drops the tasks still running on the source side.

    Attributes:
        now: The source machine's clock when the delta was taken.
        held: Ids of the tasks dropped, filled in when the edit runs.
    """

    def __init__(self, now: float) -> None:
        """Judge running tasks against *now*, the source machine's clock."""
        self.now = now
        self.held: list[str] = []

    def __call__(self, delta_path: str) -> None:
        """Delete the running tasks' rows and events from the uncompressed delta at *delta_path*."""
        self.held = unfinished_tasks(delta_path, self.now)
        if not self.held:
            return
        conn = sqlite3.connect(delta_path)
        try:
            marks = ",".join("?" * len(self.held))
            for table, key in (("events", "task_id"), ("task_history", "id")):
                if table in _tables(conn):
                    conn.execute(f'DELETE FROM "{table}" WHERE "{key}" IN ({marks})', self.held)
            conn.commit()
        finally:
            conn.close()


def unfinished_tasks(delta_path: str, now: float) -> list[str]:
    """Return the ids of the tasks whose row is in a ``sync_db`` delta and that are still running.

    The rule is the module docstring's: an event younger than
    :data:`RUNNING_WINDOW`, or the start placeholder with an event
    younger than :data:`ABANDONED_AFTER`.  A task whose events alone
    are in the delta (the other side has its row) is never held back.

    Args:
        delta_path: The uncompressed delta database (``task_history`` and
            ``events`` with the source's columns, only the rows about to travel).
        now: The source machine's clock, seconds since the epoch.
    """
    conn = sqlite3.connect(f"{Path(delta_path).absolute().as_uri()}?mode=ro", uri=True)
    try:
        tables = _tables(conn)
        if "task_history" not in tables:
            return []
        newest: dict[str, float] = {}
        if "events" in tables and "timestamp" in _columns(conn, "events"):
            for task_id, stamp in conn.execute(
                'SELECT "task_id", MAX("timestamp") FROM "events" GROUP BY "task_id"'
            ):
                newest[str(task_id)] = float(stamp or 0.0)
        columns = _columns(conn, "task_history")
        selected = ", ".join(
            f'"{column}"' if column in columns else "NULL"
            for column in ("result", "timestamp", "end_ts")
        )
        rows = conn.execute(f'SELECT "id", {selected} FROM "task_history" ORDER BY "id"').fetchall()
    finally:
        conn.close()
    held: list[str] = []
    for task_id, result, started, ended in rows:
        last = max(newest.get(str(task_id), 0.0), float(started or 0.0))
        running = float(ended or 0.0) <= 0 and last > now - RUNNING_WINDOW
        placeholder = str(result or "") == UNFINISHED_RESULT and last > now - ABANDONED_AFTER
        if running or placeholder:
            held.append(str(task_id))
    return held


def _tables(conn: sqlite3.Connection) -> set[str]:
    """Return the table names of a database."""
    return {
        str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    """Return the column names of *table*."""
    return {str(row[1]) for row in conn.execute(f'PRAGMA table_info("{table}")')}


class PeerLocation(Location):
    """A peer's history database, its host and its path given apart.

    ``Location`` reads both out of one ``host:path`` text, which it
    splits at the first colon: an IPv6 address has colons of its own.
    """

    def __init__(self, host: str, path: str) -> None:
        """Name the database at *path* on *host*, the ``[user@]host`` ssh is given."""
        self.spec = f"{host}:{path}"
        self.host = host
        self.path = path


class LockedRunner(PeerRunner):
    """A peer's ``sync_db`` runner that takes a lock around merges into this machine's database."""

    def __init__(self, peer: SshPeer, lock: threading.Lock) -> None:
        """Run *peer*'s phases; local merges run under *lock*."""
        super().__init__(peer)
        self.lock = lock

    def run(
        self, location: Location, phase: str, args: list[str], inp: str | None, out: str
    ) -> None:
        """Run a phase; a merge into a local database holds the lock, other phases do not."""
        if not location.is_remote and phase == PHASE_MERGE:
            with self.lock:
                super().run(location, phase, args, inp, out)
        else:
            super().run(location, phase, args, inp, out)


class _RunStop(threading.Event):
    """The Stop of a run: set at the run's end, and once a Stop of the thread it runs on is.

    The workers see neither the Stop of the task the run was called in
    nor that of its tool call, and the thread of the run looks at them
    once per slice of its wait.  A worker that asks this event, as it
    starts and before each ssh, has their answer as of that moment.
    """

    def __init__(self) -> None:
        """Only :meth:`set` stops the run until :meth:`PeerSync.run` names its thread's Stops."""
        super().__init__()
        self.callers: list[threading.Event] = []

    def is_set(self) -> bool:
        """Whether the run was stopped; a Stop of its thread found now is passed on to waiters."""
        if not super().is_set() and any(stop.is_set() for stop in self.callers):
            self.set()
        return super().is_set()


class PeerSync:
    """One run of the sync against a set of machines.

    Attributes:
        home: This machine's KISS home (``~/.kiss``).
        home_candidates: Directory names a peer's KISS home may have under its
            ``$HOME``, in order of preference (:func:`home_probe`).
        dry_run: Report what would travel without changing any machine.
        reports: One :class:`PeerReport` per machine, in the order given.
        tolerance: Seconds within which two page stamps count as the same
            moment in every merge of the run: the spread of the clocks of
            this machine and the peers reached, known after the first wave.
    """

    def __init__(
        self,
        machines: list[Machine],
        dry_run: bool = False,
        home: Path | None = None,
        home_candidates: tuple[str, ...] = HOME_CANDIDATES,
    ) -> None:
        """Prepare a run against *machines*; ssh machines only, the rest are reported as skipped.

        Args:
            machines: Registered machines (``kiss.agents.sorcar.machines.load_machines``).
            dry_run: Roll the history merges back and only count the memory entries
                that would travel.
            home: This machine's KISS home; the configured one when None.
            home_candidates: Directory names a peer's KISS home may have, so a
                branded install syncs with stock ones and the other way round.
        """
        self.home = home or kiss_home()
        self.home_candidates = home_candidates
        self.machines = {machine.name: machine for machine in machines}
        self.remote_homes: dict[str, str] = {}
        self.daemon_ports: dict[str, int | None] = {}
        self.dry_run = dry_run
        self.lock = threading.Lock()
        self.cancel = _RunStop()
        self.control_dir = control_directory()
        self.reports: list[PeerReport] = []
        self.peers: list[tuple[SshPeer, PeerReport]] = []
        self.remote_entries: dict[str, dict[str, str]] = {}
        self.manifests: dict[str, str] = {}
        self.tolerance = 0.0
        self.script = MEMORY_DELTA_PATH.read_bytes()
        self.shipped = {memory_delta.MERGE_MODULE: MERGE_PAGES_PATH.read_bytes()}
        for machine in machines:
            report = PeerReport(machine.name, machine.ssh)
            self.reports.append(report)
            if machine.ssh:
                self.daemon_ports[machine.name] = urlsplit(machine.url).port
                peer = SshPeer(machine.name, machine.ssh, self.control_dir, cancel=self.cancel)
                self.peers.append((peer, report))
            else:
                report.error = f"not an ssh machine ({machine.url}); only ssh machines are synced"

    @property
    def local_db(self) -> Location:
        """This machine's history database."""
        return Location(str(self.home / HISTORY_DB))

    @property
    def local_memory(self) -> Path:
        """This machine's memory directory."""
        return self.home / MEMORIES_DIR

    def remote_db(self, peer: SshPeer) -> Location:
        """A peer's history database."""
        return PeerLocation(peer.login, f"{self.remote_homes[peer.name]}/{HISTORY_DB}")

    def run(self) -> list[PeerReport]:
        """Sync every machine: connect to all, pull from all of them, then push the union to all.

        The Stop of the calling thread's task, or of the tool call it is
        in, stops the run (:attr:`cancel`).  Both are looked up here, on
        the thread they belong to: the workers cannot see them, and ask
        :attr:`cancel` instead.

        Returns:
            The per-machine reports; a machine that failed carries the error
            and whatever was done before it, one a stopped run did not
            finish says so.

        Raises:
            ToolCallInterrupted: When the tool call the run is in was stopped.
        """
        self.cancel.callers = [
            event
            for event in (
                stop_signal.get_thread_stop_event(),
                tool_interrupt.current_tool_interrupt_event(),
            )
            if event is not None
        ]
        pool = ThreadPoolExecutor(max_workers=max(1, len(self.peers)))
        try:
            self._wave(pool, self.connect)
            skews = [0.0] + [report.skew for _, report in self.peers if not report.error]
            self.tolerance = round(max(skews) - min(skews), 3)
            self._wave(pool, self.pull)
            self._wave(pool, self.push)
        finally:
            # The run is over, however it ended: nothing of it starts from
            # here on, and a worker a Stop left behind is not waited for.
            # Joined, as ``with`` joins it, a worker that could not be
            # ended kept this thread in a wait no Stop reaches.
            self.cancel.set()
            pool.shutdown(wait=False, cancel_futures=True)
            # All at once: a master that does not answer keeps its close
            # waiting for CLOSE_SECONDS, which one after another added up.
            with ThreadPoolExecutor(max_workers=max(1, len(self.peers))) as closing:
                list(closing.map(SshPeer.close, [peer for peer, _ in self.peers]))
            shutil.rmtree(self.control_dir, ignore_errors=True)
        return self.reports

    def _wave(self, pool: ThreadPoolExecutor, wave: Any) -> None:
        """Run *wave* for every peer not yet failed, all at once, to the last one's end or a Stop.

        The wait is taken in slices, between which a Stop is seen and an
        exception injected into this thread is raised.  Each submit and
        each slice is held against that injection: raised inside the
        pool's or a future's lock, it left the lock held and a worker
        blocked on it for good.

        A Stop keeps the workers of the wave that have not started from
        starting anything (:meth:`_guarded`), whether it was pressed
        before the wave or while its workers were handed out: the peers
        are reported as stopped.  So is a peer whose worker a Stop left
        running.  Each worker fills in a copy of its peer's report,
        taken over once the worker has ended: one left running changes
        nothing in the reports the run has returned by then.

        Raises:
            ToolCallInterrupted: When the tool call the run is in was stopped.
        """
        started = [(peer, report) for peer, report in self.peers if not report.error]
        drafts = [copy.deepcopy(report) for _, report in started]
        futures = [
            tool_interrupt.call_without_injection(pool.submit, self._guarded, wave, peer, draft)
            for (peer, _), draft in zip(started, drafts, strict=True)
        ]
        while not tool_interrupt.call_without_injection(self._ended, futures):
            pass
        for future, (peer, report), draft in zip(futures, started, drafts, strict=True):
            if future.done():
                future.result()
                vars(report).update(vars(draft))
            else:
                report.error = f"{peer.name} ({peer.ssh}): stopped"
        # Closing the call before the raise keeps the forced interrupt out
        # of the cleanup the raise unwinds through.
        tool_interrupt.raise_if_interrupted()

    def _ended(self, futures: list[Future[None]]) -> bool:
        """Wait for a wave's *futures*, one slice of the wait; whether the wave is over.

        The slice is :data:`POLL_SECONDS`, and the wave is over once all
        are done, unless a Stop was asked for by now (:attr:`cancel`).
        That kills the ssh commands the workers wait for, and the slice
        is then the time those workers need to end with them: their own
        slice of the wait, the kill and the reap.
        A worker still running after it merges into this machine's
        stores, which nothing ends: the wave is over without it.
        """
        if self.cancel.is_set():
            wait(futures, timeout=POLL_SECONDS + REAP_SECONDS)
            return True
        return not wait(futures, timeout=POLL_SECONDS).not_done

    def _guarded(self, wave: Any, peer: SshPeer, report: PeerReport) -> None:
        """Run one wave for one peer, recording its time and any failure in the report.

        Nothing of the wave starts once the run was stopped.
        """
        started = time.monotonic()
        try:
            if self.cancel.is_set():
                raise PeerError(f"{peer.name} ({peer.ssh}): stopped")
            wave(peer, report)
        except (PeerError, SyncError, OSError, ValueError) as exc:
            report.error = str(exc)
        finally:
            report.seconds = round(report.seconds + time.monotonic() - started, 2)

    def connect(self, peer: SshPeer, report: PeerReport) -> None:
        """Wave one for one peer: connect, find its KISS home, read its clock and memory prints.

        Only a development install goes on from the home probe: a peer
        whose answer does not say that its home holds
        :data:`~kiss.core.config.DEV_INSTALL_MARK` is a customer's machine,
        or one the check could not be made on, and no further command is
        sent to it in this run.

        Raises:
            PeerError: When the peer cannot be reached, the probe's answer
                is not the name of a directory under its ``$HOME`` (alone,
                or followed by the mark), or the peer is not a development
                install.
        """
        peer.open()
        probe_home = home_probe(self.daemon_ports[peer.name], self.home_candidates)
        answer = peer.run(probe_home).decode("utf-8").strip()
        name, _, mark = answer.partition("\n")
        if name in ("", ".", "..") or "/" in name or mark not in ("", DEV_INSTALL_MARK):
            raise PeerError(f"{peer.name} ({peer.ssh}): unexpected KISS home {answer!r}")
        if not mark:
            raise PeerError(
                f"{peer.name} ({peer.ssh}): skipped, not a development install (its KISS home "
                f"~/{name} has no {DEV_INSTALL_MARK} file, which `./install.sh --dev` writes); "
                "a customer install never syncs its history and memory"
            )
        report.home = self.remote_homes[peer.name] = f"~/{name}"
        # The CHATS panel names the rows pulled from the peer by this host
        # name (machines.label_synced_rows), even before its daemon answers.
        probe_host = f"{shlex.quote(peer.python)} -c {shlex.quote(HOST_PROBE)}"
        host = peer.run(probe_host).decode("utf-8").strip().split(".")[0]
        note_host(self.machines[peer.name], host)
        before = time.time()
        probe = json.loads(peer.run(self.memory_command(peer, "probe")).decode("utf-8"))
        report.skew = round(float(probe["now"]) - (before + time.time()) / 2, 3)
        self.remote_entries[peer.name] = probe["entries"]

    def pull(self, peer: SshPeer, report: PeerReport) -> None:
        """Wave two for one peer: pull its history and pages into this machine.

        The peer's history manifest, which the push wave needs, is taken
        now, alongside the pull: both are reads on the peer and ride the
        same connection, so the wave costs the longer of the two instead
        of their sum.

        The pages pulled are the ones that differ from this machine's and
        the ones another peer holds in another version: of two equal
        copies the peer's may be the later written, which decides against
        that third version (``merge_memory_pages.merge`` keeps the later
        time), whichever peer is merged first.

        Raises:
            PeerError: When a command on the peer failed, or the run was
                stopped: also while this merge waited for another's end.
        """
        theirs = self.remote_entries[peer.name]
        held = UnfinishedFilter(time.time() + report.skew)
        with ThreadPoolExecutor(max_workers=1) as side:
            listing = side.submit(self.remote_manifest, peer)
            report.pulled = self.history(
                self.remote_db(peer), self.local_db, LockedRunner(peer, self.lock), held
            )
        listing.result()
        report.held_back_there = held.held
        mine = memory_delta.fingerprints(self.local_memory)
        others = [found for name, found in list(self.remote_entries.items()) if name != peer.name]
        wanted = sorted(
            memory_delta.differing(mine, theirs) & theirs.keys()
            | memory_delta.contested(theirs, others)
        )
        report.memory_pulled = {"entries": len(wanted)}
        if not wanted or self.dry_run:
            return
        stream = peer.run(self.memory_command(peer, "pack"), json.dumps(wanted).encode("utf-8"))
        with self.lock:
            if self.cancel.is_set():  # as a history merge that waited here (LockedRunner)
                raise PeerError(f"{peer.name} ({peer.ssh}): stopped")
            merged = memory_delta.unpack_and_merge(
                io.BytesIO(stream), self.local_memory, self.tolerance
            )
        report.memory_pulled.update(merged)
        report.conflicts += merged["conflicts"]

    def push(self, peer: SshPeer, report: PeerReport) -> None:
        """Wave three for one peer: push this machine's history and the pages the peer lacks."""
        held = UnfinishedFilter(time.time())
        report.pushed = self.history(
            self.local_db,
            self.remote_db(peer),
            peer.runner(),
            held,
            target_manifest=self.manifests.get(peer.name),
        )
        report.held_back_here = held.held
        theirs = self.remote_entries[peer.name]
        mine = memory_delta.fingerprints(self.local_memory)
        wanted = sorted(memory_delta.differing(mine, theirs) & mine.keys())
        report.memory_pushed = {"entries": len(wanted)}
        if not wanted or self.dry_run:
            return
        stream = io.BytesIO()
        memory_delta.pack(self.local_memory, wanted, stream)
        merged = json.loads(
            peer.run(
                self.memory_command(peer, "merge", str(self.tolerance)), stream.getvalue()
            ).decode("utf-8")
        )
        report.memory_pushed.update(merged)
        report.conflicts += [name for name in merged["conflicts"] if name not in report.conflicts]

    def remote_manifest(self, peer: SshPeer) -> None:
        """Take the peer's history manifest for the push wave; a peer without a database has none.

        Args:
            peer: The machine, connected.
        """
        path = self.control_dir / f"{peer.socket.name}.manifest.gz"
        try:
            peer.runner().run(self.remote_db(peer), PHASE_MANIFEST, [], None, str(path))
        except SyncError as exc:
            if "database not found" not in str(exc):
                raise
            return
        self.manifests[peer.name] = str(path)

    def history(
        self,
        source: Location,
        target: Location,
        runner: Runner,
        held: UnfinishedFilter,
        target_manifest: str | None = None,
    ) -> dict[str, Any]:
        """Copy the history rows *target* lacks from *source*, *held* dropping the running tasks.

        A machine that has never run a task has no database; the history
        is then skipped (the memory still syncs) and the statistics say so.

        Args:
            source: Database rows are read from.
            target: Database rows are written to.
            runner: Runs the phases, over the peer's connection.
            held: Drops the running tasks from the delta and records them.
            target_manifest: A manifest of *target* taken earlier, if any.

        Returns:
            The ``sync_db`` statistics, or ``{"skipped": reason}``.
        """
        try:
            return sync_db.synchronize(
                source,
                target,
                runner,
                dry_run=self.dry_run,
                delta_edits=[held],
                target_manifest=target_manifest,
            )
        except SyncError as exc:
            if "database not found" not in str(exc):
                raise
            return {"skipped": str(exc)}

    def memory_command(self, peer: SshPeer, mode: str, *args: str) -> str:
        """The remote command running :mod:`memory_delta` in *mode* on the peer's memory."""
        return peer.python_command(
            self.script,
            self.shipped,
            [mode, f"{self.remote_homes[peer.name]}/{MEMORIES_DIR}", *args],
        )


def home_probe(port: int | None, candidates: tuple[str, ...]) -> str:
    """Return a remote command printing the name of the machine's KISS home under ``$HOME``.

    A second line, :data:`~kiss.core.config.DEV_INSTALL_MARK`, follows
    the name when that home holds the file of that name, which makes the
    machine a development install; a home without the file, or one that
    does not exist, gets the name alone.

    A stock install keeps its state in ``~/.kiss`` and a branded one in
    the directory its brand names (``home_dir`` of ``brand.json``), and
    one machine may run several daemons, each with its own home, so the
    home is not known in advance.  The home is the one of the daemon the
    machine was registered with: the directory whose endpoint file names
    the daemon's *port*, looked for in *candidates* first and then in
    every other ``~/.*``.  When that daemon is not running (a stopped
    daemon removes its endpoint file) or the port is unknown, the first
    candidate holding a ``history.db`` wins; failing that, the first
    that exists (a machine that has never run a task); failing that,
    the first.  A directory with a history database beats one without
    because syncs made before the home was probed may have left a stray
    memory under this install's brand name on a stock machine.

    Args:
        port: The port of the daemon the machine was registered with, or None.
        candidates: Directory names under the peer's ``$HOME``, in order of preference.
    """
    names = " ".join(shlex.quote(name) for name in candidates)
    homes = " ".join(f'"$HOME"/{shlex.quote(name)}' for name in candidates)
    mark = shlex.quote(DEV_INSTALL_MARK)
    # found NAME: print the answer and end, for whichever rule finds the home first.
    found = f'found() {{ echo "$1"; [ -f "$HOME/$1"/{mark} ] && echo {mark}; exit 0; }}; '
    script = (
        f'for d in {homes} "$HOME"/.*; do case "$d" in */.|*/..) continue;; esac; '
        f'grep -qs ":{port}/" "$d/{LOCAL_ENDPOINT_FILE}" && found "$(basename "$d")"; done; '
        if port
        else ""
    ) + (
        f'for d in {names}; do [ -f "$HOME/$d/{HISTORY_DB}" ] && found "$d"; done; '
        f'for d in {names}; do [ -d "$HOME/$d" ] && found "$d"; done; '
        f"found {shlex.quote(candidates[0])}"
    )
    return f"sh -c {shlex.quote(found + script)}"

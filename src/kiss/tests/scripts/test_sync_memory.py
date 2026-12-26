# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for ``scripts/sync-memory.sh`` and ``merge_memory_pages.py``.

``./rsorcar`` (step 4c) syncs the agent's persistent memory -- the flat
directory of Markdown pages under ``~/.kiss/memories`` -- with the machine it
deploys to, in both directions, so the agent on either side remembers what the
agent on the other learned.

These tests run the real script against a sandbox "remote": a private ``sshd``
on the loopback whose sessions have another directory as ``HOME``, reached by
the real ``ssh`` client (the ``box`` fixture), so the remote half runs as in a
deploy: in a login of its own, through the remote shell, with the system's
``python3``.  The pages are real memory pages (written and read back through
:class:`MemoryDir`) and the vector index is the real one.

No server can be made to cut a tar stream, refuse a file it may write, answer
nonsense or run on another clock.  The four tests of those faults put a bash
stand-in for ``ssh`` on ``PATH`` instead (three of them :data:`FAKE_SSH`, which
runs the remote half locally), and each says what its stand-in changes.
"""

from __future__ import annotations

import errno
import json
import math
import os
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import pytest

from kiss.core.file_lock import exclusive_file_lock
from kiss.core.memoryfield.index import VectorIndex, hashed_embedding
from kiss.core.memoryfield.pages import MemoryDir
from kiss.core.processes import exited_unreaped
from kiss.scripts import merge_memory_pages
from kiss.tests.conftest import is_root, posix_only, source_pinned_env
from kiss.tests.scripts.ssh_stand_in import (
    FAKE_SSH,
    NO_LISTENER,
    REAL_SSH,
    dial,
    install_program,
    log_in_to,
)
from kiss.tests.ssh_server import SSHD, SshServer, start_sshd

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts" / "sync-memory.sh"
MERGE = ROOT / "src" / "kiss" / "scripts" / "merge_memory_pages.py"

pytestmark = posix_only("drives the bash sync-memory.sh against a POSIX login")


def page_text(body: str, updated: str, title: str = "t") -> str:
    """A page as MemoryDir writes it, with a chosen ``updated`` stamp."""
    return (
        f"---\ntitle: '{title}'\nuuid: 00000000-0000-0000-0000-000000000000\n"
        f"summary: s\ncreated: '2026-09-01T00:00:00Z'\nupdated: '{updated}'\n---\n{body}\n"
    )


class Sandbox:
    """The homes of two machines and the ``ssh`` on ``PATH`` that leads from one to the other."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.local_home = tmp / "home"
        self.remote_home = tmp / "rhome"
        self.local_mem = self.local_home / ".kiss" / "memories"
        self.remote_mem = self.remote_home / ".kiss" / "memories"
        self.bindir = tmp / "bin"
        self.target = "me@fakehost"
        for directory in (self.local_home / ".kiss", self.remote_home / ".kiss", self.bindir):
            directory.mkdir(parents=True)

    def install(self, name: str, text: str) -> None:
        """Put an executable program named *name* on the sandbox PATH."""
        install_program(self.bindir, name, text)

    def run(self, script: Path = SCRIPT) -> subprocess.CompletedProcess[str]:
        """Run the real sync-memory.sh (or the copy *script*) against the sandbox remote."""
        sync = self.start(script)
        try:
            stdout, stderr = sync.communicate(timeout=300)
        finally:
            stop([sync])
        return subprocess.CompletedProcess(sync.args, sync.returncode, stdout, stderr)

    def start(self, script: Path = SCRIPT) -> subprocess.Popen[str]:
        """Start sync-memory.sh against the sandbox remote, in a session of its own (:func:`stop`).

        Args:
            script: The script to run: the real one, or a copy in another checkout.
        """
        env = dict(os.environ)
        env.update(
            {
                "HOME": str(self.local_home),
                "REMOTE_HOME": str(self.remote_home),
                "PATH": f"{self.bindir}:{env['PATH']}",
                # The sandbox's memory, not the developer's own.
                "KISS_HOME": str(self.local_home / ".kiss"),
            }
        )
        return subprocess.Popen(
            ["bash", str(script), self.target],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )


def wait_until(ready: Callable[[], object], running: list[subprocess.Popen[str]]) -> None:
    """Poll until *ready* holds; fail when one of *running* ends first, or after a minute.

    A minute is as long as a merge itself waits for a lock: a child that is
    alive and has not got as far as *ready* by then is stalled.
    """
    deadline = time.monotonic() + 60
    while not ready():
        for process in running:
            if exited_unreaped(process):
                # Before communicate reaps the leader: then its session goes unsignalled.
                kill_sessions(running)
                try:
                    output = process.communicate(timeout=30)
                finally:
                    stop(running)
                pytest.fail(f"{process.args!r} ended first: {output}")
        if time.monotonic() >= deadline:
            stop(running)
            pytest.fail(f"{ready} did not hold within a minute")
        time.sleep(0.01)


def stop(processes: list[subprocess.Popen[str]]) -> None:
    """Kill every one of *processes* not reaped yet with the session it leads, then reap them.

    A leader that has exited is killed with its session as well: what it
    started may still run, and until it is reaped its pid is no stranger's.
    Every kill, reap and pipe close is attempted before the first error is raised.
    """
    errors = kill_sessions(processes)
    for process in processes:
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired as error:
            errors.append(error)
        for pipe in (process.stdout, process.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError as error:
                    errors.append(error)
    if errors:
        raise errors[0]


def kill_sessions(processes: list[subprocess.Popen[str]]) -> list[Exception]:
    """``SIGKILL`` the session of every one of *processes* not reaped yet; return the errors."""
    errors: list[Exception] = []
    for process in processes:
        if process.returncode is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError as error:
                errors.append(error)
    return errors


def test_wait_until_kills_what_a_leader_that_ended_first_left_running(tmp_path: Path) -> None:
    """The session of a leader that ended first is killed before its output is read."""
    marker = tmp_path / "marker"
    leader = subprocess.Popen(
        ["bash", "-c", f"(sleep 0.5; touch {shlex.quote(str(marker))}) >/dev/null 2>&1 &"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    with pytest.raises(pytest.fail.Exception, match="ended first"):
        wait_until(bool, [leader])
    time.sleep(1)
    assert not marker.exists()


@pytest.fixture
def bare(tmp_path: Path) -> Sandbox:
    """A fresh pair of machines with no ``ssh`` between them: the test installs the one it needs."""
    return Sandbox(tmp_path)


@pytest.fixture
def server(bare: Sandbox) -> Iterator[SshServer]:
    """An ``sshd`` of the test's own whose sessions have the remote home of *bare* as ``HOME``."""
    if not (SSHD and REAL_SSH):
        pytest.skip("no sshd or ssh here")
    sshd = start_sshd(bare.tmp / "sshd", None, home=bare.remote_home)
    try:
        yield sshd
    finally:
        sshd.stop()


@pytest.fixture
def box(bare: Sandbox, server: SshServer) -> Sandbox:
    """A fresh pair of machines per test, the remote one reached by the real ``ssh`` and *server*.

    A login is checked before anything is synced there (:func:`log_in_to`): it
    lands in the sandbox's remote home, not in this user's.
    """
    bare.target = log_in_to(bare.bindir, server, bare.remote_home)
    return bare


def epoch(stamp: str) -> int:
    """Seconds since the epoch of an ``updated`` stamp."""
    return int(datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp())


def write(directory: Path, name: str, body: str, updated: str) -> None:
    """Create a page file directly, as another agent would have left it.

    The file's modification time is the stamp, as it is (to the second) for a
    page the agent writes.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.md"
    path.write_text(page_text(body, updated))
    os.utime(path, (epoch(updated), epoch(updated)))


def tombstone(directory: Path, name: str, deleted: str) -> Path:
    """Leave the tombstone ``MemoryDir.delete`` leaves, with a chosen deletion time."""
    (directory / ".tombstones").mkdir(parents=True, exist_ok=True)
    path = directory / ".tombstones" / name
    path.write_text(deleted + "\n")
    return path


def test_pages_from_both_machines_end_up_on_both(box: Sandbox) -> None:
    """A page that exists on one machine exists on both afterwards, unchanged."""
    MemoryDir(box.local_mem).write("laptop-lesson", "learned on the laptop", summary="a")
    MemoryDir(box.remote_mem).write("server-lesson", "learned on the server", summary="b")
    result = box.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert MemoryDir(box.local_mem).page_names() == ["laptop-lesson", "server-lesson"]
    assert MemoryDir(box.remote_mem).page_names() == ["laptop-lesson", "server-lesson"]
    assert MemoryDir(box.local_mem).read("server-lesson").body.strip() == "learned on the server"
    assert MemoryDir(box.remote_mem).read("laptop-lesson").body.strip() == "learned on the laptop"
    assert "This machine's memory: added 1 updated 0 kept 0 conflicts 0 removed 0" in result.stdout
    assert f"{box.target}'s memory: added 1 updated 0 kept 1 conflicts 0 removed 0" in result.stdout
    assert f"Merged the memories here and on {box.target} both ways." in result.stdout


def test_the_newer_copy_of_a_page_wins_in_either_direction(box: Sandbox) -> None:
    """Of a page both have, the copy with the later ``updated`` replaces the other."""
    write(box.local_mem, "newer-here", "laptop v2", "2026-09-20T10:00:00Z")
    write(box.remote_mem, "newer-here", "server v1", "2026-09-19T10:00:00Z")
    write(box.local_mem, "newer-there", "laptop v1", "2026-09-19T10:00:00Z")
    write(box.remote_mem, "newer-there", "server v2", "2026-09-20T10:00:00Z")
    result = box.run()
    assert result.returncode == 0, result.stdout + result.stderr
    for mem in (box.local_mem, box.remote_mem):
        assert MemoryDir(mem).read("newer-here").body.strip() == "laptop v2"
        assert MemoryDir(mem).read("newer-there").body.strip() == "server v2"
    assert "This machine's memory: added 0 updated 1 kept 1 conflicts 0 removed 0" in result.stdout
    assert f"{box.target}'s memory: added 0 updated 1 kept 1 conflicts 0 removed 0" in result.stdout


def test_a_page_changed_on_both_in_the_same_second_is_a_named_conflict(box: Sandbox) -> None:
    """Same stamp, different content: each machine keeps its own and the page is named."""
    write(box.local_mem, "clash", "laptop view", "2026-09-20T10:00:00Z")
    write(box.remote_mem, "clash", "server view", "2026-09-20T10:00:00Z")
    result = box.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert MemoryDir(box.local_mem).read("clash").body.strip() == "laptop view"
    assert MemoryDir(box.remote_mem).read("clash").body.strip() == "server view"
    assert "both machines changed (or one deleted) clash in the same second" in result.stdout
    assert "1 page(s) conflicted (named above)" in result.stdout
    assert "Merged the memories here" not in result.stdout


def test_domain_memories_travel_with_the_general_memory(box: Sandbox) -> None:
    """Pages of a nested domain memory (``<memory>/kiss/``) sync like general pages."""
    MemoryDir(box.local_mem / "kiss").write("laptop-repo-fact", "from the laptop", summary="a")
    MemoryDir(box.remote_mem / "kiss").write("server-repo-fact", "from the server", summary="b")
    MemoryDir(box.local_mem).write("general-fact", "general", summary="c")
    write(box.local_mem / "kiss", "clash", "laptop view", "2026-09-20T10:00:00Z")
    write(box.remote_mem / "kiss", "clash", "server view", "2026-09-20T10:00:00Z")
    result = box.run()
    assert result.returncode == 0, result.stdout + result.stderr
    for mem in (box.local_mem, box.remote_mem):
        assert MemoryDir(mem / "kiss").page_names() == [
            "clash",
            "laptop-repo-fact",
            "server-repo-fact",
        ]
        assert MemoryDir(mem).page_names() == ["general-fact"]
    assert MemoryDir(box.remote_mem / "kiss").read("clash").body.strip() == "server view"
    assert "This machine's memory: added 1 updated 0 kept 0 conflicts 1 removed 0" in result.stdout
    assert f"{box.target}'s memory: added 2 updated 0 kept 1 conflicts 1 removed 0" in result.stdout
    assert "both machines changed (or one deleted) kiss/clash in the same second" in result.stdout


def test_a_second_sync_changes_nothing(box: Sandbox) -> None:
    """Once in sync, a sync copies nothing and rewrites no file."""
    MemoryDir(box.local_mem).write("a", "aa")
    MemoryDir(box.remote_mem).write("b", "bb")
    assert box.run().returncode == 0
    sides = (box.local_mem, box.remote_mem)
    before = [{p.name: p.stat().st_mtime_ns for p in side.iterdir()} for side in sides]
    result = box.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "This machine's memory: added 0 updated 0 kept 2 conflicts 0 removed 0" in result.stdout
    assert f"{box.target}'s memory: added 0 updated 0 kept 2 conflicts 0 removed 0" in result.stdout
    assert [{p.name: p.stat().st_mtime_ns for p in side.iterdir()} for side in sides] == before


def test_the_index_does_not_travel_and_rebuilds_from_the_synced_pages(box: Sandbox) -> None:
    """The ``*.sqlite3`` cache stays where it is; the receiving index picks up the new page."""
    local = MemoryDir(box.local_mem)
    local.write("only-here", "a fact about carbon fibre woks")
    local_index = VectorIndex(local, embed=hashed_embedding)
    local_index.sync()
    remote = MemoryDir(box.remote_mem)
    remote.write("only-there", "a fact about the cron agent")
    remote_index = VectorIndex(remote, embed=hashed_embedding)
    remote_index.sync()
    indexes = [(index, index.path.read_bytes()) for index in (local_index, remote_index)]
    result = box.run()
    assert result.returncode == 0, result.stdout + result.stderr
    # No index file arrived beside the pages, and neither index was rewritten.
    for index, data in indexes:
        files = sorted(p.name for p in index.path.parent.iterdir() if p.suffix == ".sqlite3")
        assert files == [index.path.name] and index.path.read_bytes() == data
    assert "incoming" not in {p.name for p in box.local_mem.iterdir()}
    # The next agent to open either memory embeds what arrived.
    assert remote_index.sync().added == 1
    assert local_index.sync().added == 1
    assert [hit.name for hit in remote_index.search("carbon fibre woks", k=1)] == ["only-here"]


def test_a_remote_without_a_memory_gets_this_machines(box: Sandbox) -> None:
    """First deploy: nothing to bring back, everything here goes there."""
    MemoryDir(box.local_mem).write("a", "aa")
    result = box.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"No memory on {box.target} yet" in result.stdout
    assert MemoryDir(box.remote_mem).page_names() == ["a"]


def test_a_machine_without_a_memory_receives_the_remotes(box: Sandbox) -> None:
    """A fresh laptop gets the server's pages, and has nothing to send."""
    MemoryDir(box.remote_mem).write("b", "bb")
    result = box.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert MemoryDir(box.local_mem).page_names() == ["b"]
    # Pass 2 now sends the page that just arrived, and the remote keeps its own.
    assert f"{box.target}'s memory: added 0 updated 0 kept 1 conflicts 0 removed 0" in result.stdout


def test_neither_machine_having_a_memory_is_not_an_error(box: Sandbox) -> None:
    """Two machines that never wrote a page have nothing to sync."""
    result = box.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"No memory on {box.target} yet" in result.stdout
    assert "No memory on this machine" in result.stdout
    assert not box.local_mem.exists() and not box.remote_mem.exists()


@pytest.mark.parametrize(
    ("here", "there"),
    [("elsewhere-local", "elsewhere-remote"), ("the laptop's memory", "the server's memory")],
)
def test_the_configured_memory_dir_is_honoured_on_both_sides(
    box: Sandbox, here: str, there: str
) -> None:
    """``memory_dir`` in config.json names the directory on each machine.

    A name holding a space and an apostrophe is quoted for the remote shell.
    """
    local_dir = box.tmp / here
    remote_dir = box.tmp / there
    (box.local_home / ".kiss" / "config.json").write_text(
        json.dumps({"memory_dir": str(local_dir)})
    )
    (box.remote_home / ".kiss" / "config.json").write_text(
        json.dumps({"memory_dir": str(remote_dir)})
    )
    MemoryDir(local_dir).write("a", "aa")
    MemoryDir(remote_dir).write("b", "bb")
    result = box.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert MemoryDir(local_dir).page_names() == ["a", "b"]
    assert MemoryDir(remote_dir).page_names() == ["a", "b"]
    assert not box.local_mem.exists() and not box.remote_mem.exists()


@pytest.mark.skipif(not REAL_SSH, reason="no ssh client here")
def test_an_unreachable_remote_is_not_reported_as_synced(bare: Sandbox) -> None:
    """A connection that nobody takes fails the run and leaves this machine's pages alone.

    The port is bound and never listened on: no connection to it is taken
    (:data:`NO_LISTENER` is what the client says of it), and no other
    process can open it meanwhile.
    """
    MemoryDir(bare.local_mem).write("a", "aa")
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        bare.target = dial(bare.bindir, closed.getsockname()[1])
        result = bare.run()
    assert result.returncode == 1
    assert NO_LISTENER in result.stderr
    assert "Could not ask 127.0.0.1 where it keeps its memory" in result.stderr
    assert MemoryDir(bare.local_mem).page_names() == ["a"]


@pytest.mark.skipif(not REAL_SSH, reason="no ssh client here")
def test_a_host_that_never_answers_fails_the_run_instead_of_hanging_it(bare: Sandbox) -> None:
    """A host that accepts the connection and then says nothing is given up on.

    The listening socket is never accepted from: the kernel completes the
    connection and the real ssh client waits for a banner that never comes.
    Without a ConnectTimeout it waited forever, and ``./rsorcar`` with it.
    """
    with socket.create_server(("127.0.0.1", 0)) as silent:
        bare.target = dial(bare.bindir, silent.getsockname()[1])
        sync = bare.start()
        try:
            _, stderr = sync.communicate(timeout=60)
        finally:
            stop([sync])
    assert sync.returncode == 1
    assert "Could not ask 127.0.0.1 where it keeps its memory" in stderr


def test_a_login_that_asks_a_question_fails_instead_of_waiting(
    box: Sandbox, server: SshServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ssh asking to trust an unknown host key gets no answer: the run fails at once.

    ``SSH_ASKPASS_REQUIRE=force`` makes the client put the question to an
    askpass program, which here never answers (as nobody at an unattended
    run would); without BatchMode the sync waited on it forever.
    """
    asked = box.tmp / "asked"
    askpass = box.tmp / "askpass"
    askpass.write_text(f"#!/bin/bash\ntouch {shlex.quote(str(asked))}\nexec sleep 600\n")
    askpass.chmod(0o755)
    monkeypatch.setenv("SSH_ASKPASS", str(askpass))
    monkeypatch.setenv("SSH_ASKPASS_REQUIRE", "force")
    box.install(
        "ssh",
        f"#!/bin/bash\nexec {shlex.quote(REAL_SSH)} -F {shlex.quote(str(server.config))}"
        f" -p {server.port} -o StrictHostKeyChecking=ask"
        ' -o UserKnownHostsFile=/dev/null "$@"\n',
    )
    sync = box.start()
    try:
        _, stderr = sync.communicate(timeout=60)
    finally:
        stop([sync])
    assert sync.returncode == 1
    assert "Could not ask" in stderr
    assert not asked.exists()


def test_a_memory_dir_holding_a_line_break_is_refused(bare: Sandbox) -> None:
    """Only the first line of such a path was read: the sync ran on another directory."""
    meant = bare.tmp / "memories\nfiles"
    MemoryDir(meant).write("intended", "the configured memory")
    MemoryDir(bare.tmp / "memories").write("unrelated", "some other directory")
    (bare.local_home / ".kiss" / "config.json").write_text(json.dumps({"memory_dir": str(meant)}))
    result = bare.run()
    assert result.returncode == 1
    assert "holds a line break" in result.stderr
    assert "Could not tell where this machine keeps its memory" in result.stderr
    assert not bare.remote_mem.exists()


@pytest.mark.skipif(is_root(), reason="root reads a page of mode 000")
def test_a_page_that_cannot_be_read_here_sends_nothing(box: Sandbox) -> None:
    """tar still ends its archive well after a page it could not read; that part is not merged."""
    MemoryDir(box.local_mem).write("new", "would have been sent")
    MemoryDir(box.remote_mem).write("b", "bb")
    unreadable = box.local_mem / "secret.md"
    unreadable.write_text(page_text("cannot be read", "2026-09-20T10:00:00Z"))
    unreadable.chmod(0)
    result = box.run()
    assert result.returncode == 1
    assert f"Could not send this machine's pages to {box.target}" in result.stdout
    assert MemoryDir(box.remote_mem).page_names() == ["b"]
    assert not list((box.remote_home / ".kiss").glob("memories.incoming*"))


def test_a_conflict_that_arises_between_the_passes_is_named(box: Sandbox) -> None:
    """A remote write after pass 1 that clashes with this machine's page is no equality.

    The remote writes ``clash`` and a new page ``fresh`` once pass 2 has sent
    it this machine's pages; its merge waits meanwhile for the memory's lock,
    held here as by the agent that writes them.  Only pass 2's merge sees the
    conflict, and ``fresh`` waits on the remote for the next sync.
    """
    write(box.local_mem, "clash", "laptop view", "2026-09-20T10:00:00Z")
    with ExitStack() as owner:
        with exclusive_file_lock(Path(f"{box.remote_mem}.lock"), timeout=5.0):
            sync = box.start()
            owner.callback(stop, [sync])
            wait_until(partial(staged, box.remote_home / ".kiss", "clash.md"), [sync])
            write(box.remote_mem, "clash", "server view", "2026-09-20T10:00:00Z")
            write(box.remote_mem, "fresh", "written meanwhile", "2026-09-20T10:05:00Z")
        stdout, stderr = sync.communicate(timeout=120)
    assert sync.returncode == 0, stdout + stderr
    assert f"{box.target}'s memory: added 0 updated 0 kept 0 conflicts 1 removed 0" in stdout
    assert "both machines changed (or one deleted) clash in the same second" in stdout
    assert "Both passes ran; 1 page(s) conflicted (named above) and were left as they are." \
        in stdout
    assert "Merged the memories here" not in stdout
    assert MemoryDir(box.local_mem).page_names() == ["clash"]
    assert MemoryDir(box.remote_mem).page_names() == ["clash", "fresh"]


def opened_for_writing(pipe: Path, writers: list[int]) -> bool:
    """Open the named *pipe* for writing into *writers* without waiting.

    Returns:
        False while no process has the pipe open for reading.
    """
    try:
        writers.append(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
    except OSError as error:
        if error.errno != errno.ENXIO:
            raise
        return False
    return True


def test_a_connection_lost_after_the_first_probe_is_reported(
    box: Sandbox, server: SshServer
) -> None:
    """A server gone once the memory directory is known makes the run incomplete, not silent.

    The remote's ``config.json`` is a named pipe: the opening probe waits in
    its login to read it until the server has been stopped here, and answers
    then.  Every later login is refused, and ssh exits 255.
    """
    MemoryDir(box.local_mem).write("a", "aa")
    MemoryDir(box.remote_mem).write("b", "bb")
    config = box.remote_home / ".kiss" / "config.json"
    os.mkfifo(config)
    writers: list[int] = []
    with ExitStack() as owner:
        sync = box.start()
        owner.callback(stop, [sync])
        wait_until(partial(opened_for_writing, config, writers), [sync])
        with os.fdopen(writers[0], "w") as answer:
            server.stop()
            answer.write("{}")
        stdout, stderr = sync.communicate(timeout=120)
    assert sync.returncode == 1
    assert f"Could not look for {box.target}'s memory (ssh exited 255)" in stdout
    assert "not in sync yet" in stderr
    assert MemoryDir(box.local_mem).page_names() == ["a"]
    assert MemoryDir(box.remote_mem).page_names() == ["b"]


def test_a_transfer_that_breaks_leaves_both_memories_as_they_were(bare: Sandbox) -> None:
    """A tar stream cut short is an incomplete pass; the merge never sees half a page.

    No real server breaks a stream at a chosen point: in the stand-in, the
    remote's ``tar`` fails before it writes a page and after it has read them all.
    """
    MemoryDir(bare.local_mem).write("a", "aa")
    MemoryDir(bare.remote_mem).write("b", "bb")
    bare.install(
        "ssh",
        FAKE_SSH.replace(
            'exec bash -c "$*"',
            'case "$*" in *"tar -cf -"*) exit 1 ;; *"tar -xf -"*) cat >/dev/null; exit 1 ;; esac\n'
            'exec bash -c "$*"',
        ),
    )
    result = bare.run()
    assert result.returncode == 1
    assert f"Could not fetch the memory pages from {bare.target}" in result.stdout
    assert f"Could not send this machine's pages to {bare.target}" in result.stdout
    assert MemoryDir(bare.local_mem).page_names() == ["a"]
    assert MemoryDir(bare.remote_mem).page_names() == ["b"]
    assert not list((bare.remote_home / ".kiss").glob("memories.incoming*"))


def test_the_helper_that_cannot_be_copied_stops_the_push(bare: Sandbox) -> None:
    """Without merge_memory_pages.py on the remote, nothing is sent there.

    A real remote made the directory the script goes into a moment before and
    never refuses the file: in the stand-in, that one command fails.
    """
    MemoryDir(bare.local_mem).write("a", "aa")
    bare.install(
        "ssh",
        FAKE_SSH.replace(
            'exec bash -c "$*"', 'case "$*" in *"cat > "*) exit 1 ;; esac\nexec bash -c "$*"'
        ),
    )
    result = bare.run()
    assert result.returncode == 1
    assert f"Could not copy merge_memory_pages.py to {bare.target}" in result.stdout
    assert not bare.remote_mem.exists()
    assert not list((bare.remote_home / ".kiss").glob("memories.incoming*"))


def test_a_remote_answering_nonsense_for_its_home_directory_stops_the_run(
    bare: Sandbox,
) -> None:
    """A one-line or relative answer to the opening probe is not a place to stage pages.

    A remote that runs the probe answers with three lines, its kiss directory
    absolute: this ``ssh`` answers in its place.
    """
    bare.install("ssh", "#!/bin/bash\necho relative/path\n")
    result = bare.run()
    assert result.returncode == 1
    assert "Could not tell where me@fakehost keeps its memory (answer: 'relative/path')" in (
        result.stderr
    )


def test_the_target_is_required() -> None:
    """No user@host is a usage error."""
    result = subprocess.run(
        ["bash", str(SCRIPT)], capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 1
    assert "Usage:" in result.stderr


def staged(kiss_dir: Path, page: str) -> list[Path]:
    """The copies of *page* that pushes under way have unpacked under the remote's *kiss_dir*."""
    return list(kiss_dir.glob(f"memories.incoming*/pages/{page}"))


def test_two_syncs_sending_to_one_machine_each_merge_their_own_pages(
    box: Sandbox, server: SshServer
) -> None:
    """Every run unpacks into a scratch directory of its own on the remote, and removes only that.

    All runs shared ``~/.kiss/memories.incoming``, which each emptied before
    it unpacked: a second laptop's sync replaced the pages the first had sent
    while the first's merge waited for the memory's lock -- held here, as by
    an agent writing a page -- and the first then merged the second's pages
    for its own.  Its newer ``note`` never arrived, and it still reported the
    two memories in sync.

    They shared ``~/.kiss/merge_memory_pages.py`` as well, which each copied
    there before it ran it: the second's copy emptied the script the first was
    starting, and an empty script merges nothing and fails nothing (the next
    test).  That moment cannot be held open here; what is checked is that a
    run leaves nothing in the place the runs share.

    Inside one merge, the moment between comparing a page and copying it
    cannot be held open without a test double; the merge copies the bytes it
    compared (``merge_memory_pages.read_file``).
    """
    kiss_dir = box.remote_home / ".kiss"
    write(box.remote_mem, "note", "v2", "2026-01-02T00:00:00Z")
    write(box.local_mem, "note", "v3", "2026-01-03T00:00:00Z")
    second = Sandbox(box.tmp / "second")
    second.remote_home = box.remote_home
    write(second.local_mem, "from-second", "page", "2026-01-01T00:00:00Z")
    second.target = log_in_to(second.bindir, server, second.remote_home)
    syncs: list[subprocess.Popen[str]] = []
    try:
        with exclusive_file_lock(Path(f"{box.remote_mem}.lock"), timeout=5.0):
            for laptop, sent in ((box, "note.md"), (second, "from-second.md")):
                syncs.append(laptop.start())
                wait_until(partial(staged, kiss_dir, sent), syncs)
        outputs = [sync.communicate(timeout=120) for sync in syncs]
    finally:
        stop(syncs)
    assert [sync.returncode for sync in syncs] == [0, 0], outputs
    assert MemoryDir(box.remote_mem).read("note").body.strip() == "v3"
    assert MemoryDir(box.remote_mem).page_names() == ["from-second", "note"]
    assert sorted(path.name for path in kiss_dir.iterdir()) == ["memories", "memories.lock"]


def test_a_merge_that_reports_nothing_is_not_a_sync(box: Sandbox) -> None:
    """A merge script that ends without its count line has merged nothing, whatever its status.

    An empty ``merge_memory_pages.py`` runs without an error and prints
    nothing: the sync announced ``This machine's memory: .`` and that both
    machines hold the same pages.  It is what a run found on the remote
    while another run's copy of the script was under way; here the script of
    the checkout the sync runs from is empty, so both passes meet it, the
    remote one in its login.
    """
    scripts = box.tmp / "checkout" / "src" / "kiss" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / MERGE.name).write_text("")
    (box.tmp / "checkout" / "scripts").mkdir()
    sync = Path(shutil.copy(SCRIPT, box.tmp / "checkout" / "scripts"))
    MemoryDir(box.local_mem).write("a", "aa")
    MemoryDir(box.remote_mem).write("b", "bb")
    result = box.run(sync)
    assert result.returncode == 1
    assert f"Could not merge {box.target}'s pages into" in result.stdout
    assert f"Could not merge this machine's pages into {box.target}:" in result.stdout
    assert "not in sync yet" in result.stderr
    assert MemoryDir(box.local_mem).page_names() == ["a"]
    assert MemoryDir(box.remote_mem).page_names() == ["b"]
    assert not list((box.remote_home / ".kiss").glob("memories.incoming*"))


def test_a_relative_memory_dir_on_the_remote_is_refused_with_advice(box: Sandbox) -> None:
    """The sync cannot know what a relative directory is relative to, and says so."""
    (box.remote_home / ".kiss" / "config.json").write_text(json.dumps({"memory_dir": "custom"}))
    result = box.run()
    assert result.returncode == 1
    assert "keeps its memory in 'custom', which is not an absolute path" in result.stderr


def test_a_thousand_conflicts_are_all_named(box: Sandbox) -> None:
    """A conflict report longer than a pipe buffer is read whole, not cut short by SIGPIPE."""
    for i in range(1000):
        write(box.local_mem, f"page-{i:04d}", "laptop", "2026-09-20T10:00:00Z")
        write(box.remote_mem, f"page-{i:04d}", "server", "2026-09-20T10:00:00Z")
    result = box.run()
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("in the same second; each keeps its own copy.") == 1000
    assert "1000 page(s) conflicted (named above)" in result.stdout


def test_a_page_deleted_on_one_machine_is_deleted_on_the_other(box: Sandbox) -> None:
    """``memory_delete`` on either machine reaches the other instead of being undone by it."""
    for mem in (box.local_mem, box.remote_mem):
        write(mem, "wrong-here", "a wrong lesson", "2026-09-20T10:00:00Z")
        write(mem, "wrong-there", "another wrong lesson", "2026-09-20T10:00:00Z")
        write(mem, "still-right", "a good lesson", "2026-09-20T10:00:00Z")
    MemoryDir(box.local_mem).delete("wrong-here")
    MemoryDir(box.remote_mem).delete("wrong-there")
    result = box.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert MemoryDir(box.local_mem).page_names() == ["still-right"]
    assert MemoryDir(box.remote_mem).page_names() == ["still-right"]
    # The tombstones are on both machines now, so a third one learns of the deletions too.
    for mem in (box.local_mem, box.remote_mem):
        assert sorted(p.name for p in (mem / ".tombstones").iterdir()) == [
            "wrong-here",
            "wrong-there",
        ]
    # ``kept 2``: the unchanged page, and the deleted one held out by this machine's tombstone.
    assert "This machine's memory: added 0 updated 0 kept 2 conflicts 0 removed 1" in result.stdout
    # Pass 2 carries the local deletion out there; the remote's own is done already.
    assert f"{box.target}'s memory: added 0 updated 0 kept 1 conflicts 0 removed 1" in result.stdout
    assert f"Merged the memories here and on {box.target} both ways." in result.stdout
    # The next sync has nothing left to do, and the deleted pages stay deleted.
    result = box.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "This machine's memory: added 0 updated 0 kept 1 conflicts 0 removed 0" in result.stdout
    assert MemoryDir(box.local_mem).page_names() == ["still-right"]
    assert MemoryDir(box.remote_mem).page_names() == ["still-right"]


def test_a_deletion_travels_on_to_a_machine_that_never_had_the_page(box: Sandbox) -> None:
    """A tombstone is copied even where there is no page to remove, so it reaches every machine."""
    tombstone(box.remote_mem, "long-gone", "2026-09-20T10:00:00Z")
    MemoryDir(box.remote_mem).write("b", "bb")
    result = box.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert (box.local_mem / ".tombstones" / "long-gone").read_text() == "2026-09-20T10:00:00Z\n"
    assert MemoryDir(box.local_mem).page_names() == ["b"]


def test_a_page_written_again_after_its_deletion_comes_back_everywhere(box: Sandbox) -> None:
    """A page newer than the deletion of its namesake wins, and the tombstone is dropped."""
    tombstone(box.remote_mem, "lesson", "2026-09-19T10:00:00Z")
    write(box.local_mem, "lesson", "learned again", "2026-09-20T10:00:00Z")
    tombstone(box.local_mem, "other", "2026-09-19T10:00:00Z")
    write(box.remote_mem, "other", "written again there", "2026-09-20T10:00:00Z")
    result = box.run()
    assert result.returncode == 0, result.stdout + result.stderr
    for mem in (box.local_mem, box.remote_mem):
        assert MemoryDir(mem).page_names() == ["lesson", "other"]
        assert MemoryDir(mem).read("lesson").body.strip() == "learned again"
        assert MemoryDir(mem).read("other").body.strip() == "written again there"
        assert list((mem / ".tombstones").iterdir()) == []
    assert "This machine's memory: added 1 updated 0 kept 0 conflicts 0 removed 0" in result.stdout
    assert f"{box.target}'s memory: added 1 updated 0 kept 1 conflicts 0 removed 0" in result.stdout


def test_a_deletion_and_a_change_in_the_same_second_keep_the_page(box: Sandbox) -> None:
    """Too close to call goes to the page: a deletion is the destructive choice."""
    write(box.local_mem, "close-call", "changed", "2026-09-20T10:00:00Z")
    tombstone(box.remote_mem, "close-call", "2026-09-20T10:00:00Z")
    result = box.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert MemoryDir(box.local_mem).page_names() == ["close-call"]
    assert MemoryDir(box.remote_mem).page_names() == []
    assert (box.remote_mem / ".tombstones" / "close-call").exists()
    assert "both machines changed (or one deleted) close-call in the same second" in result.stdout
    assert "This machine's memory: added 0 updated 0 kept 0 conflicts 1 removed 0" in result.stdout
    assert f"{box.target}'s memory: added 0 updated 0 kept 0 conflicts 1 removed 0" in result.stdout


def test_a_page_edited_by_hand_travels(box: Sandbox) -> None:
    """Same ``updated`` on both sides, one file modified later: that copy is the edit."""
    stamp = "2026-09-20T10:00:00Z"
    write(box.local_mem, "edited-here", "agent text, then fixed by hand", stamp)
    write(box.remote_mem, "edited-here", "agent text", stamp)
    os.utime(box.local_mem / "edited-here.md", (epoch(stamp) + 3600, epoch(stamp) + 3600))
    write(box.local_mem, "edited-there", "agent text", stamp)
    write(box.remote_mem, "edited-there", "agent text, then fixed by hand there", stamp)
    os.utime(box.remote_mem / "edited-there.md", (epoch(stamp) + 3600, epoch(stamp) + 3600))
    result = box.run()
    assert result.returncode == 0, result.stdout + result.stderr
    for mem in (box.local_mem, box.remote_mem):
        assert MemoryDir(mem).read("edited-here").body.strip() == "agent text, then fixed by hand"
        assert (
            MemoryDir(mem).read("edited-there").body.strip()
            == "agent text, then fixed by hand there"
        )
    assert "This machine's memory: added 0 updated 1 kept 1 conflicts 0 removed 0" in result.stdout
    assert f"{box.target}'s memory: added 0 updated 1 kept 1 conflicts 0 removed 0" in result.stdout
    assert f"Merged the memories here and on {box.target} both ways." in result.stdout


def test_a_clock_running_ahead_cannot_make_an_older_edit_win(bare: Sandbox) -> None:
    """Two changes closer together than the measured clock difference are a conflict.

    The remote's clock is two minutes ahead: its python3 is a shim that
    moves ``time.time`` before running the probe.  Without the measurement,
    the server's copy of ``close`` -- stamped 30 s later by that fast clock
    though written earlier -- would silently overwrite the laptop's.

    Both machines of a test share this host's one clock, and a login to a
    real ``sshd`` finds the system's ``python3``: only the stand-in, whose
    sessions get the ``PATH`` it sets, runs the shim.
    """
    remote_bin = bare.remote_home / "bin"
    remote_bin.mkdir()
    shim = remote_bin / "python3"
    shim.write_text(
        "#!/bin/bash\n"
        'if [ "$1" = -c ]; then\n'
        f'    exec {shlex.quote(sys.executable)} -c "import time\n'
        "time.time = (lambda real: lambda: real() + 120)(time.time)\n"
        '$2" "${@:3}"\n'
        "fi\n"
        f'exec {shlex.quote(sys.executable)} "$@"\n'
    )
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
    bare.install(
        "ssh",
        FAKE_SSH.replace(
            'export HOME="$REMOTE_HOME"',
            'export HOME="$REMOTE_HOME" PATH="$REMOTE_HOME/bin:$PATH"',
        ),
    )
    write(bare.local_mem, "close", "laptop, really the later edit", "2026-09-20T10:00:00Z")
    write(bare.remote_mem, "close", "server, stamped by a fast clock", "2026-09-20T10:00:30Z")
    # Exactly the clock difference apart: written at the same real moment.
    write(bare.local_mem, "boundary", "laptop", "2026-09-20T10:00:00Z")
    write(bare.remote_mem, "boundary", "server", "2026-09-20T10:02:00Z")
    write(bare.local_mem, "far", "laptop, an hour earlier", "2026-09-20T09:00:00Z")
    write(bare.remote_mem, "far", "server, an hour later", "2026-09-20T10:00:00Z")
    started = time.monotonic()
    result = bare.run()
    took = time.monotonic() - started
    assert result.returncode == 0, result.stdout + result.stderr
    # The clock difference is measured as the largest it may be, given the
    # probe's round trip (part of the run's time), and rounded up.
    match = re.search(r"The clock on me@fakehost is about (\d+)s off", result.stdout)
    assert match and 120 <= int(match.group(1)) <= 120 + math.ceil(took), result.stdout
    skew = match.group(1)
    assert MemoryDir(bare.local_mem).read("close").body.strip() == "laptop, really the later edit"
    assert (
        MemoryDir(bare.remote_mem).read("close").body.strip() == "server, stamped by a fast clock"
    )
    assert MemoryDir(bare.local_mem).read("boundary").body.strip() == "laptop"
    assert MemoryDir(bare.remote_mem).read("boundary").body.strip() == "server"
    for name in ("close", "boundary"):
        assert f"both machines changed (or one deleted) {name} within {skew}s of each other" in (
            result.stdout
        )
    for mem in (bare.local_mem, bare.remote_mem):
        assert MemoryDir(mem).read("far").body.strip() == "server, an hour later"
    assert "This machine's memory: added 0 updated 1 kept 0 conflicts 2 removed 0" in result.stdout
    assert "2 page(s) conflicted (named above)" in result.stdout


def test_a_relative_memory_dir_here_is_refused_with_advice(bare: Sandbox) -> None:
    """This machine's memory_dir gets the same check as the remote's."""
    (bare.local_home / ".kiss" / "config.json").write_text(json.dumps({"memory_dir": "custom"}))
    MemoryDir(bare.remote_mem).write("b", "bb")
    result = bare.run()
    assert result.returncode == 1
    assert "This machine keeps its memory in 'custom', which is not an absolute path" in (
        result.stderr
    )
    assert MemoryDir(bare.remote_mem).page_names() == ["b"]


# --- merge_memory_pages.py on its own ---------------------------------------


def merge(source: Path, dest: Path, *options: str) -> subprocess.CompletedProcess[str]:
    """Run the merge script the way the sync runs it."""
    return subprocess.run(
        [sys.executable, str(MERGE), *options, str(source), str(dest)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_merge_skips_everything_that_is_not_a_page(tmp_path: Path) -> None:
    """Index files, debris, symlinks, sub-directories and bad names stay behind."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    write(src, "good-page", "kept", "2026-09-20T10:00:00Z")
    (src / "hashed-bow-v1.sqlite3").write_bytes(b"index")
    (src / ".DS_Store").write_text("debris")
    (src / "backup.md~").write_text("debris")
    (src / "Bad_Name.md").write_text("not a page name")
    (src / "notes.txt").write_text("not markdown")
    (src / "page.sync-conflict-20260920.md").write_text("a sync tool's leftover")
    (src / "sub.md").mkdir()
    (src / "sub.md" / "nested.md").write_text("in a sub-directory")
    (src / "link.md").symlink_to(src / "good-page.md")
    # A name ending in a newline is no page name to the memory (``fullmatch``), so not here either:
    # as a page, as a domain memory or as a tombstone.
    (src / "newline\n.md").write_text("a name the memory refuses")
    write(src / "domain\n", "page", "in a directory the memory refuses", "2026-09-20T10:00:00Z")
    tombstone(src, "gone\n", "2026-09-20T10:00:00Z")
    result = merge(src, dst)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "added 1 updated 0 kept 0 conflicts 0 removed 0\n"
    assert sorted(p.name for p in dst.iterdir()) == ["good-page.md"]


def test_merge_recurses_one_level_into_domain_memories_only(tmp_path: Path) -> None:
    """``src/kiss/*.md`` lands in ``dst/kiss/``; deeper levels and symlinked dirs stay behind."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    write(src / "kiss", "repo-fact", "about the repo", "2026-09-20T10:00:00Z")
    write(src / "kiss" / "deeper", "too-deep", "two levels down", "2026-09-20T10:00:00Z")
    write(src / "other", "elsewhere", "another domain", "2026-09-20T10:00:00Z")
    (src / "linked").symlink_to(src / "other")
    write(dst / "kiss", "repo-fact", "older view", "2026-09-19T10:00:00Z")
    result = merge(src, dst)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "added 1 updated 1 kept 0 conflicts 0 removed 0\n"
    # The ``<domain>.lock`` files are the domain memories' mutation locks,
    # the ones MemoryDir leaves beside a domain memory it wrote to.
    assert sorted(p.name for p in dst.iterdir()) == ["kiss", "kiss.lock", "other", "other.lock"]
    assert (dst / "kiss" / "repo-fact.md").read_bytes() == (
        (src / "kiss" / "repo-fact.md").read_bytes()
    )
    assert not (dst / "kiss" / "deeper").exists()
    assert (dst / "other" / "elsewhere.md").exists()


def test_merge_falls_back_to_the_file_time_without_a_parsable_stamp(tmp_path: Path) -> None:
    """Pages without frontmatter, with a bad stamp or an unterminated block use mtime."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    cases = {
        "no-frontmatter": ("plain body\n", "plain body, older\n"),
        "bad-stamp": (page_text("new", "yesterday"), page_text("old", "not a date")),
        "no-stamp": ("---\ntitle: x\n---\nnew\n", "---\ntitle: x\n---\nold\n"),
        # The source's block never closes, so its ancient stamp is body text,
        # not frontmatter (as kiss.core.memoryfield.pages reads it), and its
        # newer mtime decides against the destination's real, older stamp.
        "unterminated": (
            "---\nupdated: '2001-01-01T00:00:00Z'\nno end\n",
            page_text("old", "2020-01-01T00:00:00Z"),
        ),
    }
    for name, (newer, older) in cases.items():
        (src / f"{name}.md").write_text(newer)
        (dst / f"{name}.md").write_text(older)
        os.utime(src / f"{name}.md", (2_000_000_000, 2_000_000_000))
        os.utime(dst / f"{name}.md", (1_000_000_000, 1_000_000_000))
    result = merge(src, dst)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "added 0 updated 4 kept 0 conflicts 0 removed 0\n"
    for name, (newer, _) in cases.items():
        assert (dst / f"{name}.md").read_text() == newer
        # copy2 keeps the source's mtime, which is what a later comparison reads.
        assert (dst / f"{name}.md").stat().st_mtime == 2_000_000_000


def test_merge_compares_bytes_so_line_endings_count(tmp_path: Path) -> None:
    """An LF page and its CRLF twin with one stamp differ in bytes: a conflict, not 'kept'."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    text = page_text("same words", "2026-09-20T10:00:00Z")
    (src / "endings.md").write_bytes(text.replace("\n", "\r\n").encode())
    (dst / "endings.md").write_bytes(text.encode())
    for path in (src / "endings.md", dst / "endings.md"):
        os.utime(path, (1_000_000_000, 1_000_000_000))
    result = merge(src, dst)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "added 0 updated 0 kept 0 conflicts 1 removed 0\nendings\n"
    assert (dst / "endings.md").read_bytes() == text.encode()


@pytest.mark.skipif(
    sys.platform != "darwin", reason="needs a file the owner cannot replace: chflags uchg"
)
def test_merge_leaves_no_scratch_file_when_a_page_cannot_be_replaced(tmp_path: Path) -> None:
    """A rename that fails after the copy takes the ``*.incoming`` scratch file away again.

    The only way to make the rename fail once the copy into the same directory
    succeeded, without a test double, is a file the owner may not replace: the
    BSD immutable flag.  Linux needs root for the equivalent (``chattr +i``).
    """
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    write(src, "locked", "new", "2026-09-20T10:00:00Z")
    write(dst, "locked", "old", "2020-01-01T00:00:00Z")
    # ``os.chflags`` exists on BSD/macOS only: looked up by name so the type
    # checkers pass on every platform without a platform-dependent ignore.
    chflags = getattr(os, "chflags")
    chflags(dst / "locked.md", stat.UF_IMMUTABLE)
    try:
        result = merge(src, dst)
    finally:
        chflags(dst / "locked.md", 0)
    assert result.returncode != 0
    assert "locked.md" in result.stderr
    assert sorted(p.name for p in dst.iterdir()) == ["locked.md"]
    assert MemoryDir(dst).read("locked").body.strip() == "old"


def test_merge_of_a_missing_source_creates_nothing(tmp_path: Path) -> None:
    """A source that does not exist holds no pages; the destination is not even created."""
    result = merge(tmp_path / "absent", tmp_path / "dst")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "added 0 updated 0 kept 0 conflicts 0 removed 0\n"
    assert not (tmp_path / "dst").exists()


TELLS_BLOCKED = """
import os, runpy, sys

blocked = sys.argv.pop(1)


def tell(frame, event, result):
    if event == "return" and frame.f_code.co_name == "_try_lock" and result is False:
        status = os.fstat(frame.f_locals["descriptor"])
        with open(blocked, "a") as out:
            out.write(f"{status.st_dev} {status.st_ino}\\n")


sys.setprofile(tell)
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name="__main__")
"""
"""A program that runs the script named by its second argument with the arguments after it,
and adds a line naming the lock file (device and inode) to the file named first each time the
script finds a lock held by another process (``merge_memory_pages._try_lock`` returns False)."""


def merge_in_background(source: Path, dest: Path, owner: ExitStack) -> subprocess.Popen[str]:
    """Start the merge script the way the sync runs it, without waiting for it.

    It tells :func:`waits_for` which locks it found held.  *owner* stops it
    (:func:`stop`) when it closes, however the test got there.
    """
    script = subprocess.Popen(
        [sys.executable, "-c", TELLS_BLOCKED, f"{dest}.blocked", MERGE, source, dest],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    owner.callback(stop, [script])
    return script


def waits_for(dest: Path, lock: Path) -> bool:
    """Whether the merge into *dest* (:func:`merge_in_background`) has found *lock* held."""
    blocked, status = Path(f"{dest}.blocked"), lock.stat()
    return blocked.exists() and f"{status.st_dev} {status.st_ino}\n" in blocked.read_text()


def test_merge_waits_for_an_agent_writing_the_memory(tmp_path: Path) -> None:
    """The script holds the locks ``MemoryDir`` takes around a write, as the SEA's merge does.

    An agent in the middle of a write holds ``<memory>.lock`` (a domain
    memory: ``<memory>/<domain>.lock``).  The script waits for it, so it
    compares against the page the agent leaves rather than the one it
    found, and the agent's newer page is kept instead of being replaced
    by the older incoming copy.
    """
    src, dst = tmp_path / "src", tmp_path / "dst"
    write(src, "note", "incoming", "2026-01-02T00:00:00Z")
    write(dst, "note", "old", "2026-01-01T00:00:00Z")
    with ExitStack() as owner:
        with exclusive_file_lock(Path(f"{dst}.lock"), timeout=5.0):
            script = merge_in_background(src, dst, owner)
            # The script found the lock held: it waits for it, and has not merged.
            wait_until(partial(waits_for, dst, Path(f"{dst}.lock")), [script])
            write(dst, "note", "agent's", "2030-01-01T00:00:00Z")
        stdout, stderr = script.communicate(timeout=30)
    assert script.returncode == 0, stderr
    assert stdout == "added 0 updated 0 kept 1 conflicts 0 removed 0\n"
    assert MemoryDir(dst).read("note").body.strip() == "agent's"

    # A domain memory's lock, which the script takes after the memory's own.
    write(src / "dom", "deep", "deep", "2026-01-02T00:00:00Z")
    with ExitStack() as owner:
        with exclusive_file_lock(dst / "dom.lock", timeout=5.0):
            script = merge_in_background(src, dst, owner)
            wait_until(partial(waits_for, dst, dst / "dom.lock"), [script])
            assert not (dst / "dom" / "deep.md").exists()
        stdout, stderr = script.communicate(timeout=30)
    assert script.returncode == 0, stderr
    assert stdout == "added 1 updated 0 kept 1 conflicts 0 removed 0\n"
    assert MemoryDir(dst / "dom").read("deep").body.strip() == "deep"
    assert sorted(p.name for p in dst.iterdir()) == ["dom", "dom.lock", "note.md"]


def test_merge_into_an_alias_takes_the_locks_memory_dir_takes(tmp_path: Path) -> None:
    """``MemoryDir`` names its lock after the resolved directory, and so must the script.

    Reached through a symlink, an agent's delete holds ``<resolved>.lock``.  A
    script locking ``<alias>.lock`` ran between the delete's two halves --
    tombstone published, page not yet unlinked -- and dropped the tombstone as
    stale: the delete then left neither, and the next sync brought the page back.
    """
    src, dst, alias = tmp_path / "src", tmp_path / "dst", tmp_path / "alias"
    write(src, "note", "incoming", "2026-01-02T00:00:00Z")
    write(dst, "note", "old", "2026-01-01T00:00:00Z")
    alias.symlink_to(dst, target_is_directory=True)
    with ExitStack() as owner:
        with MemoryDir(alias)._mutation_lock():  # an agent in the middle of deleting the page
            tombstone(dst, "note", "2026-01-03T00:00:00Z")
            script = merge_in_background(src, alias, owner)
            wait_until(partial(waits_for, alias, Path(f"{dst}.lock")), [script])
            (dst / "note.md").unlink()
        stdout, stderr = script.communicate(timeout=30)
    assert script.returncode == 0, stderr
    assert stdout == "added 0 updated 0 kept 1 conflicts 0 removed 0\n"
    assert MemoryDir(dst).page_names() == [] and (dst / ".tombstones" / "note").is_file()
    # Two domain memories that are symlinks to one directory: the lock is the one
    # beside the directory they point to, and the script takes it once.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for name in ("dom", "twin"):
        (dst / name).symlink_to(elsewhere, target_is_directory=True)
        write(src / name, f"in-{name}", "deep", "2026-01-02T00:00:00Z")
    with ExitStack() as owner:
        with MemoryDir(alias / "dom")._mutation_lock():
            script = merge_in_background(src, alias, owner)
            wait_until(partial(waits_for, alias, Path(f"{elsewhere}.lock")), [script])
        stdout, stderr = script.communicate(timeout=30)
    assert script.returncode == 0, stderr
    assert stdout == "added 2 updated 0 kept 1 conflicts 0 removed 0\n"
    assert sorted(p.name for p in elsewhere.iterdir()) == ["in-dom.md", "in-twin.md"]


def locked_by_another_process(lock: Path) -> bool:
    """Probe *lock* once, without waiting: True while a merge holds it."""
    with exclusive_file_lock(lock, blocking=False) as free:
        return not free


@pytest.mark.parametrize(
    ("domains", "shared"),
    [
        # Domains ``a`` and ``z`` lead to the same two directories, the other way round.
        (
            {"dst1": {"a": "one", "m": "zzz", "z": "two"}, "dst2": {"a": "two", "z": "one"}},
            "one",
        ),
        # Each memory is a domain memory of the other: here the memories' own locks cross.
        ({"dst1": {"m": "zzz", "z": "dst2"}, "dst2": {"z": "dst1"}}, "dst1"),
    ],
)
def test_two_merges_take_the_locks_they_share_in_one_order(
    tmp_path: Path, domains: dict[str, dict[str, str]], shared: str
) -> None:
    """Two merges into different memories that reach two directories under swapped names.

    Locked in the order of the names, each merge held one of the two and waited
    for the other, until one of them gave up after 60 s and failed.  ``zzz``,
    locked here, stops the first merge after the locks it shares, or between
    them, until the second merge has found *shared* held: in either order it
    takes, the second merge then waits for a lock the first holds.
    """
    for dst, targets in domains.items():
        for name, target in targets.items():
            for directory in (tmp_path / target, tmp_path / dst):
                directory.mkdir(exist_ok=True)
            (tmp_path / dst / name).symlink_to(tmp_path / target, target_is_directory=True)
            write(tmp_path / f"src-{dst}" / name, f"{dst}-{name}", "page", "2026-01-02T00:00:00Z")
    merges: list[subprocess.Popen[str]] = []
    with ExitStack() as owner:
        with exclusive_file_lock(tmp_path / "zzz.lock", timeout=5.0):
            for dst, held in zip(domains, ("zzz", shared)):
                merges.append(merge_in_background(tmp_path / f"src-{dst}", tmp_path / dst, owner))
                wait_until(partial(waits_for, tmp_path / dst, tmp_path / f"{held}.lock"), merges)
        outputs = [script.communicate(timeout=30) for script in merges]
    assert outputs == [
        (f"added {len(targets)} updated 0 kept 0 conflicts 0 removed 0\n", "")
        for targets in domains.values()
    ]


@pytest.mark.parametrize(
    "meanwhile", ["the source gets a domain memory", "an alias is retargeted", "a link appears"]
)
def test_merge_writes_only_into_the_directories_it_locked(tmp_path: Path, meanwhile: str) -> None:
    """What a merge writes into is what it took the locks of before it waited, or nothing.

    The merge listed the source's domain memories and resolved the
    destination's to take their locks, waited, and then listed and resolved
    again to write.  ``zzz``, locked here before the merge starts, holds it
    between the two with the lock of ``dom`` taken.  Meanwhile one of:

    * the source gets a domain memory ``late``, which the merge leaves out;
    * the alias ``dom`` is pointed from ``one`` at another directory, ``two``;
    * ``dom``, a directory of the destination's own -- there was none until
      the merge made it -- gives way to a link to ``two``.

    The locks of ``late`` and ``two`` are held here to the end, as by agents
    writing there; the merge wrote into ``late`` and, through the link that
    appeared, into ``two`` without them.  A destination whose names lead
    elsewhere after the wait is refused whole: the directory locked is no
    longer the one the memory names.
    """
    src, dst = tmp_path / "src", tmp_path / "dst"
    for name in ("dst", "one", "two", "zzz"):
        (tmp_path / name).mkdir()
    (dst / "m").symlink_to(tmp_path / "zzz", target_is_directory=True)
    held = dst / "dom.lock"
    if meanwhile != "a link appears":
        (dst / "dom").symlink_to(tmp_path / "one", target_is_directory=True)
        held = tmp_path / "one.lock"
    for name in ("dom", "m"):
        write(src / name, "memo", "page", "2026-01-02T00:00:00Z")
    with (
        exclusive_file_lock(tmp_path / "two.lock", timeout=5.0),
        exclusive_file_lock(dst / "late.lock", timeout=5.0),
        ExitStack() as owner,
    ):
        with exclusive_file_lock(tmp_path / "zzz.lock", timeout=5.0):
            script = merge_in_background(src, dst, owner)
            wait_until(partial(locked_by_another_process, held), [script])
            if meanwhile == "the source gets a domain memory":
                write(src / "late", "memo", "page", "2026-01-02T00:00:00Z")
            else:
                if (dst / "dom").is_symlink():
                    (dst / "dom").unlink()
                elif (dst / "dom").exists():
                    (dst / "dom").rmdir()
                (dst / "dom").symlink_to(tmp_path / "two", target_is_directory=True)
        stdout, stderr = script.communicate(timeout=30)
        written = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.glob("*/memo.md"))
        if meanwhile == "the source gets a domain memory":
            assert stdout == "added 2 updated 0 kept 0 conflicts 0 removed 0\n", stderr
            assert written == ["one/memo.md", "zzz/memo.md"] and not (dst / "late").exists()
        else:
            assert script.returncode == 1, stdout
            assert f"{dst / 'dom'} leads to {tmp_path / 'two'} now" in stderr
            assert written == []


def test_merge_refuses_a_domain_that_moved_after_the_locks_were_taken(tmp_path: Path) -> None:
    """A domain memory that gave way to a link during the merge is refused when its turn comes.

    The names were followed again once, when the locks had been taken.  The
    pages before a domain memory can take long to merge after that, and a
    domain moved away meanwhile, with a link to ``two`` in its place, had
    its pages written into ``two`` -- whose lock is held here to the end,
    as by an agent writing there.  The moment is held open by taking the
    locks here and merging under them, which is all ``locked_merge`` does.
    """
    src, dst, two = tmp_path / "src", tmp_path / "dst", tmp_path / "two"
    two.mkdir()
    write(src, "a", "page", "2026-01-02T00:00:00Z")
    write(src / "dom", "memo", "page", "2026-01-02T00:00:00Z")
    with (
        exclusive_file_lock(tmp_path / "two.lock", timeout=5.0),
        merge_memory_pages.memory_locks(dst, ["dom"]) as roots,
    ):
        (dst / "dom").rename(tmp_path / "original")
        (dst / "dom").symlink_to(two, target_is_directory=True)
        with pytest.raises(OSError, match=re.escape(f"{dst / 'dom'} leads to {two} now")):
            merge_memory_pages.merge(src, roots[""], 0.0, domains=roots)
    assert (dst / "a.md").exists()  # merged before the domain's turn, and stays
    assert not list(tmp_path.glob("*/memo.md"))


def test_the_time_of_an_equal_page_goes_to_the_file_that_was_read(tmp_path: Path) -> None:
    """The later time of two equal copies goes to the page that was compared, not to its name.

    The merge read the destination's page, found the incoming bytes equal
    and then set the time by name: a page moved away in between, with a
    link or another file left at its name, had that one take the time.  The
    moment between the read and the timestamp cannot be held open in a
    running merge, so the two steps the merge takes are taken here.
    """
    page, moved, other = tmp_path / "lesson.md", tmp_path / "moved.md", tmp_path / "other.txt"
    for path in (page, other):
        path.write_text("same")
        os.utime(path, (1_000_000_000, 1_000_000_000))
    merge_memory_pages.set_time(page, merge_memory_pages.read_file(page)[1], 1_500_000_000)
    assert page.stat().st_mtime == 1_500_000_000
    status = merge_memory_pages.read_file(page)[1]
    page.rename(moved)
    page.symlink_to(other)
    with pytest.raises(OSError):
        merge_memory_pages.set_time(page, status, 1_700_000_000)
    page.unlink()
    page.write_text("same")
    written = page.stat().st_mtime
    with pytest.raises(OSError, match="replaced while it was compared"):
        merge_memory_pages.set_time(page, status, 1_700_000_000)
    assert [path.stat().st_mtime for path in (other, moved, page)] == [
        1_000_000_000,
        1_500_000_000,
        written,
    ]


@pytest.mark.parametrize("entry", ["pipe", "link", "dangling link"])
def test_merge_refuses_what_is_no_regular_file_where_a_page_belongs(
    tmp_path: Path, entry: str
) -> None:
    """A named pipe or a symlink at a destination page's name fails the merge and stays as it is.

    Nothing writes to such a pipe, so reading it as the page it stands for
    never returned -- for an incoming page as for an incoming deletion --
    with the memory's locks held: every agent writing to that memory then
    waited as well, until its own timeout.

    A link is no page to the memory either, and the merge followed it: the
    file it leads to, here one with the incoming page's bytes, was given that
    page's time, and an incoming deletion removed the link; a dangling link
    counted as no page at all and the incoming page took its place.
    """
    for incoming in ("page", "deletion"):
        src, dst = tmp_path / f"src-{incoming}", tmp_path / f"dst-{incoming}"
        linked = tmp_path / f"linked-{incoming}.txt"
        dst.mkdir()
        if entry == "pipe":
            os.mkfifo(dst / "lesson.md")
        else:
            (dst / "lesson.md").symlink_to(linked)
        if entry == "link":
            linked.write_text(page_text("incoming", "2026-01-02T00:00:00Z"))
            os.utime(linked, (1_000_000_000, 1_000_000_000))
        if incoming == "page":
            write(src, "lesson", "incoming", "2026-01-02T00:00:00Z")
        else:
            tombstone(src, "lesson", "2026-01-03T00:00:00Z")
        before = os.lstat(dst / "lesson.md")
        with ExitStack() as owner:
            script = merge_in_background(src, dst, owner)
            _, stderr = script.communicate(timeout=30)
        assert script.returncode == 1, incoming
        assert "not a regular file" in stderr and "lesson.md" in stderr, incoming
        after = os.lstat(dst / "lesson.md")
        assert (after.st_ino, after.st_mode) == (before.st_ino, before.st_mode), incoming
        assert linked.exists() == (entry == "link"), incoming
        assert entry != "link" or linked.stat().st_mtime == 1_000_000_000, incoming
        assert not locked_by_another_process(Path(f"{dst}.lock")), incoming
        assert sorted(p.name for p in dst.iterdir()) == ["lesson.md"], incoming


def test_merge_leaves_the_files_beside_a_page_alone(tmp_path: Path) -> None:
    """The copy of a page is staged under a name of its own, not ``<page>.md.incoming``.

    A file of that name lying in the memory was written over by the staged
    copy and gone with the rename -- or, when the rename failed (here: a
    directory where the tombstone belongs), removed as the copy's remains.
    """
    src, dst = tmp_path / "src", tmp_path / "dst"
    write(src, "lesson", "new", "2026-01-02T00:00:00Z")
    (src / "lesson.md").chmod(0o640)
    write(dst, "lesson", "old", "2026-01-01T00:00:00Z")
    (dst / "lesson.md.incoming").write_text("someone's own file")
    # A page's file name may be as long as a file name can be: the staged copy's name
    # was the page's with 18 characters added, which no directory takes.
    longest = "a" * (os.pathconf(dst, "PC_NAME_MAX") - len(".md"))
    write(src, longest, "long", "2026-01-02T00:00:00Z")
    result = merge(src, dst)
    assert result.stdout == "added 1 updated 1 kept 0 conflicts 0 removed 0\n", result.stderr
    assert sorted(p.name for p in dst.iterdir()) == [
        f"{longest}.md",
        "lesson.md",
        "lesson.md.incoming",
    ]
    assert (dst / "lesson.md.incoming").read_text() == "someone's own file"
    assert stat.S_IMODE((dst / "lesson.md").stat().st_mode) == 0o640
    tombstone(src, "gone", "2026-01-03T00:00:00Z")
    (dst / ".tombstones" / "gone").mkdir(parents=True)
    (dst / ".tombstones" / "gone.incoming").write_text("someone's own file")
    result = merge(src, dst)
    assert result.returncode == 1 and "gone" in result.stderr
    assert sorted(p.name for p in (dst / ".tombstones").iterdir()) == ["gone", "gone.incoming"]
    assert (dst / ".tombstones" / "gone.incoming").read_text() == "someone's own file"


FAILED_UNLOCK = """
import fcntl, os, sys
from contextlib import suppress
from pathlib import Path

from kiss.scripts.merge_memory_pages import memory_locks


def descriptors_on(path):
    target = path.stat()
    found = []
    for name in os.listdir("/dev/fd"):
        with suppress(OSError):  # the listing's own descriptor is closed by now
            if os.path.samestat(os.fstat(int(name)), target):
                found.append(int(name))
    return found


memory = Path(sys.argv[1])
own, domain = Path(f"{memory}.lock"), memory / "dom.lock"
try:
    with memory_locks(memory, ["dom"]):
        [descriptor] = descriptors_on(domain)
        os.close(descriptor)
except OSError as error:
    print(error.errno)
print(descriptors_on(own))
with open(own) as probe:
    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
"""
"""A program that takes the locks of the memory named first and its domain ``dom``, closes the
domain lock's descriptor under the block, and prints the error the block ended with and the
descriptors still open on the memory's own lock; it fails when that lock is still held."""


def test_a_failed_unlock_still_releases_the_other_locks(tmp_path: Path) -> None:
    """A merge lets go of every lock it took even when releasing one of them fails.

    The domain lock, taken last, has its descriptor closed under the block, so
    its unlock fails with ``EBADF``; the memory's own lock was then left held
    and open.  The Windows case this was found in cannot run here: a merge
    that timed out on its second lock unlocked a byte range it never took,
    ``msvcrt.locking`` raised and both descriptors stayed open; reaching
    ``msvcrt`` on POSIX takes a stand-in module, which is a test double.
    """
    memory = tmp_path / "memories"
    (memory / "dom").mkdir(parents=True)
    # A process of its own: a descriptor closed here could be reopened by another thread
    # of this one before the merge's unlock and close reach it, and those hit that file.
    done = subprocess.run(
        [sys.executable, "-c", FAILED_UNLOCK, memory],
        env=source_pinned_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert (done.returncode, done.stdout) == (0, f"{errno.EBADF}\n[]\n"), done.stderr


def test_merge_usage_error(tmp_path: Path) -> None:
    """The wrong number of arguments is refused with the usage line."""
    result = subprocess.run(
        [sys.executable, MERGE, tmp_path], capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 2
    assert "Usage: merge_memory_pages.py [--tolerance SECONDS] SOURCE_DIR DEST_DIR" in result.stderr
    # A tolerance that is not a number, or is negative, is a usage error too.
    for bad in ("soon", "-1", "nan"):
        result = merge(tmp_path, tmp_path, "--tolerance", bad)
        assert result.returncode == 2, bad
        assert "Usage:" in result.stderr
    # A destination that cannot be a memory is one line of error, not a traceback.
    source, blocker = tmp_path / "source", tmp_path / "a-file"
    source.mkdir()
    blocker.write_text("")
    result = subprocess.run(
        [sys.executable, str(MERGE), str(source), str(blocker)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 1
    assert result.stderr.startswith("merge_memory_pages.py: "), result.stderr
    assert len(result.stderr.splitlines()) == 1, result.stderr


def test_merge_tolerance_turns_close_calls_into_conflicts(tmp_path: Path) -> None:
    """Stamps closer together than the tolerance are not ordered; farther apart they are."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    write(src, "close-newer", "src", "2026-09-20T10:01:00Z")
    write(dst, "close-newer", "dst", "2026-09-20T10:00:00Z")
    write(src, "close-older", "src", "2026-09-20T10:00:00Z")
    write(dst, "close-older", "dst", "2026-09-20T10:01:00Z")
    write(src, "far-newer", "src", "2026-09-20T10:03:00Z")
    write(dst, "far-newer", "dst", "2026-09-20T10:00:00Z")
    # Same stamp, hand-edited 60 s later on the source: the file times are
    # just as uncertain, so this is a conflict too at this tolerance.
    write(src, "hand-edit", "src", "2026-09-20T10:00:00Z")
    write(dst, "hand-edit", "dst", "2026-09-20T10:00:00Z")
    later = epoch("2026-09-20T10:01:00Z")
    os.utime(src / "hand-edit.md", (later, later))
    result = merge(src, dst, "--tolerance", "120")
    assert result.returncode == 0, result.stderr
    assert result.stdout == (
        "added 0 updated 1 kept 0 conflicts 3 removed 0\nclose-newer\nclose-older\nhand-edit\n"
    )
    assert MemoryDir(dst).read("far-newer").body.strip() == "src"
    for name in ("close-newer", "close-older", "hand-edit"):
        assert MemoryDir(dst).read(name).body.strip() == "dst"
    # Without a tolerance the same pages are ordered by their stamps and file times.
    result = merge(src, dst)
    assert result.stdout == "added 0 updated 2 kept 2 conflicts 0 removed 0\n"
    assert MemoryDir(dst).read("close-newer").body.strip() == "src"
    assert MemoryDir(dst).read("hand-edit").body.strip() == "src"
    assert MemoryDir(dst).read("close-older").body.strip() == "dst"


def test_merge_honours_tombstones_on_either_side(tmp_path: Path) -> None:
    """Every combination of a page on one side and a tombstone on the other."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    # Source tombstone newer than the destination's page: page removed, tombstone copied.
    write(dst, "removed", "old", "2026-09-19T10:00:00Z")
    tombstone(src, "removed", "2026-09-20T10:00:00Z")
    # Source tombstone older than the destination's page: page stays, tombstone not copied.
    write(dst, "rewritten", "new", "2026-09-20T10:00:00Z")
    tombstone(src, "rewritten", "2026-09-19T10:00:00Z")
    # Destination tombstone newer than the source's page: page held out.
    write(src, "held-out", "old", "2026-09-19T10:00:00Z")
    tombstone(dst, "held-out", "2026-09-20T10:00:00Z")
    # Destination tombstone older than the source's page: page added, tombstone dropped.
    write(src, "revived", "new", "2026-09-20T10:00:00Z")
    tombstone(dst, "revived", "2026-09-19T10:00:00Z")
    # Tombstones on both sides: the newer deletion time is kept.
    tombstone(src, "twice-newer", "2026-09-20T10:00:00Z")
    tombstone(dst, "twice-newer", "2026-09-19T10:00:00Z")
    tombstone(src, "twice-older", "2026-09-19T10:00:00Z")
    tombstone(dst, "twice-older", "2026-09-20T10:00:00Z")
    # Not tombstones: a bad name, a symlink, a sub-directory.
    (src / ".tombstones" / "Bad Name").write_text("2026-09-20T10:00:00Z\n")
    (src / ".tombstones" / "linked").symlink_to(src / ".tombstones" / "removed")
    (src / ".tombstones" / "nested").mkdir()
    # A tombstone without a readable stamp counts its file time.
    tombstone(src, "unstamped", "deleted at some point")
    deleted = epoch("2026-09-20T10:00:00Z")
    os.utime(src / ".tombstones" / "unstamped", (deleted, deleted))
    write(dst, "unstamped", "old", "2026-09-19T10:00:00Z")
    result = merge(src, dst)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "added 1 updated 0 kept 1 conflicts 0 removed 2\n"
    assert MemoryDir(dst).page_names() == ["revived", "rewritten"]
    assert sorted(p.name for p in (dst / ".tombstones").iterdir()) == [
        "held-out",
        "removed",
        "twice-newer",
        "twice-older",
        "unstamped",
    ]
    assert (dst / ".tombstones" / "twice-newer").read_text() == "2026-09-20T10:00:00Z\n"
    assert (dst / ".tombstones" / "twice-older").read_text() == "2026-09-20T10:00:00Z\n"
    assert (dst / ".tombstones" / "removed").read_text() == "2026-09-20T10:00:00Z\n"
    # A symlinked .tombstones directory is not one.
    other = tmp_path / "other"
    write(other, "page", "p", "2026-09-20T10:00:00Z")
    (other / ".tombstones").symlink_to(src / ".tombstones")
    target = tmp_path / "target"
    write(target, "removed", "still here", "2026-09-19T10:00:00Z")
    assert merge(other, target).stdout == "added 1 updated 0 kept 0 conflicts 0 removed 0\n"
    assert MemoryDir(target).page_names() == ["page", "removed"]


def test_memory_dir_delete_leaves_a_tombstone_the_merge_understands(tmp_path: Path) -> None:
    """The real ``MemoryDir.delete`` and ``write`` leave and clear tombstones the merge reads."""
    memory = MemoryDir(tmp_path / "mem")
    memory.write("lesson", "first version")
    memory.delete("lesson")
    stone = tmp_path / "mem" / ".tombstones" / "lesson"
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ\n", stone.read_text())
    assert memory.page_names() == []
    # The tombstone is newer than an old copy elsewhere, which the merge then removes.
    other = tmp_path / "other"
    write(other, "lesson", "stale copy", "2026-09-01T00:00:00Z")
    assert merge(tmp_path / "mem", other).stdout == (
        "added 0 updated 0 kept 0 conflicts 0 removed 1\n"
    )
    assert MemoryDir(other).page_names() == []
    # Writing the page again clears the tombstone.
    memory.write("lesson", "second version")
    assert not stone.exists()
    assert memory.page_names() == ["lesson"]


def test_merge_reconciles_a_page_beside_its_own_tombstone(tmp_path: Path) -> None:
    """Both present means an interrupted write: the page stays, the stale tombstone goes.

    A source page beside its own tombstone is a page, not a deletion.
    """
    src, dst = tmp_path / "src", tmp_path / "dst"
    # Destination: page plus stale tombstone; the source's tombstone is older than both.
    write(dst, "interrupted", "written again", "2026-09-20T10:00:00Z")
    tombstone(dst, "interrupted", "2026-09-19T10:00:00Z")
    tombstone(src, "interrupted", "2026-09-18T10:00:00Z")
    # Destination: page plus stale tombstone, and the source deleted the page
    # after it was written: the page is what the destination showed, and it goes.
    write(dst, "then-deleted", "old", "2026-09-18T10:00:00Z")
    tombstone(dst, "then-deleted", "2026-09-20T10:00:00Z")
    tombstone(src, "then-deleted", "2026-09-19T10:00:00Z")
    # Source: page beside its own tombstone; the destination has the page, older.
    write(src, "alive", "new", "2026-09-20T10:00:00Z")
    tombstone(src, "alive", "2026-09-21T10:00:00Z")
    write(dst, "alive", "old", "2026-09-19T10:00:00Z")
    result = merge(src, dst)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "added 0 updated 1 kept 0 conflicts 0 removed 1\n"
    assert MemoryDir(dst).page_names() == ["alive", "interrupted"]
    assert MemoryDir(dst).read("alive").body.strip() == "new"
    assert MemoryDir(dst).read("interrupted").body.strip() == "written again"
    assert sorted(p.name for p in (dst / ".tombstones").iterdir()) == ["then-deleted"]
    assert (dst / ".tombstones" / "then-deleted").read_text() == "2026-09-19T10:00:00Z\n"
    # The reverse direction brings the source in line, and drops its stale tombstone too.
    assert merge(dst, src).stdout == "added 1 updated 0 kept 1 conflicts 0 removed 0\n"
    assert MemoryDir(src).page_names() == ["alive", "interrupted"]
    assert sorted(p.name for p in (src / ".tombstones").iterdir()) == ["then-deleted"]


@pytest.mark.skipif(is_root(), reason="root ignores directory permission bits")
def test_merge_that_cannot_publish_keeps_the_page_or_its_tombstone(tmp_path: Path) -> None:
    """A deletion or a revival that fails half-way leaves the page or its tombstone behind.

    Neither of the two is the one state a later sync cannot tell from "never
    existed": the stale copy of a third machine would bring the deleted page back.
    """
    src, dst, stale = tmp_path / "src", tmp_path / "dst", tmp_path / "stale"
    write(stale, "note", "stale copy", "2026-09-18T10:00:00Z")
    # An incoming deletion whose tombstone cannot be written: the page is not removed.
    write(dst, "note", "old", "2026-09-19T10:00:00Z")
    tombstone(src, "note", "2026-09-20T10:00:00Z")
    (dst / ".tombstones").mkdir(mode=0o500)
    assert merge(src, dst).returncode != 0
    assert MemoryDir(dst).page_names() == ["note"]
    os.chmod(dst / ".tombstones", 0o700)
    assert merge(src, dst).stdout == "added 0 updated 0 kept 0 conflicts 0 removed 1\n"
    assert merge(stale, dst).stdout == "added 0 updated 0 kept 1 conflicts 0 removed 0\n"
    # An incoming page newer than the deletion that cannot be written: the tombstone stays.
    write(src, "note", "written again", "2026-09-21T10:00:00Z")
    os.chmod(dst, 0o500)
    try:
        assert merge(src, dst).returncode != 0
    finally:
        os.chmod(dst, 0o700)
    assert (dst / ".tombstones" / "note").read_text() == "2026-09-20T10:00:00Z\n"
    assert merge(stale, dst).stdout == "added 0 updated 0 kept 1 conflicts 0 removed 0\n"
    assert MemoryDir(dst).page_names() == []


def test_merge_writes_no_tombstone_through_a_symlinked_directory(tmp_path: Path) -> None:
    """A ``.tombstones`` that is a symlink holds no tombstones and receives none.

    A deletion that cannot be recorded there is not carried out: the page stays.
    """
    src, dst = tmp_path / "src", tmp_path / "dst"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "gone").write_text("unrelated file\n")
    dst.mkdir()
    (dst / ".tombstones").symlink_to(elsewhere)
    write(dst, "gone", "page", "2026-09-19T10:00:00Z")
    tombstone(src, "gone", "2026-09-20T10:00:00Z")
    tombstone(src, "never-here", "2026-09-20T10:00:00Z")
    result = merge(src, dst)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "added 0 updated 0 kept 0 conflicts 0 removed 0\n"
    assert MemoryDir(dst).page_names() == ["gone"]
    assert (elsewhere / "gone").read_text() == "unrelated file\n"
    assert sorted(p.name for p in elsewhere.iterdir()) == ["gone"]

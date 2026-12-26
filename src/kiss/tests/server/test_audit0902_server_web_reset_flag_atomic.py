# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the server-reset flag is published through the shared atomic writer.

``RemoteAccessServer._write_server_reset_flag`` hand-rolled its own
"write a temp file, then ``os.replace``" sequence instead of calling
the shared ``atomic_write_text`` helper, and did it worse: the temp
name was the FIXED ``server-reset-pending.json.tmp`` (so sibling
daemons sharing a KISS home can interleave writes into one temp file —
the hazard the helper's unique staging name prevents) and a failed
publish left the temp file behind (the helper unlinks it).  These
tests pin the shared helper's contract on the flag path: no residue on
failure, and a flag that is either absent or a complete JSON document
under concurrent writers from two server instances (real threads, one
shared directory).
"""

from __future__ import annotations

import _thread
import functools
import json
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import HOT_READER_PAUSE
from kiss.tests.server.conftest import find_free_port, run_workers

_WRITERS = 6


def _server(root: Path) -> RemoteAccessServer:
    """Return a server working in ``root/wd`` whose URL file lives in ``root/url``."""
    (root / "wd").mkdir(exist_ok=True)
    (root / "url").mkdir(exist_ok=True)
    return RemoteAccessServer(
        host="127.0.0.1",
        port=find_free_port(),
        work_dir=str(root / "wd"),
        url_file=root / "url" / "remote-url.json",
    )


def test_flag_is_written_as_json_with_conn_id(tmp_path: Path) -> None:
    server = _server(tmp_path)
    url_dir = tmp_path / "url"
    server._write_server_reset_flag("conn-42")
    flag = server._server_reset_flag_path()
    data = json.loads(flag.read_text(encoding="utf-8"))
    assert data["conn_id"] == "conn-42"
    assert isinstance(data["requested_at"], float)
    assert sorted(p.name for p in url_dir.iterdir()) == [flag.name]


def test_failed_publish_leaves_no_temp_file(tmp_path: Path) -> None:
    """A publish that cannot land must not leave a temp file behind."""
    server = _server(tmp_path)
    url_dir = tmp_path / "url"
    flag = server._server_reset_flag_path()
    # A stray DIRECTORY at the flag path makes the final rename fail
    # (a file cannot replace a non-empty directory on any platform).
    flag.mkdir()
    (flag / "occupant").write_text("x", encoding="utf-8")
    server._write_server_reset_flag("conn")  # logs, does not raise
    assert flag.is_dir()
    leftovers = sorted(p.name for p in url_dir.iterdir() if p != flag)
    assert leftovers == [], (
        f"BUG: failed flag publish left temp residue behind: {leftovers}"
    )


@pytest.mark.timeout(60)
def test_concurrent_writers_never_expose_a_torn_flag(tmp_path: Path) -> None:
    """Two server instances + many threads: every read is a whole document."""
    servers = [_server(tmp_path), _server(tmp_path)]
    url_dir = tmp_path / "url"
    flag = servers[0]._server_reset_flag_path()
    # A long conn id makes a torn (partially written) file more likely to
    # be caught by the reader if writes are not atomic; a spliced one is
    # none of the ids submitted.
    conn_ids = {str(i) * 4000 for i in range(_WRITERS)}
    first_read = threading.Event()
    stop = threading.Event()
    torn: list[str] = []
    left = [_WRITERS]
    left_lock = threading.Lock()

    def _whole(raw: str) -> bool:
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError:
            return False
        return set(doc) == {"requested_at", "conn_id"} and doc["conn_id"] in conn_ids

    def _reader() -> None:
        while not stop.is_set():
            # Lets the writers' os.replace land on Windows (see conftest).
            time.sleep(HOT_READER_PAUSE)
            try:
                raw = flag.read_text(encoding="utf-8")
            except OSError:  # not published yet, or (Windows) mid-replace
                continue
            if not _whole(raw):
                torn.append(raw)
            first_read.set()
            if torn:
                return

    def _writer(i: int) -> None:
        try:
            for n in range(150):
                servers[i % 2]._write_server_reset_flag(str(i) * 4000)
                if not n:
                    # The reader is reading by the time the writers publish the rest.
                    assert first_read.wait(30), "the reader never read the flag"
        finally:
            with left_lock:
                left[0] -= 1
                if not left[0]:
                    stop.set()

    try:
        errors = run_workers(
            [_reader, *(functools.partial(_writer, i) for i in range(_WRITERS))], 50,
        )
    finally:
        stop.set()  # a writer wedged past the deadline leaves the reader reading
    assert torn == [], f"torn flag observed: {torn[0][:80]!r}..."
    assert errors == []
    assert _whole(flag.read_text(encoding="utf-8"))
    assert sorted(p.name for p in url_dir.iterdir()) == [flag.name], (
        "temp files left behind after concurrent publishes"
    )


class _LaunchInterruptedError(Exception):
    """What the test's SIGINT handler raises in the launching thread."""


def _raise_launch_interrupted(signum: int, frame: object) -> None:
    raise _LaunchInterruptedError


class _InterruptSecondWorker:
    """A ``threading.setprofile`` hook: the second worker thread interrupts the launch.

    It interrupts the main thread and then holds that thread until
    :attr:`resume` is set, so the launch cannot complete first.
    """

    def __init__(self) -> None:
        self.threads: list[threading.Thread] = []
        self.resume = threading.Event()
        self._lock = threading.Lock()

    def __call__(self, frame: object, event: str, arg: object) -> None:
        sys.setprofile(None)
        thread = threading.current_thread()
        if not thread.name.endswith("(_run_when_launched)"):
            return
        with self._lock:
            self.threads.append(thread)
            second = len(self.threads) == 2
        if second:
            _thread.interrupt_main(signal.SIGINT)
            self.resume.wait(30)


def test_a_failed_launch_runs_no_worker() -> None:
    """An exception while the workers start runs none of them and names the survivors."""
    ran: list[int] = []
    hook = _InterruptSecondWorker()
    previous_handler = signal.signal(signal.SIGINT, _raise_launch_interrupted)
    previous_profile = threading.getprofile()
    threading.setprofile(hook)
    try:
        with pytest.raises(_LaunchInterruptedError) as caught:
            run_workers([functools.partial(ran.append, i) for i in range(4)], 1)
    finally:
        threading.setprofile(previous_profile)
        signal.signal(signal.SIGINT, previous_handler)
        hook.resume.set()
    assert "workers still running after the failed launch" in str(caught.value.__notes__)
    for thread in hook.threads:
        thread.join(10)
        assert not thread.is_alive()
    assert ran == []

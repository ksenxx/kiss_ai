# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: ``tabs.json`` is never published torn by two registry instances.

``TabRegistry._save_locked`` staged every save in the FIXED sibling
``tabs.json.tmp`` (``Path.write_text`` truncates, then fills) before
``os.replace``-ing it into place.  The instance lock cannot serialise
a second instance — a sibling daemon, or a test next to a live daemon
— so writer B could truncate the temp inode writer A was about to
rename onto ``tabs.json``, publishing an empty or half-written
document.  The save must stage through a unique temp file (the shared
``kiss.core.utils.atomic_write_text``), which also guarantees a failed
publish leaves no residue behind.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import FrameType

import pytest

from kiss.core.utils import atomic_write_text
from kiss.server.tab_registry import OpenTabOutcome, TabRegistry
from kiss.tests.conftest import HOT_READER_PAUSE
from kiss.tests.lock_injection import inject

_WRITERS = 8
_ROUNDS = 150


def _open_close_loop(
    reg: TabRegistry, tag: str, start: threading.Barrier,
) -> None:
    start.wait()
    title = f"title-{tag}-" + "x" * 190
    for i in range(_ROUNDS):
        tab_id = f"tab-{tag}-{i}"
        assert reg.open_tab(tab_id, title, f"/work/{tag}") is OpenTabOutcome.OPENED
        assert reg.close_tab(tab_id)


@pytest.mark.timeout(120)
def test_two_registry_instances_never_publish_a_torn_file(tmp_path: Path) -> None:
    path = tmp_path / "tabs.json"
    registries = [TabRegistry(path) for _ in range(_WRITERS)]
    start = threading.Barrier(_WRITERS + 1)
    stop = threading.Event()
    torn: list[str] = []
    reads = [0]

    def _reader() -> None:
        start.wait()
        while not stop.is_set():
            time.sleep(HOT_READER_PAUSE)
            try:
                raw = path.read_text(encoding="utf-8")
            except (FileNotFoundError, PermissionError):
                # Not written yet — or, on Windows, opened in the few
                # milliseconds the writer's os.replace holds the name.
                continue
            reads[0] += 1
            try:
                doc = json.loads(raw)
            except json.JSONDecodeError:
                torn.append(raw)
                return
            if not isinstance(doc, dict) or not isinstance(doc.get("tabs"), list):
                torn.append(raw)
                return

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    writers = [
        threading.Thread(
            target=_open_close_loop, args=(registries[i], str(i), start),
        )
        for i in range(_WRITERS)
    ]
    for t in writers:
        t.start()
    for t in writers:
        t.join()
    stop.set()
    reader.join(timeout=10)
    assert reads[0] > 0, "reader never observed tabs.json"
    assert torn == [], (
        f"BUG: torn tabs.json observed ({len(torn[0])} bytes): {torn[0][:80]!r}"
    )
    final = json.loads(path.read_text(encoding="utf-8"))
    assert final == {"tabs": [], "acks": []}  # the decided open tokens live with the tabs
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tabs.json"], (
        "temp residue left next to tabs.json"
    )


def test_failed_save_leaves_no_temp_residue_and_heals(tmp_path: Path) -> None:
    """A save that cannot land leaves nothing behind and heals on the next one."""
    path = tmp_path / "tabs.json"
    reg = TabRegistry(path)
    # A non-empty DIRECTORY at the target makes the final rename fail.
    path.mkdir()
    (path / "occupant").write_text("x", encoding="utf-8")
    assert reg.open_tab("t1", "one") is OpenTabOutcome.OPENED
    assert reg.open_tab("t2", "two") is OpenTabOutcome.OPENED  # second failure: quiet
    assert path.is_dir()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tabs.json"], (
        "failed publish left temp residue"
    )
    # The in-memory registry stays authoritative and the next
    # successful mutation heals the file.
    (path / "occupant").unlink()
    path.rmdir()
    assert reg.close_tab("t2")
    assert json.loads(path.read_text(encoding="utf-8"))["tabs"][0]["tabId"] == "t1"
    # ``flush`` after a healed save is a no-op.
    reg.flush()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tabs.json"]


def test_flush_retries_a_failed_save(tmp_path: Path) -> None:
    path = tmp_path / "tabs.json"
    reg = TabRegistry(path)
    path.mkdir()
    (path / "occupant").write_text("x", encoding="utf-8")
    assert reg.open_tab("t1", "one") is OpenTabOutcome.OPENED
    (path / "occupant").unlink()
    path.rmdir()
    reg.flush()
    assert json.loads(path.read_text(encoding="utf-8"))["tabs"][0]["tabId"] == "t1"


def test_flush_saves_what_a_stop_during_the_save_left_unwritten(tmp_path: Path) -> None:
    """A task's Stop landing in a mutation's save leaves the change for ``flush``.

    The change is in memory by then; the registry used to count itself
    clean all the same, so shutdown skipped it and a restart restored
    the old tabs.
    """
    path = tmp_path / "tabs.json"
    reg = TabRegistry(path)
    reg.update_tab("t", title="old title", create=True)

    def stop_at_the_save(frame: FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is atomic_write_text.__code__:
            inject(threading.current_thread())  # the runner's Stop, as the save begins

    sys.setprofile(stop_at_the_save)
    try:
        with pytest.raises(KeyboardInterrupt):
            reg.update_tab("t", title="new title")
    finally:
        sys.setprofile(None)
    assert json.loads(path.read_text(encoding="utf-8"))["tabs"][0]["title"] == "old title"
    reg.flush()
    assert TabRegistry(path).snapshot() == reg.snapshot()
    assert reg.snapshot()[0]["title"] == "new title"


def test_flush_saves_what_a_stop_after_the_replace_left_unnoted(tmp_path: Path) -> None:
    """A save whose outcome a Stop hid is unsaved, whatever the state changes to next.

    The Stop lands once the file is replaced (title B), before the
    registry has noted it; the title then changes back to A while the
    disk cannot be written.  The registry compared A with the text it
    had noted last (A) and skipped the flush: a restart restored B.
    """
    path, aside = tmp_path / "tabs.json", tmp_path / "aside"
    reg = TabRegistry(path)
    reg.update_tab("t", title="A", create=True)

    def stop_after_the_replace(frame: FrameType, event: str, arg: object) -> None:
        if event == "return" and frame.f_code is atomic_write_text.__code__:
            sys.setprofile(None)
            inject(threading.current_thread())  # the runner's Stop, the file replaced

    sys.setprofile(stop_after_the_replace)
    try:
        with pytest.raises(KeyboardInterrupt):
            reg.update_tab("t", title="B")
    finally:
        sys.setprofile(None)
    assert json.loads(path.read_text(encoding="utf-8"))["tabs"][0]["title"] == "B"
    # The disk cannot be written (a non-empty directory at the target) for the next change.
    path.rename(aside)
    path.mkdir()
    (path / "occupant").write_text("x", encoding="utf-8")
    reg.update_tab("t", title="A")
    (path / "occupant").unlink()
    path.rmdir()
    aside.rename(path)
    reg.flush()
    assert TabRegistry(path).snapshot()[0]["title"] == "A"


# A daemon of another process: it serves the file, and when told to stop
# changes a tab a second later (a task it stops) before it lets the file go.
_SERVING_DAEMON = """
import sys, time
from pathlib import Path
from kiss.server.tab_registry import TabRegistry
reg = TabRegistry(Path(sys.argv[1]))
reg.take_over(0)
reg.open_tab("served")
print("serving", flush=True)
sys.stdin.readline()
time.sleep(1)
reg.open_tab("last")
reg.release()
sys.stdin.readline()
"""


def _ids_on_disk(path: Path) -> list[str]:
    return [row["tabId"] for row in json.loads(path.read_text(encoding="utf-8"))["tabs"]]


@pytest.mark.timeout(120)
def test_take_over_waits_for_the_daemon_serving_the_file(tmp_path: Path) -> None:
    """V7-1: the file is read again once the daemon serving it has written its last.

    A registry kept the rows read at construction, so a daemon built
    while the last one still served published them over the newer ones.
    The file has one writer at a time (V7-R1): a registry that did not
    get the lock, and one that let it go, wrote their rows over those
    of the daemon serving the file.
    """
    path = tmp_path / "tabs.json"
    early = TabRegistry(path)  # built before the daemon wrote anything
    daemon = subprocess.Popen(
        [sys.executable, "-c", _SERVING_DAEMON, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
    )
    try:
        assert daemon.stdout is not None and daemon.stdin is not None
        assert daemon.stdout.readline() == "serving\n"
        # A daemon that does not let go is waited for no longer than asked;
        # the file is read, and stays that daemon's to write.
        started = time.monotonic()
        assert early.take_over(0.5) is True
        assert time.monotonic() - started >= 0.5
        assert [tab["tabId"] for tab in early.snapshot()] == ["served"]
        early.open_tab("unowned")
        early.flush()
        assert [tab["tabId"] for tab in early.snapshot()] == ["served", "unowned"]
        assert _ids_on_disk(path) == ["served"], "a second writer replaced the served rows"
        early.release()
        # One that is stopping is waited for, to its last write.
        successor = TabRegistry(path)
        daemon.stdin.write("\n")
        daemon.stdin.flush()
        assert successor.take_over(60) is True
        assert [tab["tabId"] for tab in successor.snapshot()] == ["served", "last"]
        # A second server of this process is not waited for: the first serves on, the writer.
        twin = TabRegistry(path)
        started = time.monotonic()
        assert twin.take_over(60) is False, "nothing changed in the file"
        assert time.monotonic() - started < 30
        successor.open_tab("current")
        twin.open_tab("twin")
        twin.release()
        assert _ids_on_disk(path) == ["served", "last", "current"]
        # Nor does a registry write once it has let the file go (a worker
        # that outlived the shutdown's wait): the file is its successor's.
        successor.release()
        heir = TabRegistry(path)
        assert heir.take_over(60) is False
        heir.open_tab("heir")
        successor.open_tab("late")
        successor.flush()
        assert _ids_on_disk(path) == ["served", "last", "current", "heir"]
        # The same registry serves again (a server started a second time): it reads, then writes.
        heir.release()
        assert successor.take_over(60) is True
        assert successor.take_over(60) is False, "its own lock kept it out"
        successor.open_tab("again")
        assert _ids_on_disk(path) == ["served", "last", "current", "heir", "again"]
        successor.release()
    finally:
        daemon.kill()
        daemon.wait()


@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="lists descriptors through /dev/fd")
def test_a_take_over_that_gets_no_lock_keeps_no_lock_file_open(tmp_path: Path) -> None:
    """V7-RR1: each attempt kept out by the server of its process left the lock file open.

    ``release`` closes the lock of the registry that has it, so the
    file an attempt without it had opened stayed open on the registry.
    """
    path = tmp_path / "tabs.json"
    owner, twin = TabRegistry(path), TabRegistry(path)
    owner.take_over(0)
    lock = os.stat(path.with_name("tabs.json.lock"))
    for _ in range(3):
        twin.take_over(0)
        twin.release()
    held = []
    for name in os.listdir("/dev/fd"):
        try:
            held.append(os.path.samestat(os.fstat(int(name)), lock))
        except OSError:  # the listing's own descriptor is closed by now
            pass
    assert held.count(True) == 1, "only the owner holds the lock file"
    owner.release()

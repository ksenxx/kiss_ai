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

import contextlib
import functools
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import CodeType, FrameType
from typing import IO, Any

import pytest

from kiss.core.file_lock import lock_exclusive
from kiss.core.utils import atomic_write_text
from kiss.server.tab_registry import OpenTabOutcome, TabRegistry
from kiss.tests.conftest import HOT_READER_PAUSE, wait_for
from kiss.tests.lock_injection import inject
from kiss.tests.server.conftest import run_workers

_WRITERS = 8
_ROUNDS = 150


def _open_close_loop(reg: TabRegistry, tag: str, first_read: threading.Event) -> None:
    """Open and close ``_ROUNDS`` tabs; after the first open, wait for the reader's first read."""
    title = f"title-{tag}-" + "x" * 190
    for i in range(_ROUNDS):
        tab_id = f"tab-{tag}-{i}"
        assert reg.open_tab(tab_id, title, f"/work/{tag}") is OpenTabOutcome.OPENED
        if i == 0:
            # The reader is reading by the time the writers publish the rest.
            assert first_read.wait(30), "the reader never read tabs.json"
        assert reg.close_tab(tab_id)


@pytest.mark.timeout(120)
def test_two_registry_instances_never_publish_a_torn_file(tmp_path: Path) -> None:
    path = tmp_path / "tabs.json"
    registries = [TabRegistry(path) for _ in range(_WRITERS)]
    first_read = threading.Event()
    stop = threading.Event()
    torn: list[str] = []
    left = [_WRITERS]
    left_lock = threading.Lock()

    def _writer(i: int) -> None:
        try:
            _open_close_loop(registries[i], str(i), first_read)
        finally:
            with left_lock:
                left[0] -= 1
                if not left[0]:
                    stop.set()

    def _reader() -> None:
        while not stop.is_set():
            time.sleep(HOT_READER_PAUSE)
            try:
                raw = path.read_text(encoding="utf-8")
            except (FileNotFoundError, PermissionError):
                # Not written yet — or, on Windows, opened in the few
                # milliseconds the writer's os.replace holds the name.
                continue
            try:
                doc = json.loads(raw)
            except json.JSONDecodeError:
                torn.append(raw)
                first_read.set()
                return
            if not isinstance(doc, dict) or not isinstance(doc.get("tabs"), list):
                torn.append(raw)
                first_read.set()  # the writers finish; the torn read fails the test
                return
            first_read.set()

    try:
        errors = run_workers(
            [_reader, *(functools.partial(_writer, i) for i in range(_WRITERS))], 100,
        )
    finally:
        stop.set()  # a writer wedged past the deadline leaves the reader reading
    assert torn == [], (
        f"BUG: torn tabs.json observed ({len(torn[0])} bytes): {torn[0][:80]!r}"
    )
    assert errors == []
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
# changes a tab (a task it stops) before it lets the file go.
_SERVING_DAEMON = """
import sys
from pathlib import Path
from kiss.server.tab_registry import TabRegistry
reg = TabRegistry(Path(sys.argv[1]))
reg.take_over(0)
reg.open_tab("served")
print("serving", flush=True)
sys.stdin.readline()
reg.open_tab("last")
reg.release()
sys.stdin.readline()
"""


def _append_line(stream: IO[str], lines: list[str]) -> None:
    lines.append(stream.readline())


def _append_take_over(reg: TabRegistry, outcomes: list[bool]) -> None:
    outcomes.append(reg.take_over(60))


def _waits_in(thread: threading.Thread, code: CodeType) -> bool:
    """Whether *thread* is running *code* now, at any depth of its stack."""
    frame = sys._current_frames().get(thread.ident or 0)
    while frame is not None and frame.f_code is not code:
        frame = frame.f_back
    return frame is not None


def _reap(daemon: subprocess.Popen[str]) -> None:
    """Kill *daemon*, close its pipes and wait a bounded time for it to exit."""
    daemon.kill()
    for pipe in (daemon.stdin, daemon.stdout):
        if pipe is not None:
            with contextlib.suppress(OSError):
                pipe.close()
    daemon.wait(timeout=30)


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
    with contextlib.ExitStack() as cleanup:
        daemon = subprocess.Popen(
            [sys.executable, "-c", _SERVING_DAEMON, str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
        )
        cleanup.callback(_reap, daemon)
        assert daemon.stdout is not None and daemon.stdin is not None
        lines: list[str] = []
        assert run_workers([functools.partial(_append_line, daemon.stdout, lines)], 60) == []
        assert lines == ["serving\n"]
        # Each registry lets the file go whatever fails (``release`` is idempotent);
        # the handoffs below stay explicit.
        cleanup.callback(early.release)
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
        # One that is stopping is waited for, to its last write: the
        # daemon is told to stop once the successor waits for the lock.
        successor = TabRegistry(path)
        cleanup.callback(successor.release)
        outcomes: list[bool] = []
        waiter = threading.Thread(
            target=_append_take_over, args=(successor, outcomes), daemon=True,
        )
        waiter.start()
        assert wait_for(functools.partial(_waits_in, waiter, lock_exclusive.__code__)), (
            "the successor never waited for the daemon's lock"
        )
        daemon.stdin.write("\n")
        daemon.stdin.flush()
        waiter.join(60)
        assert outcomes == [True]
        assert [tab["tabId"] for tab in successor.snapshot()] == ["served", "last"]
        # A second server of this process is not waited for: the first serves on, the writer.
        twin = TabRegistry(path)
        cleanup.callback(twin.release)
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
        cleanup.callback(heir.release)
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


@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="lists descriptors through /dev/fd")
def test_a_take_over_that_gets_no_lock_keeps_no_lock_file_open(tmp_path: Path) -> None:
    """V7-RR1: each attempt kept out by the server of its process left the lock file open.

    ``release`` closes the lock of the registry that has it, so the
    file an attempt without it had opened stayed open on the registry.
    """
    path = tmp_path / "tabs.json"
    owner, twin = TabRegistry(path), TabRegistry(path)
    with contextlib.ExitStack() as cleanup:
        cleanup.callback(owner.release)  # idempotent, as is the twin's
        cleanup.callback(twin.release)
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


# A daemon of another process that serves the file: it saves the tab that each line it
# reads names (the tab's id, chat, title, folder and user), and lets the file go at the end.
_SAVING_DAEMON = """
import json, sys
from pathlib import Path
from kiss.server.tab_registry import TabRegistry
reg = TabRegistry(Path(sys.argv[1]))
reg.take_over(0)
print("serving", flush=True)
for line in sys.stdin:
    tab, chat, title, folder, user = json.loads(line)
    reg.claim(tab, user)
    reg.update_tab(tab, chat_id=chat, title=title, work_dir=folder, create=True)
    print("saved", flush=True)
reg.release()
"""

_GUEST, _OTHER = "alice@example.com", "bob@example.com"
_BLANK = ("new chat", "")


def _save(reg: TabRegistry, tab: str, chat: str, title: str, folder: str) -> None:
    """Have *reg* keep the tab *tab* of the guest on the chat *chat*, with a title and a folder."""
    assert reg.claim(tab, _GUEST)
    reg.update_tab(tab, chat_id=chat, title=title, work_dir=folder, create=True)


def _told_by(rows: list[dict[str, str]], user: str = _GUEST) -> dict[str, tuple[str, str]]:
    """Return the title and the work folder of each tab of *user* among *rows*, by its id."""
    return {
        row["tabId"]: (row["title"], row["workDir"]) for row in rows if row.get("user") == user
    }


def _on_disk(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = json.loads(path.read_text(encoding="utf-8"))["tabs"]
    return rows


def _as_restored(*told: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return what was told as the history vault gives it back: the newest item of a ``tabId``."""
    return list({item["tabId"]: item for items in told for item in items}.values())


@pytest.mark.timeout(120)
def test_a_title_saved_after_a_registry_read_the_file_is_back_after_the_fill(
    tmp_path: Path,
) -> None:
    """F5: a registry that does not write the file blanked there what it had not kept.

    Such a registry blanks a guest's entries in the file itself once no daemon serves
    it, and gives back there what was kept (the guest locks their files, and unlocks
    them).  Kept was what its own tabs told: an entry that the daemon serving the file
    saved after this registry had read it was blanked with the others, so the title and
    the folder that the file had of it were gone.
    """
    path = tmp_path / "tabs.json"
    daemon = subprocess.Popen(
        [sys.executable, "-c", _SAVING_DAEMON, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
    )
    try:
        assert daemon.stdout is not None and daemon.stdin is not None
        assert daemon.stdout.readline() == "serving\n"
        saves = [
            ("both", "c1", "first title", "/work/both", _GUEST),
            ("same", "c2", "same title", "/work/same", _GUEST),
            ("bobs", "c3", "Bob's title", "/work/bob", _OTHER),
            None,  # here the registry reads the file, which the daemon serves on
            ("both", "c1", "saved title", "/work/both", _GUEST),
            ("late", "c4", "late title", "/work/late", _GUEST),
            ("bobs-late", "c5", "Bob's late title", "/work/bob", _OTHER),
        ]
        reader = TabRegistry(path)
        for save in saves:
            if save is None:
                reader.take_over(0.1)
                continue
            daemon.stdin.write(json.dumps(save) + "\n")
            daemon.stdin.flush()
            assert daemon.stdout.readline() == "saved\n"
        # Its own tabs change in memory alone: the tab both have (it shows another chat by
        # now, under another title), and one the file has not.
        reader.update_tab("both", chat_id="c7", title="unsaved title")
        _save(reader, "mine", "c6", "my title", "/work/mine")
        saved = {
            "both": ("saved title", "/work/both"),
            "same": ("same title", "/work/same"),
            "late": ("late title", "/work/late"),
        }
        own = {
            "both": ("unsaved title", "/work/both"),
            "same": saved["same"],
            "mine": ("my title", "/work/mine"),
        }
        bobs = _told_by(_on_disk(path), _OTHER)
        assert sorted(bobs) == ["bobs", "bobs-late"] and _BLANK not in bobs.values()
        # While the daemon serves the file, the entries there are that daemon's to keep.
        assert [item["tabId"] for item in reader.told(_GUEST)] == ["both", "same", "mine"]
        daemon.stdin.close()
        assert daemon.wait(60) == 0

        kept = reader.told(_GUEST)
        assert "Bob" not in json.dumps(kept)
        assert not reader.blank(_GUEST, kept[:-1]), "the tab whose title was not kept keeps it"
        assert _told_by(_on_disk(path)) == saved
        assert reader.blank(_GUEST, kept)
        # Away: neither the file nor the registry tells a title or a folder of the guest's.
        assert _told_by(_on_disk(path)) == dict.fromkeys(saved, _BLANK)
        assert _told_by(reader.snapshot()) == dict.fromkeys(own, _BLANK)
        assert reader.told(_GUEST) == [] and _told_by(_on_disk(path), _OTHER) == bobs

        assert reader.fill(_GUEST, _as_restored(kept))
        # Back: the file tells what was last saved in it, the registry's tabs what they told.
        assert _told_by(_on_disk(path)) == saved, "what the daemon saved after the read is lost"
        assert _told_by(reader.snapshot()) == own
        assert reader.told(_GUEST) == kept and _told_by(_on_disk(path), _OTHER) == bobs
        # Away again: the daemon that serves the file next gives its tabs what was saved,
        # not what a tab of the other registry told beside it.
        assert reader.blank(_GUEST, kept)
        successor = TabRegistry(path)
        successor.take_over(60)
        assert successor.fill(_GUEST, _as_restored(kept))
        assert _told_by(successor.snapshot()) == saved == _told_by(_on_disk(path))
        successor.release()
    finally:
        _reap(daemon)


def test_a_registry_that_does_not_write_the_file_blanks_there_only_what_was_kept(
    tmp_path: Path,
) -> None:
    """What the file tells beyond what was kept stays there, and the blank fails until it is kept.

    Whoever saved it between what the registry told and its blank: nothing is blanked
    that a fill could not give back.  So a fill of nothing kept leaves the file alone,
    whoever serves it: the file lacks nothing.
    """
    path = tmp_path / "tabs.json"
    reader, serving = TabRegistry(path), TabRegistry(path)
    reader.take_over(0)
    _save(reader, "tab", "c1", "a title", "/work/tab")
    assert [item["tabId"] for item in reader.told(_GUEST)] == ["tab"]  # as the file's writer
    reader.release()
    _save(reader, "mine", "c2", "my title", "/work/mine")  # in memory alone from here on
    own = {"tab": ("a title", "/work/tab"), "mine": ("my title", "/work/mine")}
    kept = reader.told(_GUEST)
    assert [item["tabId"] for item in kept[:1]] == ["tab"] and len(kept) == 2
    # A lock file that cannot be opened is as one that a daemon holds: the file's entries
    # are not this registry's to keep.
    lock = path.with_name("tabs.json.lock")
    lock.unlink()
    lock.mkdir()
    assert [item["tabId"] for item in reader.told(_GUEST)] == ["tab", "mine"]
    lock.rmdir()
    # A daemon that serves the file meanwhile saves a tab of the guest's: its own to blank.
    serving.take_over(60)
    _save(serving, "since", "c3", "saved since", "/work/since")
    told = {"tab": own["tab"], "since": ("saved since", "/work/since")}
    with pytest.raises(OSError, match="another daemon's to write"):
        reader.blank(_GUEST, kept)
    assert _told_by(_on_disk(path)) == told
    serving.release()
    # Once that daemon has let go: what was kept is blanked, the title saved since is not.
    with pytest.raises(OSError, match="what was not kept"):
        reader.blank(_GUEST, kept)
    assert _told_by(_on_disk(path)) == {**told, "tab": _BLANK}
    with pytest.raises(OSError, match="what was not kept"):
        reader.blank(_GUEST, [])
    since = reader.told(_GUEST)
    assert [item["tabId"] for item in since] == ["since"]
    assert reader.blank(_GUEST, since) and reader.blank(_GUEST, [])
    assert _told_by(_on_disk(path)) == dict.fromkeys(told, _BLANK)
    # While a daemon serves the file: nothing kept leaves the file alone, and what was kept
    # stays kept until the file can have it (the registry's own tabs have theirs meanwhile).
    serving.take_over(60)
    assert not reader.fill(_GUEST, [])
    with pytest.raises(OSError, match="another daemon's to write"):
        reader.fill(_GUEST, _as_restored(kept, since))
    assert _told_by(reader.snapshot()) == own
    assert _told_by(_on_disk(path)) == dict.fromkeys(told, _BLANK)
    serving.release()
    assert not reader.fill(_GUEST, _as_restored(kept, since)), "its own tabs have theirs"
    assert _told_by(_on_disk(path)) == told and _told_by(reader.snapshot()) == own

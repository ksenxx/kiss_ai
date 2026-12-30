# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from
#   kiss.tests.server.test_explorer_scm_commands and is intentionally
#   shadowed by test parameters of the same name)
"""End-to-end tests: the Explorer's ``upload``, a file of the viewer's computer dropped on a folder.

The page sends ``fsAction`` ``upload`` with the destination folder
(``path``), the file's ``name`` (which may hold the folders of a dropped
folder) and its bytes in base64 (``data``).  The tests write real files
in temp folders, call the real :func:`~kiss.server.fs_actions.fs_action`
and talk to a real daemon
(:class:`~kiss.tests.server.test_explorer_scm_commands.ExplorerHarness`)
over a real wss:// connection.  A profile hook stands in for an external
writer that changes the tree between the action's checks and its write,
at a fixed point, so the interleaving is the same on every run.

Not covered here: an upload by a guest of the machine.  A guest exists
only where the private ``multiuser`` module is installed, and the
released tests have no harness that makes one; the guest's write goes
through :func:`kiss.core.guest.open_file` and
:func:`kiss.core.guest.write_bytes`, whose owner forms these tests run.
"""

from __future__ import annotations

import base64
import logging
import os
import stat
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.core.locked import locked_call
from kiss.core.utils import _sharing_violation_may_clear
from kiss.server.fs_actions import MUTATION_LOCK, fs_action
from kiss.server.web_server import _OPEN_BINARY_MAX_BYTES, _UPLOAD_MAX_BYTES
from kiss.tests.conftest import IS_WINDOWS
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    _request,
    harness,  # noqa: F401  (module fixture used by param name)
)

_BINARY = bytes(range(256)) * 3 + b"\0\0\r\n\0"


@contextmanager
def _profiled(hook: Callable[[Any, str, Any], None]) -> Iterator[None]:
    """Run the block with *hook* as this thread's profiler, then put the previous one back."""
    prior = sys.getprofile()
    sys.setprofile(hook)
    try:
        yield
    finally:
        sys.setprofile(prior)


def _started_upload(
    folder: Path, name: str, data: bytes, **kw: Any,
) -> tuple[threading.Thread, list[dict[str, Any]]]:
    """Start :func:`_upload` on a daemon thread; return it and the list its reply goes to.

    Daemon, and joined with a bound by the tests: an upload stuck on a
    lock fails its test instead of holding pytest at exit.
    """
    results: list[dict[str, Any]] = []
    worker = threading.Thread(
        target=_upload_into, args=(results, folder, name, data), kwargs=kw, daemon=True,
    )
    worker.start()
    return worker, results


def _upload_into(
    results: list[dict[str, Any]], folder: Path, name: str, data: bytes, **kw: Any,
) -> None:
    """Upload *data* as *name* into *folder*; append the reply, or what it raised, to *results*."""
    try:
        results.append(_upload(folder, name, data, **kw))
    except Exception as exc:  # the test's comparison of *results* then shows it
        results.append({"raised": repr(exc)})


def _upload(folder: Path, name: str, data: bytes, **kw: Any) -> dict[str, Any]:
    """Upload *data* as *name* into *folder*, the workspace itself unless *kw* says otherwise."""
    kw.setdefault("root", str(folder))
    return fs_action("upload", str(kw.pop("dest_dir", folder)), name=name, data=data, **kw)


def _noted_for(path: Path, called: threading.Event, frame_locals: dict[str, Any]) -> bool:
    """Note a sharing-violation retry on *path* only (a :class:`Pause` matching, via partial).

    The upload also reads its config through the same retry helper; that
    call is for another path and must not count as meeting the reader.
    """
    if frame_locals.get("path") == path:
        called.set()
    return False


def _names(folder: Path) -> set[str]:
    """Every entry below *folder*, links not followed, as paths relative to it."""
    return {path.relative_to(folder).as_posix() for path in folder.rglob("*")}


def test_binary_bytes_are_written_exactly_with_new_file_permissions(folder: Path) -> None:
    result = _upload(folder, "blob.bin", _BINARY)
    assert result == {"ok": True, "path": str(folder / "blob.bin")}
    assert (folder / "blob.bin").read_bytes() == _BINARY
    assert fs_action("newFile", str(folder), name="made.txt", root=str(folder))["ok"]
    assert (folder / "blob.bin").stat().st_mode == (folder / "made.txt").stat().st_mode
    assert _names(folder) == {"blob.bin", "made.txt"}  # no staged file left


def test_a_nested_name_creates_its_folders(folder: Path) -> None:
    (folder / "have").mkdir()
    assert _upload(folder, "have/new/deeper/x.txt", b"X")["ok"]
    assert (folder / "have/new/deeper/x.txt").read_bytes() == b"X"
    assert _upload(folder, "have/y.txt", b"Y", dest_dir=folder)["ok"]
    assert _names(folder) == {
        "have", "have/new", "have/new/deeper", "have/new/deeper/x.txt", "have/y.txt",
    }


def test_empty_data_is_an_empty_file(folder: Path) -> None:
    assert _upload(folder, "empty", b"")["ok"]
    assert (folder / "empty").read_bytes() == b""


@pytest.mark.parametrize("kind", ["file", "dangling link"])
def test_an_entry_in_the_way_is_refused_with_exists(folder: Path, kind: str) -> None:
    entry = folder / "taken"
    if kind == "file":
        entry.write_bytes(b"OLD")
    else:
        entry.symlink_to(folder / "nowhere")
    result = _upload(folder, "taken", b"NEW")
    assert result == {"error": "A file or folder taken already exists", "exists": True}
    assert _names(folder) == {"taken"}
    if kind == "file":
        assert entry.read_bytes() == b"OLD"


def test_overwrite_replaces_the_file_in_one_step_and_keeps_the_rest(folder: Path) -> None:
    (folder / "keep.txt").write_text("KEEP")
    target = folder / "doc.txt"
    target.write_bytes(b"OLD CONTENT")
    target.chmod(0o750)
    refused = threading.Event()
    reader = target.open("rb")  # opened before
    upload: threading.Thread | None = None
    try:
        with Pause(_sharing_violation_may_clear.__code__, partial(_noted_for, target, refused)):
            upload, results = _started_upload(folder, "doc.txt", _BINARY, overwrite=True)
            if IS_WINDOWS:
                # Windows renames no file onto one that is open: the upload
                # waits for the reader to let go of the file.
                assert refused.wait(10), "the upload never met the open reader"
                assert upload.is_alive()
            else:
                upload.join(10)
                assert not refused.is_set()
            assert reader.read() == b"OLD CONTENT"  # still the old file, never truncated
    finally:
        reader.close()
        if upload is not None:
            upload.join(10)
    assert upload is not None and not upload.is_alive()
    assert results == [{"ok": True, "path": str(target)}]
    assert target.read_bytes() == _BINARY
    # Windows has no such bits: a file that may be written says 0o666.
    assert stat.S_IMODE(target.stat().st_mode) == (0o666 if IS_WINDOWS else 0o750)
    assert (folder / "keep.txt").read_text() == "KEEP"
    assert _names(folder) == {"doc.txt", "keep.txt"}


@pytest.mark.parametrize("dangling", [False, True])
def test_overwrite_of_a_link_replaces_the_link_not_its_target(
    folder: Path, dangling: bool,
) -> None:
    outside = folder / "outside"
    outside.mkdir()
    workspace = folder / "ws"
    workspace.mkdir()
    secret = outside / "secret.txt"
    if not dangling:
        secret.write_text("SECRET")
    (workspace / "link").symlink_to(secret)
    result = _upload(workspace, "link", b"NEW", overwrite=True)
    assert result == {"ok": True, "path": str(workspace / "link")}
    assert not (workspace / "link").is_symlink()
    assert (workspace / "link").read_bytes() == b"NEW"
    assert _names(outside) == (set() if dangling else {"secret.txt"})
    if not dangling:
        assert secret.read_text() == "SECRET"


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_folder_in_the_way_is_never_replaced(folder: Path, overwrite: bool) -> None:
    """Nor is the user asked whether to replace it: the refusal says no ``exists``."""
    (folder / "dir").mkdir()
    (folder / "dir" / "inside.txt").write_text("IN")
    result = _upload(folder, "dir", b"NEW", overwrite=overwrite)
    assert result == {"error": "A folder dir is in the way: a folder is not replaced by a file"}
    assert (folder / "dir" / "inside.txt").read_text() == "IN"


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_file_in_the_way_of_a_folder_of_the_name_stays(folder: Path, overwrite: bool) -> None:
    (folder / "f").write_text("FILE")
    assert _upload(folder, "f/x.txt", b"X", overwrite=overwrite) == {
        "error": "A file f is in the way of a folder",
    }
    assert (folder / "f").read_text() == "FILE"
    assert _names(folder) == {"f"}


@pytest.mark.parametrize("name", ["", ".", "..", "a/../b", "a//b", "../up", "x\0y", "a/"])
def test_an_invalid_name_gets_the_reply_new_file_gives(folder: Path, name: str) -> None:
    result = _upload(folder, name, b"X")
    assert result == fs_action("newFile", str(folder), name=name, root=str(folder))
    assert result == {"error": f"Not a valid name: {name!r}"}
    assert _names(folder) == set()


def test_an_unknown_action_is_still_refused(folder: Path) -> None:
    assert fs_action("uploads", str(folder), name="x", data=b"X", root=str(folder)) == {
        "error": "Unknown file action: uploads",
    }
    assert _names(folder) == set()


def test_nothing_is_written_outside_the_workspace(folder: Path) -> None:
    workspace, outside = folder / "ws", folder / "outside"
    workspace.mkdir()
    outside.mkdir()
    (workspace / "out").symlink_to(outside, target_is_directory=True)
    assert _upload(outside, "x.txt", b"X", root=str(workspace)) == {
        "error": f"upload failed: Not inside the workspace: {outside}",
    }
    assert _upload(workspace, "out/x.txt", b"X", root=str(workspace)) == {
        "error": "Not inside the folder: out/x.txt",
    }
    assert _upload(workspace / "out", "x.txt", b"X", root=str(workspace)) == {
        "error": f"upload failed: Not inside the workspace: {workspace / 'out'}",
    }
    assert _upload(workspace, "missing/x", b"X", dest_dir=workspace / "nope") == {
        "error": f"Not a folder: {workspace / 'nope'}",
    }
    assert _names(outside) == set()


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize(
    ("menu", "name", "swap"),
    [
        ("", "keep/sub/new/entry", "keep/sub"),
        ("keep/sub", "new/entry", "keep"),
        ("keep/sub", "entry", "keep"),
    ],
)
def test_a_folder_swapped_for_a_link_after_the_checks_is_not_entered(
    folder: Path, menu: str, name: str, swap: str, overwrite: bool,
) -> None:
    """An external writer moves a folder away and puts a link out of the workspace there.

    The swap comes at the upload's first opening or creating call, after
    its checks.  The folders are pinned only where ``os`` has ``O_PATH``
    and ``dir_fd`` (Linux); macOS and Windows keep the creation by path
    and with it this race, as ``newFile`` does there.
    """
    if not (hasattr(os, "O_PATH") and {os.open, os.mkdir} <= os.supports_dir_fd):
        pytest.skip("the folders are pinned only where os has O_PATH and dir_fd")
    parent, outside = folder / "allowed", folder / "outside"
    (parent / "keep" / "sub").mkdir(parents=True)
    (outside / "sub").mkdir(parents=True)
    swapped = False

    def editor(frame: Any, event: str, arg: Any) -> None:
        nonlocal swapped
        if not swapped and event == "c_call" and arg in (os.mkdir, os.open):
            swapped = True
            (parent / swap).rename(parent / "moved")
            (parent / swap).symlink_to(outside, target_is_directory=True)

    with _profiled(editor):
        result = _upload(parent / menu, name, b"X", root=str(parent), overwrite=overwrite)
    assert swapped and "error" in result, result
    assert not list(folder.rglob("entry"))
    assert _names(outside) == {"sub"}


@pytest.mark.parametrize(
    ("name", "made", "reply"),
    [
        ("race.txt", "file", {"error": "A file or folder race.txt already exists", "exists": True}),
        (
            "race", "folder",
            {"error": "A folder race is in the way: a folder is not replaced by a file"},
        ),
    ],
)
def test_a_name_taken_while_the_file_is_written_is_kept(
    folder: Path, name: str, made: str, reply: dict[str, Any],
) -> None:
    """Another program creates the name after the check: its entry stays, nothing is staged.

    A folder gets the reply of a folder there from the start, without
    ``exists``: asking to replace it would be in vain.
    """
    entry = folder / name
    taken = False

    def other_program(frame: Any, event: str, arg: Any) -> None:
        nonlocal taken
        if not taken and event == "call" and frame.f_code.co_name == "_rename_noreplace":
            taken = True
            if made == "file":
                entry.write_text("OTHER")
            else:
                entry.mkdir()

    with _profiled(other_program):
        result = _upload(folder, name, b"MINE")
    assert taken and result == reply
    assert (entry.read_text() == "OTHER") if made == "file" else entry.is_dir()
    assert _names(folder) == {name}


@pytest.mark.parametrize("kind", ["file", "link"])
def test_a_failed_replacement_leaves_no_staged_file(folder: Path, kind: str) -> None:
    """A folder takes the entry's place before the rename: it stays, and nothing is staged."""
    entry = folder / "doc.txt"
    if kind == "file":
        entry.write_text("OLD")
    else:
        entry.symlink_to(folder / "nowhere")

    replaced = False

    def writer(frame: Any, event: str, arg: Any) -> None:
        nonlocal replaced
        if not replaced and event == "c_call" and arg is os.replace:
            replaced = True
            entry.unlink()
            entry.mkdir()

    with _profiled(writer):
        result = _upload(folder, "doc.txt", b"NEW", overwrite=True)
    assert replaced, "the upload never replaced the entry"
    assert result == {"error": "A folder doc.txt is in the way: a folder is not replaced by a file"}
    assert entry.is_dir()
    assert _names(folder) == {"doc.txt"}


def _waits_for_mutation_lock(thread: threading.Thread) -> bool:
    """Whether *thread* gets into ``locked_call`` for :data:`MUTATION_LOCK` within 10 s."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        frame = sys._current_frames().get(thread.ident or -1)
        while frame is not None:
            if frame.f_code is locked_call.__code__ and frame.f_locals.get("lock") is MUTATION_LOCK:
                return True
            frame = frame.f_back
        time.sleep(0.01)
    return False


def test_an_upload_waits_for_the_tree_lock(folder: Path) -> None:
    worker: threading.Thread | None = None
    MUTATION_LOCK.acquire()
    try:
        worker, results = _started_upload(folder, "a", b"A")
        assert _waits_for_mutation_lock(worker), "the upload never came for the tree lock"
        worker.join(0.1)
        assert worker.is_alive() and results == [] and not (folder / "a").exists()
    finally:
        MUTATION_LOCK.release()
        if worker is not None:
            worker.join(10)
            # Checked here so a failed assertion above still reports a stuck
            # upload; raising in finally chains the earlier error.
            assert not worker.is_alive(), "the upload did not finish"
    assert results == [{"ok": True, "path": str(folder / "a")}]


def _command(folder: Path, name: str, **cmd: Any) -> dict[str, Any]:
    """An ``upload`` command for *name* into *folder*, the Explorer's root."""
    return {
        "type": "fsAction", "action": "upload", "tabId": "t-up", "token": "up:1",
        "workDir": str(folder), "path": str(folder), "name": name, **cmd,
    }


def _send(harness: ExplorerHarness, cmd: dict[str, Any]) -> dict[str, Any]:
    """Send *cmd* to the daemon; return its ``fsResult``."""
    return _request(harness, cmd, "fsResult")


def test_the_daemon_writes_the_file_and_echoes_the_command(
    harness: ExplorerHarness, folder: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    data = _BINARY + b"a marker no log may hold"
    encoded = base64.b64encode(data).decode()
    with caplog.at_level(logging.DEBUG):
        reply = _send(harness, _command(folder, "sub/blob.bin", data=encoded))
    assert reply == {
        "type": "fsResult", "workDir": str(folder), "tabId": "t-up", "token": "up:1",
        "action": "upload", "path": str(folder / "sub" / "blob.bin"), "ok": True,
    }
    assert (folder / "sub" / "blob.bin").read_bytes() == data
    assert not [r for r in caplog.records if encoded[:64] in r.getMessage()]
    taken = _send(harness, _command(folder, "sub/blob.bin", data="TkVX"))
    assert taken["exists"] is True
    assert taken["error"] == "A file or folder sub/blob.bin already exists"
    replaced = _send(harness, _command(folder, "sub/blob.bin", data="TkVX", overwrite=True))
    assert replaced["ok"] is True
    assert (folder / "sub" / "blob.bin").read_bytes() == b"NEW"
    # Another action's reply keeps its keys.
    made = _send(harness, {**_command(folder, "made.txt"), "action": "newFile"})
    assert made == {
        "type": "fsResult", "workDir": str(folder), "tabId": "t-up", "token": "up:1",
        "action": "newFile", "path": str(folder / "made.txt"), "ok": True,
    }


@pytest.mark.parametrize("data", ["abc", "YQ", "@@@@", "YQ==\n", "é", None, 5, True, ["YQ=="]])
def test_data_that_is_not_base64_text_is_refused(
    harness: ExplorerHarness, folder: Path, data: Any,
) -> None:
    cmd = _command(folder, "x.bin", data=data)
    if data is None:
        del cmd["data"]
    reply = _send(harness, cmd)
    assert reply["error"] == "upload failed: the data is not base64", reply
    assert _names(folder) == set()


def test_a_file_above_the_upload_cap_is_refused(harness: ExplorerHarness, folder: Path) -> None:
    """An upload takes 32 MiB, more than a download gives: a chat file of 25 MiB is stored."""
    assert _OPEN_BINARY_MAX_BYTES < _UPLOAD_MAX_BYTES == 32 * 1024 * 1024
    at_cap = base64.b64encode(b"\1" * _UPLOAD_MAX_BYTES).decode()
    assert _send(harness, _command(folder, "at.bin", data=at_cap))["ok"] is True
    assert (folder / "at.bin").stat().st_size == _UPLOAD_MAX_BYTES
    above = base64.b64encode(b"\1" * (_UPLOAD_MAX_BYTES + 1)).decode()
    reply = _send(harness, _command(folder, "big.bin", data=above))
    assert reply["error"] == "File too large to upload: big.bin (the limit is 32 MB)"
    assert _names(folder) == {"at.bin"}
    # A download keeps its own limit: the stored file is beyond it, and is not sent.
    opened = _request(
        harness,
        {
            "type": "openFile", "path": str(folder / "at.bin"), "workDir": str(folder),
            "download": True,
        },
        "fileContent",
    )
    assert "base64" not in opened, sorted(opened)
    assert opened["error"] == f"File too large to display: {folder / 'at.bin'}"


def test_the_daemon_refuses_a_folder_outside_the_explorer_root(
    harness: ExplorerHarness, folder: Path,
) -> None:
    workspace, outside = folder / "ws", folder / "outside"
    workspace.mkdir()
    outside.mkdir()
    (workspace / "out").symlink_to(outside, target_is_directory=True)
    for path in (outside, workspace / "out"):
        reply = _send(harness, _command(workspace, "x", data="WA==", path=str(path)))
        assert reply["error"] == f"Not inside the workspace: {path}", reply
    reply = _send(harness, _command(workspace, "x", data="WA==", path=str(workspace / "gone")))
    assert reply["error"] == f"Not found: {workspace / 'gone'}"
    assert _names(outside) == set()

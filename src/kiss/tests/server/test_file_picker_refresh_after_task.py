# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: after an agent task finishes, the ``@``-mention
file index must reflect files the agent created or deleted on disk
inside ``work_dir``.

The index is built lazily on the first ``@``-mention for a given
root and used to be refreshed only on cold start, daemon
``setWorkDir``, or an explicit refresh request — so any files the
agent created or deleted during its turn never reached it.  The next
``@``-mention served stale suggestions: brand-new files (e.g. the
test file the agent just authored) were invisible and deleted files
lingered.

This test reproduces the bug by:

1. warming the index with a ``getFiles`` command,
2. simulating an agent run that creates ``new_file.py`` and deletes
   the previously-existing ``old_file.py`` inside the work_dir,
3. invoking the task-completion hook the production task runner
   fires at the end of every ``_run_task_inner`` cleanup,
4. asserting the next ``getFiles`` returns the post-task file set
   (``new_file.py`` present, ``old_file.py`` absent).

The hook must NOT broadcast an unsolicited ``files`` event: a reply
stamped ``conn_id="", prefix=""`` would be accepted by every client
whose picker shows a bare ``@`` — including windows rooted at a
DIFFERENT work_dir — overwriting their picker with files from this
task's workspace (fixer-5 F5-03/R5-03).  The refreshed index is
served by the next ``getFiles`` instead.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from kiss.server.file_index import FileIndexRegistry, FileView
from kiss.tests.server.conftest import file_names, local_view
from kiss.tests.server.test_file_index import _Server

_Workspace = tuple[str, _Server]


def _wait_for_view(
    registry: FileIndexRegistry, work_dir: str, containing: str, timeout: float = 5.0,
) -> FileView:
    """Poll until the view of *work_dir* lists *containing* and return it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        view = local_view(registry, work_dir)
        if view is not None and containing in view:
            return view
        time.sleep(0.01)
    view = local_view(registry, work_dir)
    raise AssertionError(
        f"{containing!r} never appeared in the index of {work_dir}; "
        f"got {None if view is None else view.paths}"
    )


@pytest.fixture()
def workspace(tmp_path: Path) -> Iterator[_Workspace]:
    """Yield ``(work_dir, daemon)`` for a daemon pinned to a temp dir.

    The work_dir holds a single ``old_file.py``.  The agent simulation
    creates ``new_file.py`` and deletes ``old_file.py``, so both names
    uniquely identify which side of the refresh a file came from.  The
    server's file-index registry is a private one whose home is an
    empty directory, so the work_dir is a root of its own and nothing
    outside ``tmp_path`` is scanned.  ``daemon`` records every
    ``printer.broadcast`` call under a lock (replies may arrive from
    the registry's worker thread).
    """
    wd = tmp_path / "work"
    wd.mkdir()
    (wd / "old_file.py").write_text("# old file content\n")
    home = tmp_path / "home"
    home.mkdir()

    daemon = _Server(tmp_path, home, str(wd), [])
    try:
        yield str(wd), daemon
    finally:
        daemon.server._file_index.stop()


def test_file_index_refreshes_after_task_completion(
    workspace: _Workspace,
) -> None:
    """End-to-end: the ``@``-mention index must update after an agent
    task that created and deleted files.

    1. Warm the index via ``getFiles`` — asserts the pre-task baseline.
    2. Simulate the agent: create ``new_file.py``, delete ``old_file.py``.
    3. Fire the task-completion hook the production task runner calls
       at the tail of ``_run_task_inner``.
    4. Wait for the index to refresh — WITHOUT any unsolicited
       ``files`` broadcast (which other-workspace pickers would
       wrongly accept).
    5. Issue another ``getFiles`` — it must serve the new list.
    """
    wd, daemon = workspace
    server = daemon.server

    server._handle_command(
        {"type": "getFiles", "prefix": "", "workDir": wd},
    )
    warm_names = file_names(daemon.wait_populated())
    assert "./old_file.py" in warm_names
    assert "./new_file.py" not in warm_names

    (Path(wd) / "./new_file.py").write_text("# new\n")
    (Path(wd) / "./old_file.py").unlink()

    daemon.clear()
    server._refresh_files_after_task(wd)

    view = _wait_for_view(server._file_index, wd, "new_file.py")
    assert "old_file.py" not in view, view.paths
    daemon.idle()
    assert daemon.files_events() == [], (
        "the post-task refresh must not broadcast an unsolicited "
        f"files event (cross-workspace stale picker); got {daemon.files_events()}"
    )

    daemon.clear()
    server._handle_command(
        {"type": "getFiles", "prefix": "", "workDir": wd},
    )
    second_names = file_names(daemon.wait_populated())
    assert "./new_file.py" in second_names
    assert "./old_file.py" not in second_names


def test_refresh_is_silent_when_no_files_added_or_removed(
    workspace: _Workspace,
) -> None:
    """When the agent only *modified* existing files (no creation or
    deletion), the hook must not broadcast a ``files`` event and the
    index must keep listing the same entries.

    Modifications never change the picker's list, so a broadcast
    would only push a no-op event to every connected client.
    """
    wd, daemon = workspace
    server = daemon.server

    server._handle_command(
        {"type": "getFiles", "prefix": "", "workDir": wd},
    )
    assert "./old_file.py" in file_names(daemon.wait_populated())

    (Path(wd) / "old_file.py").write_text("# modified\n")

    daemon.clear()
    server._refresh_files_after_task(wd)
    daemon.idle()

    view = local_view(server._file_index, wd)
    assert view is not None and view.paths == ["old_file.py"]
    files_events = daemon.files_events()
    assert files_events == [], (
        "Hook must not broadcast a files event when the file set is "
        f"unchanged; got {files_events}"
    )


def test_refresh_no_op_when_index_never_built(
    workspace: _Workspace,
) -> None:
    """When no ``@``-mention picker has ever opened on *work_dir*,
    the hook must be a no-op: there is nothing to keep fresh, and
    the next ``getFiles`` will scan from scratch anyway.
    """
    wd, daemon = workspace
    registry = daemon.server._file_index

    assert local_view(registry, wd) is None

    (Path(wd) / "new_file.py").write_text("# new\n")
    daemon.server._refresh_files_after_task(wd)

    # A refresh of an unknown root never queues a build: the fresh
    # registry has not even started its worker.
    assert registry._worker is None
    assert registry._pending == {}
    assert wd not in registry._indexes
    assert local_view(registry, wd) is None
    assert daemon.files_events() == []

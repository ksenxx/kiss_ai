# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: the ``@``-mention file picker must list files
relative to the *active chat tab's* ``work_dir``, not the daemon-wide
``AgentServer.work_dir``.

Each chat tab in the extension/webapp UI can be pinned to its own
working directory (set from background-task events the agent emits
while it runs).  When the user types ``@`` in the chat-input textbox
the frontend posts a ``getFiles`` command that must scope the file
index to that tab's directory so a user editing in tab A (rooted at
``/proj-a``) doesn't see suggestions from the unrelated tab B (rooted
at ``/proj-b``).

These tests drive ``AgentServer._handle_command`` directly with
``{"type": "getFiles", "workDir": ...}`` payloads and verify the
emitted ``files`` event reflects the requested directory regardless
of the daemon-wide ``work_dir``.  They also verify the
``FileIndexRegistry`` builds an index per root so two tabs rooted at
different folders never share results.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.tests.server.conftest import file_names, local_view
from kiss.tests.server.test_file_index import _Server, _wait

_Picker = tuple[str, str, _Server]


def _first_reply_per_tab(daemon: _Server) -> dict[str, dict[str, Any]]:
    """The first non-loading ``files`` reply of each tab, keyed by tab id."""
    replies: dict[str, dict[str, Any]] = {}
    for e in daemon.populated():
        replies.setdefault(str(e.get("tabId")), e)
    return replies


@pytest.fixture()
def picker(tmp_path: Path) -> Iterator[_Picker]:
    """Yield ``(a, b, daemon)``: two workspaces and a daemon on ``a``.

    Folder ``a`` contains only ``alpha.txt``; folder ``b`` contains
    only ``beta.txt``.  Each filename uniquely identifies which
    folder an index picked up so assertions can match without
    ambiguity.  The server's file-index registry is a private one
    whose home is an empty directory, so both workspaces are roots
    of their own and nothing outside ``tmp_path`` is scanned.
    ``daemon`` records every ``printer.broadcast`` call under a lock
    (the populated reply arrives from the registry's worker thread
    while the test polls from the main thread).
    """
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "alpha.txt").write_text("alpha")
    (b / "beta.txt").write_text("beta")
    home = tmp_path / "home"
    home.mkdir()

    daemon = _Server(tmp_path, home, str(a), [])
    try:
        yield str(a), str(b), daemon
    finally:
        daemon.server._file_index.stop()


def test_get_files_uses_explicit_work_dir_overriding_daemon_default(
    picker: _Picker,
) -> None:
    """``getFiles`` with ``workDir=b`` must index folder B even when
    the daemon-wide ``work_dir`` is folder A.

    Reproduces the bug: previously the handler ignored ``workDir``
    on the command and always scanned ``self.work_dir``, so every
    tab's file picker leaked the daemon-wide files regardless of
    which folder the tab was tied to.
    """
    _a, b, daemon = picker

    daemon.server._handle_command(
        {"type": "getFiles", "prefix": "", "workDir": b},
    )
    files = file_names(daemon.wait_populated())
    assert "./beta.txt" in files, (
        f"workDir=b must index folder B; got {files}"
    )
    assert "./alpha.txt" not in files, (
        f"folder A files must not leak when workDir=b; got {files}"
    )


def test_get_files_per_tab_indexes_are_independent(
    picker: _Picker,
) -> None:
    """Two tabs pointed at different folders must each get their own
    file list — no cross-contamination from a shared index.

    Two tabs on their own connections send cold ``getFiles`` commands
    for different ``workDir`` values before either index is built;
    each tab's reply must carry its own tab, connection and folder and
    list only that folder's files.  Then checks the registry holds
    one index per root, each listing only its own files, and
    re-queries directory A: with its index warm the reply must be
    sent before ``_handle_command`` returns (no ``loading``
    placeholder) and still be folder-A only.
    """
    a, b, daemon = picker
    server = daemon.server

    # The registry worker is held on another root while both requests
    # arrive, so both are outstanding at once.
    entered, gate = threading.Event(), threading.Event()
    unrelated = str(daemon.tmp_path / "unrelated")
    daemon.hold_worker(entered, gate)
    try:
        assert entered.wait(10.0), "the registry worker never ran the holding job"
        server._handle_command(
            {"type": "getFiles", "prefix": "", "workDir": a, "connId": "ca", "tabId": "ta"},
        )
        server._handle_command(
            {"type": "getFiles", "prefix": "", "workDir": b, "connId": "cb", "tabId": "tb"},
        )
        held = [(e["tabId"], e.get("loading")) for e in daemon.files_events()]
        assert held == [("ta", True), ("tb", True)], held
    finally:
        gate.set()
    _wait(lambda: {"ta", "tb"} <= _first_reply_per_tab(daemon).keys())
    replies = _first_reply_per_tab(daemon)
    for tab, conn, folder, own, other in (
        ("ta", "ca", a, "./alpha.txt", "./beta.txt"),
        ("tb", "cb", b, "./beta.txt", "./alpha.txt"),
    ):
        reply = replies[tab]
        assert (reply["connId"], reply["workDir"]) == (conn, folder), reply
        files = file_names(reply)
        assert own in files and other not in files, (tab, files)

    registry = server._file_index
    assert set(registry._indexes) == {a, b, unrelated}
    view_a = local_view(registry, a)
    view_b = local_view(registry, b)
    assert view_a is not None and view_b is not None
    assert "alpha.txt" in view_a and "beta.txt" not in view_a
    assert "beta.txt" in view_b and "alpha.txt" not in view_b

    daemon.clear()
    server._handle_command(
        {"type": "getFiles", "prefix": "", "workDir": a, "connId": "ca", "tabId": "ta"},
    )
    warm = daemon.files_events()
    assert [(e.get("loading"), e["tabId"]) for e in warm] == [(None, "ta")], (
        f"a warm index must answer synchronously; got {warm}"
    )
    assert "./alpha.txt" in file_names(warm[0])
    assert "./beta.txt" not in file_names(warm[0])


def test_every_files_reply_echoes_the_work_dir_it_was_asked_for(
    picker: _Picker,
) -> None:
    """The placeholder and the cold-index reply both carry the directory asked for.

    A16-3: the page keeps only a reply stamped with the directory its
    tab browses *now*.  Without the stamp a surface that adopted another
    surface's workspace pick while its ``@`` query was still building
    the old workspace's index rendered the old workspace's files under
    the new one (the reply matched on tab, machine and prefix alone).
    A request for the daemon-wide directory (``""``) gets that
    directory back as ``configData`` spells it, which is what the page
    compares against once the config arrived (a page that typed ``@``
    before it sent ``""``).
    """
    _a, b, daemon = picker

    daemon.server._handle_command(
        {"type": "getFiles", "prefix": "", "workDir": b, "connId": "c1", "tabId": "t1"},
    )
    daemon.wait_populated()
    replies = daemon.files_events()
    assert [bool(e.get("loading")) for e in replies] == [True, False], replies
    assert [e.get("workDir") for e in replies] == [b, b], replies

    daemon.clear()
    daemon.server._handle_command({"type": "getFiles", "prefix": "", "workDir": ""})
    populated = daemon.wait_populated()
    assert populated["workDir"] == daemon.server.work_dir != ""


def test_get_files_falls_back_to_daemon_work_dir_when_workdir_missing(
    picker: _Picker,
) -> None:
    """A ``getFiles`` command without ``workDir`` must fall back to
    the daemon-wide ``work_dir`` (legacy behaviour).

    This guards against breaking any code path that hasn't been
    updated to stamp ``workDir`` (e.g. older clients) — the handler
    must still serve files, just from the daemon's default folder.
    """
    _a, _b, daemon = picker

    daemon.server._handle_command({"type": "getFiles", "prefix": ""})
    files = file_names(daemon.wait_populated())
    assert "./alpha.txt" in files, (
        f"missing workDir must fall back to daemon work_dir; got {files}"
    )


def test_get_files_empty_string_workdir_falls_back_to_daemon_work_dir(
    picker: _Picker,
) -> None:
    """An explicit empty-string ``workDir`` must also fall back.

    The frontend's ``workDirForTab`` helper returns ``''`` when a
    tab has not yet received a background-task event setting its
    ``workDir``, so the handler must treat an empty string the
    same as a missing field — and never index folder B.
    """
    _a, b, daemon = picker

    daemon.server._handle_command(
        {"type": "getFiles", "prefix": "", "workDir": ""},
    )
    files = file_names(daemon.wait_populated())
    assert "./alpha.txt" in files
    assert "./beta.txt" not in files, (
        f"empty workDir must NOT index folder B; got {files}"
    )
    assert b not in daemon.server._file_index._indexes
    assert local_view(daemon.server._file_index, b) is None

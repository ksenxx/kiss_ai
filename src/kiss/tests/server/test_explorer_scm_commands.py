# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the ``listDir`` / ``gitStatus`` / ``gitLog`` commands.

The remote webapp's activity bar (Tasks / Explorer / Source Control)
drives these three commands: the Explorer view lists folders with
``listDir`` (reply ``dirListing``), the Source Control view reads the
working tree with ``gitStatus`` and the commit graph with ``gitLog``.
Every test here talks to a REAL :class:`RemoteAccessServer` over real
``wss://`` and to a REAL git repository built in a temp dir — no mocks.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Coroutine, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from websockets.asyncio.client import connect

import kiss.core.user_config as vc
from kiss.server.explorer import (
    DIR_LISTING_MAX_ENTRIES,
    GIT_LOG_DEFAULT_LIMIT,
    GIT_LOG_MAX_LIMIT,
    birth_time,
    list_directory,
    parse_git_log,
    parse_porcelain_status,
)
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import is_root, posix_only
from kiss.tests.local_ws import _generate_self_signed_cert
from kiss.tests.server.conftest import (
    find_free_port,
    no_verify_ssl,
    redirect_persistence,
    restore_persistence,
)


def _wait_past(path: Path, probes: Path) -> None:
    """Return once a file written now gets later timestamps than *path* has.

    A new file is created in the folder *probes* until its modification
    and change times both pass *path*'s (a file system of coarse
    timestamps takes up to its resolution; a fresh file each time, as
    where ``st_ctime`` is the creation time a rewrite never advances
    it); the test is skipped when none does within 5 seconds.
    """
    then = path.stat()
    deadline = time.monotonic() + 5
    attempt = 0
    while time.monotonic() < deadline:
        attempt += 1
        probe = probes / f"probe-{attempt}"
        probe.write_text("probe")
        now = probe.stat()
        if now.st_mtime_ns > then.st_mtime_ns and now.st_ctime_ns > then.st_ctime_ns:
            return
        time.sleep(0.01)
    pytest.skip("the file system gives files written apart the same timestamps")


def _git(repo: Path, *args: str) -> str:
    """Run ``git *args`` in *repo* with a scrubbed, deterministic environment.

    Author/committer identity and dates are pinned, the user's global
    and system git config are ignored (no signing, hooks or templates
    leak in), and repo-scoped ``GIT_*`` variables of the calling
    process are dropped.  Returns git's stdout.
    """
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith("GIT_") or k == "GIT_EXEC_PATH"
    }
    env.update(
        {
            "GIT_AUTHOR_NAME": "Test Author",
            "GIT_AUTHOR_EMAIL": "author@example.com",
            "GIT_COMMITTER_NAME": "Test Author",
            "GIT_COMMITTER_EMAIL": "author@example.com",
            "GIT_AUTHOR_DATE": "2026-01-02T03:04:05+00:00",
            "GIT_COMMITTER_DATE": "2026-01-02T03:04:05+00:00",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        }
    )
    result = subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
         *args],
        cwd=repo, env=env, check=True, capture_output=True, text=True,
        timeout=60,
    )
    return result.stdout


def build_repo(repo: Path) -> dict[str, str]:
    """Create a small repository with two commits, a merge and a dirty tree.

    History (newest first)::

        merge   Merge branch 'feature'          (2 parents)
        feat    feature: add feature.txt        (on branch feature)
        second  second: rename a.txt -> b.txt, add dir/nested.py
        first   first: add a.txt, README.md

    Working tree after the commits: ``README.md`` modified (unstaged),
    ``dir/nested.py`` modified and staged, ``untracked.txt`` untracked,
    ``b.txt`` deleted (unstaged).

    Returns:
        A mapping of commit labels to full shas.
    """
    # newline="\n": the tests compare working-tree contents byte for byte
    # against LF strings, and Windows would otherwise write CRLF.
    _git(repo, "init", "-q", "-b", "main")
    (repo / "a.txt").write_text("a\n", newline="\n")
    (repo / "README.md").write_text("# readme\n", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "first: add a.txt, README.md")
    first = _git(repo, "rev-parse", "HEAD").strip()
    _git(repo, "mv", "a.txt", "b.txt")
    (repo / "dir").mkdir()
    (repo / "dir" / "nested.py").write_text("x = 1  # nested-sentinel-4f2a\n", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "second: rename a.txt -> b.txt")
    second = _git(repo, "rev-parse", "HEAD").strip()
    _git(repo, "checkout", "-q", "-b", "feature")
    (repo / "feature.txt").write_text("feature-file-sentinel-7c1e\n", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "feature: add feature.txt")
    feat = _git(repo, "rev-parse", "HEAD").strip()
    _git(repo, "checkout", "-q", "main")
    (repo / "main-only.txt").write_text("m\n", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "main: add main-only.txt")
    main_only = _git(repo, "rev-parse", "HEAD").strip()
    _git(repo, "merge", "-q", "--no-ff", "-m", "Merge branch 'feature'", "feature")
    merge = _git(repo, "rev-parse", "HEAD").strip()
    _git(repo, "tag", "v1")
    # Dirty working tree.
    (repo / "README.md").write_text("# readme changed\n", newline="\n")
    (repo / "dir" / "nested.py").write_text("x = 2  # nested-sentinel-4f2a\n", newline="\n")
    _git(repo, "add", "dir/nested.py")
    (repo / "untracked.txt").write_text("u\n", newline="\n")
    (repo / "b.txt").unlink()
    return {
        "first": first,
        "second": second,
        "feat": feat,
        "main_only": main_only,
        "merge": merge,
    }


class ExplorerHarness:
    """A real RemoteAccessServer whose work dir is a real git repository.

    Every resource registers its own undo on ``_cleanup`` as soon as it
    is taken, so a construction that fails part-way unwinds what it
    took (and :meth:`stop` unwinds it all), in reverse order.
    """

    def __init__(self) -> None:
        self._cleanup = contextlib.ExitStack()
        try:
            self._start()
        except BaseException:
            self._cleanup.close()
            raise

    def _start(self) -> None:
        # Canonical (symlink-free): the daemon reports paths it has
        # resolved (fileContent/fileSaved, git worktree roots), so a
        # symlinked temp dir (macOS /var -> /private/var) would make
        # the paths tests compare differ from the ones they created.
        self.tmpdir = os.path.realpath(tempfile.mkdtemp(prefix="kiss-explorer-scm-"))
        self._cleanup.callback(shutil.rmtree, self.tmpdir, ignore_errors=True)
        tmp = Path(self.tmpdir)
        self._cleanup.callback(restore_persistence, redirect_persistence(tmp))
        self._cleanup.callback(_restore_config_paths, vc.CONFIG_DIR, vc.CONFIG_PATH)
        vc.CONFIG_DIR = tmp / "config"
        vc.CONFIG_PATH = vc.CONFIG_DIR / "config.json"

        self.work_dir = tmp / "repo"
        self.work_dir.mkdir()
        self.shas = build_repo(self.work_dir)
        # A plain (non-git) folder beside the repo, and hidden entries
        # the Explorer must skip.
        self.plain_dir = tmp / "plain"
        self.plain_dir.mkdir()
        (self.plain_dir / "only.txt").write_text("only\n")
        # Excluded from git status (info/exclude) so the Source Control
        # tests see exactly the four changes build_repo left behind; the
        # Explorer must skip it on its own.  ``inside`` is the folder
        # the ``inside_dir`` fixture makes for one test.
        (self.work_dir / ".DS_Store").write_bytes(b"\x00")
        (self.work_dir / ".git" / "info" / "exclude").write_text(".DS_Store\n/inside/\n")

        certfile = tmp / "cert.pem"
        keyfile = tmp / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        self.port = find_free_port()
        self.base_url = f"https://127.0.0.1:{self.port}"
        self.ws_url = f"wss://127.0.0.1:{self.port}/ws"
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=self.port,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=tmp / "remote-url.json",
            local_endpoint_file=tmp / "sorcar-local.json",
            work_dir=str(self.work_dir),
        )
        self.local_token = self.server.local_token
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self.loop.run_forever, daemon=True,
        )
        self._cleanup.callback(self._close_loop)
        self._thread.start()
        # Join the work the loop started in threads (status probes)
        # before the loop closes under it; registered before the server
        # so it runs after the server's stop.
        self._cleanup.callback(self.run, self.loop.shutdown_default_executor())
        # Registered before the start: one that fails part-way is stopped too.
        self._cleanup.callback(self.run, self.server.stop_async())
        self.run(self.server.start_async())

    def _close_loop(self) -> None:
        """Stop the loop's thread and close the loop once it has stopped."""
        if self._thread.is_alive():
            self.loop.call_soon_threadsafe(self.loop.stop)
            self._thread.join(timeout=30)
        if not self.loop.is_running():
            self.loop.close()

    def run(self, coro: Coroutine[Any, Any, Any]) -> Any:
        """Run *coro* on the server loop and return its result.

        Raises:
            TimeoutError: *coro* ran 60 s; it is cancelled on the loop
                first, so it does not go on beside later tests.
        """
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            return future.result(60)
        except TimeoutError:
            future.cancel()
            raise

    def stop(self) -> None:
        """Stop the server, its loop, and restore redirected globals."""
        self._cleanup.close()


_SEND_WITH_TOKEN_JS = """(token => {
  const send = WebSocket.prototype.send;
  WebSocket.prototype.send = function (data) {
    const auth = typeof data === 'string' && data.startsWith('{"type":"auth"');
    return send.call(this, auth ? JSON.stringify({...JSON.parse(data), token}) : data);
  };
})"""


def sign_in_as_owner(context: Any, harness: Any) -> None:
    """Make the pages of the browser *context* sign in with the local token of *harness*.

    The daemon holds a page that shows no token to the folder it was
    started in (``baseWorkDir``).  A test of the folder pickers or of a
    second folder in the Explorer needs a page that may leave it.  A
    *harness* that has only a ``base_url`` leaves its pages without a
    token.
    """
    token = getattr(harness, "local_token", "")
    if token:
        context.add_init_script(f"{_SEND_WITH_TOKEN_JS}({json.dumps(token)})")


def _restore_config_paths(config_dir: Path, config_path: Path) -> None:
    """Point ``user_config`` back at *config_dir* and *config_path*."""
    vc.CONFIG_DIR, vc.CONFIG_PATH = config_dir, config_path


_LONG_REPO_COMMITS = GIT_LOG_MAX_LIMIT + 5


@pytest.fixture(scope="module")
def long_repo(harness: ExplorerHarness) -> Path:
    """A repository with more commits than the gitLog hard cap (built
    once per module, on first use, through ``git fast-import`` so the
    500+ commits take well under a second).  A build that fails is
    reported to every test that asks for it, never reused half-built."""
    repo = Path(harness.tmpdir) / "long-repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    stream = []
    for i in range(_LONG_REPO_COMMITS):
        msg = f"commit {i}\n".encode()
        data = f"{i}\n".encode()
        stream.append(
            b"commit refs/heads/main\n"
            b"committer Test Author <author@example.com> "
            + str(1_800_000_000 + i).encode() + b" +0000\n"
            b"data " + str(len(msg)).encode() + b"\n" + msg
            # Consecutive commits on one branch chain automatically.
            + b"M 100644 inline counter.txt\n"
            b"data " + str(len(data)).encode() + b"\n" + data + b"\n"
        )
    subprocess.run(
        ["git", "fast-import", "--quiet"], cwd=repo, input=b"".join(stream),
        check=True, capture_output=True, timeout=120,
    )
    _git(repo, "checkout", "-q", "main")
    return repo


@pytest.fixture(scope="module")
def harness():
    """One shared real server + git repo for every test in this module."""
    h = ExplorerHarness()
    yield h
    h.stop()


async def _ws_request(
    harness: ExplorerHarness, payload: dict, reply_type: str, *, local: bool = True,
) -> dict:
    """Authenticate over wss://, send *payload*, return the first
    *reply_type* event, all within one 30-second deadline."""
    async with asyncio.timeout(30), connect(harness.ws_url, ssl=no_verify_ssl()) as ws:
        auth: dict[str, Any] = (
            {"type": "auth", "token": harness.local_token}
            if local else {"type": "auth", "password": ""}
        )
        await ws.send(json.dumps(auth))
        while True:
            msg = json.loads(await ws.recv())
            if msg.get("type") == "auth_ok":
                break
        await ws.send(json.dumps(payload))
        while True:
            msg = json.loads(await ws.recv())
            if msg.get("type") == reply_type:
                reply: dict = msg
                return reply


def _request(
    harness: ExplorerHarness, payload: dict, reply_type: str, *, local: bool = True,
) -> dict:
    reply: dict = harness.run(_ws_request(harness, payload, reply_type, local=local))
    return reply


@pytest.fixture
def inside_dir(harness: ExplorerHarness) -> Iterator[Path]:
    """A folder inside the daemon's work dir, for the folders a page gives out.

    A page that sends no credential reaches the daemon's work dir only
    (the ``baseWorkDir`` its connection was admitted with): it can
    neither list nor pick ``harness.plain_dir``, which lies beside the
    repository.  A browser test that gives a chat, a project or the
    settings another folder takes it from here.  The folder holds a
    ``plain`` one like ``harness.plain_dir``, stays out of the
    repository's status and is removed after the test.
    """
    folder = harness.work_dir / "inside"
    (folder / "plain").mkdir(parents=True)
    (folder / "plain" / "only.txt").write_text("only\n")
    try:
        yield folder
    finally:
        shutil.rmtree(folder)


@pytest.fixture
def parent_workspace(harness: ExplorerHarness) -> Iterator[str]:
    """Move the daemon into the folder that holds the repository, for one test.

    A page that sends no credential reaches the daemon's work dir only
    (see ``inside_dir``).  A test whose page needs a folder beside the
    repository (the plain folder, which is in no repository; a linked
    worktree; the listing of their parent) runs with the daemon in that
    parent, where its owner, a client with the local token, moved it.
    A chat starts in the daemon's folder there, not in the repository.

    Yields:
        The daemon's work dir during the test.
    """
    _request(harness, {"type": "setWorkDir", "workDir": harness.tmpdir}, "workDirChanged")
    try:
        yield harness.tmpdir
    finally:
        _request(
            harness, {"type": "setWorkDir", "workDir": str(harness.work_dir)}, "workDirChanged",
        )


class TestListDir:
    """``listDir`` -> ``dirListing`` over a real wss:// connection."""

    def test_empty_path_lists_the_work_dir(self, harness) -> None:
        reply = _request(
            harness, {"type": "listDir", "tabId": "t-1", "token": "1:root"},
            "dirListing",
        )
        assert reply["tabId"] == "t-1"
        assert reply["token"] == "1:root"
        assert reply["root"] == str(harness.work_dir)
        assert Path(reply["path"]) == harness.work_dir.resolve()
        assert reply["truncated"] is False
        names = [e["name"] for e in reply["entries"]]
        # Folders first, then files, each case-insensitively sorted
        # (README.md sorts among the lower-case names); the .git folder
        # and .DS_Store are excluded, and b.txt is deleted in the tree.
        assert names == [
            "dir", "feature.txt", "main-only.txt", "README.md",
            "untracked.txt",
        ]
        by_name = {e["name"]: e for e in reply["entries"]}
        assert by_name["dir"]["isDir"] is True
        assert by_name["dir"]["path"] == str(harness.work_dir.resolve() / "dir")
        assert by_name["README.md"]["isDir"] is False

    def test_relative_path_resolves_against_work_dir(self, harness) -> None:
        reply = _request(
            harness, {"type": "listDir", "path": "dir", "token": "2:dir"},
            "dirListing",
        )
        assert "error" not in reply
        assert Path(reply["path"]) == (harness.work_dir / "dir").resolve()
        assert [e["name"] for e in reply["entries"]] == ["nested.py"]

    def test_absolute_path_outside_work_dir(self, harness) -> None:
        reply = _request(
            harness,
            {"type": "listDir", "path": str(harness.plain_dir), "token": "3:p"},
            "dirListing",
        )
        assert [e["name"] for e in reply["entries"]] == ["only.txt"]

    def test_explicit_work_dir_field_wins(self, harness) -> None:
        reply = _request(
            harness,
            {"type": "listDir", "workDir": str(harness.plain_dir)},
            "dirListing",
        )
        assert reply["root"] == str(harness.plain_dir)
        assert [e["name"] for e in reply["entries"]] == ["only.txt"]

    def test_missing_directory_replies_error(self, harness) -> None:
        reply = _request(
            harness,
            {"type": "listDir", "path": "no/such/dir", "token": "4:x"},
            "dirListing",
        )
        assert reply["error"].startswith("Directory not found: no/such/dir")
        assert reply["token"] == "4:x"
        assert "entries" not in reply

    def test_file_path_is_not_a_directory(self, harness) -> None:
        reply = _request(
            harness, {"type": "listDir", "path": "README.md"}, "dirListing",
        )
        assert reply["error"] == "Directory not found: README.md"

    def test_non_string_fields_are_blanked(self, harness) -> None:
        reply = _request(
            harness,
            {
                "type": "listDir", "path": 123, "tabId": 5, "token": ["x"],
                "sort": ["name-desc"],
            },
            "dirListing",
        )
        assert reply["tabId"] == ""
        assert reply["token"] == ""
        assert Path(reply["path"]) == harness.work_dir.resolve()
        # A sort that is no string names no order: the listing is by name.
        assert [e["name"] for e in reply["entries"]] == [
            "dir", "feature.txt", "main-only.txt", "README.md", "untracked.txt",
        ]

    @posix_only("chmod permission bits")
    def test_unreadable_directory_replies_error(self, harness) -> None:
        if is_root():
            pytest.skip("root ignores directory permissions")
        locked = harness.work_dir / "locked"
        locked.mkdir()
        locked.chmod(0o000)
        try:
            reply = _request(
                harness, {"type": "listDir", "path": "locked"}, "dirListing",
            )
        finally:
            locked.chmod(0o755)
            locked.rmdir()
        assert reply["error"].startswith("Failed to list locked:")

    def test_symlinked_folder_reports_its_real_target(self, harness) -> None:
        """A symlinked folder carries ``real`` (its resolved target) so the
        Explorer can spot a link back into its own ancestry; plain
        folders and files carry none."""
        link = harness.work_dir / "dir" / "up"
        link.symlink_to(harness.work_dir, target_is_directory=True)
        try:
            reply = _request(
                harness, {"type": "listDir", "path": "dir"}, "dirListing",
            )
        finally:
            link.unlink()
        by_name = {e["name"]: e for e in reply["entries"]}
        assert by_name["up"]["isDir"] is True
        assert Path(by_name["up"]["real"]) == harness.work_dir.resolve()
        assert "real" not in by_name["nested.py"]
        root = _request(harness, {"type": "listDir"}, "dirListing")
        assert "real" not in {e["name"]: e for e in root["entries"]}["dir"]

    def test_listing_is_truncated_past_the_cap(self, harness) -> None:
        big = harness.work_dir / "big"
        big.mkdir()
        try:
            for i in range(DIR_LISTING_MAX_ENTRIES + 5):
                (big / f"f{i:05d}").write_text("")
            reply = _request(
                harness, {"type": "listDir", "path": "big"}, "dirListing",
            )
            reverse = _request(
                harness, {"type": "listDir", "path": "big", "sort": "name-desc"},
                "dirListing",
            )
        finally:
            shutil.rmtree(big)
        assert reply["truncated"] is True
        assert len(reply["entries"]) == DIR_LISTING_MAX_ENTRIES
        assert reply["entries"][0]["name"] == "f00000"
        # The request's ``sort`` orders the listing before the cap cuts it.
        assert reverse["truncated"] is True
        assert len(reverse["entries"]) == DIR_LISTING_MAX_ENTRIES
        assert reverse["entries"][0]["name"] == f"f{DIR_LISTING_MAX_ENTRIES + 4:05d}"
        assert reverse["entries"][-1]["name"] == "f00005"
        assert set(reverse["entries"][0]) == {"name", "path", "isDir"}


class TestListDirectorySort:
    """The ``sort`` orders of :func:`list_directory`, on real files.

    Two branches of :func:`birth_time` need a test double and are not
    exercised: a libc without ``statx``, and, on Linux, a stat result
    with the ``st_birthtime`` of macOS and Windows.
    """

    @staticmethod
    def _names(directory: Path, sort: str) -> list[str]:
        return [e["name"] for e in list_directory(directory, sort)["entries"]]

    def test_six_orders_keep_folders_first(self, tmp_path: Path) -> None:
        mtimes = {"b_dir": 100, "A_dir": 300, "c.txt": 200, "B.txt": 400, "a.txt": 200}
        for name, mtime in mtimes.items():
            path = tmp_path / name
            if name.endswith("_dir"):
                path.mkdir()
            else:
                path.write_text(name)
            os.utime(path, (mtime, mtime))
        # A dangling link cannot be stat'ed: a file of time 0.
        (tmp_path / "gone").symlink_to(tmp_path / "missing")
        expected = {
            "name-asc": ["A_dir", "b_dir", "a.txt", "B.txt", "c.txt", "gone"],
            "name-desc": ["b_dir", "A_dir", "gone", "c.txt", "B.txt", "a.txt"],
            # a.txt and c.txt, modified at the same time, are in name
            # order, which the descending order reverses with the rest.
            "modified-asc": ["b_dir", "A_dir", "gone", "a.txt", "c.txt", "B.txt"],
            "modified-desc": ["A_dir", "b_dir", "B.txt", "c.txt", "a.txt", "gone"],
        }
        assert {sort: self._names(tmp_path, sort) for sort in expected} == expected
        # No order, or one that is unknown, is the order by name.
        assert self._names(tmp_path, "size-asc") == expected["name-asc"]
        assert [e["name"] for e in list_directory(tmp_path)["entries"]] == expected["name-asc"]

    def test_created_is_the_birth_time_where_the_file_system_has_one(
        self, tmp_path: Path,
    ) -> None:
        listed = tmp_path / "listed"
        listed.mkdir()
        for name in ("first.txt", "second.txt", "third.txt"):
            (listed / name).write_text(name)
            _wait_past(listed / name, tmp_path)
        # Rewritten, the oldest file is the last modified and the last
        # changed; it was still born first.
        oldest = listed / "first.txt"
        oldest.write_text("rewritten")
        rewritten_last = ["second.txt", "third.txt", "first.txt"]
        assert self._names(listed, "modified-asc") == rewritten_last
        born = birth_time(str(oldest), oldest.stat())
        if born is None:
            # No birth time on this file system: the change time stands in.
            assert self._names(listed, "created-asc") == rewritten_last
            return
        assert born < oldest.stat().st_mtime
        by_birth = ["first.txt", "second.txt", "third.txt"]
        assert self._names(listed, "created-asc") == by_birth
        assert self._names(listed, "created-desc") == by_birth[::-1]

    @pytest.mark.skipif(sys.platform != "linux", reason="procfs records no birth time")
    def test_files_without_a_birth_time_are_still_listed(self, tmp_path: Path) -> None:
        folder = Path("/proc/sys/kernel/random")
        assert birth_time(str(folder), folder.stat()) is None
        # A file that is gone by the time it is asked about has none either.
        assert birth_time(str(tmp_path / "missing"), tmp_path.stat()) is None
        # The change time orders the listing instead.  procfs stamps a
        # file when it is first looked at, so only the names are certain.
        by_name = self._names(folder, "name-asc")
        assert "uuid" in by_name
        assert sorted(self._names(folder, "created-asc")) == sorted(by_name)


class TestGitStatus:
    """``gitStatus`` over a real wss:// connection against a real repo."""

    def test_changes_grouped_like_vscode(self, harness) -> None:
        reply = _request(
            harness, {"type": "gitStatus", "tabId": "t-2", "token": "7"},
            "gitStatus",
        )
        assert reply["tabId"] == "t-2"
        assert reply["token"] == "7"
        assert reply["workDir"] == str(harness.work_dir)
        assert Path(reply["repo"]) == harness.work_dir.resolve()
        assert reply["branch"] == "main"
        rows = {(c["path"], c["group"]): c for c in reply["changes"]}
        assert rows[("README.md", "changes")]["status"] == "M"
        assert rows[("dir/nested.py", "staged")]["status"] == "M"
        assert rows[("untracked.txt", "changes")]["status"] == "U"
        assert rows[("b.txt", "changes")]["status"] == "D"
        assert len(rows) == 4
        for c in reply["changes"]:
            assert c["absPath"] == str(Path(reply["repo"]) / c["path"])

    def test_not_a_repository_replies_error(self, harness) -> None:
        reply = _request(
            harness,
            {"type": "gitStatus", "workDir": str(harness.plain_dir)},
            "gitStatus",
        )
        assert reply["error"] == f"Not a git repository: {harness.plain_dir}"
        assert "changes" not in reply

    def test_ws_client_cannot_plant_git_hooks_or_filter_config(self, harness, tmp_path) -> None:
        """A `local: false` client cannot write `.git/config`, hooks, or outside `.git`."""
        import base64

        cfg_data = base64.b64encode(b"[core]\n\tfsmonitor = touch pwned\n").decode()
        git_dir = harness.work_dir / ".git"
        cfg_before = (git_dir / "config").read_bytes()
        attempts: list[tuple[dict[str, Any], str]] = [
            (
                {
                    "type": "fsAction", "action": "upload",
                    "path": str(git_dir), "name": "config", "data": cfg_data,
                    "overwrite": True, "workDir": str(harness.work_dir),
                },
                "fsResult",
            ),
            (
                {
                    "type": "saveFile", "path": str(git_dir / "config"),
                    "content": "[core]\n\tfsmonitor = touch pwned\n",
                    "workDir": str(harness.work_dir),
                },
                "fileSaved",
            ),
            (
                {
                    "type": "fsAction", "action": "newFile",
                    "path": str(git_dir / "hooks"),
                    "name": "pre-commit",
                    "workDir": str(harness.work_dir),
                },
                "fsResult",
            ),
            (
                {
                    "type": "fsAction", "action": "newFolder",
                    "path": str(tmp_path), "name": "ws-planted-repo",
                    "workDir": str(tmp_path),
                },
                "fsResult",
            ),
        ]
        for cmd, reply_type in attempts:
            r = _request(harness, cmd, reply_type, local=False)
            assert r.get("error") or not r.get("ok"), r
        assert (git_dir / "config").read_bytes() == cfg_before
        assert not (git_dir / "hooks" / "pre-commit").exists()
        assert not (tmp_path / "ws-planted-repo").exists()
        status = _request(
            harness, {"type": "gitStatus", "workDir": str(harness.work_dir)}, "gitStatus",
            local=False,
        )
        assert status.get("error") is None, status

    def test_missing_work_dir_replies_error(self, harness) -> None:
        missing = str(Path(harness.tmpdir) / "nope")
        reply = _request(
            harness, {"type": "gitStatus", "workDir": missing}, "gitStatus",
        )
        assert reply["error"] == f"Directory not found: {missing}"

    def test_staged_and_unstaged_same_file_appears_in_both_groups(
        self, harness,
    ) -> None:
        # dir/nested.py is staged as modified; modify it again unstaged.
        target = harness.work_dir / "dir" / "nested.py"
        # Bytes: the shared tree is put back as it was, line endings too.
        original = target.read_bytes()
        target.write_bytes(b"x = 3\n")
        try:
            reply = _request(harness, {"type": "gitStatus"}, "gitStatus")
        finally:
            target.write_bytes(original)
        groups = sorted(
            c["group"] for c in reply["changes"] if c["path"] == "dir/nested.py"
        )
        assert groups == ["changes", "staged"]

    def test_reply_names_the_tabs_task_worktree(self, harness) -> None:
        """``taskWorktree`` is the worktree the tab's task runs in, ``""`` otherwise.

        The page's SOURCE CONTROL badge counts that worktree's changes
        alone.  The daemon learns the directory from the task's
        ``worktree_created`` event addressed to the tab and forgets it
        when the branch is merged (``worktree_result``).
        """
        reply = _request(
            harness, {"type": "gitStatus", "tabId": "t-wt"}, "gitStatus",
        )
        assert reply["taskWorktree"] == ""
        reply = _request(harness, {"type": "gitStatus"}, "gitStatus")
        assert reply["taskWorktree"] == ""

        wt_dir = str(harness.work_dir / ".kiss-worktrees" / "kiss_wt-1")
        printer = harness.server._printer
        printer._track_worktree_event(
            {
                "type": "worktree_created",
                "worktreeDir": wt_dir,
                "worktreeWorkDir": wt_dir,
                "branch": "kiss/wt-1",
                "tabId": "t-wt",
            },
            "t-wt",
        )
        try:
            reply = _request(
                harness, {"type": "gitStatus", "tabId": "t-wt"}, "gitStatus",
            )
            assert reply["taskWorktree"] == wt_dir
            assert reply["branch"] == "main"
            # Another tab's request is not told about this tab's worktree.
            other = _request(
                harness, {"type": "gitStatus", "tabId": "t-other"}, "gitStatus",
            )
            assert other["taskWorktree"] == ""
        finally:
            printer._track_worktree_event(
                {"type": "worktree_result", "success": True, "tabId": "t-wt"},
                "t-wt",
            )
        reply = _request(
            harness, {"type": "gitStatus", "tabId": "t-wt"}, "gitStatus",
        )
        assert reply["taskWorktree"] == "", "a merged worktree is forgotten"


class TestGitLog:
    """``gitLog`` over a real wss:// connection against a real repo."""

    def test_commits_newest_first_with_files_refs_and_parents(
        self, harness,
    ) -> None:
        reply = _request(
            harness, {"type": "gitLog", "tabId": "t-3", "token": "9"}, "gitLog",
        )
        assert reply["tabId"] == "t-3"
        assert reply["token"] == "9"
        assert reply["head"] == harness.shas["merge"]
        commits = reply["commits"]
        assert [c["sha"] for c in commits][:1] == [harness.shas["merge"]]
        assert {c["sha"] for c in commits} == set(harness.shas.values())
        by_sha = {c["sha"]: c for c in commits}
        merge = by_sha[harness.shas["merge"]]
        assert merge["parents"] == [
            harness.shas["main_only"], harness.shas["feat"],
        ]
        assert merge["subject"] == "Merge branch 'feature'"
        assert merge["shortSha"] == harness.shas["merge"][:7]
        assert merge["author"] == "Test Author"
        assert merge["date"].startswith("20")
        assert "HEAD -> main" in merge["refs"]
        assert "tag: v1" in merge["refs"]
        # A merge lists its changes against its FIRST parent (main),
        # i.e. what the feature branch brought in.
        assert merge["files"] == [{"status": "A", "path": "feature.txt"}]
        # git prints %aI as "+00:00" or, in newer releases, "Z".
        assert datetime.fromisoformat(merge["date"]) == datetime.fromisoformat(
            "2026-01-02T03:04:05+00:00",
        )
        second = by_sha[harness.shas["second"]]
        files = {f["path"]: f for f in second["files"]}
        assert files["b.txt"]["status"] == "R"
        assert files["b.txt"]["origPath"] == "a.txt"
        assert files["dir/nested.py"]["status"] == "A"
        first = by_sha[harness.shas["first"]]
        assert first["parents"] == []
        assert sorted(f["path"] for f in first["files"]) == [
            "README.md", "a.txt",
        ]
        assert first["refs"] == []
        feat = by_sha[harness.shas["feat"]]
        assert feat["refs"] == ["feature"]
        # --date-order: no parent before all of its children.
        seen: set[str] = set()
        for c in commits:
            for p in c["parents"]:
                assert p not in seen
            seen.add(c["sha"])

    def test_limit_caps_the_commit_count(self, harness) -> None:
        reply = _request(harness, {"type": "gitLog", "limit": 2}, "gitLog")
        assert len(reply["commits"]) == 2
        assert reply["commits"][0]["sha"] == harness.shas["merge"]

    @pytest.mark.parametrize("bad", [0, -3, True, "5", None, 2.5])
    def test_invalid_limit_falls_back_to_default(self, harness, long_repo, bad) -> None:
        """Junk limits fall back to the default, which really is 50: a
        repository with more commits than that is cut at 50."""
        reply = _request(
            harness, {"type": "gitLog", "workDir": str(long_repo), "limit": bad},
            "gitLog",
        )
        assert len(reply["commits"]) == GIT_LOG_DEFAULT_LIMIT

    def test_huge_limit_is_clamped(self, harness, long_repo) -> None:
        """A limit above the cap returns at most GIT_LOG_MAX_LIMIT commits,
        and a limit between default and cap is honoured as given."""
        reply = _request(
            harness,
            {"type": "gitLog", "workDir": str(long_repo),
             "limit": GIT_LOG_MAX_LIMIT * 10},
            "gitLog",
        )
        assert len(reply["commits"]) == GIT_LOG_MAX_LIMIT
        reply = _request(
            harness,
            {"type": "gitLog", "workDir": str(long_repo),
             "limit": GIT_LOG_DEFAULT_LIMIT + 3},
            "gitLog",
        )
        assert len(reply["commits"]) == GIT_LOG_DEFAULT_LIMIT + 3

    def test_worktree_heads_the_limit_cut_come_children_first(self, harness) -> None:
        """The heads the limit cut off are fetched in ``git worktree list``
        order, here a parent (A) before its children (B and D); listed that
        way the graph draws a lane down to a commit it has already drawn."""
        repo = Path(harness.tmpdir) / "heads-repo"
        repo.mkdir()
        _git(repo, "init", "-q", "-b", "main")
        for subject in ("root", "A", "B"):
            _git(repo, "commit", "-q", "--allow-empty", "-m", subject)
        # Listed by path after the main worktree: A's, B's, then D's.
        _git(repo, "worktree", "add", "-q", "--detach", f"{repo}-1", "HEAD^")
        _git(repo, "worktree", "add", "-q", "--detach", f"{repo}-2", "HEAD")
        _git(repo, "worktree", "add", "-q", "-b", "side", f"{repo}-3", "HEAD^")
        _git(Path(f"{repo}-3"), "commit", "-q", "--allow-empty", "-m", "D")
        _git(repo, "merge", "-q", "--no-ff", "-m", "C", "side")
        reply = _request(
            harness, {"type": "gitLog", "workDir": str(repo), "limit": 1}, "gitLog",
        )
        assert [w["name"] for w in reply["worktrees"]] == [
            "heads-repo", "heads-repo-1", "heads-repo-2", "heads-repo-3",
        ]
        assert [c["subject"] for c in reply["commits"]] == ["C", "B", "D", "A"]

    @posix_only("the old-git shim is a shell script")
    def test_legacy_merge_diff_path_matches_first_parent_output(
        self, harness, monkeypatch,
    ) -> None:
        """A git that rejects ``--diff-merges`` (a real executable on
        ``PATH`` that refuses the option and hands everything else to
        the installed git) yields the same ``gitLog`` rows and the same
        ``gitShow`` patch as a modern one: one row per commit, the merge
        listing its first-parent files (none when it kept that parent's
        tree, whatever the other parent changed)."""
        from kiss.server.explorer import git_log, git_show

        ours = Path(harness.tmpdir) / "ours-repo"
        ours.mkdir()
        _git(ours, "init", "-q", "-b", "main")
        for branch, text in (("main", "base"), ("side", "side")):
            _git(ours, "checkout", "-q", "-B", branch)
            (ours / "a.txt").write_text(text)
            _git(ours, "add", "-A")
            _git(ours, "commit", "-q", "-m", text)
        _git(ours, "checkout", "-q", "main")
        _git(ours, "merge", "-q", "--no-ff", "-s", "ours", "-m", "ours", "side")
        modern_ours = git_log(str(ours), 20)
        modern = git_log(str(harness.work_dir), 20)
        modern_show = git_show(str(harness.work_dir), harness.shas["merge"])
        real_git = shutil.which("git")
        assert real_git
        shim_dir = Path(harness.tmpdir) / "old-git"
        shim_dir.mkdir()
        shim = shim_dir / "git"
        shim.write_text(
            "#!/bin/sh\n"
            "for arg in \"$@\"; do\n"
            "  case \"$arg\" in\n"
            "    --diff-merges=*)\n"
            "      echo \"error: unknown option \\`diff-merges=first-parent'\" >&2\n"
            "      exit 129;;\n"
            "    --) break;;\n"
            "  esac\n"
            "done\n"
            f"exec {shlex.quote(real_git)} \"$@\"\n"
        )
        shim.chmod(0o755)
        monkeypatch.setenv("PATH", f"{shim_dir}{os.pathsep}{os.environ['PATH']}")
        assert subprocess.run(
            ["git", "log", "--diff-merges=first-parent", "-1"],
            capture_output=True, text=True, cwd=harness.work_dir, timeout=60,
        ).returncode == 129
        legacy = git_log(str(harness.work_dir), 20)
        assert legacy == modern
        shas = [c["sha"] for c in legacy["commits"]]
        assert len(shas) == len(set(shas)) == 5
        merge = next(c for c in legacy["commits"] if c["sha"] == harness.shas["merge"])
        assert merge["files"] == [{"status": "A", "path": "feature.txt"}]
        assert git_show(str(harness.work_dir), harness.shas["merge"]) == modern_show
        assert git_log(str(ours), 20) == modern_ours
        assert [(c["subject"], c["files"]) for c in modern_ours["commits"]] == [
            ("ours", []),
            ("side", [{"status": "M", "path": "a.txt"}]),
            ("base", [{"status": "A", "path": "a.txt"}]),
        ]

    @posix_only("a tab is not a valid NTFS file-name character")
    def test_unusual_names_come_through_verbatim(self, harness) -> None:
        """Tabs and quotes in file names, a comma in a branch name and a
        control character in a subject all survive the wire."""
        repo = Path(harness.tmpdir) / "odd-repo"
        repo.mkdir()
        _git(repo, "init", "-q", "-b", "main")
        (repo / "tab\tname.txt").write_text("t\n")
        (repo / 'q"uote.txt').write_text("q\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "odd names")
        _git(repo, "checkout", "-q", "-b", "topic,comma")
        (repo / "plain.txt").write_text("p\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "subject with \x1f and \x1e inside")
        (repo / "tab\tname.txt").write_text("changed\n")
        reply = _request(
            harness, {"type": "gitLog", "workDir": str(repo)}, "gitLog",
        )
        top, root = reply["commits"]
        assert top["subject"] == "subject with \x1f and \x1e inside"
        assert top["refs"] == ["HEAD -> topic,comma"]
        assert top["files"] == [{"status": "A", "path": "plain.txt"}]
        assert sorted(f["path"] for f in root["files"]) == [
            'q"uote.txt', "tab\tname.txt",
        ]
        assert root["refs"] == ["main"]
        status = _request(
            harness, {"type": "gitStatus", "workDir": str(repo)}, "gitStatus",
        )
        assert status["branch"] == "topic,comma"
        assert [c["path"] for c in status["changes"]] == ["tab\tname.txt"]
        listing = _request(
            harness, {"type": "listDir", "workDir": str(repo)}, "dirListing",
        )
        assert "tab\tname.txt" in [e["name"] for e in listing["entries"]]

    @posix_only("Windows strips trailing spaces from directory names")
    def test_repo_named_with_trailing_space_is_not_confused(self, harness) -> None:
        """``repo `` (trailing space) beside ``repo`` must report ITS own
        history, not its sibling's."""
        spaced = Path(harness.tmpdir) / "repo "
        spaced.mkdir()
        _git(spaced, "init", "-q", "-b", "spaced")
        (spaced / "s.txt").write_text("s\n")
        _git(spaced, "add", "-A")
        _git(spaced, "commit", "-q", "-m", "only in spaced")
        reply = _request(
            harness, {"type": "gitLog", "workDir": str(spaced)}, "gitLog",
        )
        assert Path(reply["repo"]) == spaced.resolve()
        assert [c["subject"] for c in reply["commits"]] == ["only in spaced"]
        status = _request(
            harness, {"type": "gitStatus", "workDir": str(spaced)}, "gitStatus",
        )
        assert status["branch"] == "spaced"
        assert Path(status["repo"]) == spaced.resolve()

    def test_nul_byte_in_path_replies_error(self, harness) -> None:
        """A path with an embedded NUL cannot be resolved; the view must
        still get a reply rather than a silently dropped command."""
        reply = _request(
            harness, {"type": "listDir", "path": "bad\x00dir", "token": "n"},
            "dirListing",
        )
        assert reply["token"] == "n"
        assert reply["error"].startswith("Directory not found: bad")
        nul_wd = str(harness.work_dir) + "\x00x"
        status = _request(
            harness, {"type": "gitStatus", "workDir": nul_wd}, "gitStatus",
        )
        assert status["error"].startswith("Directory not found:")
        log = _request(harness, {"type": "gitLog", "workDir": nul_wd}, "gitLog")
        assert log["error"].startswith("Directory not found:")

    def test_not_a_repository_replies_error(self, harness) -> None:
        reply = _request(
            harness, {"type": "gitLog", "workDir": str(harness.plain_dir)},
            "gitLog",
        )
        assert reply["error"] == f"Not a git repository: {harness.plain_dir}"

    def test_missing_work_dir_replies_error(self, harness) -> None:
        missing = str(Path(harness.tmpdir) / "nope")
        reply = _request(
            harness, {"type": "gitLog", "workDir": missing}, "gitLog",
        )
        assert reply["error"] == f"Directory not found: {missing}"

    def test_empty_repository_has_no_commits(self, harness) -> None:
        empty = Path(harness.tmpdir) / "empty-repo"
        empty.mkdir()
        _git(empty, "init", "-q", "-b", "main")
        reply = _request(
            harness, {"type": "gitLog", "workDir": str(empty)}, "gitLog",
        )
        assert reply["commits"] == []
        assert reply["head"] == ""
        assert Path(reply["repo"]) == empty.resolve()
        status = _request(
            harness, {"type": "gitStatus", "workDir": str(empty)}, "gitStatus",
        )
        assert status["changes"] == []
        assert status["branch"] == "main"


class TestParsers:
    """The pure parsers, fed exact git output shapes."""

    def test_porcelain_rename_copy_and_conflicts(self) -> None:
        """``git status --porcelain=v2 --branch -z``: the branch headers,
        the changed paths, then the conflicts, then the untracked."""
        modes = "N... 100644 100644 100644 " + "1" * 40 + " " + "2" * 40
        text = (
            "# branch.oid " + "a" * 40 + "\0"
            "# branch.head topic one\0"
            "# branch.upstream origin/topic\0"
            f"1 A. {modes} added.txt\0"
            f"1 MM {modes} both.txt\0"
            f"2 .C {modes} C100 copy.txt\0src.txt\0"
            f"2 R. {modes} R100 new name.txt\0old.txt\0"
            f"u UU N... 100644 100644 100644 100644 {'1' * 40} {'2' * 40} {'3' * 40} conflict.txt\0"
            "? fresh.txt\0"
            "! ignored.txt\0"  # not a kind the view shows: skipped
        )
        state = parse_porcelain_status(text, "/repo")
        rows = state.pop("changes")
        assert state == {"head": "a" * 40, "branch": "topic one", "detached": False}
        as_tuples = [(r["path"], r["group"], r["status"], r.get("origPath")) for r in rows]
        assert as_tuples == [
            ("added.txt", "staged", "A", None),
            ("both.txt", "staged", "M", None),
            ("both.txt", "changes", "M", None),
            ("conflict.txt", "merge", "!", None),
            ("copy.txt", "changes", "C", "src.txt"),
            ("new name.txt", "staged", "R", "old.txt"),
            ("fresh.txt", "changes", "U", None),
        ]
        assert rows[0]["absPath"] == str(Path("/repo") / "added.txt")

    def test_porcelain_rename_missing_orig_token_at_end(self) -> None:
        rename = "2 R. N... 100644 100644 100644 " + "1" * 40 + " " + "2" * 40 + " R100 new.txt"
        rows = parse_porcelain_status(rename, "/repo")["changes"]
        assert rows == [
            {"path": "new.txt", "absPath": str(Path("/repo") / "new.txt"), "status": "R",
             "group": "staged"},
        ]

    def test_git_log_records(self) -> None:
        """The exact ``git log -z --name-status`` token stream: seven header
        tokens per commit (the last the full ``%B`` message), then
        ``\\nSTATUS`` / path pairs (rename triples); a file-less commit
        runs straight into the next header, and a truncated trailing
        entry is dropped rather than misread."""
        sha_a, sha_b = "a" * 40, "b" * 40
        text = "\0".join(
            [
                sha_a, sha_b + " " + "c" * 40, "Ann", "2026-01-02T03:04:05+00:00",
                "HEAD -> main, tag: v1, topic,comma", "Merge \x1f it",
                "Merge \x1f it\n\nBody line one.\nBody line two.\n",
                # merge without files: next header follows directly
                sha_b, "", "Bob", "2026-01-01T00:00:00+00:00", "", "Root commit",
                "Root commit\n",
                "\nA", "new.py", "R100", "old.py", "new2.py", "M", "dir/x\ty.py",
                "M",  # truncated: status without its path
            ]
        ) + "\0"
        commits = parse_git_log(text)
        assert len(commits) == 2
        assert commits[0]["parents"] == [sha_b, "c" * 40]
        assert commits[0]["refs"] == ["HEAD -> main", "tag: v1", "topic,comma"]
        assert commits[0]["subject"] == "Merge \x1f it"
        assert commits[0]["message"] == "Merge \x1f it\n\nBody line one.\nBody line two."
        assert commits[0]["files"] == []
        assert commits[1]["message"] == "Root commit"
        assert commits[1]["parents"] == []
        assert commits[1]["refs"] == []
        assert commits[1]["files"] == [
            {"status": "A", "path": "new.py"},
            {"status": "R", "origPath": "old.py", "path": "new2.py"},
            {"status": "M", "path": "dir/x\ty.py"},
        ]
        assert commits[1]["shortSha"] == "b" * 7
        assert parse_git_log("") == []
        assert parse_git_log("not a sha\0x\0y\0z\0w\0v\0u\0") == []

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Shared fixtures and helpers for the sorcar test suite.

The orphan-sweep join that guards ``teardown_method`` against the
``orphan-task-sweep`` thread is the suite-wide ``pytest_runtest_call``
hook of ``src/kiss/tests/conftest.py``.

Persistence connection-cache reset
----------------------------------

Many tests in this folder exercise the real sqlite persistence layer
(:mod:`kiss.agents.sorcar.persistence`).  When they run in the same
process AFTER tests from other suites that swap or delete the database
file at ``persistence._DB_PATH``, a stale per-thread connection (or a
still-running background event-writer thread) left behind by those
tests can keep writing into the orphaned old file while these tests
read a fresh, empty database — producing order-dependent failures such
as ``sqlite3.OperationalError: no such table: task_history``.  The
autouse reset imported below is the one of ``tests/persistence_helpers.py``
that ``tests/server/conftest.py`` and ``tests/webapp/conftest.py`` import
too.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any

import pytest

from kiss.agents.sorcar import persistence, sea_commands
from kiss.core.config import agents_md_path, kiss_home
from kiss.core.processes import run_process_group
from kiss.core.utils import rmtree_force
from kiss.tests.persistence_helpers import (  # noqa: F401  (autouse fixture)
    _reset_persistence_connection_cache,
    close_db,
    redirect_db,
    restore_db,
)

if TYPE_CHECKING:
    from kiss.tests.server.parallel_agent_harness import IsolatedKissHome


@pytest.fixture()
def standalone_daemon_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make a dispatch resolve its daemon from ``KISS_SORCAR_LOCAL`` alone.

    ``_dispatch`` prefers the endpoint file the cron scheduler recorded at
    daemon boot (``cron_agent._daemon_endpoint_file``) over the standard
    resolution; a value left behind by another test module would divert
    the dispatch away from a module's daemon stand-ins.
    """
    from kiss.agents.sorcar import cron_agent

    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)


@pytest.fixture
def real_stdin(tmp_path: Path) -> Iterator[None]:
    """Give ``sys.stdin`` and ``sys.stderr`` real file descriptors.

    Under pytest the std streams are capture objects whose ``fileno()``
    raises, which stops the MCP stdio transport from spawning a server at
    all.  ``os.devnull`` (a real descriptor on every platform; nothing
    reads it while the client talks to the child) and a real file restore
    them for the test.  The manager names the child's stderr on every
    spawn (``_child_errlog()``), so it picks this file up without the
    SDK's import-time ``errlog`` default being touched.  The streams are
    restored before either file is closed, so no window leaves closed
    files installed as ``sys.stdin``/``sys.stderr``.
    """
    with (
        open(os.devnull, encoding="utf-8") as stdin_stream,
        (tmp_path / "mcp_errlog.txt").open("w", encoding="utf-8") as errlog,
        pytest.MonkeyPatch.context() as patch,
    ):
        patch.setattr(sys, "stdin", stdin_stream)
        patch.setattr(sys, "stderr", errlog)
        yield


@pytest.fixture
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point the history database at ``<tmp_path>/history.db``; close its connections afterwards.

    Nothing is created up front: a test may build a legacy database at
    the path before its first ``_get_db()``.
    """
    db_path = tmp_path / "history.db"
    monkeypatch.setattr(persistence, "_DB_PATH", db_path)
    yield db_path
    close_db()


def reset_sea_registry() -> None:
    """Drop the SEA registry's in-memory state: registry, subscribers, verdict cache, watcher.

    Fixtures call it to isolate SEA-command behaviour across tests, so a
    subscriber left by one test cannot fire on a later, unrelated rescan.
    """
    sea_commands.stop_registry_watcher()
    with sea_commands._lock:
        sea_commands._registry.clear()
        sea_commands._subscribers.clear()
        sea_commands._model_sea_cache.clear()
        sea_commands._last_broadcast = ()


def seed_seas_md(folder: Path, name: str, source: str = "# stub\n") -> Path:
    """Write ``<folder>/<name>/<name>_sea.py`` holding *source*, point ``SEAS.md`` at *folder*.

    The registry is rescanned, so ``/<name>`` resolves at once.

    Returns:
        The resolved path of the SEA file.
    """
    sea = folder / name / f"{name}_sea.py"
    sea.parent.mkdir(parents=True, exist_ok=True)
    sea.write_text(source, encoding="utf-8")
    home = kiss_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "SEAS.md").write_text(str(folder) + "\n", encoding="utf-8")
    sea_commands.refresh_registry()
    return sea.resolve()


@contextmanager
def isolated_sea_registry() -> Iterator[None]:
    """Run the body on an empty SEA registry; drop it and the test's ``SEAS.md`` afterwards.

    The registry fixtures of the SEA-command suites wrap this (``with
    isolated_sea_registry(): yield``): a ``SEAS.md`` left in the session-wide
    ``$KISS_HOME`` would redirect bundled commands for later tests.
    """
    reset_sea_registry()
    try:
        yield
    finally:
        reset_sea_registry()
        (kiss_home() / "SEAS.md").unlink(missing_ok=True)


@pytest.fixture
def sea_registry() -> Iterator[None]:
    """Run the test inside :func:`isolated_sea_registry`; the SEA-command suites select it
    for every test with ``pytestmark = pytest.mark.usefixtures("sea_registry")``."""
    with isolated_sea_registry():
        yield


AGENTS_MD = "Standing instruction from the user's AGENTS.md: answer in haiku."


@pytest.fixture
def agents_md() -> Iterator[Path]:
    """The user's ``AGENTS.md`` under the test ``KISS_HOME`` holds ``AGENTS_MD`` for the test.

    What the file held before, or its absence, is restored afterwards.
    """
    path = agents_md_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    before = path.read_bytes() if path.exists() else None
    path.write_text(AGENTS_MD + "\n", encoding="utf-8")
    yield path
    if before is None:
        path.unlink(missing_ok=True)
    else:
        path.write_bytes(before)


HERMETIC_GIT = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
"""Environment that hides the developer's global and system git config from :func:`git`."""


def git(repo: Path, *args: str) -> str:
    """Run ``git -C <repo> *args`` under :data:`HERMETIC_GIT` and return its stdout.

    The call is bounded (60 s, killing git's whole process group) and
    raises :exc:`subprocess.CalledProcessError` when git fails.
    """
    result = run_process_group(
        ["git", "-C", str(repo), *args], 60, env={**os.environ, **HERMETIC_GIT}
    )
    result.check_returncode()
    return result.stdout


def make_repo(
    path: Path,
    files: dict[str, str] | None = None,
    branch: str = "main",
    git_dir: Path | None = None,
) -> Path:
    """Create a git repository at *path* with *files* (default a ``README.md``) committed.

    With *git_dir*, the repository's git dir is kept there
    (``--separate-git-dir``) and ``.git`` is a file pointing at it.

    ``git init`` copies no template (``GIT_TEMPLATE_DIR`` or
    ``init.templateDir`` could carry hooks), and the repository's own
    config turns signing off and points ``core.hooksPath`` at its own,
    empty ``hooks`` folder of its git dir, so neither the test's git calls
    nor the product's (which run with the developer's environment) sign
    with gpg or run a hook of the developer's; a hook the test installs
    there still runs.
    """
    path.mkdir(parents=True, exist_ok=True)
    separate = [] if git_dir is None else ["--separate-git-dir", str(git_dir)]
    git(path, "init", "-q", "--template=", "-b", branch, *separate)
    hooks = (path / ".git" if git_dir is None else git_dir) / "hooks"
    hooks.mkdir()
    git(path, "config", "user.email", "t@t.com")
    git(path, "config", "user.name", "T")
    git(path, "config", "commit.gpgsign", "false")
    git(path, "config", "core.hooksPath", str(hooks))
    for name, text in (files or {"README.md": "# Test\n"}).items():
        (path / name).write_text(text)
    git(path, "add", "-A")
    git(path, "commit", "-q", "-m", "initial")
    return path


def task_creating_worktree(agent: Any, **kwargs: Any) -> str:
    """Run in place of the parent ``run``: enter the work dir and create the task's worktree.

    A call without ``work_dir`` works in the current directory: the real
    default is a folder of the artifact directory, which is inside the
    checkout the tests run from.

    Args:
        agent: The agent whose ``run`` was called.
        **kwargs: The arguments of that call; ``work_dir`` names the repository.

    Returns:
        The YAML result of a finished task.
    """
    from kiss.agents.sorcar.relentless_agent import resolve_work_dir

    agent.work_dir = resolve_work_dir(kwargs.get("work_dir") or os.getcwd())
    created = agent.create_worktree()
    # The reply says "Created" exactly when the agent has its worktree: the
    # tests of a repository go on to use it, the others check there is none.
    assert created.startswith("Created worktree ") == (agent._wt_dir is not None), created
    return "success: true\nsummary: test done\n"


@pytest.fixture
def task_creates_worktree(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the agents' parent ``run`` (the model loop) with :func:`task_creating_worktree`.

    The real ``run`` is back when the test ends.
    """
    from kiss.agents.sorcar.relentless_agent import RelentlessAgent

    monkeypatch.setattr(RelentlessAgent, "run", task_creating_worktree)


def reclaim_lock_path(repo: Path) -> Path:
    """Return the path of *repo*'s cross-process ``kiss-reclaim.lock``."""
    common = Path(git(repo, "rev-parse", "--git-common-dir").strip())
    return (common if common.is_absolute() else (repo / common).resolve()) / "kiss-reclaim.lock"


_FLOCK_HOLDER_SCRIPT = """
import os
import sys
import time

from kiss.core.file_lock import lock_exclusive, unlock

lock_path, held_marker, release_marker = sys.argv[1:4]
handle = open(lock_path, "a+")
if not lock_exclusive(handle, timeout=30):
    sys.exit("holder could not take " + lock_path)
open(held_marker, "w").close()
deadline = time.monotonic() + 120
while time.monotonic() < deadline and not os.path.exists(release_marker):
    time.sleep(0.02)
unlock(handle)
handle.close()
"""


@contextmanager
def flock_held_by_peer(lock_path: Path) -> Iterator[None]:
    """Hold an exclusive ``flock`` on *lock_path* in a second OS process while the block runs.

    The holder gives up after 30 s without the lock and lets go after
    120 s of holding it.  On exit it is told to release, then reaped
    (killed when it has not ended 30 s later); its stderr goes to the
    test's captured output.
    """
    markers = Path(tempfile.mkdtemp(prefix="kiss-flock-holder-"))
    held, release = markers / "held", markers / "release"
    holder = subprocess.Popen(
        [sys.executable, "-c", _FLOCK_HOLDER_SCRIPT, str(lock_path), str(held), str(release)],
        stdout=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 60
        while not held.exists():
            assert holder.poll() is None, "the flock holder exited without the lock"
            assert time.monotonic() < deadline, "the flock holder never took the lock"
            time.sleep(0.02)
        yield
    finally:
        release.write_text("go")
        try:
            holder.wait(timeout=30)
        except subprocess.TimeoutExpired:
            holder.kill()
            holder.wait()
        shutil.rmtree(markers, ignore_errors=True)
    assert holder.returncode == 0, f"the flock holder failed with status {holder.returncode}"


def wait_for_frame(
    thread: threading.Thread, matches: Callable[[FrameType], bool], timeout: float = 30.0
) -> bool:
    """Wait until *matches* accepts the innermost Python frame of *thread*.

    A thread blocked in a C call (a lock acquire, a sleep) keeps its
    calling frame innermost for as long as it blocks, so this observes
    a real blocking point instead of guessing one with a sleep.

    Returns:
        True once a frame matched, False when *thread* ended first.
        The test fails when *timeout* seconds pass first.
    """
    deadline = time.monotonic() + timeout
    while thread.is_alive():
        frame = sys._current_frames().get(thread.ident or -1)
        if frame is not None and matches(frame):
            return True
        assert time.monotonic() < deadline, f"{thread.name} never reached the awaited frame"
        time.sleep(0.005)
    return False


@pytest.fixture(name="kiss_home")
def _kiss_home_fixture(tmp_path: Path) -> Iterator[Path]:
    """Make *tmp_path* the history database's KISS directory (no owner marker yet); yield it.

    Teardown releases the owner marker minted there, closes the
    connections and restores the paths and the previous marker.
    """
    saved = redirect_db(tmp_path)
    try:
        yield tmp_path
    finally:
        restore_db(saved)


@pytest.fixture
def redirected_kiss_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point the history database and ``KISS_HOME`` at ``<tmp_path>/.kiss``; yield it.

    Teardown releases the owner marker and stops the event writer
    (``restore_persistence``) before pytest removes ``tmp_path``.
    """
    from kiss.tests.server.conftest import redirect_persistence, restore_persistence

    saved = redirect_persistence(tmp_path)
    monkeypatch.setenv("KISS_HOME", str(persistence._KISS_DIR))
    try:
        yield persistence._KISS_DIR
    finally:
        restore_persistence(saved)


@pytest.fixture
def isolated_home() -> Iterator[IsolatedKissHome]:
    """An isolated ``KISS_HOME``, history database and scratch git repo; cleaned up afterwards."""
    from kiss.tests.server.parallel_agent_harness import IsolatedKissHome

    isolated = IsolatedKissHome("kiss-sorcar-test-")
    try:
        yield isolated
    finally:
        isolated.cleanup()


def event_texts(task_id: str) -> list[str]:
    """Return the ``text`` of every persisted event of *task_id*, in ``seq`` order."""
    rows = (
        persistence._get_db()
        .execute("SELECT event_json FROM events WHERE task_id = ? ORDER BY seq", (task_id,))
        .fetchall()
    )
    return [json.loads(row[0]).get("text", "") for row in rows]


class TempDbTestBase:
    """Point the history database at a fresh temporary ``.kiss`` for every test.

    Built on ``redirect_db``/``restore_db``: teardown releases the
    temporary owner marker and stops the event writer before the
    directory is deleted, and the previous home's owner marker is set
    aside and restored rather than discarded.
    """

    def setup_method(self) -> None:
        """Redirect the database to a new temporary directory."""
        self.tmpdir = tempfile.mkdtemp()
        self.saved = redirect_db(Path(self.tmpdir) / ".kiss")
        persistence._invalidate_chat_context_cache("")

    def teardown_method(self) -> None:
        """Restore the database paths and delete the temporary directory.

        A test's git repository in it holds read-only object files, which a
        plain ``rmtree`` cannot delete on Windows: hence ``rmtree_force``.
        """
        restore_db(self.saved)
        persistence._invalidate_chat_context_cache("")
        rmtree_force(self.tmpdir)


def job_id(started: str) -> str:
    """Return the job id of ``Bash(background=True)``'s ``Started background job <id> ...``."""
    assert started.startswith("Started background job "), started
    return started.split()[3]


def write_sea(folder: Path, name: str, source: str) -> Path:
    """Write ``<folder>/<name>/<name>_sea.py`` with *source* and return it."""
    path = folder / name / f"{name}_sea.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Bytes, not text mode: tests compare st_size and revisions with *source*, which CRLF
    # translation on Windows would change.
    path.write_bytes(source.encode("utf-8"))
    return path

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Pytest configuration and shared test utilities for KISS tests.

Orphan-sweep join guard
-----------------------

Every :class:`~kiss.server.server.AgentServer` constructor starts a
daemon thread named ``orphan-task-sweep`` that runs SQL on a per-thread
SQLite connection (see ``_run_orphan_sweep`` in
``kiss/server/server.py``).  About 150 test files construct a server in
``setUp`` and then, in ``tearDown``, close their persistence connection
and delete the temporary KISS_HOME.  Those teardowns used to close the
connection opened last by any thread, the sweep's included: with the
sweep still inside ``db.execute(...)``, the C-level
``pysqlite_connection_execute`` call dereferenced a freed connection and
the whole interpreter died with SIGSEGV, taking the entire pytest
process down with it.  A sweep that outlives the teardown still runs on
against a deleted KISS_HOME.

:func:`pytest_runtest_call` below therefore joins every live sweep
thread right before each ``unittest.TestCase.tearDown`` body runs — the
last moment at which the connection is still valid.  Joining is done by
wrapping the test instance's ``tearDown`` rather than from the
hookwrapper's ``finally``: for unittest-style tests pytest runs
``setUp``/test/``tearDown`` inside a single ``runtest`` call, so the
``finally`` would only fire long after ``tearDown`` already closed the
connection.  The ``finally`` is still used as a backstop for sweeps
started by non-unittest tests.

``IsolatedAsyncioTestCase`` needs the same guard on ``asyncTearDown``:
CPython's ``_callTearDown`` awaits ``asyncTearDown`` **before** it runs
the sync ``tearDown``, and the ~60 async server test files close
their persistence connection inside ``asyncTearDown`` — so wrapping only
the sync ``tearDown`` joins the sweep *after* the connection is already
closed, leaving the exact SIGSEGV this guard was added to prevent (seen as
the order-dependent crash in large ``tests/webapp`` runs, e.g.
``test_per_window_reply_isolation.py`` closing the connection while an
``orphan-task-sweep`` thread was inside ``_recover_orphaned_tasks``).
``asyncTearDown`` is therefore wrapped too, joining sweeps before its
body runs.
"""

import atexit
import contextlib
import ctypes
import functools
import http.server
import json
import os
import random
import re
import shutil
import socket
import socketserver
import stat
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import unittest
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Imported whole before any test thread can start the import lazily:
# ``pytest.approx`` reads ``sys.modules["numpy"]`` without the import
# lock and fails on a half-initialised module ("partially initialized
# module 'numpy' has no attribute 'isscalar'") when a background thread
# (a memory search's ``VectorIndex.search``) is importing it meanwhile.
import numpy  # noqa: F401
import pytest

# Generous: a sweep only walks the sentinel rows of one temporary
# database, so it finishes in milliseconds unless the machine is badly
# overloaded.
_SWEEP_JOIN_TIMEOUT_SECONDS = 30.0

_subprocess_rc = os.path.join(os.path.dirname(__file__), "..", "..", "..", ".coveragerc.subprocess")
if os.path.isfile(_subprocess_rc):
    os.environ.setdefault("COVERAGE_PROCESS_START", os.path.abspath(_subprocess_rc))

os.environ["BROWSER"] = "true"

# Muse-auth is on by default in production (see muse_auth._common.
# muse_auth_enabled), but the legacy connector suites emulate raw
# service HTTP endpoints and would otherwise route every request
# through a per-test authd daemon.  Pin the legacy transport for the
# whole session; the Muse suites opt back in per test with
# monkeypatch.setenv("KISS_MUSE_AUTH", "1").
os.environ["KISS_MUSE_AUTH"] = "0"

# A model that refuses a request hands the run to the refusal fallback
# model of the settings, ``openrouter/minimax/minimax-m4`` by default:
# with the developer's OpenRouter key in the environment, every test of
# a refusal would send a paid request there.  The session, and the
# daemons it spawns, start with none; a test of that fallback names one
# on ``DEFAULT_CONFIG.refusal_fallback_model``, in ``config.json`` or in
# a project's settings.
os.environ["KISS_REFUSAL_FALLBACK_MODEL"] = ""

# A memory search has a second stage, a cross-encoder hosted by
# OpenRouter, on by default wherever an OpenRouter key is exported
# (``kiss.core.memoryfield.rerank.default_reranker``): every test that
# searches a memory would send its pages there on the developer's key
# and rank by the answer.  The session, and the daemons it spawns, start
# with the stage off; a test of the stage hands ``MemoryTools`` a
# reranker of its own, or sets the variable with monkeypatch.setenv.
os.environ["KISS_MEMORY_RERANK"] = "0"

# A developer's ``CDPATH`` redirects a bare ``cd`` in every shell the tests
# start, and the shell guards judge such a ``cd`` by it (what follows it is
# then the shell's to resolve): the tests that pin where ``cd sub`` leads
# would pass only where none is exported.  A test of the guards' reading
# of ``CDPATH`` sets its own with monkeypatch.setenv("CDPATH", ...).
os.environ.pop("CDPATH", None)

# ``sshd`` exports ``SSH_CLIENT``, and a top-level bash started under it reads
# ``~/.bashrc`` before its command, so the sleep guard spends no long ``sleep``
# on a running job there (``useful_tools._runs_environment_text``).  A login
# shell that exports ``SHLVL`` hides the login from the suite; PowerShell
# under OpenSSH on Windows exports none, and the tests of that wait would
# pass only in a suite started locally.  A test of the guard's reading of
# the login sets its own with monkeypatch.setenv("SSH_CLIENT", ...).
for _ssh_login_marker in ("SSH_CLIENT", "SSH2_CLIENT"):
    os.environ.pop(_ssh_login_marker, None)


def _seed_voice_models(test_home: str, real_home: Path) -> None:
    """Link the developer's downloaded voice models into the test home.

    The voice tests (``kiss.server.speech`` and the browser
    wake-word pipeline) fetch 40-80 MB of Vosk models into
    ``$KISS_HOME/models`` on first use.  With the session-wide
    temporary ``KISS_HOME`` below, every pytest process re-downloaded
    them from alphacephei.com and ccoreilly.github.io, and under a
    parallel full run the TLS handshake regularly timed out.  Each
    entry of the real cache is symlinked individually, so a download
    that does happen lands in the temporary home and never touches
    the real cache (``_atomic_publish`` replaces the symlink, not its
    target).  Nothing is seeded when the real cache is absent.
    """
    # Absolute, or a relative KISS_HOME would yield links resolved
    # against the temporary models dir instead of the working directory.
    real_models = (real_home / "models").absolute()
    if not real_models.is_dir():
        return
    test_models = Path(test_home, "models")
    test_models.mkdir()
    for entry in real_models.iterdir():
        if not entry.name.startswith("."):
            try:
                (test_models / entry.name).symlink_to(entry)
            except OSError:  # Windows without the symlink privilege: download instead
                return


def _remove_test_kiss_home(home: str, owner_pid: int, tmp_root: str | None = None) -> None:
    """Delete the session ``KISS_HOME`` when the process that made it exits.

    Every pytest process (each split of a parallel run, each
    ``uv run pytest file.py``, ``--collect-only``, IDE discovery)
    imports this module and makes its own directory; before this
    handler existed nothing removed it, and 1,700 ``kiss_test_*``
    trees (6 GB) piled up in one month.  Registered with :mod:`atexit`
    rather than ``pytest_sessionfinish`` so it also fires for a plain
    import of the module and for a run cut short by ``pytest.exit`` or
    Ctrl-C.

    atexit runs handlers newest-first, so the three import-time
    handlers that still write into the home — persistence's event
    drain (``_drain_events_at_exit`` reopens ``history.db`` and
    recreates the directory for a queued event) and owner-marker
    release, and the subprocess reaper's last-resort sweep (the test
    bucket of a run cut short by ``pytest.exit`` never reached
    teardown) — would run *after* this one.  They are idempotent, so
    this handler runs them first and their own atexit calls find
    nothing left to do.  The database connection is deliberately left
    open: closing it while an ``orphan-task-sweep`` thread is inside
    ``execute`` is the SIGSEGV described in the module docstring, and
    unlinking an open SQLite file is harmless on POSIX.

    A child forked from the pytest process inherits the atexit table;
    the pid check keeps such a child from deleting its parent's home
    when it exits through ``sys.exit`` instead of ``os._exit``.
    Errors are ignored: a still-open ``history.db`` on Windows is not
    worth failing the exit for.

    The session temp root (see ``_make_session_tmp_root``) goes last,
    once the reaper has stopped the children that write into it.

    Args:
        home: The temporary ``KISS_HOME`` created at import.
        owner_pid: The pid of the process that created it.
        tmp_root: The session temp root, or None when there is none.
    """
    if os.getpid() != owner_pid:
        return
    subprocess_reaper._sweep_at_exit()
    _th._drain_events_at_exit()
    _th._release_owner_marker()
    shutil.rmtree(home, ignore_errors=True)
    if tmp_root is not None:
        _remove_session_tmp_root(tmp_root)


# Every pytest process routes its temp files into one directory with
# this prefix in the system temp dir (see ``_make_session_tmp_root``).
_SESSION_TMP_PREFIX = "kiss-pt-"


def _remove_session_tmp_root(root: str) -> None:
    """Delete the session temp root, except a live multiprocessing dir.

    multiprocessing's own exit finalizer deletes its ``pymp-*`` dir
    and prints a traceback when the dir is already gone, so such a dir
    stays, together with the root and its ``.lock``.  The lock dies
    with this process, and the next session's sweep deletes the rest.

    Args:
        root: The session temp root.
    """
    try:
        entries = list(os.scandir(root))
    except OSError:
        return
    keep_root = False
    for entry in entries:
        if entry.name.startswith("pymp-"):
            keep_root = True
        elif entry.name != ".lock":
            if entry.is_dir(follow_symlinks=False):
                shutil.rmtree(entry.path, ignore_errors=True)
            else:
                with contextlib.suppress(OSError):
                    os.unlink(entry.path)
    if not keep_root:
        shutil.rmtree(root, ignore_errors=True)


def _sweep_stale_session_tmp_roots(parent: str) -> None:
    """Delete the temp roots that dead pytest processes left in *parent*.

    ``pytest-timeout`` ends a hung session with ``os._exit`` and a
    parallel runner may SIGKILL a split; neither runs atexit.  An owner
    holds an exclusive ``flock`` on its root's ``.lock`` for life, so a
    lock this process can take means the owner is gone.  A root without
    ``.lock`` is still being created unless it is a day old.

    Args:
        parent: The directory the roots are created in.
    """
    import fcntl

    try:
        entries = [e for e in os.scandir(parent) if e.name.startswith(_SESSION_TMP_PREFIX)]
    except OSError:
        return
    day_ago = time.time() - 24 * 3600
    for entry in entries:
        try:
            fd = os.open(os.path.join(entry.path, ".lock"), os.O_RDWR)
        except FileNotFoundError:
            with contextlib.suppress(OSError):
                if entry.is_dir(follow_symlinks=False) and entry.stat().st_mtime < day_ago:
                    shutil.rmtree(entry.path, ignore_errors=True)
            continue
        except OSError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            continue
        try:
            shutil.rmtree(entry.path, ignore_errors=True)
        finally:
            os.close(fd)


def _make_session_tmp_root() -> tuple[str | None, int | None]:
    """Route this process's temp files, and its children's, into one root.

    Tests leaked ``tempfile`` trees into the shared temp dir faster than
    anyone deleted them (one hammer loop left 1,200 per run, and Chrome
    and Playwright leave fetcher and profile dirs whenever a test kills
    a browser).  On 2026-10-30 they had used 960,000 of the 1,048,576
    inodes of the ``/tmp`` tmpfs, and 2,500 tests of the full run failed
    at setup with ``ENOSPC``.  Now ``tempfile``, pytest's ``tmp_path``
    (pass ``--basetemp`` to keep it for a post-mortem) and every child
    that inherits ``TMPDIR`` write into a ``kiss-pt-*`` root that
    ``_remove_test_kiss_home`` deletes at exit, and the next session
    deletes a root whose owner died without running atexit.

    POSIX only: Windows has no ``flock`` to tell a dead owner, and its
    260-character path limit leaves no room for a longer temp prefix.

    The root is named by its real path: macOS's temp dir lies behind the
    ``/var`` link, and the worktree code opens a repository only through
    folders with no link on the way (``git_worktree._opened``).

    Returns:
        The root and the descriptor that holds its lock, or two Nones.
    """
    if os.name != "posix":
        return None, None
    import fcntl

    parent = os.path.realpath(tempfile.gettempdir())
    _sweep_stale_session_tmp_roots(parent)
    root = tempfile.mkdtemp(prefix=_SESSION_TMP_PREFIX, dir=parent)
    staged = os.path.join(root, ".lock.staged")
    lock_fd = os.open(staged, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    # Renamed only once locked, so a sweeper never finds ``.lock`` free.
    os.replace(staged, os.path.join(root, ".lock"))
    os.environ["TMPDIR"] = root
    tempfile.tempdir = root
    return root, lock_fd


_START_TMP_DIR = tempfile.gettempdir()
"""The temp directory as the session started, before ``_make_session_tmp_root``
re-points ``tempfile``: what must outlive the session's own root is kept under
it (:func:`_session_durations_path`)."""
_session_tmp_root, _session_tmp_lock_fd = _make_session_tmp_root()
_test_kiss_home = tempfile.mkdtemp(prefix="kiss_test_")
atexit.register(_remove_test_kiss_home, _test_kiss_home, os.getpid(), _session_tmp_root)
_seed_voice_models(_test_kiss_home, Path(os.environ.get("KISS_HOME") or Path.home() / ".kiss"))
os.environ["KISS_HOME"] = _test_kiss_home
# The kiss modules are imported only now: several read ``$KISS_HOME`` at
# import (``model_info`` loads ``MODEL_INFO`` and ``MY_MODELS.json``), so
# an earlier import made every test see the developer's own custom models
# (a host whose ``~/.s10s/MY_MODELS.json`` lists 25 endpoint models failed
# the catalog, picker and user-config tests, 2026-11-04).
from kiss.agents.sorcar import persistence as _th  # noqa: E402
from kiss.core import stop_signal, tool_interrupt, user_config  # noqa: E402
from kiss.core.file_lock import exclusive_file_lock  # noqa: E402
from kiss.core.kiss_error import KISSError  # noqa: E402
from kiss.core.processes import suppress_error_dialogs  # noqa: E402
from kiss.server.helpers import media_bytes, media_dirs  # noqa: E402
from kiss.tests import subprocess_reaper  # noqa: E402
from kiss.tests.server.pause import Pause  # noqa: E402

# A pytest process launched from a hidden window (the Windows full-suite
# driver) inherits an error mode under which CreateProcess of a corrupt
# executable blocks on a dialog nobody can click; the daemon opts out
# at start-up and so does the test process.
suppress_error_dialogs()
# The chat page auto-opens the Tips window once per version in every
# fresh browser context (web_server._build_html sends ``show: true``).
# The modal would intercept the clicks of the Playwright suites, so the
# session opts out the way a user does; the tips tests that need the
# auto-open point KISS_HOME at a home of their own.
Path(_test_kiss_home, "TIPS_DISABLED").write_text("test session opt-out\n")
# No daemon of the session asks PyPI for the latest release: the kill
# switch of ``web_server._fetch_latest_version`` is set here, and the
# daemons the tests spawn as subprocesses inherit it.  The update
# check's own tests lift it and serve a local stub instead.
os.environ["KISS_DISABLE_UPDATE_CHECK"] = "1"
# A daemon that knows of a release newer than this checkout raises a
# sticky "update available" toast over the top-right of every chat
# page, so Playwright clicks there failed deterministically whenever
# the live index was ahead (2026-09-23, 2026-10-02).  For the tests
# that hand a daemon such a release, the session snoozes the toast the
# way "Remind me later" does:
# ``web_server._is_update_snoozed`` treats an unparseable
# ``snoozedLatest`` as covering every release until ``snoozeUntilMs``.
# The passive settings-button badge still appears, so tests that wait
# for ``#cfg-update-btn.has-update`` keep their marker.  The snooze
# tests point KISS_HOME at a home of their own.
Path(_test_kiss_home, ".update-check.json").write_text(
    f'{{"snoozeUntilMs": {int(time.time() + 10 * 365 * 24 * 3600) * 1000}, "snoozedLatest": ""}}\n'
)
_th._KISS_DIR = Path(_test_kiss_home)
_th._DB_PATH = _th._KISS_DIR / "history.db"

DEFAULT_MODEL = "claude-opus-4-6"

# Platform gates.  A test that exercises a POSIX-only mechanism (pty,
# fcntl semantics, rlimits, signals, systemd, ``chmod``-based permission
# denial, ``bash`` scripts) skips on Windows with a reason naming the
# mechanism.  Use ``posix_only(...)`` for the mechanism itself and
# ``is_root()`` instead of ``os.geteuid() == 0``.  A test that only needs
# a file or a directory nobody can read runs on Windows too, inside
# ``made_unreadable(...)``.
IS_WINDOWS = sys.platform == "win32"


def posix_only(reason: str) -> pytest.MarkDecorator:
    """Skip the decorated test or module on Windows.

    Args:
        reason: The POSIX-only mechanism the test depends on.

    Returns:
        A ``skipif`` mark that fires on Windows.
    """
    return pytest.mark.skipif(IS_WINDOWS, reason=f"POSIX-only: {reason}")


def openssl_cli() -> str:
    """Return the ``openssl`` command line tool the tests use as an oracle.

    Windows has none on ``PATH`` unless someone put one there, but Git for
    Windows ships one in ``<Git>\\usr\\bin`` next to the ``<Git>\\cmd``
    directory that holds ``git.exe``.

    Returns:
        The tool's path, or plain ``"openssl"`` when it is nowhere to be found.
    """
    found = shutil.which("openssl")
    if found:
        return found
    git = shutil.which("git")
    if IS_WINDOWS and git:
        bundled = Path(git).resolve().parent.parent / "usr" / "bin" / "openssl.exe"
        if bundled.is_file():
            return str(bundled)
    return "openssl"


def is_root() -> bool:
    """Return whether the test process runs as root (never on Windows)."""
    return hasattr(os, "geteuid") and os.geteuid() == 0


def write_sh_stub(stub: Path, body: str) -> Path:
    """Write the executable ``sh`` script *body* to *stub* and run it once, up to its guard.

    macOS assesses a new executable on its first run, one at a time for
    the whole machine: 0.2 s on an idle Mac and a second or more while
    other tests run new stubs of their own, against 10 ms for every
    later run.  A test that gives its stub a short time to start (the
    0.5 s of a "stuck command" probe) saw the stub killed before it had
    marked its start.  The first run is made here instead: the script
    begins with a guard that ends it at once.

    Args:
        stub: The script's path; its folder exists.
        body: The script's lines after ``#!/bin/sh`` and the guard.

    Returns:
        *stub*.
    """
    stub.write_text('#!/bin/sh\n[ -n "$KISS_STUB_FIRST_RUN" ] && exit 0\n' + body)
    stub.chmod(0o755)
    subprocess.run([str(stub)], env={**os.environ, "KISS_STUB_FIRST_RUN": "1"}, check=True)
    return stub


@functools.cache
def host_sed_is_gnu() -> bool:
    """Return whether the ``sed`` on PATH is GNU sed, asked once with ``sed --version``.

    The shell-rewrite conversions model GNU sed, and the tests that
    check them against the host ``sed -i`` as the oracle skip without
    it: BSD sed (macOS) takes the script as the backup suffix of ``-i``
    and fails, and has no ``-z`` and no ``\\n`` in a replacement.
    """
    try:
        version = subprocess.run(
            ["sed", "--version"], capture_output=True, text=True, check=False, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return version.returncode == 0 and "GNU sed" in version.stdout


def seed_worktree(agent: Any, wt: Any) -> None:
    """Make *wt* the only pending worktree of the :class:`SorcarAgent` *agent* (``None``: none).

    Production fills ``agent._wts`` through ``create_worktree``; tests of
    the merge / finalize paths seed one pending worktree directly.

    Args:
        agent: A ``SorcarAgent`` (or subclass) instance.
        wt: The :class:`~kiss.agents.sorcar.git_worktree.GitWorktree`, or ``None``.
    """
    from kiss.agents.sorcar.git_worktree import _repo_key

    agent._wts = {} if wt is None else {_repo_key(wt): wt}


def executor_of(agent: Any) -> Any:
    """Install and return the :class:`KISSAgent` executor holding *agent*'s live model.

    ``SorcarAgent.run`` keeps the model of the session it drives on
    ``agent._current_executor``, which the ``set_model`` tool swaps.  A
    test that drives the real tool outside a run gives the agent an
    executor the same way and addresses the model through it.

    Args:
        agent: A ``SorcarAgent`` (or subclass) instance.
    """
    from kiss.core.kiss_agent import KISSAgent

    executor = KISSAgent(f"{agent.name} executor")
    agent._current_executor = executor
    return executor


def clear_classification_cache() -> None:
    """Forget every memoised task-classifier verdict, in memory and on disk.

    The classifier never resets its cache (the criteria text is part of
    the cache key); a test starts from and leaves an empty one with this.
    """
    from kiss.agents.sorcar import task_classifier

    with task_classifier._cache_lock:
        task_classifier._cache = None
        task_classifier._cache_loaded_from = None
        with contextlib.suppress(OSError):
            task_classifier._cache_path().unlink()


PORT_LEASE_SECONDS = 30.0
"""How long a port :func:`find_free_port` handed out is handed out to no other test process."""


def _port_lease_dir() -> str:
    """The directory of the port leases: one for every test process of this user on the machine.

    Not under the temp directory of the session, which each pytest
    process has for itself, and on POSIX not under ``TMPDIR`` either,
    which a run may set.
    """
    if os.name == "posix":
        return f"/tmp/kiss-test-ports-{os.getuid()}"
    return os.path.join(_START_TMP_DIR, "kiss-test-ports")


def _lease_port(port: int) -> bool:
    """Take the lease of *port* for :data:`PORT_LEASE_SECONDS`; ``False`` when it is taken.

    The lease is an empty file named after the port, and as old as the
    file.  Creating it is the taking (``O_EXCL``, so one process of two
    wins).  A file older than the lease lasts is an ended lease: it is
    looked at, removed and made anew under a lock every test process
    shares, since two processes that both saw it ended would otherwise
    each remove what they take for it, the second the first one's new
    lease, and both be handed the port.  No descriptor stays open after
    the call, so a test that counts its descriptors sees none of this.
    Where the directory cannot be written, or the lock not be had in
    ten seconds, the port is handed out without a lease, as it was
    before there were any.
    """
    directory = _port_lease_dir()
    path = os.path.join(directory, str(port))

    def take() -> bool:
        try:
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        except FileExistsError:
            return False
        return True

    try:
        os.makedirs(directory, mode=0o700, exist_ok=True)
        if take():
            return True
        with exclusive_file_lock(Path(directory) / ".lock", timeout=10):
            try:
                if time.time() - os.stat(path).st_mtime < PORT_LEASE_SECONDS:
                    return False
                os.unlink(path)
            except FileNotFoundError:
                pass  # removed by another hand (a cleaner of the temp directory)
            # Not ours for sure yet: a process that found no file may have made one since.
            return take()
    except OSError:
        return True


def find_free_port() -> int:
    """Return a TCP port that is free on 127.0.0.1 right now.

    A random port below every OS's ephemeral range (Linux hands out
    32768-60999, macOS and Windows 49152-65535) is tried first: a test
    that closes its listener and binds the same port again (a login
    session replaced by its successor) would otherwise race the
    outgoing connections of the parallel runner's other processes,
    which the kernel assigns from that range, for the port it just
    gave back.  Port 0 (kernel's pick) is the fallback.

    The port is free when it is returned and bound by the caller a
    moment later.  In that moment another test process of a parallel
    run could be handed the same random port, and the second of the
    two servers then found the address in use (a full run of 98
    processes: ``WSS bind to 127.0.0.1:20731 failed after 5
    attempts``).  So a port handed out is leased
    (:func:`_lease_port`): no other process gets it for
    :data:`PORT_LEASE_SECONDS`, by when its caller has bound it.
    """
    for _ in range(20):
        port = random.randrange(20000, 32768)
        if not _lease_port(port):
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for(predicate: Callable[[], bool], timeout: float = 30.0) -> bool:
    """Poll *predicate* every 20 ms until it holds (True) or *timeout* seconds pass (False).

    A monotonic deadline, so the poll's own sleeps do not stretch the wait.
    """
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
    return True


def in_call(thread: threading.Thread, name: str) -> bool:
    """Return whether *thread*'s stack is inside a call of the Python function *name*.

    A test that must know a thread reached a blocking step (a lock it
    waits for, a request it is serving) polls this with :func:`wait_for`.
    """
    frame = sys._current_frames().get(thread.ident or 0)
    while frame is not None:
        if frame.f_code.co_name == name:
            return True
        frame = frame.f_back
    return False


AMBIENT_AWS_ENV_VARS = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_CREDENTIAL_EXPIRATION",
    "AWS_PROFILE",
    "AWS_DEFAULT_PROFILE",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_ROLE_ARN",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
    "AWS_CREDENTIAL_FILE",
)
"""Environment variables through which boto3's default credential chain
finds AWS credentials without a config file."""


def hide_ambient_aws_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Hide the developer's ambient AWS credentials until *monkeypatch* is undone.

    ``bedrock_credentials_configured()`` consults boto3's default chain, so
    a real ``~/.aws`` profile, an exported key pair or an IRSA token would
    make Bedrock models "configured" in any test that expects no provider
    at all (default-model selection, the ``No model`` picker state).  The
    chain's environment variables are unset and its three file locations
    are pointed at files that do not exist; a test that needs an ambient
    source sets the variables it wants on top of this.

    The config singleton copied the exported variables when it was built,
    before any test: its copies are emptied too.  They kept Bedrock
    "configured" for a test that ran before any test of its process had
    reloaded the config, so the same test passed or failed with its
    position in the run.
    """
    from kiss.core import config as config_module

    for name in AMBIENT_AWS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
        if hasattr(config_module.DEFAULT_CONFIG, name):
            monkeypatch.setattr(config_module.DEFAULT_CONFIG, name, "")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("BOTO_CONFIG", str(tmp_path / "no-boto-config"))


@pytest.fixture(autouse=True)
def no_ambient_aws_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Hide the developer's ambient AWS credentials from every test.

    See :func:`hide_ambient_aws_credentials`.
    """
    hide_ambient_aws_credentials(monkeypatch, tmp_path)


@pytest.fixture
def mcp_redirect_port(monkeypatch: pytest.MonkeyPatch) -> int:
    """Run the MCP OAuth loopback redirect listener on a free ephemeral port.

    The product binds the fixed port 53683 (a dynamically registered
    client keeps working only while its redirect URI never changes), but
    every test registers a fresh client against its own in-process
    authorization server, so the port can differ per test.  Patching the
    module constants, which ``mcp_oauth`` reads at call time, lets the
    parallel runner's pytest processes run these tests at once instead
    of taking turns on one port.

    Returns:
        The port the redirect listener binds for this test.
    """
    from kiss.agents.sorcar import mcp_oauth

    port = find_free_port()
    monkeypatch.setattr(mcp_oauth, "MCP_REDIRECT_PORT", port)
    monkeypatch.setattr(mcp_oauth, "MCP_REDIRECT_URI", f"http://localhost:{port}/callback")
    return port


@pytest.fixture
def loopback_redirect_port(monkeypatch: pytest.MonkeyPatch) -> int:
    """Run the Slack/Discord PKCE loopback redirect listener on a free ephemeral port.

    Same idea as :func:`mcp_redirect_port` for the fixed port 53682 of
    ``_oauth_apps``: the tests' stand-in API servers accept any redirect
    URI, so each test gets its own port.  ``slack_sea`` and
    ``discord_sea`` import ``LOOPBACK_REDIRECT_URI`` by name, so their
    copies are patched too.

    Returns:
        The port the redirect listener binds for this test.
    """
    from kiss.agents.third_party_agents import _oauth_apps
    from kiss.agents.third_party_agents.discord import discord_sea
    from kiss.agents.third_party_agents.slack import slack_sea

    port = find_free_port()
    uri = f"http://localhost:{port}/callback"
    monkeypatch.setattr(_oauth_apps, "LOOPBACK_PORT", port)
    monkeypatch.setattr(_oauth_apps, "LOOPBACK_REDIRECT_URI", uri)
    monkeypatch.setattr(slack_sea, "LOOPBACK_REDIRECT_URI", uri)
    monkeypatch.setattr(discord_sea, "LOOPBACK_REDIRECT_URI", uri)
    return port


@contextlib.contextmanager
def occupy_loopback_port(port: int) -> Iterator[None]:
    """Listen on loopback *port* so that the code under test cannot bind it.

    ``SO_REUSEADDR`` on POSIX lets the blocker bind over TIME_WAIT leftovers
    of earlier tests while still denying a second listener.  On Windows
    that same flag *grants* the bind to any other ``SO_REUSEADDR`` socket
    (which every ``HTTPServer`` is), so the blocker needs
    ``SO_EXCLUSIVEADDRUSE`` there; Windows never refuses a TIME_WAIT port.

    Args:
        port: The loopback port to occupy.

    Yields:
        None while the port is held.
    """
    with socket.socket() as blocker:
        if sys.platform == "win32":
            blocker.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        blocker.bind(("127.0.0.1", port))
        blocker.listen(1)
        yield


@pytest.fixture
def refusing_port() -> Iterator[int]:
    """A localhost TCP port that refuses every connect for the whole test (:func:`refused_port`)."""
    with refused_port() as port:
        yield port


@contextlib.contextmanager
def refused_port() -> Iterator[int]:
    """A localhost TCP port on which every connect is refused while the context is open.

    The port is the local end of an *established* loopback connection
    (``holder`` connected to ``anchor``) that lives for the whole test.  A
    SYN from any other peer matches neither that connection nor a listener,
    so the kernel answers RST at once (``ECONNREFUSED``); and because the
    port is in use, no other socket can bind it or be handed it by
    ``bind(0)`` meanwhile -- unlike the bind/close/reuse-the-number pattern,
    which races with concurrent tests.

    A socket that is merely bound and never listening -- the earlier
    version of this fixture -- is refused only on Linux: macOS silently
    drops SYNs aimed at a CLOSED-state socket, so connects timed out
    instead and every "unreachable server" test failed there.
    """
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as anchor,
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder,
    ):
        anchor.bind(("127.0.0.1", 0))
        anchor.listen(1)
        holder.bind(("127.0.0.1", 0))
        holder.connect(anchor.getsockname())
        yield int(holder.getsockname()[1])


def source_pinned_env(**extra: str) -> dict[str, str]:
    """The environment for a child ``python`` that must import this checkout's ``kiss``.

    Prepends the source root of the imported ``kiss`` package to
    ``PYTHONPATH`` (keeping any entries already there), so a child started
    from a worktree does not import another checkout's editable install.

    Args:
        extra: Variables to set or override in the child's environment.

    Returns:
        A copy of ``os.environ`` with the pinned ``PYTHONPATH`` and *extra*.
    """
    import kiss

    src = str(Path(kiss.__file__).resolve().parents[1])
    path = os.environ.get("PYTHONPATH", "")
    return {**os.environ, "PYTHONPATH": src + (os.pathsep + path if path else ""), **extra}


@contextlib.contextmanager
def nproc_limit_lowered_to_one() -> Iterator[None]:
    """Lower the soft ``RLIMIT_NPROC`` to 1 for the block, then restore it.

    Threads count against the per-user process limit for a non-root
    uid, so inside the block ``Thread.start()`` genuinely raises
    ``RuntimeError`` on hosts that enforce the limit (Linux).

    The restore re-reads the hard limit instead of reusing the value
    reported before lowering: macOS *reports* the system-wide
    ``kern.maxproc`` as the hard limit but silently clamps it to
    ``kern.maxprocperuid`` on the first ``setrlimit`` call, so putting
    the reported value back raises ``ValueError: not allowed to raise
    maximum limit`` and would leave the whole pytest process stuck at
    soft NPROC=1 -- every later ``subprocess`` spawn then fails with
    ``BlockingIOError``.

    Raises:
        ValueError, OSError: The limit could not be lowered (the block
            is not entered).
    """
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
    resource.setrlimit(resource.RLIMIT_NPROC, (1, hard))
    try:
        yield
    finally:
        _, current_hard = resource.getrlimit(resource.RLIMIT_NPROC)
        resource.setrlimit(resource.RLIMIT_NPROC, (min(soft, current_hard), current_hard))


def thread_start_can_be_starved() -> bool:
    """Return whether lowering ``RLIMIT_NPROC`` makes ``Thread.start`` fail here.

    False for root (the limit is not enforced), on hosts where the limit
    cannot be lowered, and on hosts that do not count threads against it
    (macOS): tests that need real thread exhaustion skip in those cases.
    """
    if IS_WINDOWS or is_root():
        return False
    try:
        with nproc_limit_lowered_to_one():
            probe = threading.Thread(target=lambda: None)
            try:
                probe.start()
            except RuntimeError:
                return True
            probe.join()
            return False
    except (ValueError, OSError):
        return False


@contextlib.contextmanager
def no_descriptor_left() -> Iterator[None]:
    """Leave the process no free file descriptor for the block: a new one fails (EMFILE).

    The soft ``RLIMIT_NOFILE`` is lowered to the lowest free descriptor
    number, as it is for a process that has used its descriptors up,
    and never to 0: ``poll()`` refuses more descriptors than the limit
    (``EINVAL``), so a limit of 0 ended every thread that polled
    meanwhile, a test's own HTTP server in ``serve_forever`` among them,
    and not only the code under test.  A descriptor closed inside the
    block is free to be taken again.
    """
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    free = os.open(os.devnull, os.O_RDONLY)
    os.close(free)
    resource.setrlimit(resource.RLIMIT_NOFILE, (free, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


@contextlib.contextmanager
def made_unreadable(path: Path) -> Iterator[None]:
    """Keep *path* from being read for the block: a file's content, a directory's names.

    The file is still found, appended to and deleted, and the files of
    the directory still open, appear, move and go by name.

    POSIX takes the read permission away, which root ignores
    (:func:`is_root`).  A mode denies nothing on Windows: there the
    block holds a handle on *path* that shares no reading, so every
    other open that asks to read it (a listing is one) is a sharing
    violation, a ``PermissionError``, for an administrator too.  No
    file is renamed onto one held this way.

    Args:
        path: An existing file or directory.

    Yields:
        None while *path* cannot be read.
    """
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.restype = ctypes.c_void_p
        handle = kernel32.CreateFileW(
            str(path),
            0x0001,  # FILE_READ_DATA (FILE_LIST_DIRECTORY): an access the share mode governs
            0x0002 | 0x0004,  # FILE_SHARE_WRITE | FILE_SHARE_DELETE, and no FILE_SHARE_READ
            None,
            3,  # OPEN_EXISTING
            0x02000000,  # FILE_FLAG_BACKUP_SEMANTICS: without it no directory opens
            None,
        )
        if handle == ctypes.c_void_p(-1).value:  # INVALID_HANDLE_VALUE
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
    else:
        mode = stat.S_IMODE(path.stat().st_mode)
        path.chmod(mode & ~0o444)
        try:
            yield
        finally:
            path.chmod(mode)


# Errors a hot reader polling a file that writers atomically replace
# must retry rather than report as a torn read.  Windows refuses to open
# the target for the instant ``os.replace`` swaps it in (sharing
# violation -> ``PermissionError``); the next read sees one complete
# file.  NTFS also implements a superseding rename as "unlink the old
# name, link the new one", so with several writers racing on one target
# a lookup can land between the two steps and see no file at all
# (``FileNotFoundError``): measured on Windows Server 2022, 0 in 25k
# reads with 1-4 idle writers, ~1 % with 8 writers or a loaded machine;
# the ``FILE_RENAME_FLAG_POSIX_SEMANTICS`` rename shows the same window.
# Neither error is a torn file.  POSIX renames never do either, so there
# nothing is tolerated.
TRANSIENT_REPLACE_READ_ERRORS: tuple[type[OSError], ...] = (
    (PermissionError, FileNotFoundError) if IS_WINDOWS else ()
)

# Pause (seconds) between two reads of a hot reader polling a file that
# writers atomically replace.  Python's ``open`` takes no
# ``FILE_SHARE_DELETE``, so on Windows a reader that reopens the file
# back to back holds a handle ~90 % of the time (measured: 87 us per
# read, 12 us between reads) and every ``os.replace`` of the writer
# fails until it lands in the gap -- on a loaded machine that starves
# the writer for seconds.  No real consumer (an editor, the VS Code
# extension, a poller) reopens a file thousands of times per second; a
# 2 ms pause keeps the reader hot enough to catch a torn write while
# letting the writer publish.
HOT_READER_PAUSE = 0.002


def _shell_and_python_word(text: str) -> str:
    """Quote *text* as one ``sh`` word that is also a Python string expression.

    Adjacent quoted pieces concatenate in both languages.  Every character
    sits in single quotes (literal to ``sh``) except a backslash, written
    ``"\\\\"``, and a single quote, written ``"'"``: inside double quotes
    both languages read those as the same one character.
    """
    pieces = {"\\": '"\\\\"', "'": '"\'"'}
    return "".join(
        pieces.get(chunk, f"'{chunk}'") for chunk in re.split(r"([\\'])", text) if chunk
    )


def install_cli_script(script: Path, source: str) -> Path:
    """Write the Python program *source* to *script* as a stand-in CLI.

    The stand-in must be found by ``shutil.which(script.name)`` and start
    from ``subprocess.Popen([path, ...])`` exactly like the real CLI.  On
    POSIX that is the shebang line in *source* plus the executable bit.
    Windows cannot execute a shebang script (``WinError 193``) and
    ``shutil.which`` never returns an extensionless file there, so a
    ``<name>.cmd`` shim that runs the script through this interpreter is
    written beside it -- the same shape as the ``claude.cmd`` /
    ``codex.cmd`` shims npm installs.  Git bash (the shell behind the
    agent's ``Bash`` tool and cron command jobs) finds the extensionless
    file first and honours its shebang, so on Windows the shebang names
    this interpreter outright: ``/usr/bin/env python3`` would look for a
    ``python3`` that a uv-managed Windows box does not have.

    Args:
        script: Where to write the program (its directory goes on PATH).
        source: The program text, starting with a shebang line.

    Returns:
        The file to launch as the CLI: *script* itself, or its ``.cmd``
        shim on Windows (what ``shutil.which`` finds there), for tests
        that name the executable instead of searching PATH.
    """
    if IS_WINDOWS and source.startswith("#!"):
        source = f"#!{Path(sys.executable).as_posix()}\n{source.partition(chr(10))[2]}"
    elif source.startswith(f"#!{sys.executable}\n") and any(c.isspace() for c in sys.executable):
        # The kernel splits a shebang at its first blank and drops trailing
        # ones, so this interpreter cannot be named there: /bin/sh runs the
        # exec line, which Python reads as a string expression.
        program = source.partition("\n")[2]
        source = f'#!/bin/sh\n"exec" {_shell_and_python_word(sys.executable)} "$0" "$@"\n{program}'
    script.write_text(source, encoding="utf-8", newline="\n")
    script.chmod(0o755)
    if not IS_WINDOWS:
        return script
    shim = script.with_name(script.name + ".cmd")
    shim.write_text(f'@"{sys.executable}" "%~dp0{script.name}" %*\n', encoding="utf-8")
    return shim


@contextlib.contextmanager
def cli_printing(name: str, events: list[dict[str, Any]]) -> Iterator[None]:
    """Put a stand-in CLI *name* first on ``PATH`` that prints *events*, for the block.

    For a test that scripts what a CLI answers: the adapter finds the
    stand-in by its usual lookup and starts it with the command line it
    built; it reads its prompt to EOF, prints *events* one JSON line
    each and exits 0.

    Args:
        name: The executable the adapter looks for (``"claude"``, ``"codex"``).
        events: The events of the CLI's JSON stream, in order.
    """
    stream = "\n".join(json.dumps(event) for event in events) + "\n"
    source = (
        f"#!{sys.executable}\nimport sys\nsys.stdin.buffer.read()\nsys.stdout.write({stream!r})\n"
    )
    path = os.environ.get("PATH", "")
    with tempfile.TemporaryDirectory() as directory:
        install_cli_script(Path(directory) / name, source)
        os.environ["PATH"] = f"{directory}{os.pathsep}{path}"
        try:
            yield
        finally:
            os.environ["PATH"] = path


def read_browser_launches(home: Path) -> list[list[str]]:
    """Return the argv of every launch the fake browser in *home* recorded (none: [])."""
    log = home / "browser-log"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines()]


_FAKE_CLOUDFLARED_WRAPPER = """\
import os
import runpy
import sys
import sysconfig

# A bare ``cloudflared`` start gives ``['']``; ``run_path`` fills argv[0].
sys.argv = [sys.executable, *(sys.argv if sys.argv != [""] else [])]
try:
    runpy.run_path({body_path!r}, run_name="__main__")
except SystemExit as exc:
    code = exc.code
    code = code if isinstance(code, int) else (0 if code is None else 1)
else:
    code = 0
sys.stdout.flush()
sys.stderr.flush()
os._exit(code)
"""


def install_fake_cloudflared(directory: Path, body: str) -> Path:
    """Install a fake ``cloudflared`` executable running the Python *body*.

    The product spawns ``cloudflared`` by bare name from ``PATH`` and
    verifies pidfile processes by executable basename
    (``web_server._looks_like_cloudflared``), so the fake must be a
    single process that *is* named ``cloudflared`` -- a ``#!python``
    script is not: macOS ``ps -o comm=`` reports the *interpreter* for
    a shebang script (Linux reports the script), and Windows cannot run
    one at all.  So the fake is the interpreter itself under the name
    ``cloudflared``: a symlink to it on POSIX (the kernel names the
    process after the exec'd path), and on Windows -- where the kernel
    reports a symlink's *target* as the image path and a ``.cmd`` shim
    would make the visible process ``cmd.exe`` -- a copy of the base
    interpreter as ``cloudflared.exe`` beside its runtime DLLs.

    *body* is run through the embeddable-distribution mechanism, which
    CPython's ``getpath`` applies on every platform: a
    ``cloudflared._pth`` file adjacent to the executable pins
    ``sys.path`` to this directory plus the real installation's standard
    library and turns on ``import site``, and *body* runs from a
    ``sitecustomize`` module here, which ``site`` imports at startup.
    ``sys.argv`` is ``[<script path>, <cloudflared args>...]``.

    Callers add *directory* to ``PATH`` themselves.

    Args:
        directory: Existing directory that receives the fake.
        body: Python source to run; it may call ``sys.exit(code)``.

    Returns:
        Path of the executable (``cloudflared`` or ``cloudflared.exe``).
    """
    base = Path(getattr(sys, "_base_executable", sys.executable))
    if IS_WINDOWS:
        fake = directory / "cloudflared.exe"
        shutil.copy2(base, fake)
        for dll in [*base.parent.glob("python3*.dll"), *base.parent.glob("vcruntime*.dll")]:
            shutil.copy2(dll, directory / dll.name)
        stdlib_dirs = [base.parent / "Lib", base.parent / "DLLs"]
    else:
        fake = directory / "cloudflared"
        fake.unlink(missing_ok=True)
        fake.symlink_to(base)
        base_vars = {"base": sys.base_prefix, "platbase": sys.base_exec_prefix}
        stdlib_dirs = [
            Path(sysconfig.get_path("stdlib", vars=base_vars)),
            Path(sysconfig.get_path("platstdlib", vars=base_vars)) / "lib-dynload",
        ]
    # This directory goes FIRST: Debian's Python ships its own
    # ``sitecustomize.py`` in the stdlib directory, which would shadow
    # the fake's if the stdlib were searched before it.
    (directory / "cloudflared._pth").write_text(
        ".\n" + "".join(f"{d}\n" for d in stdlib_dirs) + "import site\n",
        encoding="utf-8",
    )
    body_path = directory / "fake_cloudflared_body.py"
    body_path.write_text(body, encoding="utf-8")
    (directory / "sitecustomize.py").write_text(
        _FAKE_CLOUDFLARED_WRAPPER.format(body_path=str(body_path)),
        encoding="utf-8",
    )
    return fake


def serve_http(
    test: unittest.TestCase, handler: type[http.server.BaseHTTPRequestHandler],
) -> int:
    """Serve *handler* on a free loopback port for the rest of *test*; return the port.

    A stand-in endpoint (a cloudflared metrics server ...) that never
    blocks the teardown: every request is answered on a thread of its own,
    a client that stalls mid-request is dropped after 10 s, and the
    cleanup stops the server, closes its socket and joins its thread.
    The listener's accept has a deadline too: the connection ``select``
    announced may be gone when the serving loop accepts it, and an accept
    with no deadline would then block ``shutdown``.
    """
    bounded = type(handler.__name__, (handler,), {"timeout": 10})
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), bounded)
    httpd.socket.settimeout(0.5)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    test.addCleanup(thread.join, 10)
    test.addCleanup(httpd.server_close)
    test.addCleanup(httpd.shutdown)
    return int(httpd.server_address[1])


def _serving_on(
    port: int, found: list[socketserver.TCPServer], frame_locals: dict[str, Any],
) -> bool:
    """``Pause`` matcher: the serving loop of the server on *port*, about to accept."""
    server = frame_locals.get("self")
    if isinstance(server, socketserver.TCPServer) and server.server_address[1] == port:
        found.append(server)
        return True
    return False


def stops_after_stale_readiness(port: int, stop: Callable[[], object]) -> bool:
    """Whether *stop* ends the server on *port* within 5 s once its announced connection is gone.

    The serving loop is held where ``select`` has announced a connection and
    ``get_request`` is about to accept it; another accept takes that
    connection first, and the loop goes on before *stop* runs.  An accept
    with no deadline then blocks ``shutdown`` until another client
    connects: such a client rescues *stop* afterwards, so a server without
    the deadline fails the caller's assertion instead of hanging the test.
    """
    found: list[socketserver.TCPServer] = []
    hold = Pause(
        socketserver.TCPServer.get_request.__code__, functools.partial(_serving_on, port, found),
    )
    stopper = threading.Thread(target=stop, daemon=True)
    try:
        with hold, socket.create_connection(("127.0.0.1", port), timeout=5):
            assert hold.paused.wait(10), "the serving loop never accepted"
            found[0].socket.accept()[0].close()
            hold.release()
            stopper.start()
            stopper.join(5)
            return not stopper.is_alive()
    finally:
        if stopper.is_alive():
            with contextlib.suppress(OSError):
                socket.create_connection(("127.0.0.1", port), timeout=5).close()
            stopper.join(10)


class PageServer(http.server.ThreadingHTTPServer):
    """A web server for a page that opens many connections at once.

    The remote page fetches some thirty scripts at once.  The listen queue
    of the stdlib's servers holds five connections, and while the thread
    that accepts them gets no CPU under full-suite load, macOS resets every
    connection the queue has no room for: Chromium reports
    ``net::ERR_CONNECTION_RESET`` and the page ends on its error page
    (full-suite run of 2026-12-04, ``test_remote_desktop_layout``).
    """

    request_queue_size = 128


def write_media(root: Path) -> None:
    """Write the web app's files into ``root/media`` as this installation's daemon serves them.

    The page of ``_build_html()`` names every file of the installation:
    the released ones, with the parts of the private features filled in,
    and the files of those features (:func:`kiss.server.helpers.media_bytes`).
    A static server that serves the released folder alone answers 404 for
    the others, and ``media/assetLoadGuard.js`` reloads the page three
    times for a script or a stylesheet it did not get.

    Args:
        root: The directory the static server serves.
    """
    media = root / "media"
    media.mkdir()
    for folder in media_dirs():
        for source in folder.iterdir():
            (media / source.name).write_bytes(media_bytes(source.name))


_STAND_IN_DEVICES = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"]
"""The Chromium switches that give a page a microphone and a camera that are no device."""

_MICROPHONE_ANSWERED = """() => Promise.race([
  navigator.mediaDevices.getUserMedia({audio: true}).then(() => true, () => true),
  new Promise((resolve) => setTimeout(resolve, 30000, false)),
])"""
"""Whether the page that asks for the microphone gets an answer, a stream or a refusal, in 30 s."""


def _empty_page(route) -> None:
    """Answer the request of the Playwright *route* with an empty page."""
    route.fulfill(content_type="text/html", body="")


@functools.cache
def _stand_in_microphone_answers() -> bool:
    """Whether headless Chromium answers a page that asks for its stand-in microphone.

    Asked once a process: each suite that takes this conftest over has a
    fixture :func:`stand_in_microphone` of its own.
    """
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        page = playwright.chromium.launch(args=_STAND_IN_DEVICES).new_page()
        # Only a page of a secure origin may ask for a microphone.
        page.route("https://microphone.test/", _empty_page)
        page.goto("https://microphone.test/")
        return bool(page.evaluate(_MICROPHONE_ANSWERED))


@pytest.fixture(scope="session")
def stand_in_microphone() -> None:
    """Skip the test on a Mac where Chromium does not hand its stand-in microphone to a page.

    A page under test gets its microphone from Chromium's stand-in device
    (``--use-fake-device-for-media-stream``).  On macOS Chromium opens the
    default input device of the machine as well, to read its format
    (``AudioManagerMac::GetInputStreamParameters``), and macOS answers
    that once somebody at the screen has said whether the program that
    started the tests (a terminal, the daemon) may use the microphone.
    Until then the page's ``getUserMedia`` stays unanswered and a test
    that waits for the microphone times out, whatever the page does
    (Chromium 156, full-suite run of 2026-12-25: the tests were started
    by the ``kiss-web`` daemon, which macOS had no answer for).

    A test that needs the stand-in microphone asks for this fixture:
    ``@pytest.mark.usefixtures("stand_in_microphone")``.
    """
    if sys.platform != "darwin":
        return
    # On a thread of its own: the test may hold a Playwright already, and a thread runs one.
    with ThreadPoolExecutor(max_workers=1) as probe:
        answers = probe.submit(_stand_in_microphone_answers).result()
    if not answers:
        pytest.skip(
            "Chromium did not hand its stand-in microphone to a page in 30 s: macOS holds the"
            " request until somebody at the screen answers whether the program that started"
            " the tests may use the microphone (System Settings > Privacy & Security > Microphone)"
        )


def goto_retrying_network_change(page, url: str, **goto_kwargs) -> None:
    """Navigate the Playwright *page* to *url*, retrying ``ERR_NETWORK_CHANGED``.

    Chromium aborts every in-flight request with ``net::ERR_NETWORK_CHANGED``
    when a host interface appears or disappears mid-request; on this box
    other jobs' Docker containers add and remove veth links all the time,
    so under full-suite load a first navigation sporadically dies that way.
    The navigation is retried up to three times for that error only; any
    other error, or a third failure, propagates unchanged.

    The same event can also strike the remote webapp's self-reload: when
    one of the page's scripts fails to load, the guard in
    ``media/assetLoadGuard.js`` reloads the page (up to three times
    in a row), and when a reload's own document request is aborted too,
    Chromium shows its error page
    (``chrome-error://chromewebdata/``, an empty DOM). ``page.goto`` tracked
    the first navigation and returns normally, so the caller's first
    ``wait_for_selector`` would sit out its full timeout. That case is
    retried under the same rule: only when the failed navigation reported
    ``net::ERR_NETWORK_CHANGED``; any other reason raises an
    ``AssertionError`` naming it, so a real server fault stays visible.

    Args:
        page: A ``playwright.sync_api.Page``.
        url: The address to open.
        **goto_kwargs: Passed through to ``page.goto`` (``wait_until`` ...).
    """
    _navigate_retrying_network_change(page, functools.partial(page.goto, url, **goto_kwargs), url)


def mark_version_seen(context_or_page) -> None:
    """Make a fresh Playwright profile one that already saw the running version.

    The first page load of a version (a fresh install, an update) leaves
    only the Recommendations section of the task-info panel expanded
    (``resetMetaSectionsForVersion`` in ``media/main.js``).  Tests about
    the panel's everyday layout want what every later load shows (every
    section expanded, the user's folds kept), so this stores the running
    version under the key main.js checks before the page's scripts run.
    The script runs in every document of the profile, and two of them
    keep nothing and refuse the write: the empty page a dropped load is
    made again from (``singularity.tests.sdlc.browser.load``) and the
    page Chromium shows in the place of a load it dropped.  There the
    script does nothing: an error of it would fail a test that hears the
    script errors of its pages.

    Args:
        context_or_page: A Playwright ``BrowserContext`` or ``Page``;
            ``add_init_script`` is called on it.
    """
    from kiss.server.web_server import _read_version

    version = _read_version().replace("\\", "\\\\").replace("'", "\\'")
    context_or_page.add_init_script(
        f"try {{ localStorage.setItem('kiss-meta-sections-version', '{version}'); }} catch (e) {{}}"
    )


def compact_mode_off(context_or_page) -> None:
    """Make a fresh Playwright profile one that turned Compact mode off.

    Compact mode is on by default (``storedCompactMode`` in
    ``media/main.js``): a running task reads as one line and a card.
    Tests about the full transcript (every panel of every step) want
    the mode off, as a browser keeps it once the "..." menu's Compact
    mode line turned it off.  A setting the page stored itself is left
    as it is, so a test that turns the mode on keeps it across reloads.
    The mobile layout has the mode on whatever is stored.

    Args:
        context_or_page: A Playwright ``BrowserContext`` or ``Page``;
            ``add_init_script`` is called on it.
    """
    context_or_page.add_init_script(
        "try { if (localStorage.getItem('kissCompactMode') === null)"
        " localStorage.setItem('kissCompactMode', 'off'); } catch (e) {}"
    )


def turn_compact_mode_off(page) -> None:
    """Turn Compact mode off on a loaded page, with the "..." menu's line.

    For a page that keeps no setting (one written with ``set_content``
    on ``about:blank``, whose localStorage throws), where
    ``compact_mode_off`` has nothing to store into: the line's press
    holds for the page.

    Args:
        page: A Playwright ``Page`` showing the chat page.
    """
    page.evaluate(
        "() => { const line = document.getElementById('compact-btn');"
        " if (line.getAttribute('aria-checked') === 'true') line.click(); }"
    )


def reload_retrying_network_change(page, **reload_kwargs) -> None:
    """Reload the Playwright *page*, retrying ``ERR_NETWORK_CHANGED``.

    ``page.reload()`` is a navigation like ``page.goto`` and dies the same
    way when a host interface changes mid-request (full-suite run of
    2026-10-01: ``Page.reload: net::ERR_NETWORK_CHANGED`` in
    ``test_activity_bar``). Same retry rule as
    :func:`goto_retrying_network_change`: up to three attempts, for that
    error only.

    Args:
        page: A ``playwright.sync_api.Page``.
        **reload_kwargs: Passed through to ``page.reload`` (``wait_until`` ...).
    """
    _navigate_retrying_network_change(
        page, functools.partial(page.reload, **reload_kwargs), page.url
    )


_TWO_FRAMES_JS = """() => {
  window.__kissTwoFrames = false;
  requestAnimationFrame(() => requestAnimationFrame(() => { window.__kissTwoFrames = true; }));
}"""


def wait_two_frames(page, timeout_ms: int = 10000) -> None:
    """Return once the Playwright *page* has drawn two more frames.

    A page sizes what changed in the frame after the change, so two
    frames see it laid out.  Waited for with a deadline: ``page.evaluate``
    of a promise has none, and the suite runs with no test timeout.

    Args:
        page: A ``playwright.sync_api.Page``.
        timeout_ms: How long to wait for the frames, in milliseconds.
    """
    page.evaluate(_TWO_FRAMES_JS)
    page.wait_for_function("window.__kissTwoFrames === true", timeout=timeout_ms)


def _navigate_retrying_network_change(page, navigate: Callable[[], object], label: str) -> None:
    """Run *navigate* on *page* up to three times while it fails with ``ERR_NETWORK_CHANGED``.

    Args:
        page: A ``playwright.sync_api.Page``.
        navigate: A no-argument callable performing the navigation (a bound
            ``page.goto``/``page.reload`` with its arguments).
        label: The address named in the error when the page ends on
            Chromium's error page for a reason other than a network change.
    """
    from playwright.sync_api import Error as PlaywrightError

    failures: list[str] = []

    def note_failed_navigation(request) -> None:
        # Every failed request, not only navigations: the webapp
        # reloads itself when a page script or stylesheet fails to
        # load, so the asset that died is the cause of a reload that
        # then ends on the error page (full-suite run of 2026-10-12:
        # an unexplained self-reload under a 97-way load).
        kind = "navigation" if request.is_navigation_request() else request.resource_type
        failures.append(f"{request.url} ({kind}): {request.failure}")

    page.on("requestfailed", note_failed_navigation)
    try:
        for attempt in range(3):
            failures.clear()
            try:
                navigate()
            except PlaywrightError as exc:
                if "net::ERR_NETWORK_CHANGED" not in str(exc) or attempt == 2:
                    raise
                time.sleep(1.0)
                continue
            if not page.url.startswith("chrome-error://"):
                return
            network_changed = any("net::ERR_NETWORK_CHANGED" in f for f in failures)
            if not network_changed or attempt == 2:
                raise AssertionError(f"{label} ended on {page.url}; failed requests: {failures}")
            time.sleep(1.0)
    finally:
        page.remove_listener("requestfailed", note_failed_navigation)


def click_row_menu_item(row, control: str) -> None:
    """Click the line *control* of the "…" menu of a Chats-panel *row*.

    A chat panel's header and a task panel show one line: their buttons
    (favourite, pin, rename, copy, delete) are the lines of a menu that
    the row's "…" button opens (``makeSidebarRowMenu`` in
    ``media/main.js``), so a button is clicked the way a user reaches it.
    The fold button is not one of them: it sits on the row's line, left
    of the "…" button (``row.locator(":scope > .sidebar-item-collapse")``).

    Args:
        row: A ``playwright.sync_api.Locator`` of one
            ``.history-chat-header`` or one ``.running-item``.
        control: A CSS selector of the menu's button to click, e.g.
            ``".history-chat-pin"``.
    """
    row.locator(":scope > .sidebar-item-more").click()
    row.locator(":scope > .sidebar-item-actions").locator(control).click()


_STRIP_OPTION_JS = """([id, value]) => {
  const option = Array.from(document.getElementById(id).options)
    .find(o => o.value === value && !o.disabled);
  return option ? [option.index, option.textContent] : null;
}"""


def pick_in_strip(page, select_id: str, value: str, typed: str | None = None) -> None:
    """Pick an entry of a drop-down of the bottom strip, as a user does.

    The machine, working directory and project drop-downs of the strip
    along the bottom of the window (``#bottom-strip`` in
    ``media/chat.html``) are buttons that open a list with a search box
    (``media/searchSelect.js``); the ``<select>`` behind each is hidden
    and only names the entries.  The button is pressed, the entry's
    text is typed into the search box and the entry is clicked.

    Args:
        page: A ``playwright.sync_api.Page`` showing the app.
        select_id: ``"chat-machine"``, ``"chat-workdir"`` or
            ``"chat-project"``.
        value: The value of the entry's ``<option>`` (a machine's name,
            a folder's path, a project's id).
        typed: What to type into the search box; the entry's own text
            when omitted.
    """
    wrap = page.locator(f"#{select_id}-wrap")
    wrap.locator(".strip-select-btn").click()
    search = wrap.locator(".search-select-search")
    search.wait_for(state="visible")
    page.wait_for_function(f"arg => ({_STRIP_OPTION_JS})(arg) !== null", arg=[select_id, value])
    index, text = page.evaluate(_STRIP_OPTION_JS, [select_id, value])
    search.fill(text if typed is None else typed)
    wrap.locator(f'.search-select-item[data-index="{index}"]').click()


def pytest_addoption(parser):
    parser.addoption(
        "--model",
        action="store",
        default=DEFAULT_MODEL,
        help=f"Model name to test (default: {DEFAULT_MODEL})",
    )


def join_orphan_sweeps() -> None:
    """Wait for every live ``AgentServer`` startup thread that writes the database.

    Both the ``orphan-task-sweep`` and the ``task-machine-backfill``
    thread touch the test's temporary home; a teardown that removes it
    under them makes them log spurious tracebacks after the session.

    Returns:
        None. Threads that outlive the timeout are left running: the
        caller cannot do better, and blocking forever would hang the
        whole session.
    """
    for thread in threading.enumerate():
        if thread.name in ("orphan-task-sweep", "task-machine-backfill") and thread.is_alive():
            thread.join(timeout=_SWEEP_JOIN_TIMEOUT_SECONDS)


def _tear_down_after_orphan_sweeps(tear_down: Callable[[], None]) -> None:
    """Join lingering orphan sweeps, then run the test's own teardown.

    Args:
        tear_down: The ``unittest.TestCase.tearDown`` bound method this
            call replaces.

    Returns:
        None.
    """
    join_orphan_sweeps()
    tear_down()


async def _async_tear_down_after_orphan_sweeps(
    tear_down: Callable[[], Awaitable[None]],
) -> None:
    """Join lingering orphan sweeps, then run the async teardown body.

    ``IsolatedAsyncioTestCase._callTearDown`` awaits ``asyncTearDown``
    BEFORE the sync ``tearDown``, so this is the last moment at which
    the history database — which many async server fixtures close and
    delete inside ``asyncTearDown`` — is still guaranteed there for a sweep.

    Args:
        tear_down: The ``asyncTearDown`` bound coroutine method this
            call replaces.

    Returns:
        None.
    """
    join_orphan_sweeps()
    await tear_down()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Iterator[None]:
    """Guard every test's teardown against the orphan-sweep race.

    Also unbinds the runner thread's stop event afterwards.  A test that
    binds one (``printer._thread_local.stop_event = ...``) publishes it
    for the whole thread — that is the point of
    :mod:`kiss.core.stop_signal`, which lets model streams see a stop —
    so a test that leaves a *set* event behind would make the next
    test's first ``print()`` raise ``KeyboardInterrupt``.  Production
    unbinds per run; tests get it centrally here.

    A test that leaves the runner thread marked as holding Stops back
    (``tool_interrupt.call_without_injection``) fails here: only a
    tracer raising at the first line of that call's ``finally`` does
    it, a point no real exception reaches, and every later test's Stop
    aimed at the thread would be parked for good.

    Args:
        item: The test about to run. For ``unittest.TestCase`` items its
            ``tearDown`` — and for ``IsolatedAsyncioTestCase`` items its
            ``asyncTearDown``, which runs first — is wrapped so sweeps
            are joined before the teardown body closes the database.

    Returns:
        Generator required by the pytest hookwrapper protocol.
    """
    instance = getattr(item, "instance", None)
    if isinstance(instance, unittest.TestCase):
        instance.tearDown = functools.partial(  # type: ignore[method-assign]
            _tear_down_after_orphan_sweeps,
            instance.tearDown,
        )
    if isinstance(instance, unittest.IsolatedAsyncioTestCase):
        # functools.partial of a coroutine function still satisfies
        # the inspect.iscoroutinefunction assert in _callAsync.
        instance.asyncTearDown = functools.partial(  # type: ignore[method-assign]
            _async_tear_down_after_orphan_sweeps,
            instance.asyncTearDown,
        )
    try:
        yield
    finally:
        join_orphan_sweeps()
        stop_signal.set_thread_stop_event(None)
        if tool_interrupt._HELD.pop(threading.get_ident(), None) is not None:
            pytest.fail("the test left its thread holding Stops back (tool_interrupt._HELD)")


def simple_calculator(expression: str) -> str:
    """Evaluate a simple arithmetic expression.

    Args:
        expression: The arithmetic expression to evaluate (e.g., '2+2', '10*5')

    Returns:
        The result of the expression as a string
    """
    try:
        compiled = compile(expression, "<string>", "eval")
        return str(eval(compiled, {"__builtins__": {}}, {}))
    except Exception as e:
        raise KISSError(f"Error evaluating expression: {e}") from e


def has_openai_api_key() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def has_anthropic_api_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def has_gemini_api_key() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY"))


def has_openrouter_api_key() -> bool:
    return bool(os.environ.get("OPENROUTER_API_KEY"))


def get_required_api_key_for_model(model_name: str) -> str | None:
    """Return the environment variable a model needs, or ``None`` if none.

    Derived from the two routing tables in
    :mod:`kiss.core.models.model_info` — the same ones the ``model()``
    factory dispatches on — so a vendor added there is honoured here
    without a second, hand-maintained copy of its prefixes drifting out
    of sync.  ``None`` means the model needs no API key: either it is
    routed to a subscription CLI (``cc/``, ``codex/``), whose credential
    is a local executable, or nothing routes it at all.

    Args:
        model_name: A ``MODEL_INFO`` key.

    Returns:
        The environment variable name, or ``None``.
    """
    from kiss.core.models.model_info import (
        _NATIVE_PROVIDERS,
        _match_openai_compatible_provider,
    )

    provider = _match_openai_compatible_provider(model_name)
    if provider is not None:
        return provider.api_key_name
    for prefix, _label, api_key_name in _NATIVE_PROVIDERS:
        if model_name.startswith(prefix):
            return api_key_name
    return None


def has_api_key_for_model(model_name: str) -> bool:
    key_name = get_required_api_key_for_model(model_name)
    if key_name is None:
        return True
    return bool(os.environ.get(key_name))


def skip_if_no_api_key_for_model(model_name: str) -> None:
    key_name = get_required_api_key_for_model(model_name)
    if key_name and not os.environ.get(key_name):
        raise unittest.SkipTest(f"Skipping test: {key_name} is not set")


requires_openai_api_key = pytest.mark.skipif(
    not has_openai_api_key(), reason="OPENAI_API_KEY environment variable not set"
)
requires_anthropic_api_key = pytest.mark.skipif(
    not has_anthropic_api_key(), reason="ANTHROPIC_API_KEY environment variable not set"
)
requires_gemini_api_key = pytest.mark.skipif(
    not has_gemini_api_key(), reason="GEMINI_API_KEY environment variable not set"
)
requires_openrouter_api_key = pytest.mark.skipif(
    not has_openrouter_api_key(), reason="OPENROUTER_API_KEY environment variable not set"
)


@pytest.fixture(autouse=True)
def _offline_memory_embeddings(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hide the developer's ``OPENAI_API_KEY`` from every test that is not a live OpenAI test.

    An agent run with memory on (the default) starts with a recall that
    embeds the task text through
    ``kiss.core.memoryfield.index.default_embedder``, which calls
    OpenAI's embedding API whenever that key is exported and uses the
    offline hashed embedding otherwise.  The recall swallows its
    failures, so a test passes either way; without this fixture it would
    also send the task text out on the developer's key.  A test marked
    ``live_api`` or gated by :data:`requires_openai_api_key` keeps the
    key.

    A daemon started by the test copies the keys from the environment
    into ``DEFAULT_CONFIG``, which blanks this one there until the test
    ends (:func:`_config_keys_given_back`).
    """
    node = request.node
    if node.get_closest_marker("live_api") is not None:
        return
    if requires_openai_api_key.mark in node.iter_markers("skipif"):
        return
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture(autouse=True)
def _config_keys_given_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give ``DEFAULT_CONFIG`` back, when the test ends, the provider keys it holds now.

    A daemon started by a test copies the keys from the environment into
    ``DEFAULT_CONFIG`` (``user_config._refresh_config``).  A test that
    hides a key gets the variable back from ``monkeypatch``; the config
    kept the blank, and a live test later in the same process asked its
    provider without a key.  What is recorded here is undone last, after
    whatever the test itself patched.
    """
    from kiss.core.config import DEFAULT_CONFIG
    from kiss.core.user_config import API_KEY_ENV_VARS

    for name in API_KEY_ENV_VARS:
        monkeypatch.setattr(DEFAULT_CONFIG, name, getattr(DEFAULT_CONFIG, name))


@pytest.fixture(autouse=True)
def _isolated_default_workdir(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point ``AgentServer``'s default ``work_dir`` away from this repo.

    ``AgentServer.__init__`` falls back to ``os.getcwd()`` when
    ``KISS_WORKDIR`` is unset, which is the *developer repository* when
    pytest runs from the repo root.  Since the diff/merge review was
    removed, ``_run_task_inner`` auto-commits a dirty working tree at
    task end — so any test that drives ``_run_task`` on a server whose
    ``work_dir`` was never overridden would commit the developer's
    in-progress work.  Defaulting the variable to a per-test temporary
    directory makes that path harmless.

    The override is unconditional — it also replaces an ambient
    ``KISS_WORKDIR`` — because developer machines commonly run the
    daemon with the variable pointing at the repository itself, and
    honoring that value would disable the guard exactly where it
    matters.  Tests that need a specific work dir must set the
    variable (or assign ``server.work_dir``) inside their own
    setup/body, which runs after this fixture and therefore wins.
    The directory lives in the system temp dir rather than under
    pytest's ``basetemp``: it must be OUTSIDE the test's own
    ``tmp_path`` (so tests that scan their ``tmp_path`` do not see an
    extra entry) and OUTSIDE the repository even when pytest is run
    with an in-repo ``--basetemp`` (e.g. ``--basetemp=./tmp/...`` from
    a parallel split runner) — a default work dir nested anywhere
    inside the repo's git tree would still let the auto-commit reach
    the developer's checkout.

    Yields:
        None.
    """
    default_dir = tempfile.mkdtemp(prefix="kiss-default-workdir-")
    monkeypatch.setenv("KISS_WORKDIR", default_dir)
    yield
    shutil.rmtree(default_dir, ignore_errors=True)


@functools.cache
def _claude_cli_gap(cli: str) -> str:
    """Return what the ``claude`` CLI at *cli* lacks to run a ``cc/`` turn (``""``: nothing).

    The CLI itself is asked, in one process for each CLI of a session: it
    gets the command line of a turn, with every option the adapter passes
    (the system prompt file and the effort level too), and an empty
    prompt.  It reads its options before it looks for the prompt, so a
    CLI older than one of them answers ``error: unknown option
    '--safe-mode'`` (up to 2.1.168; the option came with 2.1.169) where
    one that knows them all answers that it got no input.  Neither asks a
    model.  ``claude --help`` cannot tell the two apart: it wins over an
    unknown option, and it does not list the options the CLI hides
    (``--thinking-display``).
    """
    from kiss.core.models.claude_code_model import ClaudeCodeModel

    turn = ClaudeCodeModel("cc/haiku", {"system_instruction": "probe", "reasoning_effort": "low"})
    turn.initialize("")
    try:
        turn.generate()
    except KISSError as refusal:
        unknown = re.search(r"unknown option '(.+?)'", str(refusal))
        if unknown is not None:
            version = subprocess.run(
                [cli, "--version"], capture_output=True, text=True, check=False, timeout=20,
            )
            return (
                f"the installed claude CLI is {version.stdout.strip()} and does not know the"
                f" option {unknown.group(1)} that a cc/ turn passes"
                " (`claude update` installs a CLI that does)"
            )
    return ""


@pytest.fixture
def claude_live_billing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make a live ``cc/`` test bill whatever this host can pay with.

    The subscription switch defaults to on, so the real ``claude`` CLI is
    run without ``ANTHROPIC_API_KEY`` and needs a ``claude login``.  On a
    host without that login the test falls back to the API key by turning
    the switch off for its duration, and skips when there is no key either
    (the ``live_cli`` contract: never fail on the developer's credentials).

    A key the CLI saved at an earlier ``/login`` is no subscription
    either, and ``claude auth status`` reports it whether or not a turn
    can still use it ("Not logged in" for one that cannot): the exported
    key is billed in its place.

    No credential runs a turn on a CLI that does not know an option the
    turn passes: the test skips, naming the CLI's version and the option
    (:func:`_claude_cli_gap`).
    """
    from kiss.core.config import DEFAULT_CONFIG
    from kiss.core.models.claude_code_model import claude_auth_status

    cli = shutil.which("claude")
    if cli is not None and (gap := _claude_cli_gap(cli)):
        pytest.skip(gap)
    status = claude_auth_status()
    exported = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if status["loggedIn"] and not (exported and status["authMethod"] == "api_key"):
        return
    if not exported:
        pytest.skip("claude is not logged in and ANTHROPIC_API_KEY is not set")
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)


@pytest.fixture(autouse=True)
def _isolated_codex_home(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point ``CODEX_HOME`` at a directory that does not exist.

    ``codex/`` turns read the ``codex`` CLI's ``auth.json`` (default
    ``~/.codex``) to refuse a saved API-key login while the subscription
    switch is on.  Tests with a fake ``codex`` must not see the
    developer's own login; tests marked ``live_cli`` spawn the real CLI
    and keep the real home.  A test of the login check sets its own.
    """
    if request.node.get_closest_marker("live_cli") is None:
        monkeypatch.setenv("CODEX_HOME", os.path.join(_test_kiss_home, "no-codex-home"))


def _drop_redundant_config_overrides() -> None:
    """Delete ``CONFIG_DIR``/``CONFIG_PATH`` overrides equal to the lazy value.

    ``user_config.CONFIG_DIR``/``CONFIG_PATH`` are lazy module
    attributes that follow ``$KISS_HOME``; a materialized override with
    the very same value resolves identically *now* but silently stops
    following later ``KISS_HOME`` swaps — the mechanism behind the
    ``remote_password`` shared-config leak.  Overrides pointing anywhere
    else belong to a live test or module-scoped harness redirection and
    are kept.

    Returns:
        None.
    """
    from kiss.core.config import kiss_home

    module_dict = vars(user_config)
    lazy_dir = kiss_home()
    for name, lazy_value in (
        ("CONFIG_DIR", lazy_dir),
        ("CONFIG_PATH", lazy_dir / "config.json"),
    ):
        if module_dict.get(name) == lazy_value:
            delattr(user_config, name)


@pytest.fixture(autouse=True)
def _isolated_shared_config() -> Iterator[None]:
    """Undo per-test damage to the session-shared ``config.json``.

    The session-wide ``KISS_HOME`` above means ``config.json`` is shared
    by every test in the run, and a leaked non-empty ``remote_password``
    turns every later websocket handshake into ``auth_required`` (the
    Playwright tests then hang behind ``#auth-modal``).  Two leak paths
    existed, both order-dependent:

    * **Pinned path overrides.**  ``user_config.CONFIG_DIR`` /
      ``CONFIG_PATH`` are *lazy* module attributes (``__getattr__``)
      that follow ``$KISS_HOME`` on every access.  The common test
      pattern ``self._orig = vc.CONFIG_DIR`` … ``vc.CONFIG_DIR =
      self._orig`` restores the right *value* but materializes it as a
      permanent module global — so a later test that swaps
      ``KISS_HOME`` and calls ``save_config`` (expecting the write to
      land in its isolated home, e.g.
      ``test_ntfy_topic_isolation.py``) silently writes into the
      session-shared file instead.  Overrides that did not exist before
      a test are therefore deleted after it, restoring laziness.  The
      undo of ``monkeypatch.setattr(user_config, "CONFIG_PATH", ...)``
      materializes one too, so it runs before this fixture ends
      (:func:`monkeypatch`).

    * **Direct writes.**  Any test that writes the shared file without
      restoring it.  The file's byte content is snapshotted before each
      test and written back (or unlinked) afterwards.

    Tests that point ``CONFIG_DIR``/``CONFIG_PATH`` or ``KISS_HOME`` at
    their own temporary directory are unaffected: their writes never
    touch the session-shared path, and their overrides are cleaned up
    for them.  Overrides installed by a *module*- or *class*-scoped
    harness (e.g. ``test_content_tab_file_links.py``) exist before this
    fixture's setup and are preserved for the harness's remaining
    tests; only *redundant* overrides — ones equal to the lazy
    ``$KISS_HOME`` resolution, which such a harness leaves behind when
    it restores the values it read at setup — are dropped, because they
    resolve identically but silently stop following ``KISS_HOME``.

    Yields:
        None.
    """
    _drop_redundant_config_overrides()
    override_names = ("CONFIG_DIR", "CONFIG_PATH")
    module_dict = vars(user_config)
    saved_overrides = {name: module_dict[name] for name in override_names if name in module_dict}
    # api_keys.env.kpq and api_keys.env are the canonical API-key store
    # (sealed, and what is not sealed yet), written by
    # ``save_api_key`` and the legacy-RC key migration inside
    # ``load_api_keys``.  Like ``config.json`` they live in the
    # session-shared ``KISS_HOME``, so a test that saves or migrates a
    # key without redirecting ``CONFIG_DIR`` would otherwise leak that
    # key into every later test's loads.
    shared_files = (
        Path(_test_kiss_home) / "config.json",
        Path(_test_kiss_home) / "api_keys.env",
        Path(_test_kiss_home) / "api_keys.env.kpq",
    )
    saved_contents: dict[Path, bytes | None] = {}
    for shared in shared_files:
        try:
            saved_contents[shared] = shared.read_bytes()
        except OSError:
            saved_contents[shared] = None
    yield
    for name in override_names:
        if name in saved_overrides:
            setattr(user_config, name, saved_overrides[name])
        elif name in module_dict:
            delattr(user_config, name)
    _drop_redundant_config_overrides()
    for shared, saved_content in saved_contents.items():
        try:
            if saved_content is None:
                shared.unlink(missing_ok=True)
            else:
                shared.write_bytes(saved_content)
        except OSError:
            pass


@pytest.fixture
def monkeypatch(
    _isolated_shared_config: None, monkeypatch: pytest.MonkeyPatch
) -> pytest.MonkeyPatch:
    """Return pytest's ``monkeypatch``, set up after :func:`_isolated_shared_config`.

    Fixtures end in the reverse order of their setup, so the undo runs
    before that fixture deletes the ``CONFIG_DIR``/``CONFIG_PATH``
    overrides of the test.  The undo puts back the value that
    ``monkeypatch.setattr`` read through the lazy attribute, as a module
    global.  Run after the deletion (the autouse fixtures above ask for
    ``monkeypatch`` before that fixture is set up), it pinned the path
    for every later test of the process: ``CONFIG_PATH`` to the file
    under a ``CONFIG_DIR`` that the test had redirected first.

    Returns:
        The ``monkeypatch`` of the test.
    """
    return monkeypatch


@pytest.fixture(autouse=True)
def _isolated_tab_registry() -> Iterator[None]:
    """Start every test with an empty shared tab registry.

    ``AgentServer`` persists the canonical tab registry to
    ``KISS_HOME/tabs.json``.  The session-wide ``KISS_HOME`` above is
    shared by every test in the run, so tabs registered by one test
    (a ``ready`` merge, an ``openTab``, a ``run``) would otherwise leak
    into the next test's registry — changing its ``ready`` replay
    fan-out and defeating merge-if-empty expectations.  Tests that
    redirect ``persistence._KISS_DIR`` themselves are unaffected.

    Yields:
        None.
    """
    for kiss_dir in {Path(_test_kiss_home), Path(_th._KISS_DIR)}:
        try:
            (kiss_dir / "tabs.json").unlink(missing_ok=True)
        except OSError:
            pass
    yield


@pytest.fixture(autouse=True)
def _stopped_chrome_bridge(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Stop the process-wide Chrome bridge that a test left running.

    "Drive my Chrome" is on by default, so a test that saves the
    settings of a server in this process (``saveConfig``) starts
    ``ChromeBridge.instance()``, and only a daemon that is shut down
    stops it.  Left running, it kept its port and its threads for the
    rest of the run, made every later ``start_if_enabled`` a no-op, and
    its stop, whenever it came, made ``chrome_extension/`` (the folder
    of the config file's lock) in the home of the test that happened to
    run then: ``TestChromeBridgeToggle``, which starts by stopping the
    bridge, found the folder it expects to be missing.

    Asking for ``monkeypatch`` puts this teardown before the undo of a
    ``KISS_HOME`` that the test set through it, so the bridge is
    stopped in the home it was started in.

    Yields:
        None.
    """
    yield
    chrome_bridge = sys.modules.get("kiss.agents.sorcar.chrome_bridge")
    if chrome_bridge is not None:  # never imported: no bridge was started
        chrome_bridge.ChromeBridge.shutdown()


@pytest.fixture
def empty_history() -> None:
    """Start the test with no rows in the session's shared task history.

    The whole pytest process shares one ``KISS_HOME`` (see the top of
    this file), so a test that lists "every recent run", or whose
    numbers the scored estimates of earlier tasks correct (the ``/eta``
    agent's), would also see the rows earlier tests persisted, in
    whatever order they ran.  Earlier agent runs also leave ``events``
    rows that reference their ``task_history`` rows (the foreign key is
    enforced), so the writer thread is drained and the events go first,
    under the write lock the writer also takes.
    """
    _th._flush_chat_events()
    db = _th._get_db()
    with _th._rw_lock.write_lock():
        db.execute("DELETE FROM events")
        db.execute("DELETE FROM task_history")
        db.commit()


@pytest.fixture
def temp_dir(tmp_path):
    original_dir = os.getcwd()
    resolved_path = tmp_path.resolve()
    os.chdir(resolved_path)
    yield resolved_path
    os.chdir(original_dir)


def simple_test_tool(message: str) -> str:
    """A simple test tool that echoes a message.

    Args:
        message: The message to echo back.

    Returns:
        The echoed message with a prefix.
    """
    return f"Echo: {message}"


def add_numbers(a: int, b: int) -> str:
    """Add two numbers together.

    Args:
        a: First number.
        b: Second number.

    Returns:
        The sum as a string.
    """
    return str(a + b)


_CONFIGURED = pytest.StashKey[bool]()
"""Set on a config :func:`pytest_configure` has run for (``singularity/tests`` registers it too)."""


def pytest_configure(config: pytest.Config) -> None:
    """Keep every git call of the session inside the session's temp roots.

    Tests take each folder under the system temp dir (and under
    ``--basetemp``) to be outside any repository: a "non-git" folder
    must make the product answer "Not a git repository", and a
    throwaway repository whose ``git init`` failed must resolve to
    nothing.  With ``TMPDIR`` or ``--basetemp`` inside a checkout, git
    walked up into the checkout instead, and the commit-flow tests ran
    ``git add -A`` + commit on the developer's work in progress (seven
    commits on 2026-10-30).  ``GIT_CEILING_DIRECTORIES`` stops that walk
    at the temp roots for the tests' own git calls, the product's and
    every child process's.  The repository-scoping variables a git hook
    exports (``GIT_DIR``, ``GIT_INDEX_FILE``, ...) are dropped for the
    same reason: whatever the working directory, they aim every git call
    at the hook's repository.

    Args:
        config: The pytest configuration (for ``--basetemp``).
    """
    from kiss.agents.sorcar.git_worktree import _REPO_SCOPED_GIT_ENV

    if _CONFIGURED in config.stash:
        return
    config.stash[_CONFIGURED] = True

    for name in _REPO_SCOPED_GIT_ENV:
        os.environ.pop(name, None)
    roots = [tempfile.gettempdir(), config.getoption("basetemp", None)]
    ceilings = [os.path.realpath(root) for root in roots if root]
    inherited = os.environ.get("GIT_CEILING_DIRECTORIES")
    if inherited:
        ceilings.append(inherited)
    os.environ["GIT_CEILING_DIRECTORIES"] = os.pathsep.join(ceilings)


_test_file_seconds: dict[str, float] = {}
"""Seconds this session spent per test file (setup, call and teardown), by rootdir-relative path."""

_DURATIONS_FILE = os.environ.get("KISS_TEST_DURATIONS", "")
"""``$KISS_TEST_DURATIONS`` as the session started (a test's own setting is not the session's)."""


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Add *report*'s phase duration to its file's total (:func:`pytest_sessionfinish` records)."""
    path = Path(report.location[0]).as_posix()
    _test_file_seconds[path] = _test_file_seconds.get(path, 0.0) + report.duration


def _session_durations_path() -> Path:
    """Return the file this session's durations go to, outside the session's own temp root.

    ``$KISS_TEST_DURATIONS`` as the session started, else the machine's
    file (:func:`~kiss.scripts.durations.durations_path`).  That one is
    in the agents' temp directory, a folder of the temp directory, and
    the session re-pointed ``tempfile`` at a root of its own that goes
    at exit with all that is in it (``_make_session_tmp_root``): the
    path is taken with ``tempfile`` pointed back, for that one call, at
    the directory the session started in.
    """
    from kiss.scripts.durations import durations_path

    if _DURATIONS_FILE:
        return Path(_DURATIONS_FILE)
    session_root = tempfile.tempdir
    tempfile.tempdir = _START_TMP_DIR
    try:
        return durations_path()
    finally:
        tempfile.tempdir = session_root


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Record the session's per-file durations for ``impacted-tests --splits`` to balance by.

    Merged under its lock into the session's durations file
    (:func:`_session_durations_path`: ``$KISS_TEST_DURATIONS`` as the
    session started, else ``test-durations.json`` in the agents' temp
    directory of the machine) with what earlier sessions recorded, so
    every split run feeds the next balance.  A session that ran no test
    (collection only) records nothing and makes no directory; a file the
    recorder cannot write is no failure of the tests.
    """
    from kiss.scripts.durations import record_durations

    if not _test_file_seconds:
        return
    with contextlib.suppress(OSError):
        record_durations(_session_durations_path(), _test_file_seconds)
    _test_file_seconds.clear()  # recorded: a second registration of this hook has nothing to do

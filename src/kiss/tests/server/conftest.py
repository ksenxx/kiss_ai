# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Shared fixtures for the kiss.server test suite.

These tests exercise the real sqlite persistence layer
(:mod:`kiss.agents.sorcar.persistence`).  When they run in the same
process AFTER tests from other suites that swap or delete the database
file at ``persistence._DB_PATH``, a stale per-thread connection (or a
still-running background event-writer thread) left behind by those
tests can keep writing into the orphaned old file while these tests
read a fresh, empty database — producing order-dependent failures such
as ``sqlite3.OperationalError: no such table: task_history`` or rows
that silently never appear in ``_get_history()``.

Many tests relocated here from the former ``tests/vscode/`` directory
relied on its identical autouse reset, and the same order-dependence
protection is appropriate for every server test.

The orphan-sweep join guard for ``AgentServer``'s ``orphan-task-sweep``
threads lives in the ROOT ``tests/conftest.py`` and protects this
directory too; see its module docstring for the mechanism.

The module also holds the helpers that most server tests need (a free
port, a permissive TLS client context, a scratch history database, a
seeded git repository, ...); test files import them with
``from kiss.tests.server.conftest import ...``.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import ipaddress
import json
import os
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

import kiss.core.user_config as user_config
from kiss.core.config import kiss_home as kiss_home_dir
from kiss.core.utils import default_route_ip
from kiss.server import agent_state
from kiss.server.json_printer import JsonPrinter
from kiss.tests.agents.sorcar.conftest import reset_sea_registry
from kiss.tests.conftest import find_free_port as find_free_port
from kiss.tests.persistence_helpers import (  # noqa: F401  (autouse fixture)
    _reset_persistence_connection_cache,
    keep_leftover_worker,
    redirect_db,
    restore_db,
    retire_when_drained,
)
from kiss.tests.server.relay_login import sign_in as sign_in

if TYPE_CHECKING:
    from websockets.sync.client import ClientConnection

    from kiss.server.browser_tab import BrowserTabService
    from kiss.server.file_index import FileIndexRegistry, FileView
    from kiss.server.server import AgentServer
    from kiss.server.task_runner import _TaskRunnerMixin
    from kiss.server.web_server import RemoteAccessServer

PersistenceState = tuple[Any, ...]

# Upgrade-request headers that make a test client on 127.0.0.1 look like a
# visitor relayed by the local cloudflared tunnel: the daemon admits a DIRECT
# loopback peer without a password, so tests of the password handshake pass
# these as ``additional_headers`` to ``websockets.connect``.
FORWARDED_VISITOR = {"X-Forwarded-For": "203.0.113.9"}


def wait_value(predicate: Callable[[], Any], what: str, timeout: float = 30.0) -> Any:
    """Poll *predicate* until it returns a truthy value and return that value.

    Args:
        predicate: Called every 20 ms.
        what: What is waited for, named in the failure.
        timeout: Seconds to wait in all.

    Returns:
        The first truthy value *predicate* returned.

    Raises:
        AssertionError: When *timeout* passed first; it names *what* and
            the last value seen.
    """
    deadline = time.monotonic() + timeout
    while True:
        found = predicate()
        if found:
            return found
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}; last={found!r}")
        time.sleep(0.02)


def ensure_loop(service: BrowserTabService) -> asyncio.AbstractEventLoop:
    """Start *service*'s private loop thread as its first call would, and return the loop.

    The service starts the loop lazily inside ``_run_threadsafe``; tests
    that drive coroutines on the loop directly start it here.
    """
    with service._lock:
        return service._ensure_loop_locked()


def local_view(registry: FileIndexRegistry, work_dir: str) -> FileView | None:
    """Return the local view of *work_dir*'s picker, or ``None`` while unindexed."""
    picker = registry.picker_for(work_dir)
    return None if picker is None else picker.local


def no_verify_ssl() -> ssl.SSLContext:
    """Return a TLS client context that accepts the daemon's self-signed cert."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def lan_ip() -> str | None:
    """Return this host's non-loopback outbound IPv4 address, or ``None``.

    A connection from this host to that address has a non-loopback peer
    address: exactly what a LAN client looks like to the daemon.
    """
    ip = default_route_ip()
    if ip is None or ipaddress.ip_address(ip).is_loopback:
        return None
    return ip


def _https_get_blocking(port: int, path: str) -> tuple[int, str]:
    import urllib.error
    import urllib.request

    url = f"https://127.0.0.1:{port}{path}"
    try:
        with urllib.request.urlopen(url, timeout=5, context=no_verify_ssl()) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode() if e.fp else ""


async def https_get(port: int, path: str) -> tuple[int, str]:
    """GET *path* from the loopback daemon on *port* in a worker thread.

    The daemon's self-signed certificate is accepted and an HTTP error
    status is returned rather than raised; the calling event loop stays
    free to serve the request.

    Args:
        port: The daemon's HTTPS port.
        path: The request path, starting with ``/``.

    Returns:
        The response status and decoded body.
    """
    return await asyncio.to_thread(_https_get_blocking, port, path)


def redirect_persistence(tmpdir: str | Path) -> PersistenceState:
    """Point the history database at ``<tmpdir>/.kiss``; return the prior state.

    :func:`~kiss.tests.persistence_helpers.redirect_db` of that directory:
    the previous home's task-owner marker is set aside, not discarded.
    Pass the result to :func:`restore_persistence` when the test is done.
    """
    return redirect_db(Path(tmpdir) / ".kiss")


def restore_persistence(saved: PersistenceState) -> None:
    """Undo :func:`redirect_persistence` (:func:`~kiss.tests.persistence_helpers.restore_db`).

    The event writer is drained and the private owner marker released
    before the previous paths and marker come back.
    """
    restore_db(saved)


def run_git(cwd: str | Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run ``git *args`` in *cwd* and return the completed process, whatever its exit status.

    Raises ``subprocess.TimeoutExpired`` after 60 s (a hanging hook or
    credential helper), so the test fails instead of stranding pytest.
    """
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def run_git_checked(cwd: str | Path, *args: str) -> str:
    """Run ``git *args`` in *cwd* and return its stdout; raise ``RuntimeError`` if git fails."""
    result = run_git(cwd, *args)
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {cwd}: {result.stderr.strip()}")
    return result.stdout


def assert_repo_root(repo: str | Path) -> None:
    """Raise ``RuntimeError`` unless *repo* is the root of its own git repository.

    A folder whose ``git init`` failed resolves to the enclosing
    repository (with ``TMPDIR`` inside a checkout: the developer's), and
    under a git hook's exported ``GIT_DIR`` / ``GIT_WORK_TREE`` every
    folder resolves to the hook's repository.  A test that went on to
    configure and commit there would rewrite that repository.
    """
    top = run_git(repo, "rev-parse", "--show-toplevel").stdout.strip()
    if not top or Path(top).resolve() != Path(repo).resolve():
        raise RuntimeError(f"{repo} is not the root of its own git repository (top: {top!r})")


def init_repo(repo: str | Path) -> None:
    """Create a git repository at *repo*, on branch ``main``, with one committed ``seed.txt``.

    Every git step must succeed, and *repo* must be the root of its own
    repository (:func:`assert_repo_root`) before anything is configured
    or committed; otherwise ``RuntimeError`` is raised.
    """
    Path(repo).mkdir(parents=True, exist_ok=True)
    run_git_checked(repo, "init", "-q", "-b", "main")
    assert_repo_root(repo)
    run_git_checked(repo, "config", "user.email", "test@example.com")
    run_git_checked(repo, "config", "user.name", "Test User")
    run_git_checked(repo, "config", "commit.gpgsign", "false")
    Path(repo, "seed.txt").write_text("seed\n", encoding="utf-8")
    # No hooks for the seed add and commit: the user's global ``core.hooksPath`` is not the test's.
    no_hooks = f"core.hooksPath={os.devnull}"
    run_git_checked(repo, "-c", no_hooks, "add", "seed.txt")
    run_git_checked(repo, "-c", no_hooks, "commit", "-q", "-m", "seed")


def kiss_wt_branches(repo: str | Path) -> list[str]:
    """Return the names of the ``kiss/wt-*`` branches of *repo*; ``RuntimeError`` if git fails."""
    out = run_git_checked(repo, "branch", "--list", "--format=%(refname:short)", "kiss/wt-*")
    return out.splitlines()


def clear_agent_states() -> None:
    """Unregister every agent state in the process-global registry."""
    for state in agent_state.snapshot():
        agent_state.unregister(state.task_id, state)


def clear_tab_states(tab_id: str) -> None:
    """Unregister every agent state registered for *tab_id*."""
    for state in agent_state.snapshot():
        if state.tab_id == tab_id:
            agent_state.unregister(state.task_id, state)


def _runs(cmd: dict[str, Any], frame_locals: dict[str, Any]) -> bool:
    """Match the ``_run_task`` call of *cmd*: a *matching* of :class:`Pause`, with ``partial``."""
    return frame_locals.get("cmd") is cmd


@contextlib.contextmanager
def admitted(
    server: AgentServer, cmd: dict[str, Any], stop: bool = True,
) -> Iterator[agent_state.AgentState]:
    """Admit *cmd* through ``_cmd_run`` and yield its state, the worker held at ``_run_task``.

    On exit the run is stopped (when *stop* is False and the block
    succeeded, it instead runs to its end), the worker released and
    joined within 15 s, and the run's own state is unregistered (by
    identity); the other states are kept.  A worker still alive after
    the join keeps its state registered and fails the test, chained to
    any earlier error.  The state and its worker are taken as soon as
    ``_cmd_run`` returns, so a worker late to the gate is still stopped
    and joined.
    """
    from kiss.tests.server.pause import Pause

    pause = Pause(server._run_task.__func__.__code__, functools.partial(_runs, cmd))  # type: ignore[attr-defined]
    state: agent_state.AgentState | None = None
    thread: threading.Thread | None = None
    succeeded = False
    with pause:
        try:
            server._cmd_run(cmd)
            state = agent_state.get(cmd.get("_state_key", ""))
            assert state is not None, "the run was not admitted"
            thread = state.task_thread
            assert thread is not None, "the run has no worker"
            assert pause.paused.wait(15), "the worker never reached _run_task"
            assert thread.is_alive()
            yield state
            succeeded = True
        finally:
            if (stop or not succeeded) and state is not None and state.stop_event is not None:
                state.stop_event.set()
            pause.release()
            if thread is not None:
                thread.join(15)
            survived = thread is not None and thread.is_alive()
            if state is not None and not survived:
                agent_state.unregister(state.task_id, state)
            assert not survived, "the worker did not finish"


class EntryGate:
    """Hold a thread at the entry of one real function until released.

    A race test needs a thread parked INSIDE a real code path (not a
    sleep that hopes the other thread gets there in time).  Installed
    as a profile hook, the gate sets ``reached`` when a thread enters
    the function whose ``__code__`` it watches and blocks that thread
    until ``release`` is set.  Nothing is replaced: the function then
    runs as it is.  :meth:`start` installs the gate with
    ``threading.setprofile``, so every thread started afterwards
    carries it (the handler's thread and any worker it spawns); call
    ``threading.setprofile(None)`` in teardown.
    """

    def __init__(self, code: Any) -> None:
        self.code = code
        self.reached = threading.Event()
        self.release = threading.Event()

    def __call__(self, frame: Any, event: str, arg: Any) -> None:
        if event == "call" and frame.f_code is self.code:
            self.reached.set()
            self.release.wait(30)

    def start(self, target: Any, *args: Any) -> threading.Thread:
        """Install the gate and run ``target(*args)`` on a daemon thread."""
        threading.setprofile(self)
        thread = threading.Thread(target=target, args=args, daemon=True)
        thread.start()
        return thread


def make_capturing_server() -> tuple[AgentServer, list[dict[str, Any]]]:
    """Create a ``AgentServer`` whose broadcasts are appended to the returned list."""
    from kiss.server.server import AgentServer

    server = AgentServer()
    events: list[dict[str, Any]] = []
    lock = threading.Lock()

    def capture(event: dict[str, Any]) -> None:
        with lock:
            events.append(event)

    server.printer.broadcast = capture  # type: ignore[assignment]
    return server, events


def make_unstarted_remote_server(test: unittest.TestCase) -> RemoteAccessServer:
    """Build an unstarted, tunnel-less :class:`RemoteAccessServer` with files in a test directory.

    The directory, removed after *test*, holds the URL and local-endpoint
    files the server would write if it started.  Constructing the server
    also constructs its owned :class:`AgentServer`, whose ``__init__``
    sweeps the process-global ``agent_state.agent_states`` registry:
    build the server before populating the registry.
    """
    from kiss.server.web_server import RemoteAccessServer

    tmp = Path(test.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
    return RemoteAccessServer(
        use_tunnel=False,
        url_file=tmp / "url.json",
        local_endpoint_file=tmp / "sorcar-local.json",
    )


def ghost_for(query: str) -> str:
    """Run a fresh server's fast-complete pipeline on *query*; return its one ghost text."""
    server, events = make_capturing_server()
    server._complete_seq_latest[""] = 1
    server._complete(query, 1)
    ghosts = [e for e in events if e.get("type") == "ghost"]
    assert len(ghosts) == 1, f"Expected exactly one ghost event, got {len(ghosts)}: {ghosts!r}"
    suggestion = ghosts[0]["suggestion"]
    assert isinstance(suggestion, str)
    return suggestion


def make_recording_server(
    persist: bool = True,
) -> tuple[AgentServer, list[dict[str, Any]], threading.Lock]:
    """Create a ``AgentServer`` whose broadcasts are recorded, persisted and captured.

    Every event gets its task id injected, is recorded into the printer's
    replay buffer, is written to the history database unless *persist* is
    false, and is then appended to the returned list under the returned lock.
    """
    from kiss.server.server import AgentServer

    server = AgentServer()
    events: list[dict[str, Any]] = []
    lock = threading.Lock()
    printer = server.printer

    def capture(event: dict[str, Any]) -> None:
        ev = printer._inject_task_id(event)
        with printer._lock:
            printer._record_event(ev)
        if persist:
            printer._persist_event(ev)
        with lock:
            events.append(ev)

    printer.broadcast = capture  # type: ignore[assignment]
    return server, events, lock


def stop_task(server: _TaskRunnerMixin, tab_id: str, run_token: str = "") -> None:
    """Stop the task *tab_id* reaches, in the two steps of a ``stop`` command.

    The Stop is acknowledged and signalled (``_signal_stop``), then its
    watchdog is started (``_enforce_stop``).  *run_token*, when given, is
    the ``taskId`` of the only run the Stop is for.
    """
    server._enforce_stop(tab_id, server._signal_stop(tab_id, run_token))


class StopWatchdogProbe:
    """Catch the Stop watchdog (``_force_stop_thread``) bound to *worker* as it starts.

    ``_enforce_stop`` starts the watchdog on an anonymous thread, and a
    watchdog that has already returned is no longer listed by
    ``threading.enumerate``.  Entered before the Stop is pressed, the
    probe installs a ``threading.setprofile`` hook that looks once at
    every thread started from then on, as it starts, and keeps the one
    whose target is that watchdog; the hook is removed when the
    watchdog is found or the probe is left.  A hook installed before
    the probe still profiles every new thread (each hands its first
    event on and leaves it in place) and is put back afterwards.  A
    test that must hold a run's cleanup until the watchdog has made its
    last ownership check calls :meth:`join`: the watchdog returns right
    after that check, or after its last injection's join.
    """

    def __init__(self, worker: threading.Thread) -> None:
        self._worker = worker
        self._found = threading.Event()
        self._thread: threading.Thread | None = None
        self._previous: Any = None

    def __enter__(self) -> StopWatchdogProbe:
        self._previous = threading.getprofile()
        threading.setprofile(self._on_thread_start)
        return self

    def __exit__(self, *exc: object) -> None:
        self._uninstall()

    def _uninstall(self) -> None:
        # Only this probe's hook is replaced: one installed since is not ours.
        if threading.getprofile() == self._on_thread_start:
            threading.setprofile(self._previous)

    def _on_thread_start(self, frame: Any, event: str, arg: Any) -> None:
        sys.setprofile(self._previous)  # one look per thread
        if self._previous is not None:
            self._previous(frame, event, arg)
        thread = threading.current_thread()
        target = getattr(thread, "_target", None)
        if (
            isinstance(target, functools.partial)
            and getattr(target.func, "__name__", "") == "_force_stop_thread"
            and target.args[:1] == (self._worker,)
        ):
            self._thread = thread
            self._uninstall()
            self._found.set()

    def join(self, timeout: float) -> bool:
        """Wait up to *timeout* seconds for the watchdog to start and return.

        Returns:
            True when the watchdog returned in time.

        Raises:
            AssertionError: No such watchdog started within *timeout* seconds.
        """
        deadline = time.monotonic() + timeout
        if not self._found.wait(timeout):
            raise AssertionError(f"no Stop watchdog for {self._worker.name} within {timeout}s")
        assert self._thread is not None
        self._thread.join(timeout=max(0.0, deadline - time.monotonic()))
        return not self._thread.is_alive()


def stop_from_worker(server: _TaskRunnerMixin, tab_id: str) -> bool:
    """On a task's worker thread: press Stop for *tab_id* and wait out its watchdog.

    Returns once the watchdog has made its ownership check (and, if it
    injected, its joins): True when it finished within 30 s.  The
    worker is held where it called this, so an injection, if any, lands
    there.
    """
    with StopWatchdogProbe(threading.current_thread()) as watchdog:
        stop_task(server, tab_id)
        return watchdog.join(30)


class CapturePrinter(JsonPrinter):
    """Real printer that records a copy of every broadcast event."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []

    def broadcast(self, event: dict[str, Any]) -> None:
        """Record a copy of *event*, then run the real record/persist path."""
        self.events.append(dict(event))
        super().broadcast(event)

    def result_texts(self) -> list[str]:
        """Return the text of every ``result`` event broadcast so far."""
        return [e["text"] for e in self.events if e.get("type") == "result"]


def launch_run(
    tab_id: str,
    agent: Any,
    printer: JsonPrinter,
    work_dir: str | Path,
    **command: Any,
) -> tuple[AgentServer, agent_state.AgentState, threading.Thread]:
    """Register a run of *agent* on *tab_id* as ``_cmd_run`` does; the worker is not started.

    The run command has no auto-commit and no classification; *command*
    adds or overrides its keys.  Skips the test when no model is
    configured.  Returns the server (printing to *printer*), the
    registered state and its worker thread.
    """
    from kiss.core.models.model_info import get_available_models
    from kiss.server.server import AgentServer

    models = get_available_models()
    if not models:
        pytest.skip("no models configured in this environment")
    server = AgentServer(printer=printer)
    # ``_cmd_run`` installs the stop event and the thread before start.
    state = agent_state.AgentState(
        f"pre-{tab_id}",
        agent=agent,
        tab_id=tab_id,
        server_owned=True,
        stop_event=threading.Event(),
    )
    agent_state.register(state)
    run = {
        "type": "run",
        "tabId": tab_id,
        "prompt": "finish immediately",
        "workDir": str(work_dir),
        "model": models[0],
        "autoCommit": False,
        "classifyTasks": False,
        "_state_key": state.task_id,
        **command,
    }
    worker = threading.Thread(target=server._run_task, args=(run,), daemon=True)
    state.task_thread = worker
    return server, state, worker


def allocate_row(agent: Any, prompt: str) -> str:
    """Allocate *agent*'s ``task_history`` row as ``ChatSorcarAgent.run`` does; return its id."""
    from kiss.agents.sorcar import persistence

    task_id, agent._chat_id = persistence._add_task(prompt, chat_id=agent._chat_id or "")
    with agent._task_id_lock:
        agent._last_task_id = task_id
    return str(task_id)


def row_result(task_id: str) -> str:
    """Return the persisted ``result`` of the ``task_history`` row *task_id*."""
    from kiss.agents.sorcar import persistence

    persistence._flush_chat_events()
    row = (
        persistence._get_db()
        .execute("SELECT result FROM task_history WHERE id = ?", (task_id,))
        .fetchone()
    )
    assert row is not None
    return str(row["result"])


def join_run_workers(earlier: set[threading.Thread], timeout: float = 30) -> None:
    """Join every live task worker not in *earlier*, re-dispatched runs included.

    A worker is a thread started on ``_run_task`` (its default name ends
    with ``(_run_task)``); *earlier* is ``set(threading.enumerate())``
    taken before the test started any.  A worker re-submits the prompts
    its run left queued from its own cleanup, so the next run is alive
    before it ends: once no worker is alive, none starts any more.
    Raises ``AssertionError`` when one is still alive after *timeout*;
    each such worker is kept as a leftover
    (:func:`~kiss.tests.persistence_helpers.keep_leftover_worker`), so no
    home is deleted or redirected under it until it has ended.
    """
    deadline = time.monotonic() + timeout
    while workers := [
        t for t in threading.enumerate() if t.name.endswith("(_run_task)") and t not in earlier
    ]:
        for worker in workers:
            worker.join(timeout=max(0.0, deadline - time.monotonic()))
        alive = [t for t in workers if t.is_alive()]
        for worker in alive:
            keep_leftover_worker(worker)
        assert not alive, f"task workers still alive after {timeout}s: {alive}"


def docker_available() -> bool:
    """Return True when a Docker daemon answers a ping."""
    import docker

    try:
        docker.from_env().ping()
        return True
    except Exception:
        return False


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """A fresh, symlink-free temp folder (the daemon reports resolved paths)."""
    return tmp_path.resolve()


@pytest.fixture
def clean_registry() -> Iterator[None]:
    """Run with an empty agent-state registry and leave it empty.

    The registry is emptied after the test once no worker it left
    running is alive (:func:`retire_when_drained`): a late admission of
    such a worker is removed too.
    """
    clear_agent_states()
    try:
        yield
    finally:
        retire_when_drained(clear_agent_states)


@pytest.fixture
def history_db(tmp_path: Path) -> Iterator[Path]:
    """Run with the history database redirected to ``<tmp_path>/.kiss``; yield *tmp_path*.

    Restored once no worker the test left running is alive
    (:func:`retire_when_drained`), so none writes to another database.
    """
    saved = redirect_persistence(tmp_path)
    try:
        yield tmp_path
    finally:
        retire_when_drained(functools.partial(restore_persistence, saved))


@pytest.fixture
def kiss_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect ``KISS_HOME`` to a fresh, empty directory for each test."""
    home = tmp_path / ".kiss"
    home.mkdir()
    monkeypatch.setenv("KISS_HOME", str(home))
    return home


@pytest.fixture
def signed_in() -> Iterator[None]:
    """Run the test with somebody signed in to the KISS home in force, signed out after it.

    For a test whose daemon is to run a tunnel in the session's home:
    ``@pytest.mark.usefixtures("signed_in")``.  A test that points
    ``KISS_HOME`` at a home of its own calls :func:`sign_in` on it instead.
    """
    home = kiss_home_dir()
    sign_in(home)
    try:
        yield
    finally:
        (home / "relay" / "credentials.json").unlink(missing_ok=True)


@contextlib.contextmanager
def environ(**values: str) -> Iterator[None]:
    """Set environment variables for the block, then restore them."""
    saved = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


async def recv_until(
    recv: Callable[[], Awaitable[str | bytes]], reply_type: str, timeout: float = 30.0,
) -> dict[str, Any]:
    """Return the first frame of type *reply_type* that ``recv()`` yields, skipping others.

    One deadline covers the whole wait: the daemon's heartbeats and other
    unrelated frames do not restart it.
    """
    async with asyncio.timeout(timeout):
        while True:
            msg = json.loads(await recv())
            if msg.get("type") == reply_type:
                return dict(msg)


async def start_tls_daemon(
    test: unittest.IsolatedAsyncioTestCase, prefix: str,
) -> tuple[RemoteAccessServer, Path]:
    """Start a ``wss://`` daemon in a fresh directory, its cleanups registered on *test*.

    The directory (resolved: replies carry resolved paths) holds the
    config dir ``config`` that ``user_config.CONFIG_DIR``/``CONFIG_PATH``
    point at, a self-signed certificate and the daemon's work dir
    ``repo``.  The directory removal and the config restore are
    registered before anything can fail, ``stop_async`` once the daemon
    has started; they run after ``asyncTearDown``.

    Returns:
        The started server and its directory.
    """
    root = _tls_daemon_dir(test, prefix)
    server = _tls_daemon(root)
    await server.start_async()
    test.addAsyncCleanup(server.stop_async)
    return server, root


def start_threaded_tls_daemon(
    test: unittest.TestCase, prefix: str,
) -> tuple[RemoteAccessServer, asyncio.AbstractEventLoop, Path]:
    """Start a ``wss://`` daemon on an event loop of its own thread, for a blocking client.

    The directory is :func:`start_tls_daemon`'s, and the history
    database is redirected into it (:func:`redirect_persistence`).
    Each step's cleanup is registered on *test* before the next step
    can fail, so they run in reverse: the daemon stops, then its loop
    (closed only once its thread ended), then the database and the
    config come back and the directory goes.

    Returns:
        The started server, the loop it runs on, and its directory.
    """
    root = _tls_daemon_dir(test, prefix)
    test.addCleanup(restore_persistence, redirect_persistence(root))
    server = _tls_daemon(root)
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    test.addCleanup(_stop_loop_thread, loop, thread)
    test.addCleanup(_stop_threaded_daemon, server, loop)
    asyncio.run_coroutine_threadsafe(server.start_async(), loop).result(60)
    return server, loop, root


def _stop_threaded_daemon(server: RemoteAccessServer, loop: asyncio.AbstractEventLoop) -> None:
    """Stop *server* on *loop*, the thread it runs on, within a minute."""
    asyncio.run_coroutine_threadsafe(server.stop_async(), loop).result(60)


def _stop_loop_thread(loop: asyncio.AbstractEventLoop, thread: threading.Thread) -> None:
    """Stop *loop*, join *thread* (which runs it) and close the loop once it has stopped."""
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=30)
    if thread.is_alive():
        raise AssertionError("the daemon's event loop did not stop within 30 s")
    loop.close()


def _tls_daemon_dir(test: unittest.TestCase, prefix: str) -> Path:
    """Make the directory of :func:`start_tls_daemon`; register its removal and config restore."""
    from kiss.tests.local_ws import _generate_self_signed_cert

    root = Path(test.enterContext(
        tempfile.TemporaryDirectory(prefix=prefix, ignore_cleanup_errors=True),
    )).resolve()
    scope_config_to(test, root / "config")
    (root / "repo").mkdir()
    _generate_self_signed_cert(root / "cert.pem", root / "key.pem")
    return root


def scope_config_to(test: unittest.TestCase, config_dir: Path) -> None:
    """Point ``config.json`` at *config_dir* for *test*, whatever override was set before.

    The test's cleanup puts each override back as it was: an earlier
    value, or the lazy attribute that follows ``$KISS_HOME``.
    """
    for name in ("CONFIG_DIR", "CONFIG_PATH"):
        test.addCleanup(restore_config_attr, name, vars(user_config).get(name))
    user_config.CONFIG_DIR = config_dir
    user_config.CONFIG_PATH = config_dir / "config.json"


def restore_config_attr(name: str, value: Path | None) -> None:
    """Put ``user_config.<name>`` back: *value*, or the lazy attribute when None.

    Setting the value read through the lazy attribute instead would pin
    it: the config would stop following a later ``$KISS_HOME``.
    """
    if value is None:
        if name in vars(user_config):
            delattr(user_config, name)
    else:
        setattr(user_config, name, value)


def _tls_daemon(root: Path) -> RemoteAccessServer:
    """Return a daemon (not started) of the directory *root* of :func:`_tls_daemon_dir`."""
    from kiss.server.web_server import RemoteAccessServer

    return RemoteAccessServer(
        host="127.0.0.1",
        port=find_free_port(),
        certfile=str(root / "cert.pem"),
        keyfile=str(root / "key.pem"),
        url_file=root / "remote-url.json",
        local_endpoint_file=root / "sorcar-local.json",
        work_dir=str(root / "repo"),
    )


def recv_frame(ws: ClientConnection, wanted: str, seconds: float) -> str:
    """Return the text of the first frame of type *wanted* that *ws* receives within *seconds*.

    One deadline covers the whole wait: heartbeats and other frames do
    not restart it.  A big frame comes as parts
    (``local_endpoint.frame_parts``), joined here.

    Raises:
        TimeoutError: When no such frame came in time.
    """
    from kiss.agents.sorcar.local_endpoint import FrameJoiner

    deadline = time.monotonic() + seconds
    joiner = FrameJoiner()
    while (remaining := deadline - time.monotonic()) > 0:
        text = ws.recv(timeout=remaining, decode=True)
        whole = joiner.feed(json.loads(text), text)
        if whole is not None and isinstance(whole[0], dict) and whole[0].get("type") == wanted:
            return whole[1]
    raise TimeoutError(f"no {wanted!r} frame within {seconds:g} s")


class Relay:
    """A TCP relay from a free loopback port to *port* of this machine.

    It counts the bytes it passes on, each way, per connection
    (``passed``, keyed by the dialler's address, counted before the
    receiver can have them), and holds each dial while ``opened`` is
    clear (``arrived`` is set when one comes).  The test's cleanup
    stops it: every socket is shut down and every thread joined.
    """

    def __init__(self, test: unittest.TestCase, port: int) -> None:
        self.port = port
        self.door = socket.create_server(("127.0.0.1", 0))
        # Closing a listener does not wake its accept on Linux: accept
        # looks at ``_stopped`` at this pace instead.
        self.door.settimeout(0.1)
        test.addCleanup(self.door.close)
        self.opened, self.arrived, self._stopped = (threading.Event() for _ in range(3))
        self.opened.set()
        self.passed: dict[tuple[str, int], dict[str, int]] = {}
        self._sockets: list[socket.socket] = []
        self._threads: list[threading.Thread] = []
        test.addCleanup(self.stop)
        self._start(self._accept)

    def _start(self, target: Callable[..., None], *args: Any) -> None:
        thread = threading.Thread(target=target, args=args, daemon=True)
        thread.start()  # only a started thread is listed: ``stop`` joins each
        self._threads.append(thread)

    def _accept(self) -> None:
        while not self._stopped.is_set():
            try:
                inside, peer = self.door.accept()  # blocking: the listener's timeout is not
            except TimeoutError:
                continue
            except OSError:
                return
            self._sockets.append(inside)
            self.arrived.set()
            self.opened.wait()
            try:
                outside = socket.create_connection(("127.0.0.1", self.port), timeout=10)
            except OSError:
                inside.close()
                continue
            outside.settimeout(None)
            self._sockets.append(outside)
            counts = self.passed[peer] = {"to_daemon": 0, "to_link": 0}
            try:
                self._start(_relay_copy, inside, outside, counts, "to_daemon")
                self._start(_relay_copy, outside, inside, counts, "to_link")
            except RuntimeError:  # no thread to be had: both ends see EOF, a started copy ends
                for sock in (inside, outside):
                    with contextlib.suppress(OSError):
                        sock.shutdown(socket.SHUT_RDWR)
                    sock.close()

    def stop(self) -> None:
        """Stop accepting, shut every relayed socket down and join every thread (10 s each)."""
        self._stopped.set()
        self.opened.set()
        if self._threads:  # the accept loop, which starts every other: none after it
            self._threads[0].join(10)
        for sock in self._sockets:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)  # wakes a recv or sendall blocked on it
            sock.close()
        for thread in self._threads:
            thread.join(10)
        if any(thread.is_alive() for thread in self._threads):
            raise AssertionError("a relay thread did not end within 10 s")


def _relay_copy(
    source: socket.socket, sink: socket.socket, counts: dict[str, int], way: str,
) -> None:
    """Copy *source* to *sink* until it ends, adding the bytes copied to ``counts[way]``."""
    with contextlib.suppress(OSError):  # an end was closed under the copy
        while data := source.recv(65536):
            counts[way] += len(data)
            sink.sendall(data)
    with contextlib.suppress(OSError):  # already closed
        sink.shutdown(socket.SHUT_WR)


def run_recording(worker: Callable[[], object], errors: list[BaseException]) -> None:
    """Run *worker*, appending what it raises to *errors* (a thread's target)."""
    try:
        worker()
    except BaseException as exc:  # handed to the test thread, which asserts on it
        errors.append(exc)


def _run_when_launched(
    worker: Callable[[], object], errors: list[BaseException], launch: threading.Barrier,
) -> None:
    """Run *worker* once every thread of the launch has started; not at all when it was aborted."""
    try:
        launch.wait()
    except threading.BrokenBarrierError:
        return
    run_recording(worker, errors)


def run_workers(workers: list[Callable[[], object]], timeout: float) -> list[BaseException]:
    """Run each of *workers* on its own daemon thread and join them all by one deadline.

    Daemon threads: a worker wedged past the deadline cannot keep the
    interpreter alive.  No worker runs before every thread has started:
    a launch that fails (a thread that cannot be started, an exception
    while they start) runs none of them, joins the started threads by
    the deadline and raises its exception, with a note naming the
    threads still alive.

    Raises:
        AssertionError: A worker is still running at the deadline.

    Returns:
        The exceptions the workers raised, in the order they were raised.
    """
    errors: list[BaseException] = []
    launch = threading.Barrier(len(workers) + 1)
    threads = [
        threading.Thread(target=_run_when_launched, args=(worker, errors, launch), daemon=True)
        for worker in workers
    ]
    deadline = time.monotonic() + timeout
    try:
        for thread in threads:
            thread.start()
        launch.wait(timeout)
    except BaseException as exc:
        launch.abort()
        for thread in threads:
            if thread.ident is not None:
                thread.join(max(0.0, deadline - time.monotonic()))
        alive = [thread.name for thread in threads if thread.is_alive()]
        if alive:
            exc.add_note(f"workers still running after the failed launch: {alive}")
        raise
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    alive = [thread.name for thread in threads if thread.is_alive()]
    assert not alive, f"workers still running after {timeout} s: {alive}"
    return errors


def file_names(event: dict[str, Any]) -> list[str]:
    """Extract the file-name strings from a ``files`` event."""
    names: list[str] = []
    for entry in event.get("files", []):
        if isinstance(entry, dict):
            names.append(str(entry.get("text", "")))
        else:
            names.append(str(entry))
    return names


def touch(root: Path, *rel: str) -> None:
    """Create empty files at each *rel* path below *root*."""
    for r in rel:
        p = root / r
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")


def write_trajectory(jobs_root: Path, job: str, name: str) -> None:
    """Create a minimal trajectory YAML under ``<jobs_root>/<job>/trajectories``."""
    traj_dir = jobs_root / job / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "name": name,
        "id": 1,
        "run_start_timestamp": 100,
        "run_end_timestamp": 200,
        "model": "test-model",
        "command": "do something",
        "step_count": 3,
        "max_steps": 10,
        "messages": [{"role": "user", "content": "hi"}],
    }
    (traj_dir / "trajectory_0.yaml").write_text(yaml.safe_dump(data))


def write_file(path: Path, source: str) -> Path:
    """Write *source* to *path*, creating its parent folders; return *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


@pytest.fixture
def seas_folder(tmp_path: Path) -> Iterator[Path]:
    """Yield ``<tmp_path>/seas``, the one folder ``$KISS_HOME/SEAS.md`` lists for the test.

    The SEA registry is reset before and after the test, and the previous
    ``SEAS.md`` (or its absence) is restored afterwards.
    """
    folder = tmp_path / "seas"
    folder.mkdir()
    home = kiss_home_dir()
    home.mkdir(parents=True, exist_ok=True)
    seas_md = home / "SEAS.md"
    previous = seas_md.read_text(encoding="utf-8") if seas_md.is_file() else None
    seas_md.write_text(f"{folder}\n", encoding="utf-8")
    reset_sea_registry()
    yield folder
    if previous is None:
        seas_md.unlink(missing_ok=True)
    else:
        seas_md.write_text(previous, encoding="utf-8")
    reset_sea_registry()


def write_fake_player(tmp_path: Path, marker_dir: Path) -> Path:
    """Write a python script standing in for the daemon's audio player.

    The script receives the audio file path as its LAST argument and
    writes one unique JSON marker file into *marker_dir* recording the
    audio bytes (base64) it read.  The marker is written under another
    name and renamed, so a reader never sees a ``.json`` half written.
    """
    marker_dir.mkdir(parents=True, exist_ok=True)
    script = tmp_path / "fake_player.py"
    script.write_text(
        "import base64, json, os, sys, uuid\n"
        f"marker_dir = {str(marker_dir)!r}\n"
        "path = sys.argv[-1]\n"
        "with open(path, 'rb') as fh:\n"
        "    data = fh.read()\n"
        "marker = os.path.join(marker_dir, uuid.uuid4().hex + '.json')\n"
        "with open(marker + '.part', 'w') as fh:\n"
        "    json.dump({'audio_b64':"
        " base64.b64encode(data).decode('ascii')}, fh)\n"
        "os.replace(marker + '.part', marker)\n"
    )
    return script

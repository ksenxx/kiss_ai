# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Shared Muse-auth helpers for the ``test_muse_*`` modules.

Each Muse test module declares a ``MUSE_POLICY`` (built with
``loopback_policy``: it documents which services get loopback
``extra_hosts`` entries) that the shared ``muse_env`` fixture in
``conftest.py`` installs through the helpers here:
``setup_muse_env`` enables Muse-auth and writes the policy file inside
the isolated ``KISS_HOME``, and ``teardown_muse_env`` stops the daemon
subprocess and waits for its socket to vanish and its process to exit so
the next test (or the next daemon in the same test) starts from a clean
slate and the subprocess reaper finds nothing left running.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import struct
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import CodeType
from typing import Any, cast

import pytest

from kiss.agents.third_party_agents._channel_agent_utils import (
    ChannelConfig,
    config_file_lock,
    write_private_file,
)
from kiss.agents.third_party_agents.muse_auth._common import (
    muse_auth_dir,
    platform_supports_muse_daemon,
    socket_path,
)
from kiss.agents.third_party_agents.muse_auth.client import stop_daemon
from kiss.core.tool_interrupt import ToolCallInterrupted, inject_async_exception
from kiss.tests.agents.third_party_agents.recording_http import RecordingHandler
from kiss.tests.server.pause import Pause

_DAEMON_SKIP_REASON = "Linux-only: the Muse-auth daemon authenticates clients with SO_PEERCRED"

requires_muse_daemon = pytest.mark.skipif(
    not platform_supports_muse_daemon(),
    reason=_DAEMON_SKIP_REASON,
)
"""Skip marker for tests that spawn the real daemon outside ``muse_env``."""


def setup_muse_env(monkeypatch: pytest.MonkeyPatch, policy: dict[str, Any]) -> None:
    """Enable Muse-auth and install ``policy`` inside the current ``KISS_HOME``.

    Sets ``KISS_MUSE_AUTH=1`` via ``monkeypatch`` (so it is undone on
    teardown) and writes ``policy`` as ``policy.json`` in the Muse-auth
    directory, creating the directory first.  Callers must already have
    pointed ``KISS_HOME`` at an isolated location (the
    ``isolated_kiss_home`` fixture).

    The daemon's only transport is a Unix-domain socket authenticated
    with ``SO_PEERCRED``, which exists on Linux only (macOS has
    ``LOCAL_PEERCRED`` instead, Windows has no ``AF_UNIX`` at all), so
    the product deliberately does not run it elsewhere
    (:func:`platform_supports_muse_daemon`).  Every daemon-backed test
    is therefore skipped here, the one place the shared ``muse_env``
    fixture passes through; without the skip each test waited ~40 s for
    a daemon that cannot start.

    Args:
        monkeypatch: The test's monkeypatch, used for the env var.
        policy: The Muse-auth policy document to write.
    """
    if not platform_supports_muse_daemon():
        pytest.skip(_DAEMON_SKIP_REASON)
    monkeypatch.setenv("KISS_MUSE_AUTH", "1")
    directory = muse_auth_dir()
    directory.mkdir(parents=True, exist_ok=True)
    write_private_file(directory / "policy.json", json.dumps(policy))


def teardown_muse_env(timeout: float = 10.0) -> None:
    """Stop the Muse-auth daemon and wait until its process has exited.

    ``stop_daemon`` only asks the daemon to exit.  The daemon unlinks its
    socket as its serve loop ends and then still needs tens of
    milliseconds (more under coverage) to shut its interpreter down, so
    waiting for the socket alone let the subprocess reaper find the
    daemon alive at test teardown and ``SIGTERM`` it.  The daemon's pid
    is therefore read before the stop and awaited afterwards; waiting
    for the socket to vanish also keeps a follow-up ``ensure_daemon``
    from handshaking with the dying daemon.

    A daemon that is still there when *timeout* runs out is reported as
    a failure of the test that leaked it: silently returning would let
    the next daemon start on the same socket path while the old one is
    alive, and the subprocess reaper would blame the next test.

    Args:
        timeout: Seconds to wait for the socket and the process to go.

    Raises:
        AssertionError: When the socket or the daemon process outlives
            *timeout*.
    """
    pid = _daemon_pid() or 0  # there is no /proc/0: no daemon, no start time
    # The start time tells the daemon from a later process that reuses its pid.
    started = _running_since(pid)
    stop_daemon()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and (
        socket_path().exists() or (started is not None and _running_since(pid) == started)
    ):
        time.sleep(0.02)
    assert not socket_path().exists(), f"Muse daemon socket still present after {timeout}s"
    assert started is None or _running_since(pid) != started, (
        f"Muse daemon pid={pid} still running after {timeout}s"
    )


def _daemon_pid() -> int | None:
    """Return the pid of the daemon listening on the Muse-auth socket.

    Returns:
        The listener's pid from the kernel's ``SO_PEERCRED`` record, or
        None when no daemon accepts connections.
    """
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        # Bounded: a listener with a full backlog must not stall teardown.
        sock.settimeout(5.0)
        try:
            sock.connect(str(socket_path()))
        except OSError:
            return None
        peercred = getattr(socket, "SO_PEERCRED")  # Linux-only constant
        creds = sock.getsockopt(socket.SOL_SOCKET, peercred, struct.calcsize("3i"))
    pid: int = struct.unpack("3i", creds)[0]
    return pid


def muse_daemons_of(home: Path | str) -> set[int]:
    """Return the pids of every ``muse_auth.daemon`` process whose ``KISS_HOME`` is *home*.

    Args:
        home: The ``KISS_HOME`` value that identifies a test's daemons.

    Returns:
        The matching pids, from ``/proc``; always empty where there is no ``/proc``.
    """
    wanted = f"KISS_HOME={home}".encode()
    pids: set[int] = set()
    if not Path("/proc").is_dir():
        return pids
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            cmdline = Path(f"/proc/{entry}/cmdline").read_bytes()
            if b"muse_auth.daemon" not in cmdline:
                continue
            environ = Path(f"/proc/{entry}/environ").read_bytes()
        except OSError:
            continue
        if wanted in environ.split(b"\0"):
            pids.add(int(entry))
    return pids


def _running_since(pid: int) -> str | None:
    """Return the start time of process *pid* while it runs (``None`` once gone or a zombie).

    Args:
        pid: Process id to check.

    Returns:
        Field 22 of ``/proc/<pid>/stat`` (clock ticks since boot), which
        differs for any later process the kernel gives the same pid.
    """
    with contextlib.suppress(OSError):
        stat = Path(f"/proc/{pid}/stat").read_text()
        # The fields after the parenthesised command name: state first, start time 20th.
        fields = stat[stat.rindex(")") + 2 :].split()
        return None if fields[0] == "Z" else fields[19]
    return None


def _process_running(pid: int) -> bool:
    """Return whether ``pid`` exists and has not exited (a zombie has exited)."""
    return _running_since(pid) is not None


def wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> bool:
    """``kiss.tests.conftest.wait_for`` with the 5 s default the Muse tests use.

    The conftest is imported at the call, not with this module: its
    import gives the process a temp directory and a ``KISS_HOME`` of its
    own, which a child interpreter that imports this module for a thread
    helper (``HoldAt``, ``traced_worker``) must not get in the place of
    the ones its test supplied.
    """
    from kiss.tests.conftest import wait_for

    return wait_for(predicate, timeout)


@contextlib.contextmanager
def process_time_zone(tz: str) -> Iterator[None]:
    """Run the block with the process's local time zone set to *tz* (a POSIX ``TZ`` value).

    A zone away from UTC shows any conversion through local time.  Windows has no
    ``time.tzset``: there the block runs in the machine's own zone.
    """
    if not hasattr(time, "tzset"):
        yield
        return
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TZ", tz)
        time.tzset()
        try:
            yield
        finally:
            patch.undo()
            time.tzset()


def _asks_for_lock(path: Path, asked: threading.Event, frame_locals: dict[str, Any]) -> bool:
    """Note a call of ``config_file_lock`` for *path*: a *matching* of :class:`Pause`."""
    if frame_locals.get("path") == path:
        asked.set()
    return False


@contextlib.contextmanager
def asking_for_config_lock(path: Path) -> Iterator[threading.Event]:
    """Yield an event set once a call in the block asks for the config lock of *path*.

    The call is noted when it enters ``config_file_lock``, before it waits
    for the lock: a test sees that a competing operation has reached the
    contested lock instead of timing it.

    Args:
        path: The config file.
    """
    asked = threading.Event()
    lock_code = config_file_lock.__wrapped__.__code__  # type: ignore[attr-defined]
    with Pause(lock_code, partial(_asks_for_lock, path, asked)):
        yield asked


def sign_in_waits_for_a_clear_at_its_inbox(
    config: ChannelConfig, clear: Callable[[], str], sign_in: Callable[[], str]
) -> None:
    """Check that *sign_in* waits for a *clear* held where it removes the inbox.

    The test has the inbox's lock, as a listener that keeps a message
    has, while the clear removes config and inbox as one step under
    ``sign_in_change``.  The sign-in is seen asking for that lock and
    saves nothing meanwhile, so nothing is kept for it that the clear
    would then remove; once the inbox is free both end.

    Args:
        config: The channel's config.
        clear: The clear tool of one agent.
        sign_in: A sign-in of another agent; it returns its JSON answer.
    """
    with ThreadPoolExecutor(2) as pool:
        with config_file_lock(config.account_path("inbox.json")):
            cleared = pool.submit(clear)
            assert wait_until(lambda: not config.path.exists())
            with asking_for_config_lock(config.account_path("sign_in")) as asked:
                signed_in = pool.submit(sign_in)
                assert asked.wait(10), "the sign-in never asked for the sign-in lock"
            assert not config.path.exists() and not signed_in.done()
        cleared.result(10)
        assert json.loads(signed_in.result(10))["ok"] is True


def files_under(home: Path) -> dict[str, bytes]:
    """Return the content of every file under *home* (lock files included), by relative path."""
    return {str(p.relative_to(home)): p.read_bytes() for p in home.rglob("*") if p.is_file()}


def ended_or_stopped(
    thread: threading.Thread, patience: float, wake: Callable[[], object] | None = None
) -> bool:
    """Return whether *thread* ended within *patience* seconds; stop one that did not.

    The straggler gets a tool call's Stop (``ToolCallInterrupted``
    injected into it) and as long again to end: it must not go on
    in the home of the next test.  The Stop is raised between two
    bytecodes only: a thread inside one blocking call (``Event.wait``,
    a lock) gets it once *wake* has ended that call.

    Args:
        thread: A started thread.
        patience: Seconds to wait for it, before the Stop and after it.
        wake: Called after the Stop; it ends the blocking call the thread may be in.

    Raises:
        RuntimeError: The thread is still running after the Stop.
    """
    thread.join(patience)
    if not thread.is_alive():
        return True
    inject_async_exception(cast(int, thread.ident), ToolCallInterrupted)
    if wake is not None:
        wake()
    thread.join(patience)
    if thread.is_alive():
        raise RuntimeError(f"{thread.name} is still running after its Stop")
    return False


def _relay[T](outcome: Future[T], call: Callable[[], T]) -> None:
    """Thread body: give *outcome* what *call* returned or raised."""
    outcome.set_running_or_notify_cancel()
    try:
        outcome.set_result(call())
    except BaseException as error:  # noqa: BLE001 - the test reads it from the future
        outcome.set_exception(error)


_NEVER_FINISHED = "the call held at the config lock never finished"


@contextlib.contextmanager
def held_at_config_lock[T](
    path: Path,
    call: Callable[[], T],
    patience: float = 30.0,
    wake: Callable[[], object] | None = None,
) -> Iterator[Future[T]]:
    """Hold the config lock of *path* while *call*, made on a thread, waits for it.

    The block is entered once *call* has asked for the lock, so what
    the block writes is in place before *call* reads the file under it.
    The helper returns once the thread has ended: a call still running
    *patience* seconds after the lock was freed is stopped and fails the
    block (a block that failed itself keeps its error, with a note).
    A call that the Stop did not end fails it with a ``RuntimeError``.

    Args:
        path: The config file.
        call: What the thread does; it takes the config lock of *path*.
        patience: Seconds *call* has to finish once the lock is free.
        wake: Ends a blocking call that *call* may wait in, where no Stop
            is raised (see :func:`ended_or_stopped`).

    Yields:
        The future of *call*: what it returned, or the error it raised.
    """
    asked = threading.Event()
    outcome: Future[T] = Future()
    worker = threading.Thread(target=_relay, args=(outcome, call), daemon=True)
    lock_code = config_file_lock.__wrapped__.__code__  # type: ignore[attr-defined]
    try:
        with config_file_lock(path), Pause(lock_code, partial(_asks_for_lock, path, asked)):
            worker.start()
            assert asked.wait(10), "the call never asked for the config lock"
            yield outcome
    except BaseException as failure:
        if worker.ident is not None and not ended_or_stopped(worker, patience, wake):
            failure.add_note(_NEVER_FINISHED)
        raise
    assert ended_or_stopped(worker, patience, wake), _NEVER_FINISHED


class MuseApiHandler(RecordingHandler):
    """Base for the loopback API emulators the Muse-auth daemon is pointed at.

    Every request is recorded as ``{"method", "path", "headers", "body"}``
    (the full header dict, so a test can prove which credential crossed
    the wire); :func:`bearer_of` reads the credential back out of a
    recorded entry.
    """

    server: Any

    def record_full_request(self) -> bytes:
        """Read the body, append this request to ``server.requests`` and return the raw body."""
        body = self._read_raw()
        self.server.requests.append(
            {
                "method": self.command,
                "path": self.path,
                "headers": dict(self.headers.items()),
                "body": body.decode("utf-8", errors="replace"),
            }
        )
        return body

    def authorization(self) -> str:
        """Return the request's ``Authorization`` header (``""`` when absent)."""
        return self.headers.get("Authorization", "")

    def redirect(self, status: int, location: str) -> None:
        """Send an empty-bodied *status* redirect to *location*."""
        self.send_response(status)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()


def bearer_of(request: dict[str, Any]) -> str:
    """Return the ``Authorization`` header of a request recorded by :class:`MuseApiHandler`.

    Args:
        request: One entry of ``server.requests``.

    Returns:
        The header value, or ``""`` when the request carried none.
    """
    return next((v for k, v in request["headers"].items() if k.lower() == "authorization"), "")


def auth_tools(agent: Any) -> dict[str, Any]:
    """Return ``agent``'s auth tools keyed by function name.

    Args:
        agent: Any channel agent exposing ``_get_auth_tools``.

    Returns:
        A mapping from tool function name to the tool callable.
    """
    return {tool.__name__: tool for tool in agent._get_auth_tools()}


def finish_tool(tool: Callable[[], str], attempts: int = 30) -> dict[str, Any]:
    """Call a finish tool until it stops reporting ``pending``.

    A sign-in whose callback arrived may still be exchanging its code
    when one call's grace period ends; that call validly answers
    ``pending``.

    Args:
        tool: An agent's ``finish_<service>_auth`` tool.
        attempts: How many calls to make at most.

    Returns:
        The first answer that is not ``pending``, parsed.
    """
    for _ in range(attempts):
        result: dict[str, Any] = json.loads(tool())
        if result.get("status") != "pending":
            return result
    raise AssertionError("finish tool kept reporting pending")


def tools_by_name(agent: Any) -> dict[str, Any]:
    """Return ``agent``'s tools (``_get_tools()``) keyed by function name.

    Args:
        agent: Any agent exposing ``_get_tools``.

    Returns:
        A mapping from tool function name to the tool callable.
    """
    return {tool.__name__: tool for tool in agent._get_tools()}


def loopback_policy(*services: str) -> dict[str, Any]:
    """Return the Muse-auth policy a test module's ``MUSE_POLICY`` is built from.

    Reads are allowed, writes ask the user, and every *service* gets an
    ``extra_hosts`` entry for ``127.0.0.1`` so a loopback emulator of
    that service (whose real host is a fixed cloud endpoint) passes the
    daemon's host allow-list.  Services left out are origin-bound at
    enrollment, which their tests then prove.

    Args:
        services: Muse-auth service names whose hosts include loopback.

    Returns:
        The policy document the shared ``muse_env`` fixture installs.
    """
    return {
        "defaults": {"read": "allow", "write": "ask"},
        "services": {service: {"extra_hosts": ["127.0.0.1"]} for service in services},
    }


def allow_hosts(service: str, *hosts: str) -> None:
    """Install a ``policy.json`` whose only service rule lets *service* reach *hosts*.

    Reads are allowed and writes ask the user, as in :func:`loopback_policy`.

    Args:
        service: Muse-auth service name.
        hosts: The ``host`` or ``host:port`` entries of its ``extra_hosts``.
    """
    policy = {
        "defaults": {"read": "allow", "write": "ask"},
        "services": {service: {"extra_hosts": list(hosts)}},
    }
    write_private_file(muse_auth_dir() / "policy.json", json.dumps(policy))


def set_policy(service: str, **fields: Any) -> None:
    """Merge *fields* into *service*'s entry of the installed ``policy.json``.

    Sentinel reloads the policy per decision, so a test flips a service
    rule (``read="ask"``) or adds a loopback host after the daemon is up.

    Args:
        service: Muse-auth service name (added when not in the policy).
        fields: Policy keys to set on that service.
    """
    policy_path = muse_auth_dir() / "policy.json"
    # The lock keeps two edits from losing one; the atomic replace keeps
    # the daemon, which reloads the file per decision, from a torn read.
    with config_file_lock(policy_path):
        policy = json.loads(policy_path.read_text())
        policy["services"].setdefault(service, {}).update(fields)
        write_private_file(policy_path, json.dumps(policy))


class _SleepRecorder:
    """``sys.monitoring`` CALL callback noting the calling thread's ``time.sleep`` requests."""

    def __init__(self) -> None:
        self.thread = threading.get_ident()
        self.requested: list[float] = []

    def __call__(self, code: CodeType, offset: int, callable_: object, arg0: object) -> None:
        """Record ``arg0`` when the recorded thread calls ``time.sleep``."""
        if callable_ is time.sleep and threading.get_ident() == self.thread:
            self.requested.append(float(cast(float, arg0)))


@contextlib.contextmanager
def recorded_sleeps() -> Iterator[list[float]]:
    """Record every duration the calling thread asks ``time.sleep`` for.

    The real ``time.sleep`` still runs: the interpreter's ``sys.monitoring``
    CALL event reports each call and its first argument, so nothing is
    replaced.  A test pins the delays a retry or poll loop *requests* (its
    backoff schedule, its deadline arithmetic) instead of bounding
    wall-clock time, which a loaded machine stretches past any ceiling.

    Yields:
        The list of requested durations, appended to as the calls happen.
    """
    monitoring = sys.monitoring
    tool = next(i for i in range(6) if monitoring.get_tool(i) is None)
    recorder = _SleepRecorder()
    monitoring.use_tool_id(tool, "kiss-sleep-recorder")
    monitoring.register_callback(tool, monitoring.events.CALL, recorder)
    monitoring.set_events(tool, monitoring.events.CALL)
    try:
        yield recorder.requested
    finally:
        monitoring.set_events(tool, 0)
        monitoring.register_callback(tool, monitoring.events.CALL, None)
        monitoring.free_tool_id(tool)


class HoldAt:
    """Thread tracer: the first call of *code* waits until ``release`` is set.

    Schedules a race window instead of timing it: the traced thread stops
    at the call (``held`` is set) while the test runs the competing
    operation, then goes on.

    Args:
        code: The code object of the function to hold at its call.
        path: When given, only a call whose ``path`` argument equals it is held.
        timeout: When given, the held call goes on after that many seconds
            (for a competing operation that the code under test makes wait).
            Otherwise only ``release`` lets it go: :func:`traced_worker`
            fails the test when the call went on without it, after a
            one-minute guard against a hang, since the race was not held.
    """

    def __init__(
        self, code: CodeType, path: Path | None = None, timeout: float | None = None
    ) -> None:
        self.code, self.path, self.timeout = code, path, timeout
        self.held = threading.Event()
        self.release = threading.Event()
        self.expired = False

    def __call__(self, frame: Any, event: str, arg: Any) -> Any:
        """Hold the first matching ``call`` event; trace nothing inside any frame."""
        matches = event == "call" and frame.f_code is self.code and not self.held.is_set()
        if matches and self.path in (None, frame.f_locals.get("path")):
            self.held.set()
            self.expired = not self.release.wait(60.0 if self.timeout is None else self.timeout)
        return None


@contextlib.contextmanager
def traced_worker(hold: HoldAt) -> Iterator[ThreadPoolExecutor]:
    """Yield a one-thread pool whose worker thread runs under *hold*.

    Only that worker is traced (threads the block starts otherwise are
    not).  The hold is released when the block ends, before the pool
    waits for its worker: a block that fails leaves no worker waiting
    out the hold.  A hold without a timeout that ran out fails the block.
    """
    with ThreadPoolExecutor(max_workers=1, initializer=sys.settrace, initargs=(hold,)) as pool:
        try:
            yield pool
        finally:
            hold.release.set()
    assert hold.timeout is not None or not hold.expired, "the held call went on unreleased"

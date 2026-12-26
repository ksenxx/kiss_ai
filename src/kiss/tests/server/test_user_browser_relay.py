# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end: a task's sign-in page goes to the browser of the machine its user sits at.

``kiss.server.user_browser`` is both ends of that: the daemon that runs
the task ("R") and the daemon of the machine the user sits at ("L"),
which shows the task's chat tab over a stream it dialled.

* ``TestTaskMachine``: a real daemon in this process is R.  Real
  WebSocket peers play what connects to it: the stream of a registered
  machine's daemon (a machine link: admitted by the machine's key,
  every frame sealed), a chat page on R's machine, a browser
  elsewhere.  A task is submitted over a peer and runs as tasks do: its
  work is the one tool of the ``/work`` command's SEA, on the daemon's
  real task thread, called by a local stand-in for the model.
* ``TestUserMachine``: a real daemon in this process is L.  It dials a
  daemon stand-in (``kiss.tests.local_ws.fake_daemon``: a real TLS
  WebSocket server) that admits its links as a daemon does, plays R
  and scripts the relay frames.
* ``TestTwoDaemons``: this process's daemon is R, a second real daemon
  in its own process (``kiss.tests.remote_daemon``) is L, with a
  ``$BROWSER`` recorder and an extension peer on its Chrome bridge.

The other fixtures are real too: a ``$BROWSER`` script that records
what it is asked to open, a WebSocket peer speaking the Chrome
extension's protocol, an HTTP listener standing in for a connector's
loopback redirect listener.

Not reached, and why:

* ``StreamHost._start`` and ``_Forwarder.__init__`` on thread
  exhaustion (``RuntimeError`` from ``Thread.start``): the process
  would have to be out of threads.
* A sign-in redirect across the two real daemons of ``TestTwoDaemons``:
  both run on this one machine, where the task's listener holds the
  loopback port the user's daemon would listen on (which then forwards
  nothing, by design).  Each end is tested against the other's real
  frames instead, in ``TestTaskMachine`` and ``TestUserMachine``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import faulthandler
import http.client
import json
import logging
import shutil
import socket
import sqlite3
import stat
import struct
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import CodeType, FrameType
from typing import Any, cast
from urllib.parse import quote, urlsplit

import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect
from websockets.typing import Origin

from kiss.agents.sorcar import (
    chrome_bridge,
    local_endpoint,
    machine_channel,
    mcp_oauth,
    my_chrome,
    sea_commands,
    web_stealth,
)
from kiss.agents.sorcar import machines as mach
from kiss.agents.sorcar.chrome_bridge import ChromeBridgeError
from kiss.agents.third_party_agents._device_auth import LoopbackPkceSession, PkceProvider
from kiss.core import pqc, user_config
from kiss.core.browser_handoff import (
    BROWSER_TAB,
    DEFAULT_BROWSER,
    MY_CHROME,
    my_chrome_tab,
    open_for_user,
    release_loopback_port,
)
from kiss.core.locked import locked_call
from kiss.core.tool_interrupt import inject_async_exception
from kiss.core.user_config import load_config, save_config
from kiss.server import agent_state, task_runner, user_browser, users
from kiss.server.tab_registry import _MAX_TABS
from kiss.server.web_server import RemoteAccessServer
from kiss.tests import link_stand_in
from kiss.tests.agents.sorcar.conftest import isolated_sea_registry, seed_seas_md
from kiss.tests.agents.sorcar.test_chrome_bridge import ExtensionPeer
from kiss.tests.conftest import (
    find_free_port,
    nproc_limit_lowered_to_one,
    posix_only,
    source_pinned_env,
    thread_start_can_be_starved,
)
from kiss.tests.local_ws import fake_daemon
from kiss.tests.remote_daemon import require_test_home, start_remote_daemon
from kiss.tests.server.conftest import (
    FORWARDED_VISITOR,
    redirect_persistence,
    restore_persistence,
    sign_in,
    wait_value,
)
from kiss.tests.server.parallel_agent_harness import (
    StandInModelServer,
    drop_task_work,
    queue_task_work,
    task_work_reply,
    task_work_sea,
)
from kiss.tests.server.pause import Pause, Pauses, any_call, noted, noted_taking

pytestmark = posix_only("the $BROWSER recorder is a shell script")

PASSWORD = "pw-relay"


def _reading_on(ports: set[int], reading: set[int], frame_locals: dict[str, Any]) -> bool:
    """Note a sign-in listener on one of *ports* starting to read a request; let it go on.

    A *matching* of :class:`Pause`, bound with ``partial``.
    """
    handler = frame_locals.get("self")
    if isinstance(handler, user_browser._ForwardHandler) and handler.server.server_port in ports:
        reading.add(handler.server.server_port)
    return False


def fail_once(failed: threading.Event, _frame_locals: dict[str, Any]) -> bool:
    """Raise an unreadable history's error in the first entering thread; let the others go on.

    A *matching* of :class:`Pause`, bound with ``partial``.
    """
    if not failed.is_set():
        failed.set()
        inject_async_exception(threading.get_ident(), sqlite3.OperationalError)
    return False


def fail_once_on(thread: str, failed: threading.Event, frame_locals: dict[str, Any]) -> bool:
    """:func:`fail_once` for the calls entered on the thread named *thread*."""
    return threading.current_thread().name == thread and fail_once(failed, frame_locals)


def caller(code: CodeType) -> FrameType | None:
    """The innermost call of *code* this thread is inside, or ``None``."""
    frame: FrameType | None = sys._getframe()
    while frame is not None and frame.f_code is not code:
        frame = frame.f_back
    return frame


def called_in(code: CodeType, _frame_locals: dict[str, Any]) -> bool:
    """Match a call made inside a call of *code*, on whichever thread.

    A *matching* of :class:`Pause`, bound with ``partial``.
    """
    return caller(code) is not None


def asking_about(code: CodeType, name: str, frame_locals: dict[str, Any]) -> bool:
    """Match a question asked under a lock, inside a call of *code*, about its argument *name*.

    A *matching* of :class:`Pause` on ``locked_call.__code__``, bound with ``partial``: what
    the call of *code* was given as *name* is among the arguments of the question.
    """
    frame = caller(code)
    return frame is not None and frame.f_locals[name] in frame_locals["args"]


def for_tab(tab_id: str, frame_locals: dict[str, Any]) -> bool:
    """Match a call for the tab *tab_id*: a *matching* of :class:`Pause`, bound with ``partial``."""
    return frame_locals.get("tab_id") == tab_id


def given(name: str, value: object, frame_locals: dict[str, Any]) -> bool:
    """Match a call whose argument *name* is *value*: a *matching* of :class:`Pause`."""
    return frame_locals.get(name) == value


def running(code: CodeType) -> bool:
    """Whether a thread is inside a call of *code* now."""
    frames = list(sys._current_frames().values())
    while frames:
        frame = frames.pop()
        if frame.f_code is code:
            return True
        if frame.f_back is not None:
            frames.append(frame.f_back)
    return False


def page_url(name: str, redirect_port: int = 0) -> str:
    """Return a sign-in page URL no other test opens (the handoff opens a URL once)."""
    url = f"http://127.0.0.1:{_provider_port}/{name}?nonce={uuid.uuid4().hex}"
    if redirect_port:
        url += "&redirect_uri=" + quote(f"http://localhost:{redirect_port}/callback", safe="")
    return url


class Frames:
    """The frames one end of a socket received, in order."""

    def __init__(self) -> None:
        self.frames: list[dict[str, Any]] = []

    def of_kind(self, kind: str, **fields: Any) -> list[dict[str, Any]]:
        """Return the received frames of type *kind* whose *fields* all match."""
        return [
            f for f in list(self.frames)
            if f.get("type") == kind and all(f.get(k) == v for k, v in fields.items())
        ]

    def wait(self, kind: str, timeout: float = 30.0, **fields: Any) -> dict[str, Any]:
        """Return the first received frame of type *kind* matching *fields*."""
        found: list[dict[str, Any]] = wait_value(
            partial(self.of_kind, kind, **fields), f"a {kind} frame {fields or ''}", timeout,
        )
        return found[0]

    def relay_frames(self) -> list[dict[str, Any]]:
        """Return every frame of the relay protocol this end was sent."""
        return [f for f in list(self.frames) if str(f.get("type", "")).startswith("user")]


class StillRunsError(AssertionError):
    """A stop gave up on work that still runs: the process's state is not put back."""


EXIT_SECONDS = 120.0  # what a session ended on work that still runs has to end its process in


@contextlib.contextmanager
def session_ends_on_work_that_still_runs(session: pytest.Session) -> Iterator[None]:
    """End *session* where a stop gives up on work that still runs (:class:`StillRunsError`).

    That stop left the process's state changed (the machine registry,
    the password, the history database, the ``/work`` command), and no
    test after it may run on it.  Work that never ends would hold up
    the exit of the process as well (the workers of an executor are
    joined at exit), so the process is ended ``EXIT_SECONDS`` from the
    stop at the latest, with the stack of every thread on stderr.

    The session is told to stop as well as exited from: pytest groups
    an exit raised in a teardown with any other error of that teardown,
    and would go on to the next test.
    """
    try:
        yield
    except StillRunsError as late:
        reason = f"{late}, and no test can run on it"
        session.shouldstop = reason
        # Descriptor 2 is the process's stderr itself; ``sys.stderr`` may be pytest's capture.
        faulthandler.dump_traceback_later(EXIT_SECONDS, exit=True, file=2)
        pytest.exit(reason, returncode=1)


class LoopThread:
    """An asyncio loop running on a thread of its own.

    ``restore`` takes what puts the process's state back.  ``stop``
    runs it last, and only once the work the loop handed to its
    executor has ended.  A loop thread started *within* another one (a
    second fixture of one test) changes the same state, so the two
    have one ``restore``: the stop of the outer one runs it, the last
    change first, once both have ended and the work of both.
    """

    executor_grace = 10.0  # seconds ``stop`` gives the executor's workers to end
    late_grace = 60.0  # seconds more a stop they outlasted waits for them, to put the state back

    def __init__(self, name: str, within: LoopThread | None = None) -> None:
        self.loop = asyncio.new_event_loop()
        # The loop's executor is this one, so that ``stop`` can tell when its workers ended.
        self._executor = ThreadPoolExecutor(thread_name_prefix=f"{name}-work")
        self.loop.set_default_executor(self._executor)
        if within is None:
            self.restore = contextlib.ExitStack()
            # The loop threads ``restore`` is for: this one, then those started within it.
            self._nest: list[LoopThread] = [self]
        else:
            self.restore, self._nest = within.restore, within._nest
            self._nest.append(self)
        self._thread = threading.Thread(target=self.loop.run_forever, name=name, daemon=True)
        self._thread.start()

    def call(self, coroutine: Any, timeout: float = 120) -> Any:
        """Run *coroutine* on the loop and return its result; cancel it on a timeout."""
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        try:
            return future.result(timeout)
        except TimeoutError:
            future.cancel()  # it must not go on while its caller tears things down
            raise

    def stop(self) -> None:
        """Drain the loop's work, stop the loop and its thread, then put the process's state back.

        Each step runs whatever the one before it raised, and the stop
        fails if anything still runs: at its end, having waited for
        that to put the state back (:meth:`_put_back`), so that the one
        stop a fixture makes leaves nothing changed for the next test.
        Made again once the loop has ended, it does what is left: the
        state goes back when work that outlasted that wait has ended.
        """
        with contextlib.ExitStack() as steps:
            steps.callback(self._put_back)
            if not self.loop.is_closed():
                steps.callback(self._end_thread)
                self.call(_drain(), 30)

    def _end_thread(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(10)
        assert not self._thread.is_alive(), f"{self._thread.name} still runs"
        self.loop.close()

    def _put_back(self) -> None:
        """Run ``restore``, as the outermost loop thread, once all it is for have ended.

        A ``to_thread`` call whose caller gave up cannot be cancelled
        once it runs, and what it writes late would replace what was
        put back.  Such work that still runs after ``executor_grace``,
        or a loop thread started within this one that still runs,
        fails the stop, which waits for it first (:meth:`_await_late`)
        and puts the state back once it has ended: the failure is this
        test's alone.  While it runs on, the state stays as it is:
        ``restore`` keeps the undoing for a stop made again.
        """
        if self._nest[0] is not self:
            return  # the outermost one's to do, when it stops
        late = ", ".join(
            what for each in self._nest if (what := each._outlasts(each.executor_grace))
        )
        if late:
            self._await_late()
        try:
            assert not late, f"{late} outlasted the stop: the state was put back once it had ended"
        finally:
            self.restore.close()

    def _await_late(self) -> None:
        """Give what outlasted the stop ``late_grace`` s in all to end; fail if any still runs."""
        deadline = time.monotonic() + self.late_grace
        for each in self._nest:
            each._thread.join(max(0.0, deadline - time.monotonic()))
            still = each._outlasts(max(0.0, deadline - time.monotonic()))
            if still:
                raise StillRunsError(f"{still} still runs: the state is not put back")

    def _outlasts(self, grace: float) -> str:
        """Name what of this one still runs: its thread, or work of its executor after *grace* s.

        Returns:
            The name, for a failure's text; "" when nothing of it still runs.
        """
        name = self._thread.name
        if self._thread.is_alive():
            return name
        return "" if _shut_down(self._executor, grace) else f"work of {name}'s executor"


async def _drain() -> None:
    """Cancel and await the running loop's other tasks; end its generators."""
    tasks = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await asyncio.get_running_loop().shutdown_asyncgens()


def _shut_down(executor: ThreadPoolExecutor, timeout: float) -> bool:
    """Shut *executor* down, unstarted work dropped; whether its workers ended in *timeout* s."""
    joiner = threading.Thread(
        target=partial(executor.shutdown, cancel_futures=True), name="executor-join", daemon=True,
    )
    joiner.start()  # shutdown() joins every worker, with no deadline of its own
    joiner.join(timeout)
    return not joiner.is_alive()


def _run_all(cleanups: list[Callable[[], Any]]) -> None:
    """Run every one of *cleanups*, the last first, whatever the others raise."""
    with contextlib.ExitStack() as stack:
        for cleanup in cleanups:
            stack.callback(cleanup)


def _restore_file(path: Path, text: str | None) -> None:
    """Write *text* back to *path*, or remove *path* when it did not exist (*text* None)."""
    if text is None:
        path.unlink(missing_ok=True)
    else:
        path.write_text(text)


def _keep_files(stack: contextlib.ExitStack, *paths: Path) -> None:
    """Have *stack* put each of *paths* back as it is now (removed, when it does not exist)."""
    for path in paths:
        stack.callback(_restore_file, path, path.read_text() if path.exists() else None)


def _registry_files() -> tuple[Path, Path]:
    """The machine registry, queued introductions included, and the hosts file it rewrites."""
    return mach.machines_file(), mach.machine_home() / mach.HOSTS_FILE


class Peer(Frames):
    """One real WebSocket client of a daemon, authenticated with the frame the test chooses."""

    def __init__(
        self, url: str, auth: dict[str, Any], key: pqc.SignKey | None = None,
        **connect_args: Any,
    ) -> None:
        """Connect to *url* and sign in with *auth*.

        With *key*, as the link of the machine that holds it: the
        dialling end of the handshake of ``machine_channel``, on the
        connection a link dials with, which seals every later frame.
        *auth* then travels in the sealed finish, as a link's role does.
        """
        super().__init__()
        # What a frame that names no user is sent with: a daemon's stream names who it acts for.
        self.asker: dict[str, Any] = {}
        self._ws = cast(machine_channel.SealedClientConnection, connect(
            url, compression=None, max_size=None,
            create_connection=machine_channel.SealedClientConnection, **connect_args,
        ))
        self._password = str(auth.get("password") or "")
        try:  # nobody owns the socket until this peer is made: a failed start closes it
            self._sign_in(auth, key)
            self._reader = threading.Thread(target=self._read, name="test-peer", daemon=True)
            self._reader.start()
        except BaseException:
            self._ws.close()
            raise

    def _sign_in(self, auth: dict[str, Any], key: pqc.SignKey | None) -> None:
        """Send the ``auth`` frame, sealed by the handshake when *key* is given; check the reply."""
        frame = {"type": "auth", **auth}
        if key is not None:
            hello, kem = machine_channel.new_hello("peer", key.public)
            self._ws.send(json.dumps({"type": "auth", "machine": hello.fields()}))
            answer = json.loads(self._ws.recv(timeout=30))
            session, _ = machine_channel.accept(hello, kem, answer, None)
            self._ws.channel = session.channel(client=True)
            frame = machine_channel.finish(session, key, role=auth)
        self._ws.send(json.dumps(frame))
        reply = json.loads(self._ws.recv(timeout=30))
        assert reply.get("type") == "auth_ok", reply
        if self._ws.channel is not None:
            self._ws.channel.limit = machine_channel.MESSAGE_MAX_BYTES

    @classmethod
    def local(cls, endpoint_file: Path, **auth: Any) -> Peer:
        """Connect with the local token of the daemon that published *endpoint_file*."""
        endpoint = local_endpoint.read_endpoint(endpoint_file)
        assert endpoint is not None, endpoint_file
        return cls(
            endpoint.url, {"token": endpoint.token, **auth},
            ssl=local_endpoint.client_ssl_context(endpoint),
        )

    def _read(self) -> None:
        # A big frame comes in parts to a peer that announced ``parts``, as a stream does.
        joiner = local_endpoint.FrameJoiner()
        try:
            for raw in self._ws:
                text = raw if isinstance(raw, str) else raw.decode("utf-8")
                whole = joiner.feed(json.loads(text), text)
                if whole is not None and isinstance(whole[0], dict):
                    self.frames.append(whole[0])
        except ConnectionClosed:
            pass

    def send(self, frame: dict[str, Any]) -> None:
        """Send *frame*, with the password a password-authenticated peer repeats in each."""
        frame = {**self.asker, **frame}
        if self._password:
            frame = {**frame, "password": self._password}
        self._ws.send(json.dumps(frame))

    def close(self) -> None:
        """Close the connection and wait for the reader."""
        self._ws.close()
        self._reader.join(10)


class Daemon(LoopThread):
    """A real daemon in this process: public listener, remote password, its own database.

    ``task`` submits a task over a peer; the work the test names runs
    on the daemon's task thread, as the tool of the ``/work`` command.
    """

    def __init__(self, tmp: Path) -> None:
        super().__init__("test-daemon-loop")
        self.after_stop: list[Callable[[], None]] = []
        self.work_dir = tmp / "work"
        self.endpoint_file = tmp / "sorcar-local.json"
        self.peers: list[Peer] = []
        self._machine_keys: dict[str, pqc.SignKey] = {}
        # Every step is undone, the last first, whatever an undo after it
        # raises; a start that fails half-way undoes the steps it made.
        # The process's state goes back last (``LoopThread.stop``): once
        # the work that could still write it, the executor's included,
        # has ended.
        self._undo = contextlib.ExitStack()
        try:
            self._start(tmp)
        except BaseException:
            self.stop()
            raise

    def _start(self, tmp: Path) -> None:
        self.work_dir.mkdir()
        _keep_files(self.restore, user_config.CONFIG_PATH)  # of now: a fixture may move it
        save_config({"remote_password": PASSWORD})
        _keep_files(self.restore, *_registry_files())  # streams register theirs
        self.restore.callback(mach.close_links)
        self.restore.callback(restore_persistence, redirect_persistence(tmp))
        # ``/work``: a SEA whose tool runs a test's work, and the model that calls it.
        model = StandInModelServer(task_work_reply)
        self.restore.callback(model.stop)
        self.restore.enter_context(isolated_sea_registry())
        self._model_config = model.model_config
        self.command("work")
        self.restore.callback(agent_state.agent_states.clear)
        self.restore.callback(web_stealth.stop_virtual_display)  # some tests open a Browser tab
        self._undo.callback(_run_all, self.after_stop)
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=0, work_dir=str(self.work_dir),
            use_tunnel=False, url_file=tmp / "remote-url.json",
            local_endpoint_file=self.endpoint_file,
        )
        self._undo.callback(self._stop_server)
        self.call(self.server.start_async())
        self.port = self.server.port  # the one the listener was bound to
        self.url = f"ws://127.0.0.1:{self.port}/ws"
        self._undo.callback(self._close_peers)

    def _stop_server(self) -> None:
        self.call(self.server.stop_async())

    def _close_peers(self) -> None:
        _run_all([peer.close for peer in self.peers])

    def stop(self) -> None:
        """Close the peers, stop the daemon and put the process's state back.

        Made again after it failed, it does what is left (:meth:`LoopThread.stop`).
        """
        try:
            self._undo.close()
        finally:
            super().stop()

    def _watchers(self) -> int:
        return len(self.server.user_browser._watchers)

    def _connect(self, watcher: bool, make: Callable[[], Peer]) -> Peer:
        """Connect a peer, kept for the teardown; a watcher once the daemon recorded it."""
        before = self._watchers()
        peer = make()
        self.peers.append(peer)
        if watcher:
            wait_value(lambda: self._watchers() > before, what="the daemon to record the peer")
        return peer

    def stream(self, daemon_id: str, user: str = "") -> Peer:
        """Connect as a stream of the daemon *daemon_id*, a machine registered here by that name.

        The stream is that machine's link: its sealed finish announces
        the capability as *daemon_id*, and the daemon admits it by the
        machine's key, which is registered the first time it connects.
        Its frames name *user* where they name nobody, as a daemon's
        stream names the user it acts for (``""``: the owner of a daemon
        that is signed in nowhere); a frame that names no user is nobody's.
        """
        key = self._machine_keys.get(daemon_id)
        if key is None:
            key = self._machine_keys[daemon_id] = pqc.new_sign_key()
            entry = mach.Machine(daemon_id, key=machine_channel.encoded(key.public))
            mach.save_machines([*mach.load_machines(), entry])
        auth = {"parts": True, "userBrowser": daemon_id}
        peer = self._connect(True, partial(Peer, self.url, auth, key))
        peer.asker = {"user": user}
        return peer

    def viewer(self) -> Peer:
        """Connect as a chat page in a browser elsewhere (a phone through the tunnel)."""
        return self._connect(True, partial(
            Peer, self.url, {"password": PASSWORD}, additional_headers=FORWARDED_VISITOR,
        ))

    def page(self) -> Peer:
        """Connect as a chat page in a browser on the daemon's own machine."""
        return self._connect(True, partial(
            Peer, self.url, {"password": ""}, origin=Origin(f"http://127.0.0.1:{self.port}"),
        ))

    def cli(self) -> Peer:
        """Connect as a command-line client: the local token, nothing announced."""
        return self._connect(False, partial(Peer.local, self.endpoint_file))

    def command(self, name: str, **settings: Any) -> None:
        """Add the command ``/name``: ``/work``, with more *settings* of its script."""
        script = task_work_sea(self._model_config, tool_profile="none", **settings)
        seed_seas_md(self.work_dir.parent / "seas", name, script)

    def task(
        self, peer: Peer, tab_id: str, work: Callable[[], Any], prompt: str = "/work {}",
        **fields: Any,
    ) -> Future[Any]:
        """Submit a task on *tab_id* over *peer*; ``work()`` runs on this daemon's task thread.

        Args:
            peer: The connection the ``submit`` is sent on (a client of
                another daemon, with ``machine=`` naming this one).
            tab_id: The chat tab.
            work: What the task's one tool call does.
            prompt: The prompt, ``{}`` standing for the work's marker.
            fields: More fields of the ``submit``.

        Returns:
            The future of what ``work()`` returns or raises.
        """
        marker, outcome = queue_task_work(work)
        self.after_stop.append(partial(drop_task_work, marker))  # work no task ran is not kept
        peer.send({
            "type": "submit", "prompt": prompt.format(marker), "model": "", "attachments": [],
            "workDir": str(self.work_dir), "tabId": tab_id, **fields,
        })
        return outcome


class RedirectListener(ThreadingHTTPServer):
    """Stands in for a connector's loopback redirect listener on the task's machine."""

    def __init__(self, status: int = 200, body: bytes = b"<p>Signed in.</p>",
                 content_type: str | None = "text/html") -> None:
        super().__init__(("127.0.0.1", 0), _RedirectHandler)
        self.socket.settimeout(5)  # an accept of a connection gone meanwhile does not block
        self.status, self.body, self.content_type = status, body, content_type
        self.requests: list[tuple[str, dict[str, str]]] = []
        self.answered: list[str] = []  # the paths answered, by handler threads at once
        self.proceed = threading.Event()  # cleared: the listener holds its answers
        self.proceed.set()
        self._serving = threading.Thread(
            target=self.serve_forever, name="test-redirect", daemon=True,
        )
        self._serving.start()

    def stop(self) -> None:
        """Release held answers, stop serving and close the socket (again: a no-op)."""
        self.proceed.set()
        self.shutdown()
        self._serving.join(10)
        self.server_close()


class _RedirectHandler(BaseHTTPRequestHandler):
    server: RedirectListener  # type: ignore[assignment]
    timeout = 30  # a request that never arrives whole does not park its thread

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        self.server.requests.append((self.path, dict(self.headers.items())))
        self.server.proceed.wait(60)
        self.send_response(self.server.status)
        if self.server.content_type is not None:
            self.send_header("Content-Type", self.server.content_type)
        self.send_header("Content-Length", str(len(self.server.body)))
        self.end_headers()
        self.wfile.write(self.server.body)
        self.server.answered.append(self.path)

    def log_message(self, *_args: Any) -> None:  # type: ignore[override]
        pass


class TrickleListener:
    """A listener that answers a GET with a header that comes a byte at a time, for a minute."""

    def __init__(self) -> None:
        self._listening = socket.create_server(("127.0.0.1", 0))
        self._listening.settimeout(0.2)  # how often a wait for the GET looks at the stop
        self.port: int = self._listening.getsockname()[1]
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._serve, name="test-trickle", daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        with contextlib.suppress(OSError):  # the one who asked went away, or a stop
            asking = self._accept()
            if asking is None:
                return
            with asking:
                asking.settimeout(5)
                asking.recv(65536)
                for byte in b"HTTP/1.0 200 OK\r\nX-Slow: " + b"a" * 1200:
                    asking.sendall(bytes([byte]))
                    if self._stopped.wait(0.05):
                        return

    def _accept(self) -> socket.socket | None:
        """The connection of the GET, or ``None`` once stopped before one came."""
        while not self._stopped.is_set():
            with contextlib.suppress(TimeoutError):
                return self._listening.accept()[0]
        return None

    def stop(self) -> None:
        """Stop serving, close the listening socket and wait for the thread to end."""
        self._stopped.set()
        self._listening.close()
        self._thread.join(10)
        assert not self._thread.is_alive(), "the trickle listener still serves"


_provider_port = 0


@pytest.fixture(scope="module", autouse=True)
def provider() -> Iterator[RedirectListener]:
    """The sign-in provider of the pages the tests open: a real page, for the Browser tab."""
    global _provider_port
    server = RedirectListener(body=b"<title>Sign in</title>")
    _provider_port = server.server_port
    yield server
    server.stop()


@pytest.fixture
def daemon(tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[Daemon]:
    """This process's daemon, stopped after the test.

    The one stop puts the process's state back, also when it fails on
    work that ended late (:meth:`LoopThread.stop`).  Where it gives up
    on work that still runs, the session ends.
    """
    with session_ends_on_work_that_still_runs(request.session):
        running = Daemon(tmp_path)
        try:
            yield running
        finally:
            running.stop()


@pytest.fixture
def recorder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Make this process's default browser a script that logs what it is asked to open."""
    return make_recorder(tmp_path, monkeypatch.setenv)


def make_recorder(folder: Path, setenv: Callable[[str, str], None]) -> Path:
    """Write a ``$BROWSER`` recorder into *folder*; return its log file."""
    log = folder / "opened.log"
    script = folder / "browser.sh"
    script.write_text(f'#!/bin/sh\nprintf \'%s\\n\' "$1" >> "{log}"\n', encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    setenv("BROWSER", str(script))
    setenv("KISS_HEADLESS", "0")
    return log


def opened(log: Path) -> list[str]:
    """Return the URLs the recorder of *log* was asked to open."""
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def answer_open(peer: Peer, url: str, surface: str, chrome_tab: int = 0) -> None:
    """As L: wait for the request to open *url* and answer where it went."""
    ask = peer.wait("userBrowserOpen", url=url)
    peer.send({
        "type": "userBrowserOpened", "requestId": ask["requestId"],
        "surface": surface, "chromeTab": chrome_tab,
    })


def extension(responder: Callable[[dict[str, Any]], Any]) -> ExtensionPeer:
    """Connect an extension peer to this process's Chrome bridge (started here)."""
    bridge = chrome_bridge.ChromeBridge.instance()
    return ExtensionPeer(bridge.port, bridge.token, responder=responder)


def chrome(cmd: dict[str, Any]) -> Any:
    """An extension's answers: a tab for ``open_tab``, an error for ``close_tab``, else an echo."""
    if cmd["cmd"] == "open_tab":
        return {"id": 41, "url": cmd["args"]["url"], "title": "Sign in"}
    if cmd["cmd"] == "close_tab":
        raise ChromeBridgeError("No tab with id 9")
    if cmd["cmd"] == "screenshot":
        return "data:image/png;base64," + "A" * cmd["args"].get("size", 8)
    return {"did": cmd["cmd"], "args": cmd["args"]}


class TestTaskMachine:
    """R: where the daemon that runs the task sends a page, and how it relays."""

    def test_a_page_goes_to_the_daemon_the_tab_is_shown_through(
        self, daemon: Daemon, recorder: Path,
    ) -> None:
        """Asked over the stream that addressed the task's tab; its answer is the surface."""
        mac = daemon.stream("mac")
        other = daemon.stream("mac")  # the same daemon's stream of another tab
        other.send({"type": "ready", "tabId": "tab-other", "restoredTabs": []})
        other.wait("tabMachines")  # the end of a ready's answer: the daemon shows it that tab
        first, second, third = page_url("first"), page_url("second"), page_url("third")

        def sign_in() -> list[tuple[str, int]]:
            return [(open_for_user(url), my_chrome_tab(url)) for url in (first, second, third)]

        done = daemon.task(mac, "tab-1", sign_in)
        answer_open(mac, first, DEFAULT_BROWSER)
        answer_open(mac, second, MY_CHROME, 7)
        # "Nowhere": this daemon goes on by itself.  It is watched only
        # from elsewhere, where the user opens a web page from its link.
        answer_open(mac, third, "")
        assert done.result(120) == [(DEFAULT_BROWSER, 0), (MY_CHROME, 7), ("", 0)]
        assert opened(recorder) == [], "this machine's default browser is where nobody looks"
        assert other.relay_frames() == []

    def test_an_unanswered_or_lost_request_falls_back_at_once(
        self, daemon: Daemon, recorder: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A bounded wait, a closed stream and a page that is no web page: this machine's turn."""
        monkeypatch.setattr(user_browser, "OPEN_WAIT_SECS", 0.4)
        daemon.page()  # somebody sits at this machine too: its default browser is seen
        mac = daemon.stream("mac")
        slow, local_file = page_url("slow"), f"file:///tmp/{uuid.uuid4().hex}.html"
        done = daemon.task(mac, "tab-1", lambda: [open_for_user(slow), open_for_user(local_file)])
        mac.wait("userBrowserOpen", url=slow)  # never answered
        assert done.result(60) == [DEFAULT_BROWSER, DEFAULT_BROWSER]
        assert opened(recorder) == [slow, local_file]
        assert [f["url"] for f in mac.relay_frames()] == [slow], "a file is never relayed"

        monkeypatch.setattr(user_browser, "OPEN_WAIT_SECS", 45.0)
        lost = page_url("lost")
        started = time.monotonic()
        done = daemon.task(mac, "tab-1", partial(open_for_user, lost))
        mac.wait("userBrowserOpen", url=lost)
        mac.close()
        assert done.result(30) == DEFAULT_BROWSER
        assert time.monotonic() - started < 20, "a closed stream fails its requests at once"
        assert opened(recorder)[-1] == lost

    def test_stop_ends_the_wait_for_the_other_daemon(
        self, daemon: Daemon, recorder: Path,
    ) -> None:
        """A stopped task waits for no answer and opens nothing; its request is forgotten."""
        mac = daemon.stream("mac")
        url = page_url("stopped")
        done = daemon.task(mac, "tab-1", partial(open_for_user, url))
        mac.wait("userBrowserOpen", url=url)  # never answered: 45 s to wait
        started = time.monotonic()
        mac.send({"type": "stop", "tabId": "tab-1"})
        assert done.exception(30) is not None
        assert time.monotonic() - started < 20
        watchers = daemon.server.user_browser._watchers
        wait_value(lambda: not any(w.requests for w in watchers.values()), what="the request to go")
        assert opened(recorder) == []

    def test_a_watcher_that_announced_nothing_is_never_asked(self, daemon: Daemon) -> None:
        """A browser elsewhere gets no relay frame; its user is handed the page's link."""
        viewer = daemon.viewer()
        url = page_url("viewer")
        peer = extension(chrome)
        try:
            done = daemon.task(viewer, "tab-1", lambda: (
                my_chrome.call("list_tabs", {"x": 1}, 5), open_for_user(url), my_chrome_tab(url),
            ))
            # Not relayed: both go to this machine's own Chrome.
            assert done.result(60) == ({"did": "list_tabs", "args": {"x": 1}}, MY_CHROME, 41)
        finally:
            peer.close()
        wait_value(lambda: chrome_bridge.connected_bridge() is None, what="the extension to leave")
        url = page_url("viewer-no-chrome")
        done = daemon.task(viewer, "tab-1", partial(open_for_user, url))
        assert done.result(120) == ""
        assert viewer.relay_frames() == []

    def test_one_daemon_decides_by_who_watches_it(
        self, daemon: Daemon, recorder: Path, tmp_path: Path,
    ) -> None:
        """A page here, or nobody: the default browser.  Only elsewhere: a link, or the Browser tab.

        Watched only from a browser elsewhere, a web page is its
        viewer's to open there, where they are signed in.  A sign-in
        that ends on a loopback redirect could not reach this machine
        from there, and a file is this machine's: those are streamed,
        and one the Browser tab cannot show is left to the core.
        """
        cli = daemon.cli()
        unwatched = page_url("unwatched")
        assert daemon.task(cli, "tab-0", partial(open_for_user, unwatched)).result(60) == (
            DEFAULT_BROWSER
        )
        here = daemon.page()
        viewer = daemon.viewer()
        with_page = page_url("with-page")
        assert daemon.task(here, "tab-1", partial(open_for_user, with_page)).result(60) == (
            DEFAULT_BROWSER
        )
        assert opened(recorder) == [unwatched, with_page]
        assert daemon.server.user_browser.open(page_url("direct")) == ("", 0)

        here.close()
        wait_value(daemon.server.user_browser.watched_only_from_elsewhere, what="the page to go")
        qr = tmp_path / "qr.html"
        qr.write_text("<title>Scan me</title>", encoding="utf-8")
        link, streamed = page_url("link"), [page_url("redirect", find_free_port()), qr.as_uri()]
        missing = (tmp_path / "missing.html").as_uri()
        done = daemon.task(
            viewer, "tab-2", lambda: [open_for_user(url) for url in (link, *streamed, missing)],
        )
        assert done.result(120) == ["", BROWSER_TAB, BROWSER_TAB, DEFAULT_BROWSER]
        assert opened(recorder) == [unwatched, with_page, missing]
        for url in streamed:
            viewer.wait("browserState", timeout=60, url=url)
        assert viewer.of_kind("browserState", url=link) == [], "a link is not streamed"

    def test_a_chrome_call_runs_where_the_tab_is_shown(
        self, daemon: Daemon, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The answer comes in pieces; an error, silence and a lost stream are bridge errors."""
        # A call of 0.5 s waits 1 s for its answer to begin.
        monkeypatch.setattr(user_browser, "CALL_MARGIN_SECS", 0.5)
        mac = daemon.stream("mac")

        # A call that does not test the wait itself has time for its answer.
        def call(action: str, secs: float = 30.0) -> Any:
            try:
                return my_chrome.call(action, {"n": 1}, secs)
            except ChromeBridgeError as exc:
                return f"error: {exc}"

        def answer(action: str, *pieces: str, secs: float = 30.0) -> None:
            ask = mac.wait("userChromeCall", action=action)
            assert (ask["args"], ask["timeout"]) == ({"n": 1}, secs)
            for index, piece in enumerate(pieces):
                if index:
                    time.sleep(0.8)
                mac.send({
                    "type": "userChromeResult", "requestId": ask["requestId"],
                    "data": piece, "more": index < len(pieces) - 1,
                })

        # The last piece comes 1.6 s after the first: past the wait for
        # the answer to begin, within the time an answer that began has.
        done = daemon.task(mac, "tab-1", partial(call, "list_tabs", 0.5))
        text = json.dumps({"result": [{"id": 3, "title": "Inbox"}]})
        answer("list_tabs", text[:9], text[9:20], text[20:], secs=0.5)
        assert done.result(60) == [{"id": 3, "title": "Inbox"}]

        done = daemon.task(mac, "tab-1", partial(call, "close_tab"))
        answer("close_tab", json.dumps({"error": "No tab with id 9"}))
        assert done.result(60) == "error: No tab with id 9"

        done = daemon.task(mac, "tab-1", partial(call, "snapshot"))
        answer("snapshot", "not json")
        assert done.result(60) == "error: the answer of the machine you sit at is unreadable"

        # An answer without end is cut off.
        monkeypatch.setattr(user_browser, "RESULT_MAX_CHARS", 64)
        done = daemon.task(mac, "tab-1", partial(call, "screenshot"))
        ask = mac.wait("userChromeCall", action="screenshot")
        for _ in range(2):
            mac.send({
                "type": "userChromeResult", "requestId": ask["requestId"],
                "data": "A" * 40, "more": True,
            })
        assert done.result(60) == "error: the answer of the machine you sit at is too long"
        # ... for good, whatever follows it.  The frames are handed over
        # here, under the lock the waiting call takes to forget its
        # request: on a socket the scheduler decides which comes first.
        relay = daemon.server.user_browser
        (conn_id,) = relay._watchers
        done = daemon.task(mac, "tab-1", partial(call, "type_text"))
        ask = mac.wait("userChromeCall", action="type_text")
        piece = {"type": "userChromeResult", "requestId": ask["requestId"]}
        late = json.dumps({"result": "late"}).ljust(64)  # as long as the error's text
        with relay._lock:
            relay.answered(conn_id, {**piece, "data": " " * 65, "more": True})
            relay.answered(conn_id, {**piece, "data": late})
        assert done.result(60) == "error: the answer of the machine you sit at is too long"

        # Pieces that bring nothing are no beginning: the call ends in
        # its own time, not in the minute an answer's rest would have.
        monkeypatch.setattr(user_browser, "RESULT_SECS", 60.0)
        done = daemon.task(mac, "tab-1", partial(call, "click", 0.5))
        ask = mac.wait("userChromeCall", action="click")
        started = time.monotonic()
        while not done.done():
            assert time.monotonic() - started < 20, "empty pieces keep the call waiting"
            mac.send({
                "type": "userChromeResult", "requestId": ask["requestId"], "data": "", "more": True,
            })
            time.sleep(0.1)
        assert "did not answer" in done.result(0)

        # The first piece and then nothing: the rest has its time, and no more.
        monkeypatch.setattr(user_browser, "RESULT_SECS", 0.5)
        done = daemon.task(mac, "tab-1", partial(call, "evaluate", 0.5))
        ask = mac.wait("userChromeCall", action="evaluate")
        mac.send({
            "type": "userChromeResult", "requestId": ask["requestId"], "data": "{", "more": True,
        })
        assert "did not answer" in done.result(60)
        # A piece that comes after the wait ended is dropped.
        mac.send({"type": "userChromeResult", "requestId": ask["requestId"], "data": "}"})
        mac.send({"type": "userBrowserOpened", "requestId": "nobody-waits", "surface": MY_CHROME})

        # A call that would wait a minute ends with its stream, not in its own time.
        done = daemon.task(mac, "tab-1", partial(call, "navigate", 60.0))
        mac.wait("userChromeCall", action="navigate")
        started = time.monotonic()
        mac.close()
        assert "did not answer" in done.result(30)
        assert time.monotonic() - started < 20

    def test_off_a_task_thread_one_daemon_is_asked_and_two_are_not(
        self, daemon: Daemon, recorder: Path,
    ) -> None:
        """A sign-in opened by a helper thread goes to the only daemon; with two, to neither.

        A daemon counts once a stream of its own showed a chat tab of the owner's.
        """
        daemon.page()
        mac = daemon.stream("mac")
        views = daemon.stream("mac")  # the same daemon's stream of the machine's views
        unseen = page_url("unseen")
        assert open_for_user(unseen) == DEFAULT_BROWSER  # no stream showed a tab yet
        assert opened(recorder) == [unseen]
        daemon.task(mac, "tab-1", str).result(60)
        other = daemon.stream("mac")  # the same daemon's stream of another chat tab
        daemon.task(other, "tab-2", str).result(60)
        only = page_url("only")
        done: Future[str] = Future()
        threading.Thread(target=lambda: done.set_result(open_for_user(only)), daemon=True).start()
        answer_open(other, only, DEFAULT_BROWSER)  # the stream that connected last
        assert done.result(30) == DEFAULT_BROWSER
        assert mac.relay_frames() == [] and views.relay_frames() == []
        assert opened(recorder) == [unseen]
        # Signed in nowhere, this machine has no address to name its owner with.
        assert other.wait("userBrowserOpen", url=only)["user"] == ""

        with pytest.raises(my_chrome.NotRelayed):
            # A task shown in no tab of a stream's: its user sits here.
            daemon.task(daemon.page(), "tab-here", partial(
                daemon.server.user_browser.call, "list_tabs", {}, 5,
            )).result(60)

        linux = daemon.stream("linux-box")
        late = page_url("late")
        done = Future()
        threading.Thread(target=lambda: done.set_result(open_for_user(late)), daemon=True).start()
        answer_open(other, late, DEFAULT_BROWSER)  # the other daemon showed no tab yet
        assert done.result(30) == DEFAULT_BROWSER
        daemon.task(linux, "tab-3", str).result(60)
        two = page_url("two")
        assert open_for_user(two) == DEFAULT_BROWSER
        assert opened(recorder) == [unseen, two]
        assert linux.relay_frames() == [] and len(other.relay_frames()) == 2

    def test_the_daemon_of_somebody_else_is_never_asked(
        self, daemon: Daemon, recorder: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A page and a Chrome call go only through a stream that addressed a tab of the owner's.

        Machines of different owners can be registered with each other.  The stream of such
        a daemon is admitted by its machine's key, and every command it forwards names its
        own user: this machine refuses them, and asks that daemon nothing.
        """
        monkeypatch.setattr(user_browser, "OPEN_WAIT_SECS", 0.4)
        monkeypatch.setattr(user_browser, "CALL_MARGIN_SECS", 0.5)
        home = require_test_home()
        sign_in(home, email="me@example.org")
        daemon.after_stop.append(partial((home / "relay" / "credentials.json").unlink, True))
        daemon.page()  # the owner sits at this machine
        theirs = daemon.stream("theirs")
        theirs.send({"type": "ready", "tabId": "tab-theirs", "user": "keeper@example.net"})
        assert theirs.wait("error")["text"] == users.OWNER_ONLY
        mine = page_url("mine")
        assert open_for_user(mine) == DEFAULT_BROWSER  # off a task thread
        assert theirs.relay_frames() == [] and opened(recorder) == [mine]
        with pytest.raises(my_chrome.NotRelayed):
            daemon.server.user_browser.call("list_tabs", {}, 0.5)

        # The owner signed in to that machine as its guest and bound a tab of theirs there
        # to this machine: the task is the owner's, the browser over there is not.
        guest = {"user": "me@example.org", "tabUser": "me@example.org"}
        as_guest = page_url("as-guest")
        done = daemon.task(theirs, "tab-guest", partial(open_for_user, as_guest), **guest)
        assert done.result(60) == DEFAULT_BROWSER
        assert theirs.relay_frames() == [] and opened(recorder) == [mine, as_guest]

        # The owner's other machine names the owner and the owner's own tab: it is asked,
        # though the other daemon's stream is still there.
        mac = daemon.stream("mac", "me@example.org")
        own = page_url("own")
        done = daemon.task(mac, "tab-mac", partial(open_for_user, own), user="me@example.org")
        answer_open(mac, own, MY_CHROME, 7)
        assert done.result(60) == MY_CHROME
        assert mac.wait("userBrowserOpen", url=own)["user"] == "me@example.org"
        later = page_url("later")
        helper: Future[str] = Future()
        threading.Thread(
            target=lambda: helper.set_result(open_for_user(later)), daemon=True,
        ).start()
        answer_open(mac, later, DEFAULT_BROWSER)
        assert helper.result(30) == DEFAULT_BROWSER
        assert theirs.relay_frames() == [] and opened(recorder) == [mine, as_guest]

    def test_a_sub_agent_s_page_goes_where_its_parent_is_shown(self, daemon: Daemon) -> None:
        """A child task is watched by its dispatcher only: its page goes where its ancestor is."""
        from kiss.agents.sorcar import daemon_client

        mac = daemon.stream("mac")
        url = page_url("child")
        marker, child = queue_task_work(partial(open_for_user, url))
        daemon.after_stop.append(partial(drop_task_work, marker))

        def parent() -> None:
            # What ``run_agent`` does: a task of its own, in a tab no page shows.
            daemon_client.run(
                f"/work {marker}", work_dir=str(daemon.work_dir),
                parent_task_id=daemon.server._printer.thread_binding(),
                parent_tab_id="tab-1", endpoint_file=daemon.endpoint_file, timeout=60,
            )

        done = daemon.task(mac, "tab-1", parent)
        answer_open(mac, url, DEFAULT_BROWSER)
        assert child.result(60) == DEFAULT_BROWSER
        done.result(60)

    def test_a_sub_agent_s_events_are_not_sent_for_the_tab_no_page_shows(
        self, daemon: Daemon,
    ) -> None:
        """A child's stream is sent for the tab it was dispatched in to no page and no other daemon.

        They show the child in a tab of their own, and were sent every
        event of its stream once more, for a tab they have not.
        """
        from kiss.agents.sorcar import daemon_client

        peers = here, _, mac = daemon.page(), daemon.viewer(), daemon.stream("mac")
        # Another daemon's stream is sent the owner's events once it showed a tab of the owner's.
        mac.send({"type": "getInputHistory", "tabId": "tab-2"})
        mac.wait("inputHistory")
        marker, _child = queue_task_work(partial(str, "done"))
        daemon.after_stop.append(partial(drop_task_work, marker))

        def parent() -> bool:
            return daemon_client.run(
                f"/work {marker}", work_dir=str(daemon.work_dir),
                parent_task_id=daemon.server._printer.thread_binding(),
                parent_tab_id="tab-1", endpoint_file=daemon.endpoint_file, timeout=60,
            ).success

        assert daemon.task(here, "tab-1", parent).result(60), "the dispatcher has the result"
        for peer in peers:
            peer.wait("result", tabId="tab-1")  # the parent's: sent after all of its child's
            assert [frame["tabId"] for frame in peer.of_kind("result")] == ["tab-1"]

    def test_a_stream_s_busy_tab_closed_here_is_still_told_what_names_it(
        self, daemon: Daemon,
    ) -> None:
        """A page here closes the busy tab another daemon's stream addressed: it stays a target.

        Its subscription is kept as a local client's is.  What is sent
        for a watching tab by name still reaches the stream: without
        the ``askUserDone`` of an answer given since, a page of that
        machine stayed in answer mode and its next message, sent as an
        answer to the question, was refused.

        So does the run.  That machine's pages still show the tab, and
        the copies of a tab closed here went to the local clients only:
        on those pages the transcript stopped at the close, and the
        task ended with no result.  No other peer is sent them: not the
        page that closed the tab, nor the stream of another tab.
        """
        peers = mac, here, pc = daemon.stream("mac"), daemon.page(), daemon.stream("pc")
        pc.send({"type": "getInputHistory", "tabId": "tab-2"})
        pc.wait("inputHistory")
        printer = daemon.server._printer
        started, closed = threading.Event(), threading.Event()

        def work() -> None:
            started.set()
            assert closed.wait(60)
            printer.broadcast_transient({"type": "askUserDone"})

        done = daemon.task(mac, "tab-1", work)
        try:
            assert started.wait(60)
            (task,) = printer.tasks_for_tab("tab-1")
            here.send({"type": "closeTab", "tabId": "tab-1"})
            wait_value(lambda: not printer.viewer_tab_ids(task), what="the close to end the view")
        finally:
            closed.set()
        done.result(60)
        mac.wait("askUserDone", tabId="tab-1")
        for peer in peers:
            peer.wait("status", tabId="tab-1", running=False)  # sent after all of the run's events
        assert [len(peer.of_kind("result", tabId="tab-1")) for peer in peers] == [1, 0, 0]
        assert mac.of_kind("tool_result", tabId="tab-1"), "the transcript stopped at the close"

    def test_a_closed_busy_tab_s_subscription_ends_with_its_last_client(
        self, daemon: Daemon,
    ) -> None:
        """The stream a closed busy tab's subscription was kept for disconnects: it is kept no more.

        The other machine closed the tab, or was lost: its stream does
        not come back for the tab, and the subscription stayed until
        the task ended, for nobody.  The one of a tab a local client
        addressed as well is still that client's, and a tab still open
        here stays a viewer.
        """
        mac, here, cli = daemon.stream("mac"), daemon.page(), daemon.cli()
        printer = daemon.server._printer
        tabs = ("tab-1", "tab-2", "tab-3")
        started, release = threading.Semaphore(0), threading.Event()

        def work() -> None:
            started.release()
            assert release.wait(60)

        runs = [daemon.task(mac, tab, work) for tab in tabs]
        try:
            for _ in runs:
                assert started.acquire(timeout=60)
            cli.send({"type": "getInputHistory", "tabId": "tab-2"})
            cli.wait("inputHistory")
            tasks = [printer.tasks_for_tab(tab) for tab in tabs]
            for tab in tabs[:2]:
                here.send({"type": "closeTab", "tabId": tab})
            wait_value(
                lambda: not any(printer.viewer_tab_ids(task) for (task,) in tasks[:2]),
                what="the closes to end the views",
            )
            assert [printer.tasks_for_tab(tab) for tab in tabs] == tasks, "kept for the stream"
            watchers = daemon._watchers()
            mac.close()
            wait_value(lambda: daemon._watchers() < watchers, what="the stream's end to be seen")
            assert [printer.tasks_for_tab(tab) for tab in tabs] == [[], *tasks[1:]]
            assert printer.viewer_tab_ids(tasks[2][0]) == ["tab-3"]
        finally:
            release.set()
        for run in runs:
            run.result(60)
        cli.wait("status", tabId="tab-2", running=False)
        assert len(cli.of_kind("result", tabId="tab-2")) == 1

    def test_a_stream_s_tab_closed_here_is_its_stream_s_until_a_replay_commits(
        self, daemon: Daemon,
    ) -> None:
        """The other machine resumes its busy tab that was closed here: the commit opens it again.

        The copies of a tab closed here go to its stream.  A replay
        changes nothing of the tab before its commit: what the run
        emits between the replay's attach and its commit reaches the
        stream as before, in the chat the tab still shows there, and is
        in the replayed transcript, which replaces what the tab showed.
        """
        mac, here = daemon.stream("mac"), daemon.page()
        printer = daemon.server._printer
        reopen = daemon.server._agent_server._publish_replay_reopen.__code__
        started, told = threading.Event(), threading.Semaphore(0)
        steps = {text: threading.Event() for text in ("closed here", "being bound", "open again")}

        def work() -> None:
            started.set()
            for text, step in steps.items():
                assert step.wait(60)
                printer.broadcast({"type": "text_delta", "text": text})
                told.release()

        done = daemon.task(mac, "tab-1", work)
        try:
            assert started.wait(60)
            (task,) = printer.tasks_for_tab("tab-1")
            here.send({"type": "closeTab", "tabId": "tab-1"})
            wait_value(lambda: not printer.viewer_tab_ids(task), what="the close to end the view")
            steps["closed here"].set()
            assert told.acquire(timeout=60)
            chat = mac.wait("clear", tabId="tab-1")["chat_id"]
            with Pause(reopen, any_call) as binding:
                mac.send({"type": "resumeSession", "chatId": chat, "tabId": "tab-1"})
                assert binding.paused.wait(60), "the replay never came to bind the tab"
                steps["being bound"].set()
                assert told.acquire(timeout=60)
            replay = mac.wait("task_events", tabId="tab-1")
        finally:
            for step in steps.values():
                step.set()
        done.result(60)
        mac.wait("status", tabId="tab-1", running=False)
        sent = [frame["text"] for frame in mac.of_kind("text_delta", tabId="tab-1")]
        assert sent == ["closed here", "being bound", "open again"]
        # The transcript holds the text said in a row as one event.
        replayed = [event["text"] for event in replay["events"] if event["type"] == "text_delta"]
        assert replayed == ["closed herebeing bound"]

    @pytest.mark.parametrize(
        "held",
        ["_commit_replay_publication", "_broadcast_viewer_running"],
        ids=["before the commit", "before the transcript"],
    )
    def test_a_task_its_run_starts_while_a_replay_binds_a_tab_is_shown_from_its_start(
        self, daemon: Daemon, held: str,
    ) -> None:
        """A run that starts its next task while a replay binds a tab to its chat is shown whole.

        The replay reads the task the run is on where it attaches, and
        its transcript is that task's.  The run's next ``<task>`` block
        records under a row of its own: what it said before the commit
        subscribed the tab, or ahead of the transcript's place, was in
        neither, and the tab showed the finished task with the end of
        the next one under it.
        """
        mac, here = daemon.stream("mac"), daemon.page()
        printer, server = daemon.server._printer, daemon.server._agent_server
        said = threading.Semaphore(0)
        ends = {task: threading.Event() for task in ("first", "next")}

        def work(task: str) -> None:
            printer.broadcast({"type": "text_delta", "text": f"{task} starts. "})
            said.release()
            assert ends[task].wait(60)
            printer.broadcast({"type": "text_delta", "text": f"{task} ends. "})

        first = daemon.task(mac, "tab-2", partial(work, "first"))
        try:
            assert said.acquire(timeout=60)
            chat = mac.wait("clear", tabId="tab-2")["chat_id"]
            run = agent_state.find_by_tab("tab-2")
            assert run is not None
            # A ``<task>`` message sent while a task runs is its run's next block.
            following = daemon.task(
                mac, "tab-2", partial(work, "next"), "<task>{}</task>", type="appendUserMessage",
            )
            wait_value(lambda: run.queued_followup_tasks, what="the next task to be queued")
            with Pause(getattr(server, held).__code__, any_call) as replay:
                here.send({"type": "resumeSession", "chatId": chat, "tabId": "tab-1"})
                assert replay.paused.wait(60), "the replay never came to its hold"
                ends["first"].set()
                first.result(60)
                assert said.acquire(timeout=60), "the next task never started"
            transcript = here.wait("task_events", tabId="tab-1")
        finally:
            for end in ends.values():
                end.set()
        following.result(60)
        here.wait("text_delta", tabId="tab-1", text="next ends. ")
        sent = list(here.frames)
        shown = [event["text"] for event in transcript["events"] if event["type"] == "text_delta"]
        shown += [
            frame["text"] for frame in sent[sent.index(transcript) + 1:]
            if frame.get("type") == "text_delta" and frame.get("tabId") == "tab-1"
        ]
        assert shown == ["next starts. ", "next ends. "]

    @pytest.mark.parametrize(
        "joins",
        ["onto its next task", "from its first row", "once it starts", "not once it is closed"],
    )
    def test_a_tab_at_work_that_shows_another_chat_follows_that_chat_s_run(
        self, daemon: Daemon, joins: str,
    ) -> None:
        """A tab whose own run goes on unseen is a viewer of the chat it shows, like an idle one.

        Where a run takes a row (its first, its next ``<task>``
        block's) the tabs that show its chat are subscribed to it.  A
        tab at work was skipped, also one a replay had bound to this
        chat: it was shown the task the run was on at the replay and
        nothing after it, nothing of a run it was bound to in its
        setup, and nothing of one started in the chat afterwards.  A
        tab closed since keeps its view until its own run ends, and is
        no viewer: subscribed, its clients got the chat's run started
        over what they have of the tab's own.
        """
        mac, here = daemon.stream("mac"), daemon.page()
        printer, server = daemon.server._printer, daemon.server._agent_server
        said = threading.Semaphore(0)
        ends = {task: threading.Event() for task in ("own", "past", "first", "next")}
        ends["past"].set()

        def work(task: str) -> None:
            printer.broadcast({"type": "text_delta", "text": f"{task} starts. "})
            said.release()
            assert ends[task].wait(60)
            printer.broadcast({"type": "text_delta", "text": f"{task} ends. "})

        def start(
            task: str, prompt: str = "/work {}", tab: str = "tab-2", **fields: Any,
        ) -> Future[Any]:
            return daemon.task(mac, tab, partial(work, task), prompt, **fields)

        def replay(tab: str = "tab-1", of: str = "") -> None:
            here.send({
                "type": "resumeSession", "chatId": of or chat, "tabId": tab, "replayId": tab,
            })
            here.wait("replayDone", replayId=tab)

        runs = [daemon.task(mac, "tab-1", partial(work, "own"))]
        try:
            assert said.acquire(timeout=60)
            if joins == "once it starts":  # the chat runs nothing when tab-1 is given it
                start("past").result(60)
                mac.wait("status", tabId="tab-2", running=False)
                chat = mac.wait("clear", tabId="tab-2")["chat_id"]
                replay()
                # A run started in another tab of the chat takes the chat's row, which closes
                # tab-1.  This one is put on the chat by its script, in a tab another replay
                # took meanwhile: the chat's run, with no tab of its own.
                daemon.command("moved", chat_id=chat)
                with Pause(server._apply_sea.__code__, any_call) as script:
                    runs.append(start("first", "/moved {}", tab="tab-3"))
                    assert script.paused.wait(60), "the run never came to its script"
                    replay("tab-3", mac.wait("clear", tabId="tab-1")["chat_id"])
            elif joins != "onto its next task":  # tab-1 is given the chat in its run's setup
                with Pause(server._run_task_inner.__code__, any_call) as setup:
                    runs.append(start("first"))
                    assert setup.paused.wait(60), "the run never came to its setup"
                    chat = mac.wait("clear", tabId="tab-2")["chat_id"]
                    replay()
                    if joins == "not once it is closed":
                        here.send({"type": "closeTab", "tabId": "tab-1"})
                        here.send({"type": "getInputHistory", "tabId": "tab-1"})
                        here.wait("inputHistory")  # answered once the close is over
            else:
                runs.append(start("first"))
                assert said.acquire(timeout=60)
                chat = mac.wait("clear", tabId="tab-2")["chat_id"]
                runs.append(start("next", "<task>{}</task>", type="appendUserMessage"))
                wait_value(
                    lambda: getattr(agent_state.find_by_tab("tab-2"), "queued_followup_tasks", []),
                    what="the next task to be queued",
                )
                replay()
            ends["first"].set()
            ends["next"].set()
            for run in runs[1:]:
                run.result(60)
            if joins == "not once it is closed":
                here.wait("task_done", tabId="tab-2")
            else:
                here.wait(
                    "text_delta", tabId="tab-1",
                    text="next ends. " if len(runs) == 3 else "first ends. ",
                )
        finally:
            for end in ends.values():
                end.set()
        runs[0].result(60)
        sent = [frame for frame in list(here.frames) if frame.get("tabId") == "tab-1"]
        last = max(i for i, frame in enumerate(sent) if frame["type"] == "task_events")
        shown = [e["text"] for e in sent[last]["events"] if e["type"] == "text_delta"]
        shown += [frame["text"] for frame in sent[last + 1:] if frame["type"] == "text_delta"]
        assert "".join(shown) == {  # a stored transcript holds adjacent text as one event
            "onto its next task": "first starts. first ends. next starts. next ends. ",
            "from its first row": "first starts. first ends. ",
            "once it starts": "past starts. past ends. first starts. first ends. ",
            "not once it is closed": "",
        }[joins]
        if joins == "not once it is closed":
            # The stream that started the tab's own run is its client: told that start alone.
            assert len(mac.of_kind("clear", tabId="tab-1")) == 1

    @pytest.mark.parametrize("bound", [
        "after the run left", "before the run left",
        "before the run was stopped as it left", "before the run was stopped in its setup",
        pytest.param(
            "before the run left with no thread to be had",
            marks=pytest.mark.skipif(
                not thread_start_can_be_starved(), reason="Thread.start cannot be starved here",
            ),
        ),
        "as another tab was, one of which cannot be replayed",
    ])
    def test_a_run_its_script_took_off_a_chat_is_not_what_a_replay_of_the_chat_binds(
        self, daemon: Daemon, bound: str,
    ) -> None:
        """A tab a replay gives a chat is not left with a run its script put on another chat.

        A run started in a tab is its chat's until its script's chat
        is applied.  A replay of the chat that read the run before
        that, and committed after it, subscribed its tab to the run
        and told it the chat was running: of a chat that runs nothing.
        One that committed before it left the tab so for good.  A
        Stop that found the run as it left the chat ended it before it
        had the tab replayed, and one that found it in its setup after
        that sent the tab how the run ended.  The tab is told that it
        follows nothing as the run leaves, whatever becomes of its
        replay: with no thread to be had for that the run goes on, and
        a tab that cannot be replayed keeps no other from its replay.
        """
        mac, here = daemon.stream("mac"), daemon.page()
        printer, server = daemon.server._printer, daemon.server._agent_server
        end = threading.Event()
        chats = {}
        for tab in ("tab-2", "tab-3"):
            daemon.task(mac, tab, partial(printer.broadcast, {"type": "text_delta", "text": tab}))
            chats[tab] = mac.wait("clear", tabId=tab)["chat_id"]
            mac.wait("status", tabId=tab, running=False)
        daemon.command("moved", chat_id=chats["tab-2"])
        move = Pause(server._put_run_on_chat.__code__, any_call)
        commit = Pause(server._commit_replay_publication.__code__, any_call)
        injected = threading.Event()
        injection = Pause(task_runner.inject_keyboard_interrupt.__code__, partial(noted, injected))
        # Where the run is held once it has left the chat: making the
        # thread that replays the chat, or going on with its setup
        # (while that thread has not replayed the tab yet).
        made = Pause(threading.Thread.__init__.__code__, partial(given, "name", "kiss-chat-left"))
        setup = Pause(server._run_task_inner.__code__, any_call)
        replay = Pause(server._replay_chat_left.__code__, any_call)
        failed = threading.Event()
        failure = Pause(
            server._replay_session.__code__, partial(fail_once_on, "kiss-chat-left", failed),
        )
        held = {
            "before the run was stopped as it left": [made],
            "before the run was stopped in its setup": [setup, replay],
            "before the run left with no thread to be had": [made, setup],
            "as another tab was, one of which cannot be replayed": [failure],
        }.get(bound, [])
        stopped = "stopped" in bound
        tabs = ["tab-1"]
        if failure in held:
            # Two tabs are given one chat where the registry has a row for neither.
            for i in range(_MAX_TABS - len(chats)):
                server.tab_registry.update_tab(f"full-{i}", create=True)
            tabs.append("tab-4")

        def resume(tab: str) -> None:
            here.send({
                "type": "resumeSession", "chatId": chats["tab-3"], "tabId": tab, "replayId": tab,
            })

        try:
            with Pauses(move, commit, injection, *held):
                run = daemon.task(mac, "tab-3", partial(end.wait, 60), "/moved {}")
                assert move.paused.wait(60), "the run never came to its script's chat"
                resume("tab-1")
                assert commit.paused.wait(60), "the replay never came to its commit"
                if bound != "after the run left":
                    commit.release()
                    for tab in tabs[1:]:
                        resume(tab)
                    for tab in tabs:
                        here.wait("replayDone", replayId=tab)
                        assert printer.tasks_for_tab(tab) != []
                shown = {tab: len(here.of_kind("task_events", tabId=tab)) for tab in tabs}
                told = {tab: len(here.of_kind("status", tabId=tab)) for tab in tabs}
                ended = len(mac.of_kind("result", tabId="tab-3"))
                move.release()
                if stopped:
                    assert held[0].paused.wait(60), "the run never left its chat"
                    mac.send({"type": "stop", "tabId": "tab-3"})
                    # The Stop's injection lands here, unless the run holds
                    # it off until the replay is on its way.  It is made
                    # under the state lock: over once that is free.
                    if injected.wait(30 if setup in held else 3):
                        locked_call(agent_state.STATE_LOCK, int)
                    held[0].release()
                    wait_value(
                        lambda: len(mac.of_kind("result", tabId="tab-3")) > ended,
                        what="the stopped run to end",
                    )
                elif setup in held:
                    assert made.paused.wait(60), "the run never left its chat"
                    with nproc_limit_lowered_to_one():
                        made.release()
                        assert setup.paused.wait(60), "the run did not go on without the thread"
                else:
                    wait_value(
                        lambda: getattr(agent_state.find_by_tab("tab-3"), "chat_id", "")
                        == chats["tab-2"],
                        what="the run to be on its script's chat",
                    )
                replay.release()
                commit.release()
                here.wait("replayDone", replayId="tab-1")

            def replayed() -> int:
                return sum(len(here.of_kind("task_events", tabId=tab)) > shown[tab] for tab in tabs)

            if made in held and not stopped:
                assert replayed() == 0
            else:
                wait_value(replayed, what="a tab to be replayed the chat the run left")
            assert failed.is_set() is (failure in held)
            # Told as the run left: a frame on its way to the page, with no replay to wait for.
            wait_value(
                lambda: all(len(here.of_kind("status", tabId=tab)) > told[tab] for tab in tabs),
                what="each tab to be told what it follows",
            )
            for tab in tabs:
                assert here.of_kind("status", tabId=tab)[-1]["running"] is False
                assert printer.tasks_for_tab(tab) == []
                assert here.of_kind("result", tabId=tab) == []
        finally:
            end.set()
        if not stopped:
            run.result(60)

    def test_a_tab_closed_here_while_it_is_bound_gets_nothing_of_the_chat_ahead(
        self, daemon: Daemon,
    ) -> None:
        """A close between a replay's attach and its commit sends the stream nothing ahead.

        The other machine's tab ran a task, was given another chat and
        is given its own chat back: until that replay commits, it shows
        the other chat.  Closed here meanwhile, the tab is kept for its
        own run, whose client its stream is: sent to the stream as a
        closed tab's copies are, the run's text landed under the other
        chat's transcript.
        """
        mac, here = daemon.stream("mac"), daemon.page()
        printer = daemon.server._printer
        reopen = daemon.server._agent_server._publish_replay_reopen.__code__
        daemon.task(mac, "tab-2", lambda: None).result(60)
        other = mac.wait("clear", tabId="tab-2")["chat_id"]
        mac.wait("task_done", tabId="tab-2")
        started, told = threading.Event(), threading.Semaphore(0)
        steps = {text: threading.Event() for text in ("being bound", "bound")}

        def work() -> None:
            started.set()
            for text, step in steps.items():
                assert step.wait(60)
                printer.broadcast({"type": "text_delta", "text": text})
                told.release()

        done = daemon.task(mac, "tab-1", work)
        try:
            assert started.wait(60)
            own = mac.wait("clear", tabId="tab-1")["chat_id"]
            mac.send({"type": "resumeSession", "chatId": other, "tabId": "tab-1"})
            mac.wait("task_events", tabId="tab-1")
            with Pause(reopen, any_call) as binding:
                mac.send({"type": "resumeSession", "chatId": own, "tabId": "tab-1"})
                assert binding.paused.wait(60), "the replay never came to bind the tab"
                here.send({"type": "closeTab", "tabId": "tab-1"})
                here.send({"type": "getInputHistory", "tabId": "tab-1"})
                here.wait("inputHistory")  # answered once the close is over
                steps["being bound"].set()
                assert told.acquire(timeout=60)
            wait_value(
                lambda: len(mac.of_kind("task_events", tabId="tab-1")) > 1,
                what="the replay of the tab's own chat",
            )
        finally:
            for step in steps.values():
                step.set()
        done.result(60)
        mac.wait("task_done", tabId="tab-1")
        sent = [frame["text"] for frame in mac.of_kind("text_delta", tabId="tab-1")]
        assert sent == ["bound"]

    def test_a_tab_closed_while_a_replay_is_to_bind_it_gets_nothing_of_the_replayed_run(
        self, daemon: Daemon,
    ) -> None:
        """A tab closed here while a replay is to bind it to another chat gets nothing of that chat.

        The replay subscribes the tab to nothing before its commit.
        What the other chat's run says until then (a ``talk``, the one
        event fanned out without the state lock the close holds) is
        sent for the tab to nobody: not to the stream, whose tab still
        shows the chat it had, and not to a local client, which takes
        what is stamped with its tab for its own run's.
        """
        mac, here, cli = daemon.stream("mac"), daemon.page(), daemon.cli()
        printer = daemon.server._printer
        reopen = daemon.server._agent_server._publish_replay_reopen.__code__
        cleanup = type(printer).cleanup_tab.__code__
        started = threading.Semaphore(0)
        say, said, end = threading.Event(), threading.Event(), threading.Event()

        def own() -> None:
            started.release()
            assert end.wait(60)

        def other() -> None:
            started.release()
            assert say.wait(60)
            printer.broadcast({"type": "talk", "text": "of the other chat"})
            said.set()
            assert end.wait(60)

        runs = [daemon.task(mac, "tab-1", own), daemon.task(mac, "tab-2", other)]
        try:
            for _ in runs:
                assert started.acquire(timeout=60)
            chat = mac.wait("clear", tabId="tab-2")["chat_id"]
            with Pause(reopen, any_call) as binding:
                mac.send({"type": "resumeSession", "chatId": chat, "tabId": "tab-1"})
                assert binding.paused.wait(60), "the replay never came to bind the tab"
                with printer._model_pick_lock:  # the first lock the cleanup takes
                    here.send({"type": "closeTab", "tabId": "tab-1"})
                    wait_value(partial(running, cleanup), what="the close to come to its cleanup")
                    say.set()
                    assert said.wait(60)
                    cli.wait("talk", tabId="tab-2")  # sent to the tab that shows the run
        finally:
            end.set()
        for run in runs:
            run.result(60)
        for peer in (mac, here, cli):
            peer.wait("task_done", tabId="tab-2")
            assert peer.of_kind("talk", tabId="tab-1") == []

    def test_a_tab_a_replay_is_binding_is_sent_nothing_by_name_of_its_new_chat(
        self, daemon: Daemon,
    ) -> None:
        """What a run's watchers are sent by name is not sent for a tab being given its chat.

        Until the replay's commit the tab shows the chat it had, on its
        stream's machine as on a page of this one, and gets no event of
        the run it is being bound to.  The model that run's agent had
        picked and the ``askUserDone`` of an answer given there went to
        both all the same, stamped with the tab: the chat still shown
        got the other chat's model label, and a question it was asking
        was taken for answered.  The commit tells the tab the model,
        and what is sent by name from the commit's subscription on is
        the tab's too: a model is told once, to the tabs watching then,
        and one picked before the commit had ended must not miss the
        tab.  A replay that binds the tab to the chat it shows once
        more leaves it the subscription it has: no transcript brings
        what is sent by name meanwhile.
        The end of a run went the same way to a tab being given the
        run's chat, and ended the finished chat it still showed once
        more; the commit's transcript tells how the run ended.
        """
        peers = mac, _ = daemon.stream("mac"), daemon.page()
        printer, server = daemon.server._printer, daemon.server._agent_server
        reopen = server._publish_replay_reopen.__code__
        started, answered = threading.Semaphore(0), threading.Semaphore(0)
        end, own_end, asked = threading.Event(), threading.Event(), threading.Event()
        threads: dict[str, threading.Thread] = {}

        def own() -> None:
            threads["own"] = threading.current_thread()
            started.release()
            assert own_end.wait(60)

        def other() -> None:
            threads["other"] = threading.current_thread()
            printer.broadcast_agent_model_pick("model-0", "tab-2")
            started.release()
            for model in ("model-1", "model-2", "model-3", "model-4"):
                assert answered.acquire(timeout=60)
                printer.broadcast_agent_model_pick(model, "tab-2")
                printer.broadcast_transient({"type": "askUserDone"})  # tab-2's is sent last
            assert end.wait(60)

        def by_name(peer: Peer) -> list[str]:
            """What *peer* was sent for tab-1 by name: the agent's models, the answers given."""
            return [
                frame.get("model", frame["type"]) for frame in list(peer.frames)
                if frame.get("tabId") == "tab-1"
                and (frame["type"] == "askUserDone" or frame.get("source") == "agent")
            ]

        def told(answers: int) -> list[list[str]]:
            """What each peer was sent for tab-1 by name, as of the other run's answer *answers*."""
            wait_value(
                lambda: all(len(p.of_kind("askUserDone", tabId="tab-2")) == answers for p in peers),
                what="the other run's answer",
            )
            return [by_name(peer) for peer in peers]

        runs = [daemon.task(mac, "tab-1", own), daemon.task(mac, "tab-2", other)]
        try:
            for _ in runs:
                assert started.acquire(timeout=60)
            bind = {
                "type": "resumeSession", "tabId": "tab-1",
                "chatId": mac.wait("clear", tabId="tab-2")["chat_id"],
            }
            binding = Pause(reopen, any_call)
            commit = Pause(server._emit_running_worktree.__code__, any_call)
            asks = Pause(
                locked_call.__code__,
                partial(noted_taking, threads["other"], printer.delivery_lock, asked),
            )
            with Pauses(binding, commit, asks):
                mac.send(bind)
                assert binding.paused.wait(60), "the replay never came to bind the tab"
                answered.release()
                assert told(1) == [[], []]
                asked.clear()
                binding.release()
                assert commit.paused.wait(60), "the replay never came to its commit"
                answered.release()  # the commit has subscribed the tab: the pick is its too
                assert asked.wait(60), "the other run never came to send its pick"
            bound = ["model-1", "model-2", "askUserDone"]  # the commit's catch-up first
            assert told(2) == [bound] * 2
            for peer in peers:
                peer.wait("task_events", tabId="tab-1")
            with Pause(reopen, any_call) as binding:
                mac.send(bind)
                assert binding.paused.wait(60), "the replay never came to bind the tab again"
                answered.release()
                assert told(3) == [[*bound, "model-3", "askUserDone"]] * 2
            daemon.task(mac, "tab-3", lambda: None).result(60)  # a tab that shows a finished chat
            for peer in peers:
                peer.wait("status", tabId="tab-3", running=False)
            own_chat = mac.wait("clear", tabId="tab-1")["chat_id"]
            with Pause(reopen, any_call) as binding:
                mac.send({**bind, "tabId": "tab-3", "chatId": own_chat})
                assert binding.paused.wait(60), "the replay never came to bind the idle tab"
                own_end.set()
                threads["own"].join(60)  # the run told its watchers of its end
                answered.release()
                told(4)
                ended = [peer.of_kind("task_done", tabId="tab-3", viewer=True) for peer in peers]
                assert ended == [[], []]
            for peer in peers:
                events = peer.wait("task_events", tabId="tab-3")["events"]
                assert "result" in [event["type"] for event in events]
        finally:
            end.set()
            own_end.set()
            answered.release(4)
        for run in runs:
            run.result(60)

    def test_a_row_of_its_own_run_leaves_a_tab_being_given_a_chat_no_viewer_of_it(
        self, daemon: Daemon,
    ) -> None:
        """The row a tab's own run allocates makes the tab no viewer of the chat it is being given.

        Until the replay's commit the tab is subscribed to the replayed
        chat's run headless.  The row its own run allocated in between
        subscribed it as a viewer, and it was one of both runs: what
        the other chat's run said and sent by name went to the page and
        to the stream for a tab that still showed its own chat.  Its
        own run is still sent for it, and the commit's transcript
        brings what the other said.  A second replay of the tab ends
        the first one's subscription in its cleanup; until then the
        tab is no viewer of the first one's run either (tried with a
        ``talk`` and an ``askUserDone``, which are sent without the
        state lock the second replay holds there).
        """
        peers = mac, here = daemon.stream("mac"), daemon.page()
        printer, server = daemon.server._printer, daemon.server._agent_server
        setup = Pause(server._on_run_task_id_allocated.__code__, any_call)
        binding = Pause(server._publish_replay_reopen.__code__, any_call)
        cleanup = type(printer).cleanup_tab.__code__
        started, say, end = threading.Semaphore(0), threading.Semaphore(0), threading.Event()

        def own() -> None:
            started.release()
            assert end.wait(60)

        def other() -> None:
            started.release()
            for kind in ("text_delta", "talk"):
                assert say.acquire(timeout=60)
                printer.broadcast({"type": kind, "text": "of tab-2"})
                printer.broadcast_transient({"type": "askUserDone"})  # tab-2's is sent last
            assert end.wait(60)

        def told(answers: int) -> list[list[str]]:
            """What each peer was sent of the other run for tab-1, as of its answer *answers*."""
            say.release()
            wait_value(
                lambda: all(len(p.of_kind("askUserDone", tabId="tab-2")) == answers for p in peers),
                what="the other run's answer",
            )
            return [
                [frame["type"] for frame in list(peer.frames) if frame.get("tabId") == "tab-1"
                 and frame["type"] in ("text_delta", "talk", "askUserDone")]
                for peer in peers
            ]

        runs = [daemon.task(mac, "tab-2", other)]
        try:
            assert started.acquire(timeout=60)
            bind = {"type": "resumeSession", "tabId": "tab-1"}
            chat = mac.wait("clear", tabId="tab-2")["chat_id"]
            with Pauses(setup, binding):
                runs.append(daemon.task(mac, "tab-1", own))
                assert setup.paused.wait(60), "the run never came to allocate its row"
                mac.send({**bind, "chatId": chat})
                assert binding.paused.wait(60), "the replay never came to bind the tab"
                setup.release()
                assert started.acquire(timeout=60)  # the tab's own run has its row
                assert told(1) == [[], []]
                for peer in peers:
                    peer.wait("tool_call", tabId="tab-1")  # its own run's
                own_chat = mac.wait("clear", tabId="tab-1")["chat_id"]
                with printer._model_pick_lock:  # the first lock a cleanup takes
                    here.send({**bind, "chatId": own_chat})  # a connection's commands take turns
                    wait_value(partial(running, cleanup), what="the second replay's cleanup")
                    assert told(2) == [[], []]
                mac.wait("task_events", tabId="tab-1")  # the second replay's: the first ends last
            wait_value(
                lambda: all(
                    "of tab-2" in json.dumps(p.of_kind("task_events", tabId="tab-1")) for p in peers
                ),
                what="the transcript of the chat the tab was given",
            )
        finally:
            end.set()
            say.release(2)
        for run in runs:
            run.result(60)

    def test_a_closed_tab_is_subscribed_to_its_run_s_row_for_its_clients_only(
        self, daemon: Daemon,
    ) -> None:
        """A row allocated for a tab closed here subscribes it only while a client addresses it.

        A busy tab closed here keeps its task's subscription for the
        clients that addressed it and loses it with the last of them.
        The row the run allocated after that subscribed the tab again,
        headless, to the task's end: a copy of every event, for nobody.
        """
        here, printer = daemon.page(), daemon.server._printer
        allocated = daemon.server._agent_server._on_run_task_id_allocated.__code__
        started, end = threading.Semaphore(0), threading.Event()

        def work() -> None:
            started.release()
            assert end.wait(60)

        runs = []
        try:
            for name, tab, stays in (("mac", "tab-1", True), ("pc", "tab-2", False)):
                stream = daemon.stream(name)
                with Pause(allocated, any_call) as setup:
                    runs.append(daemon.task(stream, tab, work))
                    assert setup.paused.wait(60), "the run never came to allocate its row"
                    here.send({"type": "closeTab", "tabId": tab})
                    here.send({"type": "getInputHistory"})  # answered once the close is over
                    wait_value(
                        lambda: len(here.of_kind("inputHistory")) == len(runs), what="the close",
                    )
                    if not stays:
                        watchers = daemon._watchers()
                        stream.close()
                        wait_value(
                            lambda: daemon._watchers() < watchers,
                            what="the stream's end to be seen",
                        )
                assert started.acquire(timeout=60)  # the task runs: its row is allocated
            (task,) = printer.tasks_for_tab("tab-1")
            assert printer.viewer_tab_ids(task) == [], "a tab closed here is no viewer"
            assert printer.tasks_for_tab("tab-2") == []
        finally:
            end.set()
        for run in runs:
            run.result(60)

    @pytest.mark.parametrize(
        "tab",
        [
            "closed here", "open", "given another chat", "without a run",
            "pinned to a sibling's run", "a sub-agent's own", "lost to a run started in it",
            "lost to a run yet to announce itself", "lost to a run that named it again",
            "lost to a run that got it a row", "lost to a run its script was moving",
            "lost to a run that got it a row its script was moving",
            "lost to a run at work before its commit",
            "lost to a tab opened on a row it was refused",
            "lost to a tab opened as its close ended",
            "lost to a bound tab opened as its close ended",
            "lost to a bound tab opened inside its close's cleanup",
            "closed at its commit", "closed and opened again at its commit",
            "closed at work at its commit", "closed at work and opened again at its commit",
        ],
    )
    def test_a_replay_that_does_not_commit_leaves_its_tab_as_its_owner_has_it(
        self, daemon: Daemon, tab: str,
    ) -> None:
        """A replay that fails or stands down before its commit has changed nothing of its tab.

        The tab follows what it followed and is sent nothing of the
        replayed chat's run: a tab closed here follows its run for its
        stream, an open one on every surface, also when the replay was
        giving it another chat's run; a tab that shows no run follows
        none, one pinned to the run a sibling tab started in its chat
        follows that run, not its own, and the tab a sub-agent was
        dispatched in stays its dispatcher's alone.

        The commit stands down for whoever published the tab after the
        replay did, and the tab is theirs.  A run started in it: the
        commit can come before the run announces itself, after it named
        its tab again, after it got the tab the row a full registry had
        refused the replay, while the row names its script's chat and
        the run is not on it yet, or while the run is at work.  A page
        that opened the tab, on the row the replay was refused or again
        while its close was to drop its state: the run started in it
        afterwards is sent its own output alone, also where a replay
        that did commit had bound the tab to the replayed chat before
        the close.

        Each of these was once a tab left subscribed to the replayed
        chat's run, by an attach that subscribed it ahead of the commit.

        The commit stands down as well for a close that drops the tab's
        row inside it, as it asks the registry about its publication.
        The closed tab is not bound to the replayed chat nor sent its
        run, neither is the empty tab a page opens again before the
        close's cleanup, and a tab closed at work, which its run had
        published anew, follows that run for its stream.  These were
        once bound by a commit that asked in two steps, for the row and
        then for a newer publication of it, the removal in between.

        An open gives the tab a row that names no chat, and takes over
        nothing of the closed tab: its view, its subscriptions and its
        state are dropped as the tab is opened, or when the run it was
        closed at ends.  The close's cleanup, which once stood down for
        that row and left them all, comes last here, in whole or its
        last step alone, after a run was admitted in the tab opened
        again: that run is none of the closed tab's, and is left to
        name its tab, with the view it has of it.  The empty tab was
        once sent the run of the chat the closed one showed, and the
        tab a run was closed at stayed a viewer of it.

        Only a history that cannot be read, or a registry that cannot
        be written, fails a replay there by itself: the first's error
        is raised where the commit starts instead (``fail_once``).
        """
        peers = mac, here, _ = daemon.stream("mac"), daemon.page(), daemon.cli()
        printer, server = daemon.server._printer, daemon.server._agent_server
        reopen, commit = (
            server._publish_replay_reopen.__code__, server._commit_replay_publication.__code__,
        )
        started, say, failed = threading.Semaphore(0), threading.Event(), threading.Event()

        def work(text: str) -> None:
            started.release()
            assert say.wait(60)
            printer.broadcast({"type": "text_delta", "text": text})

        sibling, child = tab == "pinned to a sibling's run", tab == "a sub-agent's own"
        lost, full = tab.startswith("lost to"), " a row" in tab
        working, opened = tab.endswith("before its commit"), " opened " in tab
        bound = " bound " in tab  # by a replay that committed, before the one that does not
        inside = " inside " in tab  # the close's cleanup is held at its last step, not its first
        closed, busy = tab.endswith("at its commit"), tab.startswith("closed at work")
        # A ``{task_id}`` in a prompt is filled in by the run, which names its tab by the result;
        # the script of ``/moved`` puts the run on the replayed chat.
        named, moving = tab == "lost to a run that named it again", tab.endswith("was moving")
        unannounced = not moving and (full or tab == "lost to a run yet to announce itself")
        prompt = "/work {} {{task_id}}" if named else "/moved {}" if moving else "/work {}"
        tabs = {"given another chat": ["tab-1", "tab-2"], "without a run": ["tab-2"]}.get(
            tab, ["tab-2"] if sibling or child or lost or closed else ["tab-1"],
        )
        runs = [daemon.task(mac, name, partial(work, f"of {name}")) for name in tabs]
        try:
            for _ in runs:
                assert started.acquire(timeout=60)
            replay = {
                "type": "resumeSession", "tabId": "tab-1",
                "chatId": mac.wait("clear", tabId=tabs[-1])["chat_id"],
            }
            if child:  # what ``run_agent`` does for tab-2's task, in a tab no page shows
                tabs.append("tab-1")
                runs.append(daemon.task(
                    daemon.cli(), "tab-1", partial(work, "of tab-1"), type="run",
                    parentTaskId=printer.tasks_for_tab("tab-2")[0], parentTabId="tab-2",
                ))
                assert started.acquire(timeout=60)
            if sibling or bound:  # tab-2's chat, shown in tab-1
                (task,) = printer.tasks_for_tab("tab-2")
                mac.send({**replay, "replayId": "shown"})
                mac.wait("replayDone", replayId="shown")
                if sibling:  # tab-1 runs there too: pinned to tab-2's run
                    tabs.append("tab-1")
                    runs.append(daemon.task(mac, "tab-1", partial(work, "of tab-1")))
                    assert started.acquire(timeout=60)
                    mac.send({**replay, "replayId": "pinned", "taskId": task})
                    mac.wait("replayDone", replayId="pinned")
            if tab == "closed here":
                (task,) = printer.tasks_for_tab("tab-1")
                here.send({"type": "closeTab", "tabId": "tab-1"})
                wait_value(
                    lambda: not printer.viewer_tab_ids(task), what="the close to end the view",
                )
            if full:  # no row is left for tab-1: the replay publishes none
                for i in range(_MAX_TABS - 1):
                    server.tab_registry.update_tab(f"full-{i}", create=True)
            hold = (
                Pause(commit, any_call) if lost or closed
                else Pause(reopen, partial(fail_once, failed))
            )
            # A run started here is held once the registry has its row, unannounced still.
            row = Pause(
                server._publish_tabs_state.__code__, partial(called_in, server._cmd_run.__code__),
            )
            move = Pause(server._put_run_on_chat.__code__, any_call)
            # One started in a tab opened again is held as it is admitted, its tab not named yet.
            admit = Pause(
                server._apply_project_defaults.__code__,
                partial(called_in, server._cmd_run.__code__),
            )
            # A close of tab-1 is held once the registry has dropped its row, or past its claim
            # of what the tab had, before it drops the view and the subscriptions.
            cleanup = server._finish_tab_teardown if inside else server._drop_tab_state
            drop = Pause(cleanup.__code__, partial(for_tab, "tab-1"))
            # One that lands inside the commit is held before that too, and the commit as it
            # asks the registry about its publication.
            removal = Pause(server.tab_registry.close_tab.__code__, partial(for_tab, "tab-1"))
            asks = Pause(locked_call.__code__, partial(asking_about, commit, "publication"))
            gates = [hold, removal, asks, drop] if closed else [hold, row, move, drop]
            with Pauses(*gates, *[admit] * bound):
                mac.send({**replay, "replayId": "r"})
                if closed:  # the close, past its lock section, drops the row inside the commit
                    assert hold.paused.wait(60), "the replay never came to its commit"
                    if busy:  # the tab is its run's by now, which published it anew
                        tabs.append("tab-1")
                        runs.append(daemon.task(here, "tab-1", partial(work, "of tab-1")))
                        assert started.acquire(timeout=60)
                    daemon.page().send({"type": "closeTab", "tabId": "tab-1"})
                    assert removal.paused.wait(60), "the close never came to the tab's row"
                    hold.release()
                    assert asks.paused.wait(60), "the commit never asked for its publication"
                    removal.release()
                    assert drop.paused.wait(60), "the close never came to the tab's state"
                    asks.release()
                    mac.wait("replayDone", replayId="r")
                    if opened:  # before the close's cleanup, which drops what the tab had
                        here.send({"type": "openTab", "tabId": "tab-1"})
                        wait_value(lambda: server.tab_registry.has_tab("tab-1"), what="the open")
                    (shown,) = printer.tasks_for_tab("tab-2")
                    view, _ = locked_call(server._state_lock, server._tab_view_locked, "tab-1")
                    assert view != replay["chatId"], "the commit bound a tab it did not own"
                    assert shown not in printer.tasks_for_tab("tab-1")
                    if busy:  # its close over, the tab follows its run for its stream
                        (task,) = printer.tasks_for_tab("tab-1")
                        drop.release()
                        wait_value(lambda: not printer.viewer_tab_ids(task), what="the close")
                    say.set()  # the close of a tab without a run has its cleanup to come
                    mac.wait("text_delta", tabId="tab-2", text="of tab-2")
                elif lost:  # the run publishes the tab anew: the replay's commit stands down
                    assert hold.paused.wait(60), "the replay never came to its commit"
                    if full:  # a row is free again, which the run takes for tab-1
                        assert not server.tab_registry.has_tab("tab-1")
                        server.tab_registry.close_tab("full-0")
                    if opened:  # an open commits nothing, and the run comes after the commit
                        closer = daemon.page()
                        if not full:  # the open is after the close, whose cleanup is yet to come
                            closer.send({"type": "closeTab", "tabId": "tab-1"})
                            assert drop.paused.wait(60), "the close never came to the tab's state"
                        here.send({"type": "openTab", "tabId": "tab-1"})
                        wait_value(lambda: server.tab_registry.has_tab("tab-1"), what="the open")
                        if not bound:
                            drop.release()
                        hold.release()
                        mac.wait("replayDone", replayId="r")
                    tabs.append("tab-1")
                    daemon.command("moved", chat_id=replay["chatId"])
                    runs.append(daemon.task(here, "tab-1", partial(work, "of tab-1"), prompt))
                    if bound:  # the close's cleanup, held so far, comes before the run's row
                        assert admit.paused.wait(60), "the run was never admitted"
                        drop.release()
                        wait_value(
                            lambda: not running(cleanup.__code__), what="the close's cleanup",
                        )
                        admit.release()
                    assert row.paused.wait(60), "the run never published its tab"
                    if unannounced:
                        hold.release()
                        mac.wait("replayDone", replayId="r")
                    row.release()
                    publication = wait_value(
                        lambda: getattr(agent_state.find_by_tab("tab-1"), "publication", None),
                        what="the run's publication",
                    )
                    if bound:  # the close's cleanup left the run the view it has of its tab
                        chat = getattr(agent_state.find_by_tab("tab-1"), "chat_id", None)
                        seen = locked_call(server._state_lock, server._tab_view_locked, "tab-1")
                        assert seen == (chat, ""), "the close's cleanup took the run's view"
                    if named:
                        wait_value(
                            lambda: server.tab_registry.republished_since("tab-1", publication),
                            what="the run to name its tab again",
                        )
                    if moving:  # the row names the script's chat, which the run is not on yet
                        assert move.paused.wait(60), "the run never came to its script's chat"
                        hold.release()
                        mac.wait("replayDone", replayId="r")
                    if working:  # tab-1 has its run's row: the replayed chat's run speaks
                        assert started.acquire(timeout=60)
                        started.release()
                        say.set()
                        mac.wait("text_delta", tabId="tab-2", text="of tab-2")
                else:
                    assert mac.wait("replayDone", replayId="r")["error"] == "OperationalError"
            if lost:
                mac.wait("replayDone", replayId="r")
                assert started.acquire(timeout=60)
        finally:
            say.set()
        for run in runs:
            run.result(60)
        for peer in peers:
            for name in tabs:
                peer.wait("status", tabId=name, running=False)  # sent after the run's events
        told = [[f["text"] for f in peer.of_kind("text_delta", tabId="tab-1")] for peer in peers]
        assert told == {
            "closed here": [["of tab-1"], [], ["of tab-1"]],  # the stream and the local peer
            "open": [["of tab-1"]] * 3,
            "given another chat": [["of tab-1"]] * 3,
            "without a run": [[]] * 3,
            "pinned to a sibling's run": [["of tab-2"]] * 3,
            "a sub-agent's own": [["of tab-1"], [], ["of tab-1"]],  # as it was: no page's
            "lost to a run started in it": [["of tab-1"]] * 3,
            "lost to a run yet to announce itself": [["of tab-1"]] * 3,
            "lost to a run that named it again": [["of tab-1"]] * 3,
            "lost to a run that got it a row": [["of tab-1"]] * 3,
            "lost to a run its script was moving": [["of tab-1"]] * 3,
            "lost to a run that got it a row its script was moving": [["of tab-1"]] * 3,
            "lost to a run at work before its commit": [["of tab-1"]] * 3,
            "lost to a tab opened on a row it was refused": [["of tab-1"]] * 3,
            "lost to a tab opened as its close ended": [["of tab-1"]] * 3,
            "lost to a bound tab opened as its close ended": [["of tab-1"]] * 3,
            "lost to a bound tab opened inside its close's cleanup": [["of tab-1"]] * 3,
            "closed at its commit": [[]] * 3,
            "closed and opened again at its commit": [[]] * 3,
            "closed at work at its commit": [["of tab-1"], [], ["of tab-1"]],  # as closed here
            "closed at work and opened again at its commit": [["of tab-1"], [], ["of tab-1"]],
        }[tab]
        if closed and opened:  # the empty tab has nothing of the closed one, its run over
            wait_value(lambda: agent_state.find_by_tab("tab-1") is None, what="the closed state")
            assert locked_call(server._state_lock, server._tab_view_locked, "tab-1") == ("", "")

    @pytest.mark.parametrize("run", ["over", "published, yet to be announced"])
    def test_a_tab_opened_again_as_another_takes_its_chat_follows_that_chat_no_more(
        self, daemon: Daemon, run: str,
    ) -> None:
        """A tab that lost its chat to another tab and is opened again has nothing of that chat.

        A chat is shown in one tab: opened in a second, it leaves the
        first, whose row goes at once and whose state, view and
        subscriptions go afterwards, as at a close.  No close marked
        that state, though, and a page that opens the tab again in
        between lists it with no chat.  The cleanup once took the state
        for that of a run admitted in the tab opened again and stood
        down: the empty tab stayed bound to the chat it had lost, and
        was sent the next run of it.  So it did for a run of the tab
        that the registry had listed and nobody had announced: its
        state learnt of the row at the announcement only.
        """
        mac, here, cli = daemon.stream("mac"), daemon.page(), daemon.cli()
        taker = daemon.page()  # a connection's commands wait for one another
        printer, server = daemon.server._printer, daemon.server._agent_server

        def say(*texts: str) -> None:
            for text in texts:
                printer.broadcast({"type": "text_delta", "text": text})

        def at_rest() -> bool:
            state = agent_state.find_by_tab("tab-1")
            return state is not None and not state.busy()

        daemon.task(mac, "tab-1", lambda: None).result(60)  # leaves tab-1 a state of its own
        mac.wait("task_done", tabId="tab-1")
        wait_value(at_rest, what="the run to be over")
        chat = mac.wait("clear", tabId="tab-1")["chat_id"]
        # A second run of tab-1 is held once the registry has its row, unannounced still.
        row = Pause(
            server._publish_tabs_state.__code__, partial(called_in, server._cmd_run.__code__),
        )
        drop = Pause(server._drop_tab_state.__code__, partial(for_tab, "tab-1"))
        runs = []
        with Pauses(drop, *[row] * (run != "over")):
            if run != "over":
                runs.append(daemon.task(mac, "tab-1", partial(say, "of tab-1")))
                assert row.paused.wait(60), "the run never published its tab"
            taker.send(
                {"type": "resumeSession", "chatId": chat, "tabId": "tab-3", "replayId": "taken"},
            )
            assert drop.paused.wait(60), "tab-1 never lost its chat"
            here.send({"type": "openTab", "tabId": "tab-1"})
            here.send({"type": "getInputHistory"})
            here.wait("inputHistory")  # answered once the open is over
            assert server.tab_registry.has_tab("tab-1")
            drop.release()
            taker.wait("replayDone", replayId="taken")  # tab-1's cleanup is over, its run held
        for task in runs:
            task.result(60)
        wait_value(lambda: not running(server._run_task.__code__), what="tab-1's run to be over")
        daemon.task(mac, "tab-3", partial(say, "of tab-3", "twice")).result(60)  # the chat's next
        for peer in (mac, here, cli):
            peer.wait("text_delta", tabId="tab-3", text="twice")  # sent after the run's first
            told = {frame["text"] for frame in peer.of_kind("text_delta", tabId="tab-1")}
            assert told <= ({"of tab-1"} if runs else set())
        assert agent_state.find_by_tab("tab-1") is None
        assert locked_call(server._state_lock, server._tab_view_locked, "tab-1") == ("", "")

    @pytest.mark.parametrize("replayed", ["before the open", "inside the open"])
    def test_an_open_takes_from_its_tab_what_a_replay_gave_it_before_and_nothing_since(
        self, daemon: Daemon, replayed: str,
    ) -> None:
        """What an open drops of its tab is what the tab had before the open, nothing newer.

        A replay that a full registry gives no row binds its tab all the
        same, and the row an open lists then names no chat: the tab was
        shown blank and sent the replayed chat's run.  An open lists its
        tab and then drops what the tab had.  In between the tab can be
        closed again and given a chat by such a replay: the open's
        cleanup, which read the registry's clock as it ran, took that
        replay for something older than itself and unbound the tab.
        """
        peers = mac, here, _ = daemon.stream("mac"), daemon.page(), daemon.cli()
        printer, server = daemon.server._printer, daemon.server._agent_server
        registry = server.tab_registry
        started, say = threading.Event(), threading.Event()

        def work() -> None:
            started.set()
            assert say.wait(60)
            printer.broadcast({"type": "text_delta", "text": "of tab-2"})

        def replay(chat: str) -> None:
            for i in range(_MAX_TABS - 1):  # no row is left for tab-1
                registry.update_tab(f"full-{i}", create=True)
            mac.send({"type": "resumeSession", "tabId": "tab-1", "replayId": "r", "chatId": chat})
            mac.wait("replayDone", replayId="r")

        run = daemon.task(mac, "tab-2", work)
        try:
            assert started.wait(60)
            chat = mac.wait("clear", tabId="tab-2")["chat_id"]
            # The open is held once the registry lists its tab, before it writes its file.
            listed = Pause(
                registry._persist.__code__, partial(called_in, server._cmd_open_tab.__code__),
            )
            if replayed == "before the open":
                replay(chat)
                registry.close_tab("full-0")  # a row for tab-1
                here.send({"type": "openTab", "tabId": "tab-1"})
            else:
                with listed:
                    here.send({"type": "openTab", "tabId": "tab-1"})
                    assert listed.paused.wait(60), "the open never listed its tab"
                    closer = daemon.page()
                    closer.send({"type": "closeTab", "tabId": "tab-1"})
                    closer.send({"type": "getInputHistory"})
                    closer.wait("inputHistory")  # answered once the close is over
                    replay(chat)
            here.send({"type": "getInputHistory"})
            here.wait("inputHistory")  # answered once the open is over
        finally:
            say.set()
        run.result(60)
        kept = ["of tab-2"] if replayed == "inside the open" else []
        for peer in peers:
            peer.wait("status", tabId="tab-2", running=False)  # sent after the run's events
            assert [f["text"] for f in peer.of_kind("text_delta", tabId="tab-1")] == kept

    def test_a_redirect_is_served_only_for_a_port_this_daemon_named(
        self, daemon: Daemon, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The GET the other daemon forwards is made on this machine's loopback, within bounds."""
        listener = RedirectListener()
        daemon.after_stop.append(listener.stop)  # whatever fails before the stop below
        port = listener.server_port
        mac, other = daemon.stream("mac"), daemon.stream("mac")
        url = page_url("oauth", port)

        def get(peer: Peer, port: Any, target: Any) -> tuple[int, str, bytes]:
            request_id = uuid.uuid4().hex
            peer.send({
                "type": "userBrowserLoopback", "requestId": request_id,
                "port": port, "target": target,
            })
            reply = peer.wait("userBrowserLoopbackReply", requestId=request_id)
            return reply["status"], reply["contentType"], base64.b64decode(reply["body"])

        try:
            assert get(mac, port, "/callback?code=early")[0] == 403, "nothing asked yet"
            done = daemon.task(mac, "tab-1", partial(open_for_user, url))
            answer_open(mac, url, DEFAULT_BROWSER)
            assert done.result(60) == DEFAULT_BROWSER

            target = "/callback?code=c0de&state=s"
            assert get(mac, port, target) == (200, "text/html", b"<p>Signed in.</p>")
            path, headers = listener.requests[-1]
            assert path == target and headers[user_browser.LOOP_GUARD_HEADER] == "1"

            assert get(other, port, target)[0] == 403, "another connection was not asked"
            assert get(mac, port + 1, target)[0] == 403
            assert get(mac, str(port), target)[0] == 403
            assert get(mac, port, "http://127.0.0.1:1/")[0] == 400
            assert get(mac, port, "/caf\u00e9")[0] == 400
            assert get(mac, port, 7)[0] == 400
            assert get(mac, port, "/" + "a" * user_browser.LOOPBACK_TARGET_CHARS)[0] == 400
            assert len(listener.requests) == 1

            listener.status, listener.content_type = 404, None
            listener.body = b"x" * (user_browser.LOOPBACK_BODY_BYTES + 10)
            status, content_type, body = get(mac, port, "/other")
            assert (status, content_type) == (404, "text/plain; charset=utf-8")
            assert body == b"x" * user_browser.LOOPBACK_BODY_BYTES
        finally:
            listener.stop()
        assert get(mac, port, "/callback")[0] == 502, "the sign-in is not waiting any more"

        # The leave to forward ends by itself: it began before the first
        # GET, which does not prolong it; once its time is up a GET is refused.
        brief = RedirectListener()
        try:
            url = page_url("brief", brief.server_port)
            done = daemon.task(mac, "tab-1", partial(open_for_user, url))
            answer_open(mac, url, DEFAULT_BROWSER)
            assert done.result(60) == DEFAULT_BROWSER
            relay = daemon.server.user_browser
            (ports,) = [w.ports for w in relay._watchers.values() if brief.server_port in w.ports]
            ends_at = ports[brief.server_port]
            assert get(mac, brief.server_port, "/callback")[0] == 200
            assert ports[brief.server_port] == ends_at, "a GET does not prolong the leave"
            with relay._lock:
                ports[brief.server_port] = time.monotonic()  # its time is up
            assert get(mac, brief.server_port, "/callback")[0] == 403
        finally:
            brief.stop()

    def test_forwarded_gets_are_bounded_in_number_and_in_time(
        self, daemon: Daemon, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A few at a time for a connection; a listener that answers a byte at a time is cut off."""
        # Each one stopped whatever fails before the try, the next one's start included.
        listener = RedirectListener()
        daemon.after_stop.append(listener.stop)
        trickle = TrickleListener()
        daemon.after_stop.append(trickle.stop)
        port = listener.server_port
        mac = daemon.stream("mac")
        for name, redirect_port in (("held", port), ("trickle", trickle.port)):
            url = page_url(name, redirect_port)
            done = daemon.task(mac, "tab-1", partial(open_for_user, url))
            answer_open(mac, url, DEFAULT_BROWSER)
            assert done.result(60) == DEFAULT_BROWSER

        def ask(peer: Peer, port: int, target: str) -> str:
            """Forward a GET as the other daemon does; return the request's id."""
            request_id = uuid.uuid4().hex
            peer.send({
                "type": "userBrowserLoopback", "requestId": request_id,
                "port": port, "target": target,
            })
            return request_id

        def status(peer: Peer, request_id: str) -> int:
            reply = peer.wait("userBrowserLoopbackReply", requestId=request_id)
            return int(reply["status"])

        try:
            listener.proceed.clear()
            held = [ask(mac, port, f"/held?n={n}") for n in range(user_browser.LOOPBACK_GETS)]
            wait_value(lambda: len(listener.requests) == len(held), what="the GETs at the listener")
            assert status(mac, ask(mac, port, "/one-too-many")) == 503
            listener.proceed.set()
            assert [status(mac, request_id) for request_id in held] == [200] * len(held)
            assert status(mac, ask(mac, port, "/after")) == 200, "a GET that ended makes room"
            assert len(listener.requests) == len(held) + 1

            # The listener has its time in all, however often it sends a byte.
            monkeypatch.setattr(user_browser, "LOOPBACK_GET_SECS", 0.5)
            started = time.monotonic()
            assert status(mac, ask(mac, trickle.port, "/callback")) == 502
            assert time.monotonic() - started < 20

            # A GET still being made when its connection closes ends as
            # any other; the leave to forward went with the connection.
            monkeypatch.setattr(user_browser, "LOOPBACK_GET_SECS", 10.0)
            listener.proceed.clear()
            ask(mac, port, "/orphan")
            wait_value(
                lambda: listener.requests[-1][0] == "/orphan", what="the GET at the listener"
            )
            mac.close()
            watchers = daemon.server.user_browser._watchers
            wait_value(lambda: not watchers, what="the daemon to forget the stream")
            listener.proceed.set()
            wait_value(lambda: "/orphan" in listener.answered, what="the listener's answer")
            again = daemon.stream("mac")
            assert status(again, ask(again, port, "/callback")) == 403
        finally:
            listener.stop()
            trickle.stop()


class StandInSocket(Frames):
    """One socket a daemon dialled to the stand-in: its finish (*auth*) and what followed."""

    def __init__(self, ws: Any, auth: dict[str, Any], channel: machine_channel.Channel) -> None:
        super().__init__()
        self.ws = ws
        self.auth = auth
        self.channel = channel


class StandIn(LoopThread):
    """A daemon stand-in that plays R: a real TLS WebSocket server, registered as machine ``box``.

    It admits every link that dials it, as a daemon does a registered
    machine's (the handshake of ``machine_channel``, signed with a key
    of its own, every later frame sealed), and keeps what each socket
    sends; the test scripts what it sends back.  A ``ping`` alone it
    answers itself, as a daemon does: the daemon under test pings a
    machine its registry gained, over the cached link a test's own
    request takes, and holds that link until the ``pong``.
    """

    def __init__(self, tmp: Path, within: LoopThread | None = None) -> None:
        tmp.mkdir()
        self.sockets: list[StandInSocket] = []
        self._key = pqc.new_sign_key()
        super().__init__("test-stand-in", within)
        # Undone as the daemon's set-up is (:class:`Daemon`), a failed start included.
        self._undo = contextlib.ExitStack()
        try:
            self._start(tmp)
        except BaseException:
            self.stop()
            raise

    def _start(self, tmp: Path) -> None:
        serving = fake_daemon(tmp, self._serve, answer_auth=False)
        endpoint_file = self.call(serving.__aenter__())
        self._undo.callback(self._leave, serving)
        endpoint = local_endpoint.read_endpoint(endpoint_file)
        assert endpoint is not None
        self.machine = mach.Machine(
            name="box", url=f"https://127.0.0.1:{urlsplit(endpoint.url).port}",
            key=machine_channel.encoded(self._key.public),
        )
        cert = self.machine.cert_file()
        cert.parent.mkdir(parents=True, exist_ok=True)
        _keep_files(self.restore, cert)
        shutil.copy(tmp / "ca.pem", cert)
        _keep_files(self.restore, *_registry_files())
        mach.save_machines([self.machine])
        self._undo.callback(mach.close_links)

    def _leave(self, serving: Any) -> None:
        self.call(serving.__aexit__(None, None, None))

    async def _serve(self, ws: Any) -> None:
        hello = machine_channel.Hello.parse(json.loads(await ws.recv())["machine"])
        answer, session = machine_channel.answer(hello, self._key)
        await ws.send(json.dumps(answer))
        channel = session.channel(client=False)
        auth = json.loads(channel.open(await ws.recv()))  # the finish: what the socket is for
        channel.limit = machine_channel.MESSAGE_MAX_BYTES
        await ws.send(channel.seal(json.dumps(link_stand_in.AUTH_OK)))
        dialled = StandInSocket(ws, auth, channel)
        self.sockets.append(dialled)
        try:
            async for raw in ws:
                frame = json.loads(channel.open(raw))
                dialled.frames.append(frame)
                if frame.get("type") == "ping":
                    await self._send(dialled, {"type": "pong"})
        except ConnectionClosed:
            pass

    def tab_stream(self) -> StandInSocket | None:
        """Return the socket the bound tab's commands arrive on (``None`` before the first)."""
        return next((s for s in list(self.sockets) if s.of_kind("submit")), None)

    async def _send(self, dialled: StandInSocket, frame: dict[str, Any]) -> None:
        """Seal *frame* and write it in one step of the loop: frames open in the order sealed."""
        await dialled.ws.send(dialled.channel.seal(json.dumps(frame)))

    def send(self, dialled: StandInSocket, frame: dict[str, Any]) -> None:
        """Send *frame* to the daemon at the other end of *dialled*."""
        self.call(self._send(dialled, frame))

    def open(self, dialled: StandInSocket, url: Any, **asker: Any) -> tuple[str, int]:
        """Ask the daemon to open *url*; return the surface and Chrome tab it answers.

        *asker* is whose task asks, as a daemon names it (``user``); an older daemon names nobody.
        """
        request_id = uuid.uuid4().hex
        ask = {"type": "userBrowserOpen", "requestId": request_id, "url": url, **asker}
        self.send(dialled, ask)
        answer = dialled.wait("userBrowserOpened", requestId=request_id)
        return answer["surface"], answer["chromeTab"]

    def chrome(
        self, dialled: StandInSocket, action: str, args: dict[str, Any], timeout: Any = 5.0,
        **asker: Any,
    ) -> tuple[dict[str, Any], int]:
        """Ask for a Chrome call; return the answer's payload and the number of its pieces."""
        request_id = uuid.uuid4().hex
        self.send(dialled, {
            "type": "userChromeCall", "requestId": request_id,
            "action": action, "args": args, "timeout": timeout, **asker,
        })
        dialled.wait("userChromeResult", requestId=request_id, more=False)
        pieces = dialled.of_kind("userChromeResult", requestId=request_id)
        assert [p["more"] for p in pieces] == [True] * (len(pieces) - 1) + [False]
        return json.loads("".join(p["data"] for p in pieces)), len(pieces)

    def drop(self, dialled: StandInSocket) -> None:
        """Close *dialled*, as a daemon that went away."""
        self.call(dialled.ws.close())

    def stop(self) -> None:
        """Forget the machine and stop serving; again after a stop that failed, as the daemon's."""
        try:
            self._undo.close()
        finally:
            super().stop()


@pytest.fixture
def box(daemon: Daemon, tmp_path: Path) -> StandIn:
    """The stand-in for a registered machine's daemon; stopped after this process's daemon.

    It runs within *daemon*: the state it changed goes back with what the daemon changed.
    """
    stand_in = StandIn(tmp_path / "box", daemon)
    daemon.after_stop.append(stand_in.stop)
    return stand_in


def recorded(hosts: list[Any], frame_locals: dict[str, Any]) -> bool:
    """Note the ``StreamHost`` serving the call and let it go on: a *matching* of ``Pause``."""
    hosts.append(frame_locals["self"])
    return False


def closing(hosts: list[Any], closed: threading.Event, frame_locals: dict[str, Any]) -> bool:
    """Note the close of the first host in *hosts* only: a *matching* of ``Pause``."""
    if frame_locals["self"] is hosts[0]:
        closed.set()
    return False


def bind(daemon: Daemon, box: StandIn, page: Peer) -> StandInSocket:
    """Have *page* submit a task on a tab bound to the machine; return the tab's stream there."""
    page.send({
        "type": "submit", "prompt": "sign me in", "model": "", "attachments": [],
        "workDir": str(daemon.work_dir), "tabId": "tab-1", "machine": "box",
    })
    stream: StandInSocket = wait_value(box.tab_stream, what="the tab's stream at the machine")
    return stream


def fetch(port: int, target: str, headers: dict[str, str] | None = None) -> Future[Any]:
    """Start the browser's GET of *target* on this machine's loopback *port*.

    Returns:
        The future of ``(status, content type, body)``.
    """
    got: Future[Any] = Future()

    def get() -> None:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            connection.request("GET", target, headers=headers or {})
            response = connection.getresponse()
            got.set_result((response.status, response.getheader("Content-Type"), response.read()))
        except Exception as exc:  # noqa: BLE001 - handed to the test
            got.set_exception(exc)
        finally:
            connection.close()

    threading.Thread(target=get, name="test-browser", daemon=True).start()
    return got


def port_is_free(port: int) -> bool:
    """Whether nothing listens on this machine's loopback *port*."""
    with socket.socket() as probe:
        # Or the closed connections of a listener that ended would count as one.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def chrome_call(action: str, args: dict[str, Any]) -> Any:
    """``my_chrome.call``, with a bridge error returned as its text."""
    try:
        return my_chrome.call(action, args, 5.0)
    except ChromeBridgeError as exc:
        return f"error: {exc}"


class TestUserMachine:
    """L: what the daemon of the machine the user sits at does for the task's daemon."""

    def test_a_stream_announces_this_daemon_and_a_request_socket_does_not(
        self, daemon: Daemon, box: StandIn,
    ) -> None:
        """The capability is in the sealed finish of the stream sockets only."""
        stream = bind(daemon, box, daemon.page())
        assert stream.auth["userBrowser"] == mach.DAEMON_ID and stream.auth["link"] is False
        mach.link_for(box.machine).request({"type": "recordFileUsage"}, "")
        links = wait_value(
            lambda: [s for s in list(box.sockets) if s.auth["link"]], what="the request socket",
        )
        assert "userBrowser" not in links[0].auth

    def test_a_page_is_opened_in_this_machine_s_browser(
        self, daemon: Daemon, box: StandIn, recorder: Path,
    ) -> None:
        """Chrome through the extension, else the default browser; web pages only."""
        page = daemon.page()
        stream = bind(daemon, box, page)
        url = page_url("asked")
        # The task's daemon opens a page once; this one opens whenever it is asked.
        assert [box.open(stream, url), box.open(stream, url)] == [(DEFAULT_BROWSER, 0)] * 2
        for not_a_page in ("file:///etc/hosts", "javascript:alert(1)", "http://[bad", 7):
            assert box.open(stream, not_a_page) == ("", 0)
        assert opened(recorder) == [url, url]

        peer = extension(chrome)
        try:
            assert box.open(stream, page_url("in-chrome")) == (MY_CHROME, 41)
        finally:
            peer.close()
        wait_value(lambda: chrome_bridge.connected_bridge() is None, what="the extension to leave")
        # Every other frame of the machine's still reaches the page.
        box.send(stream, {"type": "notice", "tabId": "tab-1", "text": "from the machine"})
        page.wait("notice", text="from the machine")

        # Watched only from elsewhere (a phone through this daemon's
        # tunnel): its default browser is where nobody looks.
        daemon.viewer()
        page.close()
        wait_value(daemon.server.user_browser.watched_only_from_elsewhere, what="the page to go")
        assert box.open(stream, page_url("phone")) == ("", 0)
        assert opened(recorder) == [url, url]
        # A process without a daemon's object opens what it is asked to.
        daemon.server.user_browser.uninstall()
        orphan = page_url("orphan")
        assert box.open(stream, orphan) == (DEFAULT_BROWSER, 0)
        assert opened(recorder) == [url, url, orphan]
        assert page.relay_frames() == [], "a relay frame never reaches a page"

    def test_a_chrome_call_runs_in_this_machine_s_chrome(
        self, daemon: Daemon, box: StandIn, monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The result goes back in pieces, an error as its text; the setting off refuses."""
        monkeypatch.setattr(user_browser, "RESULT_CHUNK_CHARS", 1000)
        page = daemon.page()
        stream = bind(daemon, box, page)
        seen: list[str] = []

        def recording(cmd: dict[str, Any]) -> Any:
            seen.append(cmd["cmd"])
            return cmd["timeout_ms"] if cmd["cmd"] == "evaluate" else chrome(cmd)

        peer = extension(recording)
        try:
            echo = {"result": {"did": "list_tabs", "args": {"a": 1}}}
            assert box.chrome(stream, "list_tabs", {"a": 1}) == (echo, 1)
            payload, pieces = box.chrome(stream, "close_tab", {"tab_id": 9})
            assert "No tab with id 9" in payload["error"] and pieces == 1
            shot = {"result": "data:image/png;base64," + "A" * 5000}
            assert box.chrome(stream, "screenshot", {"size": 5000}) == (shot, 6)
            # The call's timeout is this machine's to bound.
            assert 100_000 <= box.chrome(stream, "evaluate", {}, 9999)[0]["result"] <= 120_000
            for too_short in (-5, float("nan")):
                assert 0 < box.chrome(stream, "evaluate", {}, too_short)[0]["result"] <= 1000
            # Only what the tool can ask for is run for another daemon.
            asked = len(seen)
            payload, _ = box.chrome(stream, "debugger_attach", {})
            assert "knows no action 'debugger_attach'" in payload["error"] and len(seen) == asked

            # A call that makes no sense is dropped; the stream serves on.
            box.send(stream, {
                "type": "userChromeCall", "requestId": "odd", "action": "list_tabs",
                "args": {}, "timeout": "soon",
            })
            wait_value(lambda: "Serving userChromeCall failed" in caplog.text, what="the drop")
            assert stream.of_kind("userChromeResult", requestId="odd") == []

            asked = len(seen)
            save_config({"remote_password": PASSWORD, "chrome_bridge": False})
            payload, _ = box.chrome(stream, "list_tabs", {})
            assert "switched off" in payload["error"] and len(seen) == asked
        finally:
            peer.close()
        assert page.relay_frames() == []

    def test_the_browser_is_at_the_service_of_this_machine_s_owner_alone(
        self, daemon: Daemon, box: StandIn, recorder: Path,
    ) -> None:
        """A request that names the user of another account opens no page and runs no call."""
        stream = bind(daemon, box, daemon.page())
        seen: list[str] = []

        def recording(cmd: dict[str, Any]) -> Any:
            seen.append(cmd["cmd"])
            return chrome(cmd)

        peer = extension(recording)
        try:
            # Signed in nowhere, this machine has no address to compare with: it serves the
            # machine its user registered, whoever that machine names.
            echo = {"result": {"did": "list_tabs", "args": {}}}
            assert box.chrome(stream, "list_tabs", {}, user="keeper@example.net") == (echo, 1)
            home = require_test_home()
            sign_in(home, email="me@example.org")
            daemon.after_stop.append(partial((home / "relay" / "credentials.json").unlink, True))
            for another in ("keeper@example.net", 7):
                assert box.open(stream, page_url("theirs"), user=another) == ("", 0)
                payload, _ = box.chrome(stream, "list_tabs", {}, user=another)
                assert payload == {"error": user_browser.NOT_THE_OWNERS}
            assert seen == ["list_tabs"] and opened(recorder) == []
            # The owner's other machine names the owner, however it spells the address.
            assert box.open(stream, page_url("mine"), user=" Me@Example.org") == (MY_CHROME, 41)
            assert box.chrome(stream, "list_tabs", {}, user="me@example.org") == (echo, 1)
            # A machine that is signed in nowhere names no address, and an older daemon
            # names nobody: both serve whoever registered them, and are served.
            assert box.chrome(stream, "list_tabs", {}, user="") == (echo, 1)
            assert box.chrome(stream, "list_tabs", {}) == (echo, 1)
        finally:
            peer.close()

    def test_a_stream_serves_a_bounded_number_of_requests(
        self, daemon: Daemon, box: StandIn, monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A request past the bound is dropped; an answer for a stream that ended is not sent."""
        monkeypatch.setattr(user_browser, "HOST_WORKERS", 1)
        stream = bind(daemon, box, daemon.page())
        asked, release = threading.Event(), threading.Event()

        def slow(cmd: dict[str, Any]) -> str:
            asked.set()
            release.wait(60)
            return "late"

        peer = extension(slow)
        call = {"type": "userChromeCall", "action": "list_tabs", "args": {}, "timeout": 30}
        try:
            with caplog.at_level(logging.DEBUG, logger="kiss.server.user_browser"):
                hosts: list[Any] = []
                with Pause(user_browser.StreamHost._chrome_call.__code__, partial(recorded, hosts)):
                    box.send(stream, {**call, "requestId": "first"})
                    assert asked.wait(30)
                box.send(stream, {**call, "requestId": "second"})
                wait_value(lambda: "userChromeCall dropped" in caplog.text, what="the drop")
                closed = threading.Event()  # the close of the host serving the call, no other
                with Pause(user_browser.StreamHost.close.__code__, partial(closing, hosts, closed)):
                    box.drop(stream)
                    assert closed.wait(30), "the daemon never ended the stream's host"
                release.set()  # the call returns to a stream that has ended
                wait_value(lambda: "was not sent" in caplog.text, what="the unsent answer")
        finally:
            release.set()
            peer.close()
        assert stream.of_kind("userChromeResult") == []

    def test_a_loopback_redirect_is_forwarded_to_the_task_s_machine(
        self, daemon: Daemon, box: StandIn, recorder: Path, monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        """This machine listens on the redirect's port and answers what the task's machine does."""
        page = daemon.page()
        stream = bind(daemon, box, page)
        port = find_free_port()
        assert box.open(stream, page_url("oauth", port)) == (DEFAULT_BROWSER, 0)

        def redirect(target: str, **reply: Any) -> tuple[int, str, bytes]:
            """The browser's GET of *target*, which the stand-in answers with *reply* (if any)."""
            got = fetch(port, target)
            forwarded = stream.wait("userBrowserLoopback", target=target)
            assert forwarded["port"] == port
            if reply:
                box.send(stream, {
                    "type": "userBrowserLoopbackReply", "requestId": forwarded["requestId"],
                    **reply,
                })
            answer: tuple[int, str, bytes] = got.result(30)
            return answer

        def body(text: str) -> str:
            return base64.b64encode(text.encode()).decode()

        again = redirect(
            "/callback?error=denied", status=404, contentType="text/plain", body=body("try again"),
        )
        assert again == (404, "text/plain", b"try again")
        with monkeypatch.context() as patch:  # the bound is short for the silent GET alone
            patch.setattr(user_browser, "LOOPBACK_REPLY_SECS", 1.0)
            assert redirect("/callback?silent=1")[0] == 502, "no answer within the bound"
        assert b"did not answer" in redirect("/callback?odd=1", status="x", body="?")[2]
        assert redirect("/callback?odd=2", status=200, contentType="text/html")[0] == 502
        # Nothing that is no HTTP status or header value reaches the browser.
        for index, (status, content_type) in enumerate((
            (99999, "text/html"),
            (float("inf"), "text/html"),
            (200, "text/html\r\nSet-Cookie: a=b"),
        )):
            refused = redirect(
                f"/callback?odd={index + 3}", status=status, contentType=content_type, body="",
            )
            assert refused[:2] == (502, "text/plain; charset=utf-8")
        box.send(stream, {"type": "userBrowserLoopbackReply", "requestId": "nobody-waits"})
        # The GET of a task's daemon on this very machine is not forwarded back to it.
        guarded = fetch(port, "/guarded", {user_browser.LOOP_GUARD_HEADER: "1"}).result(30)
        assert guarded[0] == 502 and stream.of_kind("userBrowserLoopback", target="/guarded") == []
        # A request has its time to arrive in; one that comes after it is not read.
        with monkeypatch.context() as patch:
            patch.setattr(user_browser, "LOOPBACK_REQUEST_SECS", 0.0)
            with socket.create_connection(("127.0.0.1", port), 10) as browser:
                browser.sendall(b"GET /too-late HTTP/1.1\r\nHost: localhost\r\n\r\n")
                with contextlib.suppress(ConnectionResetError):  # closed with the request unread
                    assert browser.recv(4096) == b""
        assert stream.of_kind("userBrowserLoopback", target="/too-late") == []
        # A browser that hung up before its answer came is nothing for
        # the daemon's stderr; the listener serves the next GET.
        with socket.create_connection(("127.0.0.1", port), 10) as browser:
            browser.sendall(b"GET /callback?hung=up HTTP/1.1\r\nHost: localhost\r\n\r\n")
            forwarded = stream.wait("userBrowserLoopback", target="/callback?hung=up")
            browser.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        # Closed with a zero linger: a reset, so writing the answer fails.
        capfd.readouterr()
        box.send(stream, {
            "type": "userBrowserLoopbackReply", "requestId": forwarded["requestId"],
            "status": 404, "contentType": "text/plain", "body": body("try again"),
        })
        assert redirect("/callback?next=1", status=404, contentType="text/plain", body="")[0] == 404
        assert "Exception occurred during processing of request" not in capfd.readouterr().err

        # A sign-in asked for while a GET is on its way keeps the one
        # listener past that GET's success; the next success closes it.
        signed_in = {"status": 200, "contentType": "text/html", "body": body("<p>Signed in.</p>")}
        early = fetch(port, "/callback?code=early")
        forwarded = stream.wait("userBrowserLoopback", target="/callback?code=early")
        assert box.open(stream, page_url("oauth-again", port)) == (DEFAULT_BROWSER, 0)
        box.send(stream, {
            "type": "userBrowserLoopbackReply", "requestId": forwarded["requestId"], **signed_in,
        })
        assert early.result(30)[0] == 200
        done = redirect("/callback?code=c0de", **signed_in)
        assert done == (200, "text/html", b"<p>Signed in.</p>")
        wait_value(partial(port_is_free, port), what="the listener to close after the success")

        # A port that is taken here (both daemons on one machine): the page opens all the same.
        own = RedirectListener(body=b"the task's own listener")
        try:
            taken = page_url("taken", own.server_port)
            assert box.open(stream, taken) == (DEFAULT_BROWSER, 0)
            assert fetch(own.server_port, "/callback").result(30)[2] == b"the task's own listener"
        finally:
            own.stop()
        odd = page_url("odd") + "&redirect_uri=" + quote("http://localhost:notaport/cb", safe="")
        assert box.open(stream, odd) == (DEFAULT_BROWSER, 0)
        assert opened(recorder)[-2:] == [taken, odd]

        # The listener ends by itself, once its time is up ...
        brief = find_free_port()
        assert box.open(stream, page_url("brief", brief)) == (DEFAULT_BROWSER, 0)
        assert not port_is_free(brief)
        with user_browser._forwarders_lock:
            user_browser._forwarders[brief].ends_at = time.monotonic()
        wait_value(partial(port_is_free, brief), what="the listener to end by itself")
        # ... and with its stream, not with another one of the machine's.
        monkeypatch.setattr(user_browser, "LOOPBACK_REPLY_SECS", 60.0)
        last, slow, dripped = find_free_port(), find_free_port(), find_free_port()
        for name, asked_port in (("last", last), ("slow", slow), ("dripped", dripped)):
            assert box.open(stream, page_url(name, asked_port)) == (DEFAULT_BROWSER, 0)
        views = wait_value(
            lambda: [s for s in list(box.sockets) if not s.auth["link"] and s is not stream],
            what="the stream of the machine's views",
        )
        closed = threading.Event()
        with Pause(user_browser.StreamHost.close.__code__, partial(noted, closed)):
            box.drop(views[0])
            assert closed.wait(30), "the daemon never ended the views' stream"
        time.sleep(0.6)  # past the time a listener looks at its end again
        assert not port_is_free(last)
        # The GET waiting on the stream is answered at once.  One whose
        # request is still coming in is refused when it is complete:
        # the listener serves it before it looks at the time again.
        waiting = fetch(last, "/callback?code=late")
        stream.wait("userBrowserLoopback", target="/callback?code=late")
        reading: set[int] = set()
        on_read = partial(_reading_on, {slow, dripped}, reading)
        # Watched from before the connections: a listener takes one at once.
        with (
            Pause(BaseHTTPRequestHandler.handle.__code__, on_read),
            contextlib.ExitStack() as open_,
        ):
            # The slow request has longer to come in than the stream's end below takes.
            with monkeypatch.context() as patch:
                patch.setattr(user_browser, "LOOPBACK_REQUEST_SECS", 120.0)
                browser = open_.enter_context(socket.create_connection(("127.0.0.1", slow), 10))
                browser.sendall(b"GET /callback?code=slow HTTP/1.1\r\nHost: localhost\r\n")
                wait_value(lambda: slow in reading, what="the slow request's listener to read")
            dripping = open_.enter_context(socket.create_connection(("127.0.0.1", dripped), 10))
            dripping.sendall(b"GET /callback?code=dripped HTTP/1.1\r\nX-Slow: ")
            wait_value(lambda: reading == {slow, dripped}, what="both listeners to read")
            started = time.monotonic()
            box.drop(stream)
            assert waiting.result(30)[0] == 502 and time.monotonic() - started < 10
            browser.sendall(b"\r\n")
            with browser.makefile("rb") as answer:  # the whole status line, within the timeout
                assert answer.readline().startswith(b"HTTP/1.0 502")
            # A request that comes a byte at a time has its time in all:
            # its listener sees the stream's end when that time is up.
            while not port_is_free(dripped):
                assert time.monotonic() - started < 30, "a slow request holds its listener"
                with contextlib.suppress(OSError):  # the listener closed the connection
                    dripping.sendall(b"a")
                time.sleep(0.1)
        assert stream.of_kind("userBrowserLoopback", target="/callback?code=slow") == []
        for port in (last, slow):
            wait_value(partial(port_is_free, port), what="the listener to close with its stream")
        # A request that reaches its worker thread after the stream
        # ended listens nowhere: nothing would close the listener.
        answers: list[dict[str, Any]] = []
        ended = user_browser.StreamHost(answers.append)
        ended.close()
        late = find_free_port()
        ended.handle(
            {"type": "userBrowserOpen", "requestId": "late", "url": page_url("late", late)},
        )
        wait_value(lambda: answers, what="the answer to the late request")
        assert answers[0]["surface"] == DEFAULT_BROWSER and port_is_free(late)
        assert page.relay_frames() == []

    def test_a_sign_in_of_this_machine_takes_its_port_from_a_forwarder(
        self, daemon: Daemon, box: StandIn, recorder: Path, monkeypatch: pytest.MonkeyPatch,
        mcp_redirect_port: int,
    ) -> None:
        """The listener an abandoned relayed sign-in left gives way to a sign-in started here."""
        stream = bind(daemon, box, daemon.page())
        port = find_free_port()
        assert box.open(stream, page_url("abandoned", port)) == (DEFAULT_BROWSER, 0)
        assert not port_is_free(port), "forwarded for half an hour, and nobody signs in"
        # A connector of a task on this machine has the same fixed port.
        provider = PkceProvider("https://id.example.test/authorize", "https://id.example.test/token")
        redirect_uri = f"http://localhost:{port}/callback"
        sign_in = partial(LoopbackPkceSession, "relay", provider, "client", redirect_uri, {})
        session = sign_in()
        try:
            release_loopback_port(port)  # nothing is forwarded on it now: its listener stays
            answer = fetch(port, "/callback?code=c0de").result(30)
            assert answer[0] == 200 and answer[2].startswith(b"Sign-in received")
        finally:
            session.cancel()
        assert stream.of_kind("userBrowserLoopback") == []
        # An MCP server's sign-in has a listener of its own, under the same rule.
        assert box.open(stream, page_url("mcp", mcp_redirect_port)) == (DEFAULT_BROWSER, 0)
        assert not port_is_free(mcp_redirect_port)
        mcp_oauth._RedirectServer().server_close()

        # A forwarder that is answering a GET ends with that GET: the
        # sign-in waits for it, but not for long.
        monkeypatch.setattr(user_browser, "RELEASE_SECS", 0.2)
        assert box.open(stream, page_url("busy", port)) == (DEFAULT_BROWSER, 0)
        redirected = fetch(port, "/callback?code=slow")
        forwarded = stream.wait("userBrowserLoopback", target="/callback?code=slow")
        with pytest.raises(OSError):
            sign_in()
        box.send(stream, {
            "type": "userBrowserLoopbackReply", "requestId": forwarded["requestId"],
            "status": 404, "contentType": "text/plain", "body": "",
        })
        assert redirected.result(30)[0] == 404
        wait_value(partial(port_is_free, port), what="the forwarder to end with its GET")
        # A process whose daemon is gone has nobody to ask: a listener ends with its stream.
        assert box.open(stream, page_url("kept", port)) == (DEFAULT_BROWSER, 0)
        daemon.server.user_browser.uninstall()
        release_loopback_port(port)
        assert not port_is_free(port)


def _late_save(
    machine: mach.Machine, started: threading.Event, release: threading.Event,
    done: threading.Event,
) -> None:
    """Executor work that outlives its caller: once released, rewrite the machine registry."""
    started.set()
    release.wait(60)
    mach.save_machines([machine])
    done.set()


async def _hand_to_executor(work: Callable[..., None], *args: Any) -> None:
    """Start *work* on the running loop's executor and leave it running."""
    asyncio.get_running_loop().run_in_executor(None, work, *args)


def _machine_names() -> list[str]:
    """The names in the machine registry, as it is on disk now."""
    return [machine.name for machine in mach.load_machines()]


def _entry(name: str) -> mach.Machine:
    """A registry entry *name*, with a key of its own."""
    return mach.Machine(name, key=machine_channel.encoded(pqc.new_sign_key().public))


def _state() -> tuple[list[str], Any, Path | None]:
    """What a daemon and its box change: the registry's names, the password, the ``/work`` SEA."""
    return _machine_names(), load_config()["remote_password"], sea_commands.get_command("work")


@contextlib.contextmanager
def _held_writer(writer: LoopThread) -> Iterator[threading.Event]:
    """Run work on *writer*'s executor that rewrites the machine registry once it is let go.

    Yields the event that lets it go.  On the way out it is let go, if
    it was not, and has written.
    """
    started, release, done = threading.Event(), threading.Event(), threading.Event()
    writer.call(_hand_to_executor(_late_save, _entry("late"), started, release, done))
    try:
        assert started.wait(30), "the writer runs"
        yield release
    finally:
        release.set()
        assert done.wait(30), "the writer ended"


def _let_go(release: threading.Event, found: list[Any], _frame_locals: dict[str, Any]) -> bool:
    """Note the state as it is, then let the held writer go: a *matching* of :class:`Pause`."""
    found.append(_state())
    release.set()
    return False


class TestStop:
    """A fixture puts the process's state back only once its loop's work has ended."""

    def test_the_registry_is_not_put_back_under_executor_work_that_still_runs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
    ) -> None:
        """Work that outlasts both waits of a stop: the state stays, for the stop made again."""
        before = _machine_names()
        # The stand-in is no fixture's to stop.
        with session_ends_on_work_that_still_runs(request.session):
            stand_in = StandIn(tmp_path / "box")
            try:
                with _held_writer(stand_in):
                    with monkeypatch.context() as short:
                        short.setattr(stand_in, "executor_grace", 0.2)
                        short.setattr(stand_in, "late_grace", 0.2)
                        with pytest.raises(StillRunsError, match="executor still runs"):
                            stand_in.stop()
                    assert _machine_names() == ["box"], "nothing is put back under the writer"
                assert _machine_names() == ["late"], "the writer wrote after the stop gave up on it"
            finally:
                stand_in.stop()  # again, the writer has ended: what was left of the stop
        assert _machine_names() == before, "the registry is put back once the writer has ended"

    @pytest.mark.parametrize("writer", ["box", "daemon"])
    def test_one_stop_of_a_daemon_and_its_box_puts_all_back_once_late_work_has_ended(
        self, writer: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The fixtures that nest, stopped as their one finalizer stops them: once.

        Work of either that outlasts the grace fails that stop.  Nothing
        is put back under it; once it has ended, what both saved is, the
        box's first, before the stop returns: no test after inherits it.
        """
        before = _state()
        daemon: Daemon = request.getfixturevalue("daemon")
        # The registry the box finds: it goes back before the one the daemon found does.
        mach.save_machines([_entry("mac")])
        request.getfixturevalue("box")
        changed = _state()
        assert changed[:2] == (["box"], PASSWORD) and changed[2] is not before[2]
        late: LoopThread = request.getfixturevalue(writer)
        monkeypatch.setattr(late, "executor_grace", 0.2)
        found: list[Any] = []
        # The writer is let go when the stop, failed on it by then, starts to wait for it.
        with (
            _held_writer(late) as release,
            Pause(LoopThread._await_late.__code__, partial(_let_go, release, found)),
            pytest.raises(AssertionError, match="executor outlasted the stop"),
        ):
            daemon.stop()  # the one stop the fixture's finalizer makes
        assert found == [changed], "nothing was put back under the running writer"
        assert _state() == before, "that one stop put all back, after the writer had written"

    def test_nothing_is_put_back_while_a_loop_thread_started_within_still_runs(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Loop threads that nest have one undoing, run once the last of them has stopped."""
        put_back: list[str] = []
        outer = LoopThread("test-outer")
        outer.restore.callback(put_back.append, "outer")
        inner = LoopThread("test-inner", outer)
        inner.restore.callback(put_back.append, "inner")
        monkeypatch.setattr(outer, "late_grace", 0.2)  # nothing stops the inner one meanwhile
        try:
            with pytest.raises(StillRunsError, match="test-inner still runs"):
                outer.stop()
        finally:
            inner.stop()
            by_the_inner_stop = list(put_back)
            outer.stop()  # again, the inner one has ended: what was left of the stop
        assert by_the_inner_stop == [], "the undoing is the outer one's"
        assert put_back == ["inner", "outer"]

    def test_a_daemon_whose_start_fails_has_ended_its_loop_thread(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            Daemon(tmp_path / "missing")  # no folder to make its work folder in
        assert "test-daemon-loop" not in {thread.name for thread in threading.enumerate()}

    def test_a_box_whose_start_fails_has_ended_its_loop_thread_for_the_daemon_s_stop(
        self, daemon: Daemon, tmp_path: Path,
    ) -> None:
        cert = mach.Machine("box").cert_file()
        with contextlib.ExitStack() as restore:
            # The home is the session's: a test of another module may have left the pin of
            # its own "box" there.  It is put back, as the stand-in does with what it finds.
            _keep_files(restore, cert)
            cert.unlink(missing_ok=True)
            cert.mkdir(parents=True)  # where the box pins its certificate: its start fails there
            restore.callback(cert.rmdir)
            with pytest.raises(IsADirectoryError):
                StandIn(tmp_path / "box", daemon)
        assert "test-stand-in" not in {thread.name for thread in threading.enumerate()}
        daemon.stop()  # it finds the box ended: what the daemon changed goes back


class TestTwoDaemons:
    """R is this process's daemon; L is a second real daemon, in its own process."""

    def test_the_page_and_the_chrome_call_land_on_the_user_s_machine(
        self, daemon: Daemon, tmp_path: Path,
    ) -> None:
        """A chat tab of L bound to R: R's sign-in opens in L's browser, then in L's Chrome."""
        user_home = tmp_path / "mac-user"
        user_home.mkdir()
        # The child runs from its home: it imports this checkout's kiss, not an installed one.
        env = {"HOME": str(user_home), "PYTHONPATH": source_pinned_env()["PYTHONPATH"]}
        log = make_recorder(user_home, env.__setitem__)
        mac = start_remote_daemon(tmp_path / "mac" / "kiss", env=env)
        try:
            page = Peer.local(mac.home / local_endpoint.LOCAL_ENDPOINT_FILE)
            daemon.peers.append(page)  # closed with the daemon, whatever fails first
            page.send({
                "type": "machineAction", "action": "add", "name": "box",
                "address": f"https://127.0.0.1:{daemon.port}", "machinePassword": PASSWORD,
            })
            assert page.wait("machines", timeout=60)["error"] == ""

            url = page_url("two-daemons")
            done = daemon.task(page, "tab-1", partial(open_for_user, url), machine="box")
            assert done.result(120) == DEFAULT_BROWSER
            wait_value(lambda: opened(log) == [url], what="the page in the user's default browser")

            bridge = json.loads(
                (mac.home / "chrome_extension" / chrome_bridge.CONFIG_FILE_NAME).read_text(),
            )
            peer = ExtensionPeer(bridge["port"], bridge["token"], responder=chrome)
            try:
                in_chrome = page_url("in-chrome")
                done = daemon.task(page, "tab-1", lambda: (
                    open_for_user(in_chrome), my_chrome_tab(in_chrome),
                    chrome_call("list_tabs", {"a": 1}), chrome_call("close_tab", {"tab_id": 9}),
                ), machine="box")
                surface, tab, tabs, error = done.result(120)
            finally:
                peer.close()
            assert (surface, tab, tabs) == (MY_CHROME, 41, {"did": "list_tabs", "args": {"a": 1}})
            assert error.startswith("error: ") and "No tab with id 9" in error
            assert opened(log) == [url]
            assert page.relay_frames() == [], "a relay frame never reaches a page"
        finally:
            mac.stop()

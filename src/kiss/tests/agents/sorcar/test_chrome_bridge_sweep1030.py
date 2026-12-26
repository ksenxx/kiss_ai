# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Sweep 2026-10-30 (S11): races and failure paths of ``chrome_bridge``.

Real bridges on loopback, driven by the scripted extension peer of
``test_chrome_bridge`` over real sockets.  The races are landed with
:class:`LinePause`, a ``sys.monitoring`` hook that holds a thread at one
source line of the real code (nothing is replaced) until the competing
thread has done its part:

* ``_drop_connection`` checked "is this still the live connection?" and
  cleared it in two steps; a new extension's handshake landing between
  them was cleared with the old one, so the bridge reported "not
  connected" while the new extension stayed connected and pinging.  The
  check and the swap are now one step under ``_conn_lock``.
* ``stop()`` read ``self._conn`` twice; a disconnect between the reads
  made it call ``_drop_connection(None)`` and raise, so the config file
  was never withdrawn.  It reads once now.
* ``stop()`` checked the config file's token and unlinked it in two
  steps; a successor publishing in between had its file deleted, so the
  extension could not find the live bridge.  Publication and withdrawal
  now hold the same file lock.
* An unwritable ``$KISS_HOME/chrome_extension`` made ``start()`` raise
  ``OSError`` (not ``ChromeBridgeError``): it escaped ``start_if_enabled``
  (daemon boot and settings saves) and ``use_my_chrome``, and leaked the
  bound port.  It is a ``ChromeBridgeError`` now, raised before anything
  is bound; a config file that cannot be written (the failure after the
  bind) closes the port.
* ``stop()`` called ``Server.shutdown()`` holding ``_conn_lock``, and for a
  server whose loop never started.  websockets 17 waits in there for the
  loop and for every handler to end, and a handler takes that lock before
  it ends: ``stop()`` never returned.  At interpreter exit that shutdown
  raised instead, before the config file was withdrawn.  The lock is
  released first now, a loop that never ran is not waited for, and the
  file is withdrawn before the server is released.

The module passes with websockets 15 and 17; the last finding's hangs
show only with 17 on the path (the lock test fails with either).  Two
branches of ``_release_server`` exist for 17 alone and run only there:
the close of its socket pair, and the ``RuntimeError`` its shutdown
raises at interpreter exit (in the child process of the exit test).
"""

from __future__ import annotations

import gc
import inspect
import json
import logging
import os
import queue
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from pathlib import Path
from types import CodeType, FrameType, ModuleType

import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect
from websockets.sync.server import Server

from kiss.agents.sorcar import chrome_bridge
from kiss.agents.sorcar.chrome_bridge import (
    CONFIG_FILE_NAME,
    ChromeBridge,
    ChromeBridgeError,
    extension_dir,
    start_if_enabled,
)
from kiss.agents.sorcar.web_use_tool import WebUseTool
from kiss.core.user_config import save_config
from kiss.tests.agents.sorcar.test_chrome_bridge import (
    BindRecorder,
    ExtensionPeer,
    _config,
    _hello,
    bridge_fixture,  # noqa: F401 - the bridge fixture
)
from kiss.tests.conftest import IS_WINDOWS, source_pinned_env, wait_for


class LinePause:
    """Hold the first thread about to run *line* of *owner* until the block is left.

    *owner* is a function or a module; *line* is compared with each of its
    source lines stripped of indentation and trailing comment.  On leaving
    the block the held thread is let go, and the hook stays installed
    until the held frame has returned, so :attr:`returned` tells the test
    the window is closed.
    """

    def __init__(self, owner: Callable[..., object] | ModuleType, line: str) -> None:
        source, start = inspect.getsourcelines(owner)
        first = start or 1  # a module's source starts at line 1
        self._file = inspect.getsourcefile(owner)
        self._linenos = {
            first + index
            for index, text in enumerate(source)
            if text.split("#")[0].strip() == line
        }
        assert self._linenos, f"{line!r} not found"
        self._codes = [
            code
            for code in _codes_of(owner, self._file)
            if self._linenos & {lineno for _, _, lineno in code.co_lines()}
        ]
        assert self._codes, f"no code object of {owner!r} runs {line!r}"
        self.paused = threading.Event()
        self.returned = threading.Event()
        self._go = threading.Event()
        self._held: FrameType | None = None
        self._expired = False

    def __enter__(self) -> LinePause:
        sys.monitoring.use_tool_id(_LINE_TOOL, "LinePause")
        sys.monitoring.register_callback(_LINE_TOOL, _EVENTS.LINE, self._on_line)
        for event in _LEAVE:
            sys.monitoring.register_callback(_LINE_TOOL, event, self._on_leave)
        for code in self._codes:
            sys.monitoring.set_local_events(
                _LINE_TOOL, code, _EVENTS.LINE | _EVENTS.PY_RETURN | _EVENTS.PY_YIELD
            )
        sys.monitoring.set_events(_LINE_TOOL, _EVENTS.PY_UNWIND)  # a global-only event
        return self

    def __exit__(self, *exc: object) -> None:
        self._go.set()
        if self.paused.is_set():
            self.returned.wait(10)
        for code in self._codes:
            sys.monitoring.set_local_events(_LINE_TOOL, code, 0)
        sys.monitoring.set_events(_LINE_TOOL, 0)
        for event in (_EVENTS.LINE, *_LEAVE):
            sys.monitoring.register_callback(_LINE_TOOL, event, None)
        sys.monitoring.free_tool_id(_LINE_TOOL)
        assert not self._expired, "the held thread was let go by its 30 s safety bound"

    def _on_line(self, code: CodeType, lineno: int) -> None:
        if lineno in self._linenos and not self.paused.is_set():
            self._held = sys._getframe(1)
            self.paused.set()
            self._expired = not self._go.wait(30)

    def _on_leave(self, code: CodeType, offset: int, value: object) -> None:
        """A return, yield or exception unwind: the held frame, once left, closes the window."""
        if self._held is not None and sys._getframe(1) is self._held:
            self.returned.set()


# A ``sys.monitoring`` tool id of LinePause's own: debuggers hold 0, coverage 1,
# profilers 2 and kiss.tests.server.pause 3, so their hooks stay untouched.
_LINE_TOOL = 4
_EVENTS = sys.monitoring.events
_LEAVE = (_EVENTS.PY_RETURN, _EVENTS.PY_YIELD, _EVENTS.PY_UNWIND)


def _codes_of(owner: Callable[..., object] | ModuleType, file: str | None) -> list[CodeType]:
    """Every code object *owner* defines in *file*: its functions, methods and nested ones."""
    if isinstance(owner, ModuleType):
        members = [
            member
            for value in vars(owner).values()
            for member in (vars(value).values() if isinstance(value, type) else (value,))
        ]
    else:
        members = [owner]
    functions = [getattr(m, "__func__", getattr(m, "fget", m)) for m in members]
    roots = [
        code
        for function in functions
        if isinstance(code := getattr(function, "__code__", None), CodeType)
        and code.co_filename == file
    ]
    codes: list[CodeType] = []
    while roots:
        code = roots.pop()
        codes.append(code)
        roots.extend(const for const in code.co_consts if isinstance(const, CodeType))
    return codes


def _open_fds() -> int:
    """How many descriptors this process holds (0 on Windows, which has no ``/dev/fd``)."""
    return 0 if IS_WINDOWS else len(os.listdir("/dev/fd"))


@pytest.fixture(name="kiss_home")
def kiss_home_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A private ``KISS_HOME`` (extension dir, config file, config.json); no singleton."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    ChromeBridge.shutdown()
    yield tmp_path
    ChromeBridge.shutdown()


def test_a_drop_racing_a_new_handshake_keeps_the_new_connection(bridge: ChromeBridge) -> None:
    """The old connection's drop is held past its check while a new extension connects."""
    first = ExtensionPeer(bridge.port, bridge.token)
    assert wait_for(lambda: bridge.extension_connected)
    with LinePause(ChromeBridge._drop_connection, "self._conn = None") as pause:
        first.close()
        assert pause.paused.wait(5), "the old connection was never dropped"
        second = ExtensionPeer(  # its publish waits for the held drop: do not wait for it
            bridge.port, bridge.token, responder=lambda cmd: "answered", wait_published=False
        )
        # The second handler reads frames only after its swap, so a pong
        # proves the swap happened inside the window; with the swap
        # serialised behind the held drop none comes until it is let go.
        second.ws.send(json.dumps({"type": "ping"}))
        try:
            second.incoming.get(timeout=1)
        except queue.Empty:
            pass
    try:
        assert pause.returned.is_set()
        assert wait_for(lambda: bridge.extension_connected)
        assert bridge.call("list_tabs", timeout=5) == "answered"
    finally:
        second.close()


def test_stop_racing_a_disconnect_withdraws_the_config(kiss_home: Path) -> None:
    """The extension disconnects while ``stop()`` is about to take the connection."""
    b = ChromeBridge(write_config=True)
    b.start()
    stopped: Future[None] = Future()
    stopper = threading.Thread(target=_settle, args=(stopped, b.stop), daemon=True)
    try:
        peer = ExtensionPeer(b.port, b.token)
        try:
            assert wait_for(lambda: b.extension_connected)
            with LinePause(ChromeBridge.stop, "conn = self._conn") as pause:
                stopper.start()
                assert pause.paused.wait(5)
                peer.close()
                assert wait_for(lambda: not b.extension_connected)
            stopper.join(10)
            assert not stopper.is_alive(), "stop() never returned"
        finally:
            peer.close()
    finally:
        if not stopper.is_alive():
            b.stop()  # a no-op after the raced stop; frees the port when it never ran
    stopped.result(timeout=0)  # raises what the raced stop() raised
    assert not (extension_dir() / CONFIG_FILE_NAME).exists()


def test_a_hello_landing_while_the_server_shuts_down_is_turned_away() -> None:
    """``stop()`` is held inside ``Server.shutdown()``: the bridge's lock must be free there.

    The hello's handler takes ``_conn_lock`` to learn that the bridge has
    stopped.  With the lock held across the shutdown it parked there, and
    websockets 17, whose shutdown waits for the handlers, never returned.
    """
    b = ChromeBridge(port=0, write_config=False)
    b.start()
    stopped: Future[None] = Future()
    stopper = threading.Thread(target=_settle, args=(stopped, b.stop), daemon=True)
    try:
        with connect(f"ws://127.0.0.1:{b.port}") as ws:
            nonce = json.loads(ws.recv(timeout=5))["nonce"]
            with LinePause(Server.shutdown, "self.socket.close()") as pause:
                stopper.start()
                assert pause.paused.wait(5), "stop() never shut the server down"
                ws.send(json.dumps(_hello(b.token, nonce)))
                with pytest.raises(ConnectionClosed):
                    while True:
                        ws.recv(timeout=5)
            stopper.join(10)
            assert not stopper.is_alive(), "stop() waited for a handler it was blocking"
            stopped.result(timeout=0)  # raises what stop() raised
            assert not b.extension_connected
    finally:
        if not stopper.is_alive():
            b.stop()  # frees the port when the held stop never ran


def test_a_predecessors_stop_never_unlinks_the_successors_config(kiss_home: Path) -> None:
    """A successor publishes while the predecessor's stop is between its check and unlink."""
    predecessor = ChromeBridge(write_config=True)
    predecessor.start(takeover=True)
    successor = ChromeBridge(write_config=True)
    stopped: Future[None] = Future()
    started: Future[None] = Future()
    stopper = threading.Thread(target=_settle, args=(stopped, predecessor.stop), daemon=True)
    starter = threading.Thread(
        target=_settle, args=(started, successor.start, True), daemon=True
    )
    try:
        with LinePause(chrome_bridge, "config.unlink(missing_ok=True)") as pause:
            stopper.start()
            assert pause.paused.wait(5), "the predecessor never reached its unlink"
            starter.start()
            # Unserialised, the successor publishes now; serialised, it waits
            # for the predecessor's withdrawal to finish.
            starter.join(1.0)
        stopper.join(10)
        starter.join(10)
        assert not stopper.is_alive() and not starter.is_alive()
        stopped.result(timeout=0)  # each raises what its call raised
        started.result(timeout=0)
        assert _config() == {"port": successor.port, "token": successor.token}
    finally:
        for b in (predecessor, successor):
            b.stop()
    assert not (extension_dir() / CONFIG_FILE_NAME).exists()


def _settle(future: Future[None], call: Callable[..., None], *args: object) -> None:
    """Run *call* (a thread's target), settling *future* with its outcome."""
    try:
        call(*args)
    except BaseException as exc:  # noqa: BLE001 - raised by the test's result()
        future.set_exception(exc)
    else:
        future.set_result(None)


def _block_extension_dir(kiss_home: Path) -> None:
    (kiss_home / "chrome_extension").write_text("a file where the extension directory belongs")


def test_an_unwritable_config_file_is_a_bridge_error_and_frees_the_port(
    kiss_home: Path,
) -> None:
    # A directory where the config file belongs: the write fails after the bind.
    blocker = kiss_home / "chrome_extension" / CONFIG_FILE_NAME
    blocker.mkdir(parents=True)
    b = BindRecorder(write_config=True)
    with pytest.raises(ChromeBridgeError, match="cannot publish the bridge"):
        b.start()
    assert b.port != 0
    # The listener it bound is closed (probing the port could reach whoever bound it since).
    assert b.bound is not None and b.bound.socket.fileno() == -1
    # A stopped server is released whole (websockets 15 leaves its shutdown pipe
    # open; a server of websockets 17 that never served, its socket pair), and
    # one that was not published never served: a serving loop leaves its
    # selector, a descriptor, to the garbage collector.  After a failed lazy
    # start, one per use_my_chrome call...
    gc.collect()  # what the tests before left to the collector
    open_fds = _open_fds()
    for _ in range(3):
        with pytest.raises(ChromeBridgeError, match="cannot publish the bridge"):
            ChromeBridge.instance()
    assert wait_for(lambda: _open_fds() <= open_fds), (_open_fds(), open_fds)
    # ...and after a bridge that served, once the selector of its loop is collected.
    blocker.rmdir()
    assert ChromeBridge.instance().port != 0
    ChromeBridge.shutdown()
    gc.collect()
    assert wait_for(lambda: _open_fds() <= open_fds), (_open_fds(), open_fds)


def test_start_if_enabled_survives_an_unwritable_extension_dir(kiss_home: Path) -> None:
    """Daemon boot (and every settings save) logs the failure instead of raising."""
    save_config({"chrome_bridge": True})
    _block_extension_dir(kiss_home)
    start_if_enabled()
    assert ChromeBridge._instance is None


def test_use_my_chrome_reports_an_unwritable_extension_dir(kiss_home: Path) -> None:
    _block_extension_dir(kiss_home)
    out = WebUseTool().use_my_chrome("list_tabs")
    assert out.startswith("Error starting the Chrome bridge: cannot publish the bridge"), out


def test_stop_logs_a_config_it_cannot_withdraw(
    kiss_home: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """``stop()`` runs at exit: a config lock it cannot take is logged, never raised."""
    b = ChromeBridge(write_config=True)
    b.start()
    (kiss_home / "chrome_extension").rename(kiss_home / "moved_away")
    _block_extension_dir(kiss_home)
    with caplog.at_level(logging.WARNING, logger=chrome_bridge.__name__):
        b.stop()
    assert "could not withdraw" in caplog.text


def leave_connected(home: str) -> list[object]:
    """Child-process body: a published bridge, an extension connected and a hello still owed.

    Args:
        home: The ``KISS_HOME`` to publish under.  Set here, after the
            import: the test conftest the import runs points ``KISS_HOME``
            at a session directory of its own.

    Returns:
        The two connections, for the caller to keep open until the interpreter exits.
    """
    os.environ["KISS_HOME"] = home
    bridge = ChromeBridge.instance()
    assert (Path(home) / "chrome_extension" / CONFIG_FILE_NAME).exists()
    peer = ExtensionPeer(bridge.port, bridge.token)
    owing = connect(f"ws://127.0.0.1:{bridge.port}")
    assert json.loads(owing.recv(timeout=5))["type"] == "challenge"
    return [peer, owing]


def test_a_finished_run_withdraws_its_bridge_at_exit(tmp_path: Path) -> None:
    """The exit hook stops a bridge that still has connections: no error, no config left.

    websockets 17 closes a stopping server's open connections on a thread
    pool, which the interpreter refuses at exit: ``stop()`` raised there
    before it withdrew the config file, and the extension kept retrying a
    dead port.
    """
    proc = subprocess.run(
        [
            sys.executable, "-c",
            f"import sys, {__name__} as m; kept = m.leave_connected(sys.argv[1])",
            str(tmp_path),
        ],
        env=source_pinned_env(), capture_output=True, text=True, timeout=120, check=False,
    )
    assert proc.returncode == 0 and "Traceback" not in proc.stderr, proc.stderr[-3000:]
    assert not (tmp_path / "chrome_extension" / CONFIG_FILE_NAME).exists()

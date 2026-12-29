# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for the hourly PyPI update-available check.

``RemoteAccessServer`` periodically polls PyPI for the latest
``kiss-agent-framework`` release and broadcasts an
``update_available`` event to every connected client when the
installed version is older.  Every browser tab receives this event
and decorates the "Update" button in the settings panel with a green
download icon so the user notices that an upgrade is waiting.

These tests spin up a local HTTP server that impersonates the PyPI
JSON API (no mocks/patches) and override
``web_server._PYPI_LATEST_URL`` to point at it.  The
``_VERSION_CHECK_INTERVAL`` constant is also overridden to a small
value so the periodic loop runs within the test budget.

The root conftest switches the check off for the whole test session
(``KISS_DISABLE_UPDATE_CHECK=1``, inherited by subprocess daemons);
these are the check's own tests, so :class:`_UpdateCheckTestBase`
lifts the switch while one of them runs.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

import psutil

import kiss.server.web_server as ws
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import stops_after_stale_readiness
from kiss.tests.local_ws import LocalReader, LocalWriter, open_local_connection
from kiss.tests.remote_daemon import RemoteDaemon, start_remote_daemon
from kiss.tests.server.conftest import (
    environ,
    redirect_persistence,
    restore_persistence,
    wait_value,
)
from kiss.tests.server.parallel_agent_harness import override_attribute, restore_env

_KILL_SWITCH = "KISS_DISABLE_UPDATE_CHECK"
_PYPI_PATHS = ("/pypi/kiss-agent-framework/json", "pypi.org:443")
"""The stub's own URL path, and the ``CONNECT`` target of a daemon it is the proxy of."""


class _JoinedServer(ThreadingHTTPServer):
    """A threading HTTP server that can end the requests it is still serving.

    ``ThreadingHTTPServer`` forgets the thread and the socket of a request
    once it has started them, so a client that never finishes its request
    keeps both past ``server_close``.  This one remembers what it accepted.
    """

    def __init__(self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler]) -> None:
        super().__init__(address, handler)
        # Written by the serving loop only, read once that loop has ended.
        self.accepted: list[tuple[threading.Thread, socket.socket]] = []

    def process_request(self, request: Any, client_address: Any) -> None:
        """Serve *request* on a thread of its own, remembered with its socket."""
        worker = threading.Thread(
            target=self.process_request_thread, args=(request, client_address), daemon=True
        )
        # Started before it is listed: a test reads the list while the loop serves.
        worker.start()
        self.accepted.append((worker, request))

    def end_requests(self) -> None:
        """Hang up on every client still served and wait for its thread: after the serving loop."""
        for worker, request in self.accepted:
            if worker.is_alive():
                with contextlib.suppress(OSError):  # its handler closed it meanwhile
                    request.shutdown(socket.SHUT_RDWR)
                if os.name == "nt":
                    # Windows wakes a blocked read only when the socket is
                    # closed, and ``close()`` waits for the handler's ``rfile``.
                    with contextlib.suppress(OSError):  # its handler closed it meanwhile
                        socket.close(request.detach())
        for worker, _ in self.accepted:
            worker.join(timeout=5)
            assert not worker.is_alive(), "a request of the PyPI stub outlived the stub's stop"


class _PypiStub:
    """Local HTTP server impersonating the PyPI JSON endpoint.

    It also counts the ``CONNECT`` a client sends when the stub is its
    HTTPS proxy, and refuses the tunnel with *status*.  Only requests
    for PyPI count as ``hits``.  Every request is served on a thread of
    its own; :meth:`stop` hangs up on a client still in the middle of its
    request, so it waits for none and leaves no thread or socket behind.
    What such a client had sent by then is not a request: the header the
    hang-up cut short is neither counted nor answered.
    """

    def __init__(self, payload: dict[str, object] | None,
                 status: int = 200) -> None:
        self.payload = payload
        self.status = status
        self.hits = 0
        self._hits_lock = threading.Lock()
        self._stopped = False
        self._server: _JoinedServer | None = None
        self._thread: threading.Thread | None = None
        self.url: str = ""

    def start(self) -> None:
        stub = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 10

            def log_message(
                self, format: str, *args: object,  # noqa: A002
            ) -> None:
                del format, args

            def do_GET(self) -> None:
                if stub._stopped:  # the stub hung up in the middle of this header
                    return
                if self.path in _PYPI_PATHS:
                    with stub._hits_lock:
                        stub.hits += 1
                if stub.payload is None:
                    self.send_response(stub.status)
                    self.end_headers()
                    return
                body = json.dumps(stub.payload).encode("utf-8")
                self.send_response(stub.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_CONNECT = do_GET  # noqa: N815 — BaseHTTPRequestHandler API

        self._server = _JoinedServer(("127.0.0.1", 0), Handler)
        # The connection ``select`` announced may be gone when the serving
        # loop accepts it; an accept with no deadline would block ``shutdown``.
        self._server.socket.settimeout(0.5)
        port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{port}/pypi/kiss-agent-framework/json"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._stopped = True
            self._server.end_requests()
        if self._thread is not None:
            self._thread.join(timeout=2)
            assert not self._thread.is_alive(), "the PyPI stub's serving loop never ended"


class _UpdateCheckTestBase(IsolatedAsyncioTestCase):
    """Shared setup for update-check integration tests."""

    PYPI_PAYLOAD: dict[str, object] | None = {"info": {"version": "2099.1.1"}}
    PYPI_STATUS = 200
    # False: the daemon under test starts with the session's kill switch.
    LIFTS_KILL_SWITCH = True

    async def asyncSetUp(self) -> None:
        # Every step's cleanup is registered before the next step can
        # fail; they run in reverse after ``asyncTearDown``: the server
        # stops first, so its 0.2 s check loop never sees the real PyPI
        # address come back while the kill switch is lifted.
        if self.LIFTS_KILL_SWITCH:
            self.addCleanup(restore_env, _KILL_SWITCH, os.environ.pop(_KILL_SWITCH, None))
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, True)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        override_attribute(self, ws, "_VERSION_CHECK_INTERVAL", 0.2)

        self.pypi = _PypiStub(self.PYPI_PAYLOAD, status=self.PYPI_STATUS)
        self.pypi.start()
        self.addAsyncCleanup(asyncio.to_thread, self.pypi.stop)
        override_attribute(self, ws, "_PYPI_LATEST_URL", self.pypi.url)

        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        from kiss.tests.local_ws import _generate_self_signed_cert
        _generate_self_signed_cert(certfile, keyfile)

        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        # A clone to update from: a machine with the private package and none
        # is offered no update (web_server._public_update_only).
        self.server._install_root = Path(self.tmpdir) / "clone"
        self.server._install_root.mkdir()
        (self.server._install_root / "install.sh").touch()
        await self.server.start_async()
        self.addAsyncCleanup(self.server.stop_async)

    async def asyncTearDown(self) -> None:
        """Stop the server, before a subclass restores what its daemon reads.

        The cleanups registered in :meth:`asyncSetUp` undo the rest.
        """
        await self.server.stop_async()

    async def _end_updates(self, release: Path) -> None:
        """Disarm the idle update, let an installer start finish starting, then reap it.

        For a teardown that runs before the test's busy tasks are dropped:
        the poller is disarmed first, so dropping them starts nothing; a
        spawn in flight hands its process over before ``_update_proc`` is
        read.  *release* is the file the test's held installer stub waits
        for.  Every wait is bounded and off the loop.
        """
        self.server._cancel_update_when_idle()
        async with asyncio.timeout(10):
            while self.server._update_when_idle_task is not None or self.server._update_starting:
                await asyncio.sleep(0.02)
        release.write_text("")
        proc = self.server._update_proc
        if proc is None or proc.poll() is not None:
            return
        try:
            await asyncio.to_thread(proc.wait, 5)
        except subprocess.TimeoutExpired:
            proc.kill()
            await asyncio.to_thread(proc.wait, 5)

    async def _wait_until(
        self, predicate: Callable[[], object], what: str, timeout: float = 10.0,
    ) -> None:
        """Poll *predicate* every 20 ms until it is true; fail after *timeout* seconds."""
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() >= deadline:
                raise AssertionError(f"timed out waiting for {what}")
            await asyncio.sleep(0.02)

    async def _commands_handled(self, reader: LocalReader, writer: LocalWriter) -> None:
        """Return once the daemon has handled every command *writer* sent so far.

        A connection's commands are handled one after another, so the
        ``pong`` of a ``ping`` sent now arrives after the earlier
        handlers have returned, their own replies included.
        """
        writer.write(b'{"type": "ping"}\n')
        await writer.drain()
        await self._wait_for_event(reader, "pong", timeout=15.0)

    async def _connect_local(
        self,
    ) -> tuple[LocalReader, LocalWriter]:
        return await open_local_connection(
            self.server, limit=16 * 1024 * 1024,
        )

    async def _send_ready(
        self, writer: LocalWriter, tab_id: str,
    ) -> None:
        writer.write(
            json.dumps(
                {"type": "ready", "tabId": tab_id, "restoredTabs": []},
            ).encode("utf-8") + b"\n",
        )
        await writer.drain()

    async def _wait_for_event(
        self,
        reader: LocalReader,
        wanted_type: str,
        timeout: float = 30.0,
        **fields: object,
    ) -> dict[str, object]:
        """Return the first event of *wanted_type* whose *fields* have the given values.

        One deadline of *timeout* seconds covers the whole wait, however
        many other events arrive first; it raises ``TimeoutError``.  The
        default fits the first ``ready`` of a fresh process: its answer
        waits for the imports behind the model list, about 8 s on Windows.
        """
        async with asyncio.timeout(timeout):
            while True:
                line = await reader.readline()
                if not line:
                    raise AssertionError("local connection closed before " + wanted_type)
                msg = json.loads(line.decode("utf-8"))
                if (
                    isinstance(msg, dict) and msg.get("type") == wanted_type
                    and all(msg.get(k) == v for k, v in fields.items())
                ):
                    return msg


class TestUpdateAvailableBroadcast(_UpdateCheckTestBase):
    """End-to-end: newer PyPI version is broadcast over the local channel."""

    async def test_update_available_broadcast_to_new_client(self) -> None:
        """A client that connects gets an ``update_available`` event."""
        reader, writer = await self._connect_local()
        try:
            await self._send_ready(writer, "tab-update-1")
            ev = await self._wait_for_event(reader, "update_available")
            self.assertEqual(ev.get("available"), True)
            self.assertEqual(ev.get("latest"), "2099.1.1")
            current = ev.get("current")
            self.assertIsInstance(current, str)
            self.assertNotEqual(current, "2099.1.1")
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def test_periodic_loop_polls_repeatedly(self) -> None:
        """The hourly loop keeps polling — multiple hits within the test."""
        deadline = asyncio.get_event_loop().time() + 3.0
        while self.pypi.hits < 3:
            if asyncio.get_event_loop().time() >= deadline:
                break
            await asyncio.sleep(0.05)
        self.assertGreaterEqual(self.pypi.hits, 3)


class TestUpdateAvailableSameVersion(_UpdateCheckTestBase):
    """When PyPI reports the current version, ``available`` is False."""

    async def asyncSetUp(self) -> None:
        from kiss.core._version import __version__
        self.PYPI_PAYLOAD = {"info": {"version": __version__}}
        await super().asyncSetUp()

    async def test_event_marks_not_available_when_current(self) -> None:
        reader, writer = await self._connect_local()
        try:
            await self._send_ready(writer, "tab-update-2")
            ev = await self._wait_for_event(reader, "update_available")
            self.assertEqual(ev.get("available"), False)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


class TestUpdateCheckHandlesNetworkErrors(_UpdateCheckTestBase):
    """A failing PyPI endpoint must not crash the server."""

    PYPI_PAYLOAD = None
    PYPI_STATUS = 500

    async def test_failing_pypi_does_not_break_server(self) -> None:
        # A second request: the check loop ran into the HTTP 500 and lived on.
        async with asyncio.timeout(30):
            while self.pypi.hits < 2:
                await asyncio.sleep(0.05)
        self.assertIsNone(self.server._latest_version)
        reader, writer = await self._connect_local()
        try:
            await self._send_ready(writer, "tab-update-3")
            focus = await self._wait_for_event(reader, "focusInput")
            self.assertEqual(focus.get("tabId"), "tab-update-3")
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


class TestUpdateCheckSwitchedOff(_UpdateCheckTestBase):
    """With the session's ``KISS_DISABLE_UPDATE_CHECK=1`` the daemon never asks."""

    LIFTS_KILL_SWITCH = False

    async def test_the_daemon_neither_asks_pypi_nor_learns_a_release(self) -> None:
        await self.server._check_for_update()
        self.assertEqual(self.pypi.hits, 0)
        self.assertIsNone(self.server._latest_version)
        # The same check with the switch lifted asks the stub.
        with environ(**{_KILL_SWITCH: ""}):
            await self.server._check_for_update()
        self.assertGreaterEqual(self.pypi.hits, 1)
        self.assertEqual(self.server._latest_version, "2099.1.1")


_CHECK_MARKER = "version-check-returned"
"""The file in a proxied daemon's home that its observer writes when a version check returns."""

_CHECK_OBSERVER = '''\
"""Test-only: note in $KISS_CHECK_MARKER every return of web_server._fetch_latest_version."""
import importlib.util
import os
import sys


def _note(code, offset, value):
    with open(os.environ["KISS_CHECK_MARKER"], "a") as marker:
        marker.write("returned\\n")


class _Observed:
    """The loader of web_server: it runs the module, then watches the module's version check."""

    def __init__(self, loader):
        self._loader = loader

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def exec_module(self, module):
        self._loader.exec_module(module)
        returns = sys.monitoring.events.PY_RETURN
        sys.monitoring.use_tool_id(4, "update-check-observer")
        sys.monitoring.register_callback(4, returns, _note)
        sys.monitoring.set_local_events(4, module._fetch_latest_version.__code__, returns)


class _Finder:
    """Finds web_server as the finders after this one do, and has ``_Observed`` load it."""

    def find_spec(self, fullname, path, target=None):
        if fullname != "kiss.server.web_server":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        spec.loader = _Observed(spec.loader)
        return spec


if os.environ.get("KISS_CHECK_MARKER"):
    sys.meta_path.insert(0, _Finder())
'''
"""The ``sitecustomize`` of a proxied daemon: a ``sys.monitoring`` observer of the real check.

The import of ``web_server`` installs it, on the importing thread and
before that import returns: the check is watched before a server
exists that could run one, and nothing is replaced.  A return it
missed would fail the test that waits for the marker, not pass it.
"""


def _start_proxied_daemon(home: Path, proxy: _PypiStub, env: dict[str, str]) -> RemoteDaemon:
    """Start a daemon that reaches HTTPS hosts through *proxy*; return once it has started.

    Its request to PyPI arrives at the proxy as ``CONNECT pypi.org:443``,
    and every return of its version check is noted in ``_CHECK_MARKER``
    of *home* (``_CHECK_OBSERVER``).
    """
    address = proxy.url.partition("/pypi/")[0]
    observer = home.parent / f"{home.name}-observer"
    observer.mkdir()
    (observer / "sitecustomize.py").write_text(_CHECK_OBSERVER, encoding="utf-8")
    daemon = start_remote_daemon(home, env={
        "HTTPS_PROXY": address, "https_proxy": address, "NO_PROXY": "", "no_proxy": "",
        "HOME": str(home.parent),
        "PYTHONPATH": os.pathsep.join([str(observer), os.environ.get("PYTHONPATH", "")]),
        "KISS_CHECK_MARKER": str(home / _CHECK_MARKER), **env,
    })
    deadline = time.monotonic() + 30
    while not (home / "remote-url.json").exists():
        if time.monotonic() >= deadline:
            daemon.stop()
            raise AssertionError("the daemon never finished starting")
        time.sleep(0.05)
    return daemon


def test_a_subprocess_test_daemon_does_not_ask_pypi(tmp_path: Path) -> None:
    """The session's kill switch reaches the daemons ``start_remote_daemon`` spawns.

    A daemon with the switch lifted asks the proxy for PyPI.  One started
    with the session's environment has the switch, and has asked for
    nothing by the time its first check has returned: the daemon says
    nothing when a check has run, so its observer does (``_CHECK_MARKER``).
    """
    proxy = _PypiStub(None, status=502)
    proxy.start()
    try:
        daemon = _start_proxied_daemon(tmp_path / "lifted", proxy, {_KILL_SWITCH: ""})
        try:
            deadline = time.monotonic() + 30
            while proxy.hits == 0:
                assert time.monotonic() < deadline, "the daemon with the check on never asked"
                time.sleep(0.05)
        finally:
            daemon.stop()
        asked = proxy.hits
        daemon = _start_proxied_daemon(tmp_path / "switched-off", proxy, {})
        try:
            assert psutil.Process(daemon.pid).environ().get(_KILL_SWITCH) == "1"
            deadline = time.monotonic() + 30
            while not (tmp_path / "switched-off" / _CHECK_MARKER).exists():
                assert time.monotonic() < deadline, "the daemon's first version check never ended"
                time.sleep(0.05)
            assert proxy.hits == asked
        finally:
            daemon.stop()
    finally:
        proxy.stop()


def test_the_pypi_stub_stops_once_an_announced_connection_is_gone() -> None:
    stub = _PypiStub(None)
    stub.start()
    assert stub._server is not None
    assert stops_after_stale_readiness(stub._server.server_address[1], stub.stop)


def test_the_pypi_stub_leaves_no_request_behind_its_stop() -> None:
    """A client that never finishes its request is hung up on: no thread and no socket is left."""
    stub = _PypiStub(None, status=502)
    stub.start()
    server = stub._server
    assert server is not None
    with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=10) as client:
        client.sendall(b"CONNECT pypi.org:443 HTTP/1.1\r\nHost: pypi.org:443\r\n")
        # The request is accepted: its thread waits for the end of the header.
        ((worker, _),) = wait_value(server.accepted.copy, "the stub to accept the client")
        assert worker.is_alive()
        stub.stop()
        assert not worker.is_alive()
        # The stub hung up without an answer, and without counting a request it never got.
        assert client.recv(1024) == b""
        assert stub.hits == 0


def test_compare_versions_ordering() -> None:
    assert ws._compare_versions("2026.6.10", "2026.6.9") == 1
    assert ws._compare_versions("2026.6.9", "2026.6.10") == -1
    assert ws._compare_versions("2026.6.9", "2026.6.9") == 0
    assert ws._compare_versions("2026.7", "2026.6.9") == 1
    assert ws._compare_versions("2026.6", "2026.6.0") == 0
    assert ws._compare_versions("bad", "2026.6.9") == 0

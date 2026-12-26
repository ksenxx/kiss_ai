# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from
# test_explorer_scm_commands and re-exported for pytest's collector)
"""E2E: a remote machine's chat says it is on its way while it is fetched.

A click on a CHATS-panel row of a remote machine opens a tab that shows
the task's text at once, but its transcript only after the daemon has
connected to the machine and the machine has replayed the chat, a few
round trips later.  Until then the tab shows "Loading the chat from
<machine>..." under the task panel; the line goes with the answer's
first frame (the tab's status), the transcript, or the error of a
machine that could not be reached.

The real remote webapp (an in-process ``RemoteAccessServer``) with a
real second daemon (:mod:`kiss.tests.remote_daemon`) registered as
machine ``box`` behind a TCP proxy that can hold every byte back, so
the test looks at the tab while the fetch is held; driven by headless
Chromium.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import socket
import sys
import threading
import warnings
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Browser, Page, sync_playwright

from kiss.agents.sorcar import machines as mach
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.remote_daemon import RemoteDaemon, forget_machines, start_remote_daemon
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    harness,  # noqa: F401  (module fixture)
)


@pytest.fixture(scope="module")
def browser():
    """One shared headless Chromium for every test in this module."""
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--ignore-certificate-errors"])
        yield b
        b.close()


class GateProxy:
    """A TCP proxy to ``host:port`` on its own loop thread that can hold every byte back."""

    def __init__(self, host: str, port: int) -> None:
        self.host, self.port = host, port
        self.loop = asyncio.new_event_loop()
        # asyncio accepts a connection in a callback and makes its transport in a
        # task.  Started eagerly, the task makes it within that callback.  Started
        # a turn of the loop later (the default), it can find the server closed by
        # :meth:`_close` in between: the server refuses the transport and asyncio
        # drops the socket unclosed, for the garbage collector to warn about.
        self.loop.set_task_factory(asyncio.eager_task_factory)
        self.flowing = asyncio.Event()
        self.flowing.set()
        self.handlers: set[asyncio.Task[None]] = set()
        self.thread = threading.Thread(
            target=self.loop.run_forever, daemon=True, name="gate-proxy",
        )
        self.thread.start()
        # Bound (port 0: the OS picks a port nobody holds) and serving before
        # the constructor returns: a bind error raises here, and the port is known.
        try:
            self.server = asyncio.run_coroutine_threadsafe(
                asyncio.start_server(self._handle, "127.0.0.1", 0), self.loop,
            ).result(30)
        except BaseException:
            self._end_loop()
            raise
        self.local_port: int = self.server.sockets[0].getsockname()[1]

    def hold(self) -> None:
        """Hold every byte arriving from now on until :meth:`release`.

        The loop runs its callbacks in order, so the hold is in effect
        before any byte a later action of the caller makes the peers send.
        """
        self.loop.call_soon_threadsafe(self.flowing.clear)

    def release(self) -> None:
        """Let the held bytes and every later one through."""
        self.loop.call_soon_threadsafe(self.flowing.set)

    async def _pump(self, src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
        try:
            while True:
                data = await src.read(65536)
                if not data:
                    break
                await self.flowing.wait()
                dst.write(data)
                await dst.drain()
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            dst.close()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if not self.server.is_serving():
            # Handed over after :meth:`_close` began, which does not wait for it.
            writer.transport.abort()
            return
        task = asyncio.current_task()
        assert task is not None
        self.handlers.add(task)
        writers = [writer]
        try:
            upstream_reader, upstream_writer = await asyncio.open_connection(self.host, self.port)
            writers.append(upstream_writer)
            await asyncio.gather(
                self._pump(reader, upstream_writer), self._pump(upstream_reader, writer),
            )
        except OSError:
            # Nothing listens behind the proxy (the daemon stopped): the
            # peer sees the connection dropped, as a dead host's would be.
            pass
        finally:
            if self.server.is_serving():
                for w in writers:
                    w.close()
            else:
                # Cancelled by :meth:`_close`: a graceful close would wait
                # for a peer that reads nothing, so drop the bytes and wait
                # until the sockets are closed, before the loop is.
                for w in writers:
                    w.transport.abort()
                for w in writers:
                    with contextlib.suppress(OSError):
                        await w.wait_closed()
            self.handlers.discard(task)

    async def _close(self) -> None:
        """Close the listener and every relayed connection, held ones too."""
        # Nothing is accepted from now on, and every accepted connection has its
        # transport (the loop's tasks start eagerly): ``wait_closed`` waits for
        # each, closed by its relay, cancelled below, or, if handed over after
        # this, by :meth:`_handle`.
        self.server.close()
        relays = list(self.handlers)
        for task in relays:
            task.cancel()
        await asyncio.gather(*relays, return_exceptions=True)
        await self.server.wait_closed()

    def _end_loop(self) -> None:
        """Stop the loop, wait for its thread and close it."""
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(10)
        assert not self.thread.is_alive(), "the gate proxy's loop did not stop"
        self.loop.close()

    def stop(self) -> None:
        """Close the proxy and its loop."""
        try:
            asyncio.run_coroutine_threadsafe(self._close(), self.loop).result(10)
        finally:
            self._end_loop()


class Box:
    """The remote daemon ``box`` (behind the gate proxy) and its seeded chats."""

    def __init__(self, home: Path, cleanup: contextlib.ExitStack) -> None:
        self.daemon: RemoteDaemon = start_remote_daemon(
            home, password="pw-box",
            # One chat per test: a tab opened for a chat stays in this
            # daemon's registry after its page is gone, and a later page
            # adopts it, so a second click on the same chat would show
            # that tab instead of fetching the chat.
            seed=[
                {"chat_id": f"box-chat-{n}", "task": f"Box task {n}", "result": "done"}
                for n in (1, 2)
            ],
        )
        cleanup.callback(self.daemon.stop)
        target = urlsplit(self.daemon.url)
        self.proxy = GateProxy(str(target.hostname), int(target.port or 0))
        cleanup.callback(self.proxy.stop)
        url = self.daemon.url.replace(f":{target.port}", f":{self.proxy.local_port}")
        forget_machines()
        mach.add_and_introduce("box", url, "pw-box")


@pytest.fixture
def box(harness: ExplorerHarness, tmp_path: Path) -> Iterator[Box]:
    """A box of each test's own: the out-of-reach test kills its daemon."""
    with contextlib.ExitStack() as cleanup:
        cleanup.callback(forget_machines)
        yield Box(tmp_path / "box-home", cleanup)


def _open(browser: Browser, harness: ExplorerHarness) -> Page:
    context = browser.new_context(
        ignore_https_errors=True, viewport={"width": 1280, "height": 900},
        service_workers="block",
    )
    try:
        context.add_init_script("localStorage.setItem('kissTipsOptOut', '1');")
        page = context.new_page()
        goto_retrying_network_change(page, harness.base_url + "/")
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        page.wait_for_selector(
            "#history-list .sidebar-item[data-machine='box']", state="attached", timeout=30000,
        )
    except BaseException:
        context.close()
        raise
    return page


def _click_box_chat(page: Page, chat_id: str) -> None:
    group = page.locator(
        f"#history-list .history-chat-group[data-chat-id='{chat_id}']",
        has=page.locator(".sidebar-item[data-machine='box']"),
    )
    group.locator(".history-chat-header").click(timeout=20000)


def test_the_tab_says_the_chat_is_on_its_way_until_it_arrives(
    browser: Browser, harness: ExplorerHarness, box: Box,
) -> None:
    page = _open(browser, harness)
    try:
        loader = page.locator("#output #remote-chat-loader")
        # Nothing box answers gets through while the tab is looked at.
        box.proxy.hold()
        try:
            _click_box_chat(page, "box-chat-1")
            loader.wait_for(state="visible", timeout=5000)
            assert loader.text_content() == "Loading the chat from box\u2026"
            # Under the task panel, not in its place.
            assert page.locator("#output .task-panel").count() == 1
        finally:
            box.proxy.release()
        # Once the answer arrives the line is gone and the chat is bound to box.
        loader.wait_for(state="detached", timeout=30000)
        page.wait_for_function(
            "() => document.getElementById('chat-machine').value === 'box'", timeout=20000,
        )
        assert page.locator("#output #remote-chat-loader").count() == 0
    finally:
        page.context.close()


def test_the_line_goes_with_the_error_of_a_machine_out_of_reach(
    browser: Browser, harness: ExplorerHarness, box: Box,
) -> None:
    page = _open(browser, harness)
    box.daemon.stop()
    try:
        _click_box_chat(page, "box-chat-2")
        error = page.locator("#output .ev.err")
        error.first.wait_for(state="visible", timeout=30000)
        assert "box" in str(error.first.text_content())
        assert page.locator("#output #remote-chat-loader").count() == 0
    finally:
        page.context.close()


def _resource_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    gc.collect()
    return [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)]


# Before 3.15.3 asyncio does not close a connection it accepted just before its
# server closed: giving it a transport fails (``Server._attach`` asserts the
# server open) and the socket is left to the collector, whatever the proxy does.
@pytest.mark.skipif(
    sys.version_info < (3, 15, 3),
    reason="asyncio leaks a connection accepted as its server closes before Python 3.15.3",
)
def test_the_proxy_stops_with_a_connection_it_has_just_accepted() -> None:
    # What an earlier test left for the collector (a ``Popen`` nobody waited for, held by a
    # cycle) warns when it is collected: that is before the watch begins, not in it.
    gc.collect()
    with socket.create_server(("127.0.0.1", 0)) as upstream, warnings.catch_warnings(
        record=True,
    ) as caught:
        warnings.simplefilter("always", ResourceWarning)
        for _ in range(50):
            proxy = GateProxy("127.0.0.1", upstream.getsockname()[1])
            with socket.create_connection(("127.0.0.1", proxy.local_port)):
                proxy.stop()
        assert _resource_warnings(caught) == []


def _read_to_end(sock: socket.socket) -> None:
    """Read *sock* until its peer is gone; time out if the peer still holds it."""
    sock.settimeout(10)
    with contextlib.suppress(ConnectionResetError):
        while sock.recv(1 << 20):
            pass


def test_the_proxy_stops_with_bytes_its_peer_does_not_read() -> None:
    gc.collect()  # what earlier tests left warns here, not in the watch (as above)
    with socket.socket() as listener, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(10)
        proxy = GateProxy("127.0.0.1", listener.getsockname()[1])
        try:
            client = socket.create_connection(("127.0.0.1", proxy.local_port))
            upstream, _ = listener.accept()
        except BaseException:
            proxy.stop()
            raise
        with client, upstream:
            # The upstream peer reads nothing: the proxy's buffer to it fills
            # and the proxy stops reading the client, until a send blocks.
            client.settimeout(1)
            with contextlib.suppress(TimeoutError):
                while True:
                    client.sendall(b"x" * 65536)
            proxy.stop()
            _read_to_end(upstream)
            _read_to_end(client)
        assert _resource_warnings(caught) == []

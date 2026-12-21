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
  elsewhere.  A task is submitted over a peer
  and its work runs on the daemon's real task thread (the model loop is
  the only thing stood in for, as in the other server suites).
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
import http.client
import json
import logging
import shutil
import socket
import stat
import struct
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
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
    web_stealth,
)
from kiss.agents.sorcar import machines as mach
from kiss.agents.sorcar.chrome_bridge import ChromeBridgeError
from kiss.agents.third_party_agents._device_auth import LoopbackPkceSession, PkceProvider
from kiss.core import pqc
from kiss.core.browser_handoff import (
    BROWSER_TAB,
    DEFAULT_BROWSER,
    MY_CHROME,
    my_chrome_tab,
    open_for_user,
    release_loopback_port,
)
from kiss.core.user_config import CONFIG_PATH, save_config
from kiss.server import agent_state, user_browser
from kiss.server.web_server import RemoteAccessServer
from kiss.tests import link_stand_in
from kiss.tests.agents.sorcar.test_chrome_bridge import ExtensionPeer
from kiss.tests.conftest import find_free_port, posix_only
from kiss.tests.local_ws import fake_daemon
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.conftest import (
    FORWARDED_VISITOR,
    patch_sorcar_parent_run,
    redirect_persistence,
    restore_persistence,
    restore_sorcar_parent_run,
)

pytestmark = posix_only("the $BROWSER recorder is a shell script")

PASSWORD = "pw-relay"


def wait_for(predicate: Callable[[], Any], timeout: float = 30.0, what: str = "") -> Any:
    """Poll *predicate* until it is truthy and return its value; fail with *what* on timeout."""
    deadline = time.monotonic() + timeout
    while True:
        found = predicate()
        if found:
            return found
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}; last={found!r}")
        time.sleep(0.02)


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
        found: list[dict[str, Any]] = wait_for(
            partial(self.of_kind, kind, **fields), timeout, f"a {kind} frame {fields or ''}",
        )
        return found[0]

    def relay_frames(self) -> list[dict[str, Any]]:
        """Return every frame of the relay protocol this end was sent."""
        return [f for f in list(self.frames) if str(f.get("type", "")).startswith("user")]


class LoopThread:
    """An asyncio loop running on a thread of its own."""

    def __init__(self, name: str) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, name=name, daemon=True)
        self._thread.start()

    def call(self, coroutine: Any, timeout: float = 120) -> Any:
        """Run *coroutine* on the loop and return its result."""
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(timeout)

    def stop(self) -> None:
        """Stop the loop and its thread."""
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(10)
        self.loop.close()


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
        self._ws = cast(machine_channel.SealedClientConnection, connect(
            url, compression=None, max_size=None,
            create_connection=machine_channel.SealedClientConnection, **connect_args,
        ))
        self._password = str(auth.get("password") or "")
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
        self._reader = threading.Thread(target=self._read, name="test-peer", daemon=True)
        self._reader.start()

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
    on the daemon's task thread, in place of the model loop.
    """

    def __init__(self, tmp: Path) -> None:
        super().__init__("test-daemon-loop")
        self.after_stop: list[Callable[[], None]] = []
        self.work_dir = tmp / "work"
        self.work_dir.mkdir()
        self.endpoint_file = tmp / "sorcar-local.json"
        self._saved_config = CONFIG_PATH.read_text() if CONFIG_PATH.exists() else None
        save_config({"remote_password": PASSWORD})
        self._saved_persistence = redirect_persistence(tmp)
        self._work: dict[str, tuple[Callable[[], Any], Future[Any]]] = {}
        self._original_run = patch_sorcar_parent_run(self._run)
        self.peers: list[Peer] = []
        self._machine_keys: dict[str, pqc.SignKey] = {}
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=find_free_port(), work_dir=str(self.work_dir),
            use_tunnel=False, url_file=tmp / "remote-url.json",
            local_endpoint_file=self.endpoint_file,
        )
        self.port = self.server.port
        self.url = f"ws://127.0.0.1:{self.port}/ws"
        self.call(self.server.start_async())

    def stop(self) -> None:
        """Close the peers, stop the daemon and put the process's state back."""
        for peer in self.peers:
            peer.close()
        try:
            self.call(self.server.stop_async())
        finally:
            super().stop()
            web_stealth.stop_virtual_display()  # the display of the Browser tab some tests open
            for cleanup in self.after_stop:
                cleanup()
            restore_sorcar_parent_run(self._original_run)
            agent_state.agent_states.clear()
            mach.save_machines([])  # the machines whose streams connected
            restore_persistence(self._saved_persistence)
            if self._saved_config is not None:
                CONFIG_PATH.write_text(self._saved_config)
            else:
                CONFIG_PATH.unlink(missing_ok=True)

    def _watchers(self) -> int:
        return len(self.server.user_browser._watchers)

    def _connect(self, watcher: bool, make: Callable[[], Peer]) -> Peer:
        """Connect a peer, kept for the teardown; a watcher once the daemon recorded it."""
        before = self._watchers()
        peer = make()
        self.peers.append(peer)
        if watcher:
            wait_for(lambda: self._watchers() > before, what="the daemon to record the peer")
        return peer

    def stream(self, daemon_id: str) -> Peer:
        """Connect as a stream of the daemon *daemon_id*, a machine registered here by that name.

        The stream is that machine's link: its sealed finish announces
        the capability as *daemon_id*, and the daemon admits it by the
        machine's key, which is registered the first time it connects.
        """
        key = self._machine_keys.get(daemon_id)
        if key is None:
            key = self._machine_keys[daemon_id] = pqc.new_sign_key()
            entry = mach.Machine(daemon_id, key=machine_channel.encoded(key.public))
            mach.save_machines([*mach.load_machines(), entry])
        auth = {"parts": True, "userBrowser": daemon_id}
        return self._connect(True, partial(Peer, self.url, auth, key))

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

    def task(
        self, peer: Peer, tab_id: str, work: Callable[[], Any], **fields: Any,
    ) -> Future[Any]:
        """Submit a task on *tab_id* over *peer*; ``work()`` runs on this daemon's task thread.

        Args:
            peer: The connection the ``submit`` is sent on (a client of
                another daemon, with ``machine=`` naming this one).
            tab_id: The chat tab.
            work: What the task does in place of its model loop.
            fields: More fields of the ``submit``.

        Returns:
            The future of what ``work()`` returns or raises.
        """
        prompt = f"work-{uuid.uuid4().hex}"
        outcome: Future[Any] = Future()
        self._work[prompt] = (work, outcome)
        peer.send({
            "type": "submit", "prompt": prompt, "model": "", "attachments": [],
            "workDir": str(self.work_dir), "tabId": tab_id, **fields,
        })
        return outcome

    def _run(self, agent: Any, **kwargs: Any) -> str:
        """Stand-in for a task's model loop: run the work queued for its prompt."""
        prompt = str(kwargs.get("prompt_template", ""))
        for marker in list(self._work):
            if marker in prompt:
                work, outcome = self._work.pop(marker)
                try:
                    outcome.set_result(work())
                except BaseException as exc:  # noqa: BLE001 - handed to the test
                    outcome.set_exception(exc)
                    if not isinstance(exc, Exception):
                        raise  # a Stop: the daemon's to finish the task with
        agent.total_tokens_used = 5
        agent.budget_used = 0.001
        agent.total_steps = 1
        raw = "success: true\nis_continue: false\nsummary: done\n"
        printer = kwargs.get("printer") or getattr(agent, "printer", None)
        if printer is not None:
            printer.print(raw, type="result", step_count=1, total_tokens=5, cost="$0.0010")
        return raw


class RedirectListener(ThreadingHTTPServer):
    """Stands in for a connector's loopback redirect listener on the task's machine."""

    def __init__(self, status: int = 200, body: bytes = b"<p>Signed in.</p>",
                 content_type: str | None = "text/html") -> None:
        super().__init__(("127.0.0.1", 0), _RedirectHandler)
        self.status, self.body, self.content_type = status, body, content_type
        self.requests: list[tuple[str, dict[str, str]]] = []
        self.answered = 0
        self.proceed = threading.Event()  # cleared: the listener holds its answers
        self.proceed.set()
        threading.Thread(target=self.serve_forever, name="test-redirect", daemon=True).start()

    def stop(self) -> None:
        """Stop serving and close the socket."""
        self.shutdown()
        self.server_close()


class _RedirectHandler(BaseHTTPRequestHandler):
    server: RedirectListener  # type: ignore[assignment]

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        self.server.requests.append((self.path, dict(self.headers.items())))
        self.server.proceed.wait(60)
        self.send_response(self.server.status)
        if self.server.content_type is not None:
            self.send_header("Content-Type", self.server.content_type)
        self.send_header("Content-Length", str(len(self.server.body)))
        self.end_headers()
        self.wfile.write(self.server.body)
        self.server.answered += 1

    def log_message(self, *_args: Any) -> None:  # type: ignore[override]
        pass


class TrickleListener:
    """A listener that answers a GET with a header that comes a byte at a time, for a minute."""

    def __init__(self) -> None:
        self._listening = socket.create_server(("127.0.0.1", 0))
        self.port: int = self._listening.getsockname()[1]
        threading.Thread(target=self._serve, name="test-trickle", daemon=True).start()

    def _serve(self) -> None:
        try:
            asking, _ = self._listening.accept()
            with asking:
                asking.recv(65536)
                for byte in b"HTTP/1.0 200 OK\r\nX-Slow: " + b"a" * 1200:
                    asking.sendall(bytes([byte]))
                    time.sleep(0.05)
        except OSError:
            pass  # the one who asked went away, or the listener was stopped

    def stop(self) -> None:
        """Close the listening socket."""
        self._listening.close()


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
def daemon(tmp_path: Path) -> Iterator[Daemon]:
    """This process's daemon, stopped after the test."""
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
        wait_for(lambda: not any(w.requests for w in watchers.values()), what="the request to go")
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
        wait_for(lambda: chrome_bridge.connected_bridge() is None, what="the extension to leave")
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
        wait_for(daemon.server.user_browser.watched_only_from_elsewhere, what="the page to go")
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

        def call(action: str) -> Any:
            try:
                return my_chrome.call(action, {"n": 1}, 0.5)
            except ChromeBridgeError as exc:
                return f"error: {exc}"

        def answer(action: str, *pieces: str) -> None:
            ask = mac.wait("userChromeCall", action=action)
            assert (ask["args"], ask["timeout"]) == ({"n": 1}, 0.5)
            for index, piece in enumerate(pieces):
                if index:
                    time.sleep(0.8)
                mac.send({
                    "type": "userChromeResult", "requestId": ask["requestId"],
                    "data": piece, "more": index < len(pieces) - 1,
                })

        # The last piece comes 1.6 s after the first: past the wait for
        # the answer to begin, within the time an answer that began has.
        done = daemon.task(mac, "tab-1", partial(call, "list_tabs"))
        text = json.dumps({"result": [{"id": 3, "title": "Inbox"}]})
        answer("list_tabs", text[:9], text[9:20], text[20:])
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
        done = daemon.task(mac, "tab-1", partial(call, "click"))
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
        done = daemon.task(mac, "tab-1", partial(call, "evaluate"))
        ask = mac.wait("userChromeCall", action="evaluate")
        mac.send({
            "type": "userChromeResult", "requestId": ask["requestId"], "data": "{", "more": True,
        })
        assert "did not answer" in done.result(60)
        # A piece that comes after the wait ended is dropped.
        mac.send({"type": "userChromeResult", "requestId": ask["requestId"], "data": "}"})
        mac.send({"type": "userBrowserOpened", "requestId": "nobody-waits", "surface": MY_CHROME})

        done = daemon.task(mac, "tab-1", partial(call, "navigate"))
        mac.wait("userChromeCall", action="navigate")
        started = time.monotonic()
        mac.close()
        assert "did not answer" in done.result(60)
        assert time.monotonic() - started < 5

    def test_off_a_task_thread_one_daemon_is_asked_and_two_are_not(
        self, daemon: Daemon, recorder: Path,
    ) -> None:
        """A sign-in opened by a helper thread goes to the only daemon; with two, to neither."""
        daemon.page()
        mac = daemon.stream("mac")
        views = daemon.stream("mac")  # the same daemon's stream of the machine's views
        only = page_url("only")
        done: Future[str] = Future()
        threading.Thread(target=lambda: done.set_result(open_for_user(only)), daemon=True).start()
        answer_open(views, only, DEFAULT_BROWSER)  # the stream that connected last
        assert done.result(30) == DEFAULT_BROWSER
        assert mac.relay_frames() == [] and opened(recorder) == []

        with pytest.raises(my_chrome.NotRelayed):
            # A task shown in no tab of a stream's: its user sits here.
            daemon.task(daemon.page(), "tab-here", partial(
                daemon.server.user_browser.call, "list_tabs", {}, 5,
            )).result(60)

        linux = daemon.stream("linux-box")
        two = page_url("two")
        assert open_for_user(two) == DEFAULT_BROWSER
        assert opened(recorder) == [two]
        assert linux.relay_frames() == [] and len(views.relay_frames()) == 1

    def test_a_sub_agent_s_page_goes_where_its_parent_is_shown(self, daemon: Daemon) -> None:
        """A child task is watched by its dispatcher only: its page goes where its ancestor is."""
        from kiss.agents.sorcar import daemon_client

        mac = daemon.stream("mac")
        url = page_url("child")
        child: Future[str] = Future()

        def parent() -> None:
            # What ``run_agent`` does: a task of its own, in a tab no page shows.
            prompt = f"work-{uuid.uuid4().hex}"
            daemon._work[prompt] = (partial(open_for_user, url), child)
            daemon_client.run(
                prompt, work_dir=str(daemon.work_dir),
                parent_task_id=daemon.server._printer.thread_binding(),
                parent_tab_id="tab-1", endpoint_file=daemon.endpoint_file, timeout=60,
            )

        done = daemon.task(mac, "tab-1", parent)
        answer_open(mac, url, DEFAULT_BROWSER)
        assert child.result(60) == DEFAULT_BROWSER
        done.result(60)

    def test_a_redirect_is_served_only_for_a_port_this_daemon_named(
        self, daemon: Daemon, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The GET the other daemon forwards is made on this machine's loopback, within bounds."""
        listener = RedirectListener()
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

        # The leave to forward ends by itself.
        monkeypatch.setattr(user_browser, "GRANT_SECS", 0.3)
        brief = RedirectListener()
        try:
            url = page_url("brief", brief.server_port)
            done = daemon.task(mac, "tab-1", partial(open_for_user, url))
            answer_open(mac, url, DEFAULT_BROWSER)
            assert done.result(60) == DEFAULT_BROWSER
            assert get(mac, brief.server_port, "/callback")[0] == 200
            time.sleep(0.4)
            assert get(mac, brief.server_port, "/callback")[0] == 403
        finally:
            brief.stop()

    def test_forwarded_gets_are_bounded_in_number_and_in_time(
        self, daemon: Daemon, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A few at a time for a connection; a listener that answers a byte at a time is cut off."""
        listener, trickle = RedirectListener(), TrickleListener()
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
            wait_for(lambda: len(listener.requests) == len(held), what="the GETs at the listener")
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
            wait_for(lambda: listener.requests[-1][0] == "/orphan", what="the GET at the listener")
            mac.close()
            watchers = daemon.server.user_browser._watchers
            wait_for(lambda: not watchers, what="the daemon to forget the stream")
            listener.proceed.set()
            wait_for(lambda: listener.answered == len(held) + 2, what="the listener's answer")
            again = daemon.stream("mac")
            assert status(again, ask(again, port, "/callback")) == 403
        finally:
            listener.proceed.set()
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

    def __init__(self, tmp: Path) -> None:
        super().__init__("test-stand-in")
        tmp.mkdir()
        self.sockets: list[StandInSocket] = []
        self._key = pqc.new_sign_key()
        self._serving = fake_daemon(tmp, self._serve, answer_auth=False)
        endpoint = local_endpoint.read_endpoint(self.call(self._serving.__aenter__()))
        assert endpoint is not None
        self.machine = mach.Machine(
            name="box", url=f"https://127.0.0.1:{urlsplit(endpoint.url).port}",
            key=machine_channel.encoded(self._key.public),
        )
        self.machine.cert_file().parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(tmp / "ca.pem", self.machine.cert_file())
        mach.save_machines([self.machine])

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

    def open(self, dialled: StandInSocket, url: Any) -> tuple[str, int]:
        """Ask the daemon to open *url*; return the surface and Chrome tab it answers."""
        request_id = uuid.uuid4().hex
        self.send(dialled, {"type": "userBrowserOpen", "requestId": request_id, "url": url})
        answer = dialled.wait("userBrowserOpened", requestId=request_id)
        return answer["surface"], answer["chromeTab"]

    def chrome(
        self, dialled: StandInSocket, action: str, args: dict[str, Any], timeout: Any = 5.0,
    ) -> tuple[dict[str, Any], int]:
        """Ask for a Chrome call; return the answer's payload and the number of its pieces."""
        request_id = uuid.uuid4().hex
        self.send(dialled, {
            "type": "userChromeCall", "requestId": request_id,
            "action": action, "args": args, "timeout": timeout,
        })
        dialled.wait("userChromeResult", requestId=request_id, more=False)
        pieces = dialled.of_kind("userChromeResult", requestId=request_id)
        assert [p["more"] for p in pieces] == [True] * (len(pieces) - 1) + [False]
        return json.loads("".join(p["data"] for p in pieces)), len(pieces)

    def drop(self, dialled: StandInSocket) -> None:
        """Close *dialled*, as a daemon that went away."""
        self.call(dialled.ws.close())

    def stop(self) -> None:
        """Forget the machine and stop serving."""
        mach.close_links()
        mach.save_machines([])
        self.machine.cert_file().unlink(missing_ok=True)
        self.call(self._serving.__aexit__(None, None, None))
        super().stop()


@pytest.fixture
def box(daemon: Daemon, tmp_path: Path) -> StandIn:
    """The stand-in for a registered machine's daemon; stopped after this process's daemon."""
    stand_in = StandIn(tmp_path / "box")
    daemon.after_stop.append(stand_in.stop)
    return stand_in


def bind(daemon: Daemon, box: StandIn, page: Peer) -> StandInSocket:
    """Have *page* submit a task on a tab bound to the machine; return the tab's stream there."""
    page.send({
        "type": "submit", "prompt": "sign me in", "model": "", "attachments": [],
        "workDir": str(daemon.work_dir), "tabId": "tab-1", "machine": "box",
    })
    stream: StandInSocket = wait_for(box.tab_stream, what="the tab's stream at the machine")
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
        links = wait_for(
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
        wait_for(lambda: chrome_bridge.connected_bridge() is None, what="the extension to leave")
        # Every other frame of the machine's still reaches the page.
        box.send(stream, {"type": "notice", "tabId": "tab-1", "text": "from the machine"})
        page.wait("notice", text="from the machine")

        # Watched only from elsewhere (a phone through this daemon's
        # tunnel): its default browser is where nobody looks.
        daemon.viewer()
        page.close()
        wait_for(daemon.server.user_browser.watched_only_from_elsewhere, what="the page to go")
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
            wait_for(lambda: "Serving userChromeCall failed" in caplog.text, what="the drop")
            assert stream.of_kind("userChromeResult", requestId="odd") == []

            asked = len(seen)
            save_config({"remote_password": PASSWORD, "chrome_bridge": False})
            payload, _ = box.chrome(stream, "list_tabs", {})
            assert "switched off" in payload["error"] and len(seen) == asked
        finally:
            peer.close()
        assert page.relay_frames() == []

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
                box.send(stream, {**call, "requestId": "first"})
                assert asked.wait(30)
                box.send(stream, {**call, "requestId": "second"})
                wait_for(lambda: "userChromeCall dropped" in caplog.text, what="the drop")
                box.drop(stream)
                time.sleep(1.0)  # the stream has ended here by the time the call returns
                release.set()
                wait_for(lambda: "was not sent" in caplog.text, what="the unsent answer")
        finally:
            release.set()
            peer.close()
        assert stream.of_kind("userChromeResult") == []

    def test_a_loopback_redirect_is_forwarded_to_the_task_s_machine(
        self, daemon: Daemon, box: StandIn, recorder: Path, monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        """This machine listens on the redirect's port and answers what the task's machine does."""
        monkeypatch.setattr(user_browser, "LOOPBACK_REPLY_SECS", 1.0)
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
        browser = socket.create_connection(("127.0.0.1", port), 10)
        browser.sendall(b"GET /callback?hung=up HTTP/1.1\r\nHost: localhost\r\n\r\n")
        forwarded = stream.wait("userBrowserLoopback", target="/callback?hung=up")
        browser.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        browser.close()  # a reset: writing the answer fails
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
        wait_for(partial(port_is_free, port), what="the listener to close after the success")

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

        # The listener ends by itself ...
        monkeypatch.setattr(user_browser, "GRANT_SECS", 0.5)
        brief = find_free_port()
        assert box.open(stream, page_url("brief", brief)) == (DEFAULT_BROWSER, 0)
        assert not port_is_free(brief)
        wait_for(partial(port_is_free, brief), what="the listener to end by itself")
        # ... and with its stream, not with another one of the machine's.
        monkeypatch.setattr(user_browser, "GRANT_SECS", 1800.0)
        monkeypatch.setattr(user_browser, "LOOPBACK_REPLY_SECS", 60.0)
        last, slow, dripped = find_free_port(), find_free_port(), find_free_port()
        for name, asked_port in (("last", last), ("slow", slow), ("dripped", dripped)):
            assert box.open(stream, page_url(name, asked_port)) == (DEFAULT_BROWSER, 0)
        views = wait_for(
            lambda: [s for s in list(box.sockets) if not s.auth["link"] and s is not stream],
            what="the stream of the machine's views",
        )
        box.drop(views[0])
        time.sleep(0.6)
        assert not port_is_free(last)
        # The GET waiting on the stream is answered at once.  One whose
        # request is still coming in is refused when it is complete:
        # the listener serves it before it looks at the time again.
        waiting = fetch(last, "/callback?code=late")
        stream.wait("userBrowserLoopback", target="/callback?code=late")
        with (
            socket.create_connection(("127.0.0.1", slow), 10) as browser,
            socket.create_connection(("127.0.0.1", dripped), 10) as dripping,
        ):
            browser.sendall(b"GET /callback?code=slow HTTP/1.1\r\nHost: localhost\r\n")
            dripping.sendall(b"GET /callback?code=dripped HTTP/1.1\r\nX-Slow: ")
            time.sleep(0.5)  # both listeners are reading their request by now
            started = time.monotonic()
            box.drop(stream)
            assert waiting.result(30)[0] == 502 and time.monotonic() - started < 10
            browser.sendall(b"\r\n")
            assert browser.recv(4096).startswith(b"HTTP/1.0 502")
            # A request that comes a byte at a time has its time in all:
            # its listener sees the stream's end when that time is up.
            while not port_is_free(dripped):
                assert time.monotonic() - started < 30, "a slow request holds its listener"
                with contextlib.suppress(OSError):  # the listener closed the connection
                    dripping.sendall(b"a")
                time.sleep(0.1)
        assert stream.of_kind("userBrowserLoopback", target="/callback?code=slow") == []
        for port in (last, slow):
            wait_for(partial(port_is_free, port), what="the listener to close with its stream")
        # A request that reaches its worker thread after the stream
        # ended listens nowhere: nothing would close the listener.
        answers: list[dict[str, Any]] = []
        ended = user_browser.StreamHost(answers.append)
        ended.close()
        late = find_free_port()
        ended.handle(
            {"type": "userBrowserOpen", "requestId": "late", "url": page_url("late", late)},
        )
        wait_for(lambda: answers, what="the answer to the late request")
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
        wait_for(partial(port_is_free, port), what="the forwarder to end with its GET")
        # A process whose daemon is gone has nobody to ask: a listener ends with its stream.
        assert box.open(stream, page_url("kept", port)) == (DEFAULT_BROWSER, 0)
        daemon.server.user_browser.uninstall()
        release_loopback_port(port)
        assert not port_is_free(port)


class TestTwoDaemons:
    """R is this process's daemon; L is a second real daemon, in its own process."""

    def test_the_page_and_the_chrome_call_land_on_the_user_s_machine(
        self, daemon: Daemon, tmp_path: Path,
    ) -> None:
        """A chat tab of L bound to R: R's sign-in opens in L's browser, then in L's Chrome."""
        user_home = tmp_path / "mac-user"
        user_home.mkdir()
        env = {"HOME": str(user_home)}
        log = make_recorder(user_home, env.__setitem__)
        mac = start_remote_daemon(tmp_path / "mac" / "kiss", env=env)
        try:
            page = Peer.local(mac.home / local_endpoint.LOCAL_ENDPOINT_FILE)
            page.send({
                "type": "machineAction", "action": "add", "name": "box",
                "address": f"https://127.0.0.1:{daemon.port}", "machinePassword": PASSWORD,
            })
            assert page.wait("machines", timeout=60)["error"] == ""

            url = page_url("two-daemons")
            done = daemon.task(page, "tab-1", partial(open_for_user, url), machine="box")
            assert done.result(120) == DEFAULT_BROWSER
            wait_for(lambda: opened(log) == [url], what="the page in the user's default browser")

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
            page.close()
        finally:
            mac.stop()

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Harness of the multi-user tests: one daemon, a stand-in tunnel server, real pages.

The daemon is a real ``RemoteAccessServer`` in a KISS home of the test's
own, with a remote password, signed in to the tunnel server as
:data:`OWNER`.  The tunnel server's visitor API is the scripted HTTP server
of ``test_visitor_login`` on a real socket.  A :class:`Page` is a real
websocket that reaches the daemon as a visitor from the Internet does (with
``X-Forwarded-For``, as a tunnel's client hands a visitor's requests over)
and sends its credential in every frame, as ``transport.js`` does.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import http.client
import json
import threading
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

import pytest
import websockets
from websockets.asyncio.client import ClientConnection, connect
from websockets.typing import Origin

from kiss.core import sandbox
from kiss.core.user_config import save_config
from kiss.server import visitor_login, web_server
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server._ntfy_emulator import unroutable_base_url
from kiss.tests.server.conftest import find_free_port, sign_in
from kiss.tests.server.test_visitor_login import PASSWORD, POLL, _Relay

OWNER = "owner@example.com"
"""The account the machine is signed in to the tunnel server with (``conftest.sign_in``)."""
GUEST = "guest@example.org"
"""A user the owner lets sign in."""
EVENT_SECONDS = 30.0
"""How long a page waits for an event it expects."""

needs_sandbox = pytest.mark.skipif(
    sandbox.available() != "", reason=f"no sandbox on this machine: {sandbox.available()}"
)
"""Mark of a test in which a guest's task runs or a guest's command opens the guest's store.

A machine that cannot confine a guest's programs (Windows has no sandbox) turns both down
with ``sandbox.available()`` as the reason, the task where it starts
(``task_runner._sender_context``) and the command at the door (``sorcar._held``), before
anything such a test is about.  The tests of what a guest is shown or refused without
either run on every machine.
"""


class Page:
    """A page of the web app opened from the Internet.

    Attributes:
        socket: Its websocket, authenticated.
        credential: What it sends as ``password`` in every frame: the remote
            password, or the session token of an allowed user.
    """

    def __init__(self, socket: ClientConnection, credential: str) -> None:
        self.socket = socket
        self.credential = credential

    async def send(self, kind: str = "", /, **fields: Any) -> None:
        """Send the command *kind* with *fields* and the credential.

        The command is named by position, so that one of its fields can be
        called ``kind`` (a ``setShare``), or as ``kind=`` when none is.
        """
        name = kind or fields.pop("kind")
        await self.socket.send(json.dumps({"type": name, **fields, "password": self.credential}))

    async def event(self, kind: str, /, **fields: Any) -> dict[str, Any]:
        """Return the next event of type *kind* whose *fields* are as given.

        Without its ``ts``, the time every event is stamped with.  The
        events before it are dropped.  Fails after :data:`EVENT_SECONDS`.
        """
        async with asyncio.timeout(EVENT_SECONDS):
            while True:
                event = json.loads(await self.socket.recv())
                if event.get("type") == kind and all(
                    event.get(name) == value for name, value in fields.items()
                ):
                    event.pop("ts", None)
                    return dict(event)

    async def users(self, *listed: tuple[str, bool]) -> dict[str, Any]:
        """Return the next ``users`` event that lists exactly *listed*.

        Args:
            listed: The ``(address, online)`` of each user, in the event's order.
        """
        while True:
            event = await self.event("users")
            if [(row["email"], row["online"]) for row in event["users"]] == list(listed):
                return event

    async def shut_out(self) -> dict[str, Any]:
        """Return the last event the daemon sent before it closed the socket."""
        last: dict[str, Any] = {}
        try:
            async with asyncio.timeout(EVENT_SECONDS):
                while True:
                    last = json.loads(await self.socket.recv())
        except websockets.exceptions.ConnectionClosed:
            return last


class UsersCase(IsolatedAsyncioTestCase):
    """A daemon with a remote password in a KISS home signed in to a stand-in tunnel server.

    Attributes:
        home: The KISS home.
        tmp_path: A directory of the test's own.
        jobs: The directory of the jobs whose trajectories the daemon serves: empty.
        caplog: The log of the test.
        relay: The tunnel server's visitor API.
        server: The daemon; :meth:`start_daemon` replaces it.
    """

    @pytest.fixture(autouse=True)
    def _fixtures(
        self, kiss_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A remote password, a tunnel server, and a KISS home signed in to it."""
        for name in ("KISS_RELAY_URL", "KISS_RELAY_NAME", "KISS_RELAY_LOGIN_PROVIDER"):
            monkeypatch.delenv(name, raising=False)
        self.home, self.tmp_path, self.caplog = kiss_home, tmp_path, caplog
        # The trajectory data the daemon serves is that of a directory of the test's own.
        # The jobs of the checkout the tests run from are found by a walk of all of it,
        # which a request for them (jobs_status) waits out: minutes in a large checkout.
        self.jobs = tmp_path / "jobs"
        self.jobs.mkdir()
        monkeypatch.setattr(web_server, "get_jobs_root", lambda: self.jobs)
        self.relay = self.make_relay()
        threading.Thread(target=self.relay.serve_forever, daemon=True).start()
        save_config({
            "remote_password": PASSWORD, "kiss_relay_url": self.relay.url, **self.settings(),
        })
        sign_in(kiss_home, relay=self.relay.url)
        self._visitors = 0

    def settings(self) -> dict[str, Any]:
        """Return what ``config.json`` holds at the start besides the password: nothing."""
        return {}

    def make_relay(self) -> _Relay:
        """Return the stand-in tunnel server of the test: its visitor API alone."""
        return _Relay()

    async def asyncSetUp(self) -> None:
        """Start the daemon."""
        self.addCleanup(self.relay.server_close)
        self.addCleanup(self.relay.shutdown)
        await self.start_daemon()

    async def start_daemon(self) -> None:
        """Start a daemon on the home, without a tunnel: its visitors come over loopback."""
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=find_free_port(),
            work_dir=str(self.tmp_path),
            use_tunnel=False,
            url_file=self.tmp_path / "remote-url.json",
            local_endpoint_file=self.tmp_path / "local-endpoint.json",
            ntfy_base_url=unroutable_base_url(),
            scheduler=False,
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    async def _socket(self, visitor: str, path: str = "/ws") -> ClientConnection:
        """Open the socket at *path* (the web app's) as the visitor at address *visitor*.

        It keeps every event until the test reads it (``max_queue``): a page that stopped
        reading at sixteen unread events would never see the daemon answer its close.
        """
        socket = await connect(
            f"ws://box.example.test{path}",
            host="127.0.0.1",
            port=self.server.port,
            origin=Origin("https://box.example.test"),
            additional_headers={"X-Forwarded-For": visitor, "X-Forwarded-Proto": "https"},
            max_size=None,
            max_queue=None,
        )
        self.addAsyncCleanup(socket.close)
        return socket

    async def open_page(
        self, credential: str, visitor: str = "203.0.113.9", path: str = "/ws", **auth: Any,
    ) -> Page:
        """Open a page as *visitor* and get in with *credential*.

        Args:
            credential: The remote password or a session token.
            visitor: The address the visitor comes from.
            path: Where its socket connects: the web app's, or the Baby TV page's
                (``/simpleapp/ws``), which makes one call and is hung up on.
            auth: Further fields of the ``auth`` frame (``link``, ``userBrowser``).
        """
        page = Page(await self._socket(visitor, path), credential)
        await page.send("auth", **auth)
        await page.event("auth_ok")
        return page

    async def open_local_page(self) -> Page:
        """Open a page in a browser of the machine itself, which needs no credential."""
        here = f"127.0.0.1:{self.server.port}"
        socket = await connect(
            f"ws://{here}/ws", origin=Origin(f"http://{here}"), max_size=None, max_queue=None,
        )
        self.addAsyncCleanup(socket.close)
        page = Page(socket, "")
        await page.send("auth")
        await page.event("auth_ok")
        return page

    async def refused(self, credential: str, visitor: str = "203.0.113.9") -> dict[str, Any]:
        """Return what a visitor who presents *credential* is answered instead of ``auth_ok``."""
        page = Page(await self._socket(visitor), credential)
        # A daemon without a remote password refuses the visitor before they speak.
        with contextlib.suppress(websockets.exceptions.ConnectionClosed):
            await page.send("auth")
        async with asyncio.timeout(EVENT_SECONDS):
            while True:
                reply = json.loads(await page.socket.recv())
                if reply["type"] not in ("update_available", "seaCommands"):
                    return dict(reply)

    def get(self, path: str, visitor: str, header: str, value: str) -> tuple[int, bytes]:
        """GET *path* as the visitor at address *visitor*, with the header *header*: *value*.

        Returns:
            The status and the body of the answer.
        """
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=30)
        try:
            conn.putrequest("GET", path, skip_host=True)
            conn.putheader("Host", "box.example.test")
            conn.putheader("X-Forwarded-For", visitor)
            conn.putheader(header, value)
            conn.endheaders()
            reply = conn.getresponse()
            return reply.status, reply.read()
        finally:
            conn.close()

    async def jobs_status(self, credential: str, visitor: str = "203.0.113.9") -> int:
        """Return the status of a request for trajectory data that presents *credential*.

        ``GET /api/jobs``, which the web app's trajectory page asks with
        the credential as the password of HTTP Basic authentication.
        """
        basic = base64.b64encode(f"trajectories:{credential}".encode()).decode()
        status, _ = await asyncio.to_thread(
            self.get, "/api/jobs", visitor, "Authorization", f"Basic {basic}",
        )
        return status

    async def sign_in_as(
        self, email: str, owner: bool | None = False, provider: str = "", visitor: str = "",
    ) -> dict[str, Any]:
        """Sign a visitor in whose account the tunnel server confirms as *email*.

        Args:
            email: The address the tunnel server names.
            owner: What it says about whose account that is; ``None`` for an
                older tunnel server, which says nothing.
            provider: The provider the visitor picked on the page; the
                daemon's choice without one.
            visitor: The address the visitor comes from; one of its own
                without one (a daemon starts three sign-ins per address).

        Returns:
            The answer of ``/api/sign-in/poll``.
        """
        confirmed: dict[str, Any] = {"email": email, "provider": provider or "google"}
        if owner is not None:
            confirmed["owner"] = owner
        self.relay.answers[POLL] = [(200, confirmed)]
        self._visitors += 1
        visitor = visitor or f"198.51.100.{self._visitors}"
        query = f"?provider={provider}" if provider else ""
        status, started = await asyncio.to_thread(
            self.get, f"/api/sign-in/start{query}", visitor, visitor_login.HEADER, "start",
        )
        self.assertEqual(status, 200, started)
        ticket = json.loads(started)["ticket"]
        status, answer = await asyncio.to_thread(
            self.get, "/api/sign-in/poll", visitor, visitor_login.HEADER, ticket,
        )
        self.assertEqual(status, 200, answer)
        return dict(json.loads(answer))

    async def guest_page(self, owner: Page, visitor: str = "203.0.113.50") -> Page:
        """Have *owner* allow :data:`GUEST`, sign that user in and open a page of theirs."""
        await owner.send("setAllowedUsers", emails=[GUEST])
        await owner.event("tunnelStatus", allowedUsers=[GUEST])
        answer = await self.sign_in_as(GUEST)
        self.assertEqual(answer["status"], "ok", answer)
        return await self.open_page(answer["password"], visitor)

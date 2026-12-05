# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Harness of the two-browser tests: one daemon, the real tunnel server, real browsers.

The daemon is a real ``RemoteAccessServer`` in a KISS home of the test's own,
with a remote password.  Its machine is signed in as :data:`OWNER` to the
real KISS tunnel server (``kiss-relay`` of ``src/kiss/relay``, built from
this tree) by the tunnel server's own client, and the tunnel server signs
people in with the identity provider of the test
(:mod:`kiss.tests.server.real_relay`): nothing of the tunnel server is
scripted, from the machine's sign-in to the chat.

Each user has a Chromium context of their own that reaches the daemon as a
visitor from the Internet does (``X-Forwarded-For``, as a tunnel's client
hands a visitor's requests over).  The owner gets in with the remote
password.  A guest presses "Sign in with Okta" and approves the one-time code
of the dialog at the identity provider, with the account the test names.

A test of the tasks the users send has the daemon run them on the stand-in
model of ``test_task_user_attribution`` and write a history database of its
own (the fixtures ``task_model`` and ``two_browsers_with_tasks``).
"""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import (
    Browser,
    BrowserContext,
    Locator,
    Page,
    Request,
    Route,
    expect,
    sync_playwright,
)

from kiss.core.models import model_info
from kiss.core.user_config import save_config
from kiss.server.tips import TIPS_OPT_OUT_MARKER
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import wait_for
from kiss.tests.server._ntfy_emulator import unroutable_base_url
from kiss.tests.server.conftest import (
    clear_agent_states,
    find_free_port,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.identity_provider import Person
from kiss.tests.server.parallel_agent_harness import STANDIN_MODEL, OfflineFastModel
from kiss.tests.server.real_relay import RealRelay
from kiss.tests.server.test_task_user_attribution import _Model, no_task_runs
from kiss.tests.server.test_visitor_login import PASSWORD
from kiss.tests.server.users_harness import GUEST, OWNER

START_SECONDS = 30
"""How long the daemon may take to start or to stop."""
TASK_SECONDS = 120
"""How long the tasks of a test may take to end once the model holds none back."""
OWNER_ADDRESS = "203.0.113.9"
"""The address the owner's browser comes from."""
GUEST_ADDRESS = "203.0.113.50"
"""The address a guest's browser comes from."""
SWIPE_MOVES = 4
"""How many moves the finger of a swipe makes between where it lands and where it lifts."""
SWIPE_REST_MS = 200
"""How long the finger of a swipe rests before it lifts."""


def _without_forwarded_header(route: Route, request: Request) -> None:
    """Continue a CDN fetch without the header meant for the daemon.

    The CDN's CORS preflight refuses it.
    """
    route.continue_(headers={
        name: value for name, value in request.headers.items()
        if name.lower() != "x-forwarded-for"
    })


class TwoBrowsers:
    """One daemon, the tunnel server its machine is signed in to and the browsers of its users.

    Attributes:
        home: The KISS home of the daemon.
        real: The tunnel server, which runs.
        server: The daemon.
        url: The address the browsers load the page from.
    """

    def __init__(self, home: Path, work_dir: Path, browser: Browser, real: RealRelay) -> None:
        """Make the KISS home and sign its machine in as :data:`OWNER`; nothing serves yet.

        Args:
            home: The KISS home.
            work_dir: A directory of the test's own, the daemon's work directory.
            browser: The browser the users' contexts are made in.
            real: The tunnel server, running, with its identity provider.
        """
        self.home = home
        self.real = real
        self._browser = browser
        self._contexts: list[BrowserContext] = []
        # No Tips window over the page.  A first visit opens one, once: a page that
        # loads again as it starts (the web app does that for a script it lost to a
        # change of the network, which a machine busy with containers has many of)
        # opens none, so a test cannot wait for it to close it.
        (home / TIPS_OPT_OUT_MARKER).write_text("test opt-out\n", encoding="utf-8")
        save_config({"remote_password": PASSWORD, "work_dir": str(work_dir)})
        real.sign_machine_in(Person(OWNER))
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=find_free_port(),
            work_dir=str(work_dir),
            use_tunnel=False,
            url_file=work_dir / "remote-url.json",
            local_endpoint_file=work_dir / "local-endpoint.json",
            ntfy_base_url=unroutable_base_url(),
            scheduler=False,
        )
        self.url = ""
        self._ready = threading.Event()
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._run)

    def _run(self) -> None:
        """Run the daemon on an event loop of this thread until :meth:`stop`."""
        asyncio.run(self._serve())

    async def _serve(self) -> None:
        """Start the daemon, wait for :meth:`stop`, stop the daemon."""
        await self.server.start_async()
        self._ready.set()
        try:
            await asyncio.to_thread(self._stopped.wait)
        finally:
            await self.server.stop_async()

    def start(self) -> None:
        """Start the daemon and wait until it serves."""
        self._thread.start()
        assert self._ready.wait(START_SECONDS), "the daemon did not start"
        self.url = self.server._loopback_url

    def stop(self) -> None:
        """Close the browsers' contexts and stop the daemon."""
        for context in self._contexts:
            context.close()
        self._stopped.set()
        self._thread.join(START_SECONDS)
        assert not self._thread.is_alive(), "the daemon did not stop"

    def visitor(self, address: str, **options: Any) -> Page:
        """Load the page in a browser context of its own, as the visitor at *address*.

        Args:
            address: The address the visitor comes from.
            options: Options of the context (``viewport``, ``accept_downloads``, ...).

        Returns:
            The page, at the dialog that asks who the visitor is.
        """
        context = self._browser.new_context(**options)
        context.set_extra_http_headers({"X-Forwarded-For": address})
        context.route("https://cdn.jsdelivr.net/**", _without_forwarded_header)
        self._contexts.append(context)
        page = context.new_page()
        page.goto(self.url)
        expect(page.locator("#auth-modal")).to_be_visible()
        return page

    @staticmethod
    def _entered(page: Page) -> Page:
        """Wait until *page* is let in."""
        expect(page.locator("#auth-modal")).to_be_hidden()
        return page

    def owner_page(self, **options: Any) -> Page:
        """Open the owner's browser and get in with the remote password."""
        page = self.visitor(OWNER_ADDRESS, **options)
        page.fill("#auth-modal-input", PASSWORD)
        page.click("#auth-modal-ok")
        return self._entered(page)

    def allow(self, owner: Page, email: str) -> None:
        """Have the owner add *email* to the people who can sign in, in Settings."""
        owner.click("#settings-btn")
        if not owner.locator("#internet-access-body").is_visible():
            owner.click("#internet-access-toggle")
        owner.fill("#allowed-users-new", email)
        owner.click("#allowed-users-add")
        expect(owner.locator("#allowed-users-list")).to_contain_text(email)
        owner.click("#settings-panel-close")
        expect(owner.locator("#settings-overlay.open")).to_have_count(0)

    @staticmethod
    def one_time_code(page: Page) -> str:
        """Press "Sign in with Okta" in the dialog of *page*; return the code it then shows.

        The code is what the person enters on the identity provider's page:
        the provider's ``approve`` or ``refuse`` with it is that person's answer.
        """
        page.click("#auth-modal-sign-in-okta")
        code = page.locator("#auth-modal-sign-in-note code")
        expect(code).to_be_visible()
        return code.inner_text()

    def guest_page(self, email: str = GUEST, address: str = GUEST_ADDRESS, **options: Any) -> Page:
        """Open a guest's browser and get in with the sign-in button.

        The guest approves the sign-in at the identity provider with the account *email*.
        """
        assert self.real.issuer is not None, "the tunnel server signs nobody in"
        page = self.visitor(address, **options)
        self.real.issuer.approve(self.one_time_code(page), Person(email))
        return self._entered(page)

    @staticmethod
    def user_row(page: Page, email: str) -> Locator:
        """Return the row of *email* in the Users subpanel of *page*, unfolding the subpanel."""
        expect(page.locator("#meta-users")).to_be_visible()
        if not page.locator("#meta-users-body").is_visible():
            page.click("#meta-users .meta-section-toggle")
        return page.locator(f'#meta-users-list li[data-email="{email}"]')

    @staticmethod
    def internet_settings(page: Page) -> None:
        """Open Settings on *page* and unfold "Access my machine from the Internet".

        Settings opens with every subpanel folded.
        """
        page.click("#settings-btn")
        if not page.locator("#internet-access-body").is_visible():
            page.click("#internet-access-toggle")
        expect(page.locator("#internet-access-body")).to_be_visible()

    @staticmethod
    def send(page: Page, text: str) -> None:
        """Type *text* into the chat box of *page* and send it.

        A task, a message into the running task of the chat on show, or the
        answer to the agent's question, as the page takes it.  The page has
        the models of its machine by then (the model picker names the
        stand-in model of ``task_model``).
        """
        expect(page.locator("#model-name")).to_contain_text(STANDIN_MODEL)
        page.fill("#task-input", text)
        page.click("#send-btn")

    @staticmethod
    def swipe(page: Page, direction: str) -> None:
        """Swipe a finger across the middle of the phone *page*, to the ``left`` or the ``right``.

        A phone has no buttons for its other screens: from the chat a swipe to
        the left turns to the task info, one to the right to the list of chats.
        The finger is a touch sequence of the DevTools protocol, which Chromium
        turns into the touch events of a real one.  It rests before it lifts:
        lifted at speed it starts a fling, which Chromium's headless Windows
        build never ends and which takes the next tap for itself.
        """
        size = page.viewport_size
        assert size is not None, "the page has no viewport of its own"
        across = (0.85, 0.15) if direction == "left" else (0.15, 0.85)
        start, end = (share * size["width"] for share in across)
        middle = size["height"] / 2
        finger = page.context.new_cdp_session(page)
        finger.send(
            "Input.dispatchTouchEvent",
            {"type": "touchStart", "touchPoints": [{"x": start, "y": middle}]},
        )
        for move in range(1, SWIPE_MOVES + 1):
            x = start + (end - start) * move / SWIPE_MOVES
            finger.send(
                "Input.dispatchTouchEvent",
                {"type": "touchMove", "touchPoints": [{"x": x, "y": middle}]},
            )
        page.wait_for_timeout(SWIPE_REST_MS)
        finger.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        finger.detach()


@pytest.fixture(scope="module")
def chromium() -> Iterator[Browser]:
    """Chromium, with a microphone and a camera that need no person."""
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True,
            args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"],
        )
        yield browser
        browser.close()


def _world(home: Path, work_dir: Path, browser: Browser, real: RealRelay) -> Generator[TwoBrowsers]:
    """Run a :class:`TwoBrowsers` for one test."""
    world = TwoBrowsers(home, work_dir, browser, real)
    world.start()
    try:
        yield world
    finally:
        world.stop()


@pytest.fixture
def two_browsers(
    kiss_home: Path, tmp_path: Path, chromium: Browser, tunnel_server: RealRelay,
) -> Iterator[TwoBrowsers]:
    """A daemon whose machine is signed in to the real tunnel server, for its users' browsers.

    The test module imports the fixtures ``relay_binary`` and ``tunnel_server``
    of ``real_relay``, which skip where the tunnel server cannot be built or
    the identity provider of the test cannot be trusted.
    """
    yield from _world(kiss_home, tmp_path, chromium, tunnel_server)


@pytest.fixture
def task_model(
    kiss_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> Iterator[_Model]:
    """The stand-in model the daemon of the test runs its tasks on.

    The settings of the KISS home name it and its custom models list it (a
    page offers the models its machine can run, and sends the one picked),
    and the tasks write a history database of the test's own.
    """
    model = _Model()
    save_config(model.settings)
    monkeypatch.setattr(model_info, "USER_MY_MODELS_PATH", kiss_home / "MY_MODELS.json")
    refusal = model_info.save_custom_model(STANDIN_MODEL, endpoint=model.url, api_key="k")
    assert refusal is None, refusal
    saved = redirect_persistence(tmp_path / "history")
    # OfflineFastModel trims PATH and puts it back as this fixture ends; monkeypatch
    # ends later and puts back the PATH it saw when one was first set through it.
    # A fixture that sets PATH through it meanwhile (tunnel_server does) would have
    # it see the trimmed one, and leave that to every later test of the process:
    # so it sees the PATH of before the trimming here.
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))
    try:
        with OfflineFastModel():
            yield model
    finally:
        restore_persistence(saved)
        model.stop()


@pytest.fixture
def two_browsers_with_tasks(
    task_model: _Model, kiss_home: Path, tmp_path: Path, chromium: Browser,
    tunnel_server: RealRelay,
) -> Iterator[TwoBrowsers]:
    """As ``two_browsers``, with a daemon that runs the tasks its users send on ``task_model``.

    Every task has ended before the daemon stops: a call the model holds back is let go.
    """
    worlds = _world(kiss_home, tmp_path, chromium, tunnel_server)
    world = next(worlds)
    try:
        yield world
    finally:
        task_model.released.set()
        ended = wait_for(no_task_runs, TASK_SECONDS)
        clear_agent_states()
        worlds.close()
        assert ended, "a task of the daemon did not end"

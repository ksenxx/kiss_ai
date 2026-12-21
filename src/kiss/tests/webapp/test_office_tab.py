# Author: Koushik Sen (ksen@berkeley.edu)
"""The Office tile of the Apps tab on the real page of a live daemon (``kiss/server/office.py``).

Without a sign-in to a tunnel server the daemon's refusal is shown as an
error notification and no tab opens.  Signed in to a real ``kiss-relay``
that fronts a real ``kiss-office``, the tile opens a tab whose sandboxed
iframe shows the office to the machine's user; an office that a reverse
proxy serves under the page's own origin is not framed.  Those tests need
the two binaries (``OFFICE_BIN_DIR``: a directory holding ``kiss-relay``
and ``kiss-office``, as the tests of ``singularity/office`` take it) and
are skipped without them.  The daemon asks the office for one connection
at a time and for eight in all: an office that does not answer shows it.
The office also serves KISS Connect, where a user signs the connectors
in: its token endpoint is one a sign-in may renew at, and a release,
which has no KISS Connect, says so to the commands of its tab.
The tests that press the tile need the whole product's: a release has
one in its place that asks the daemon for nothing
(``test_released_page.py``).  Nothing is mocked.

One branch is not reached: the daemon's thread for an ``officeOpen`` that
cannot start (``RuntimeError`` when the process is out of threads), which
gives the connection its place back.  Only a process that is really out of
threads takes it, and then the test's own threads would not start either.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from websockets.asyncio.client import ClientConnection, connect

from kiss.agents.third_party_agents.muse_auth._common import valid_token_endpoint
from kiss.core import singularity
from kiss.core.config import machine_home
from kiss.core.utils import atomic_write_text
from kiss.server.office import _pin, is_connect_token_endpoint, pins_path
from kiss.tests.server.conftest import no_verify_ssl
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_remote_terminal_tab import (
    _open_page,
    browser,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_workspace_sections import _show_view

BIN = os.environ.get("OFFICE_BIN_DIR", "")
# On the tests that press the Office tile: it is the working one.
the_tile_opens_the_office = pytest.mark.skipif(
    not singularity.installed(), reason="the Office tile of a release asks the daemon for nothing",
)
WEB = Path(__file__).resolve().parents[4] / "singularity" / "office" / "web"
USER = "ada@example.com"
SANDBOX = (
    "allow-scripts allow-same-origin allow-downloads allow-popups allow-forms allow-modals "
    "allow-presentation"
)
ALLOW = "clipboard-write; fullscreen; camera; microphone; screen-wake-lock"
COPY = "navigator.clipboard.writeText('copied').then(() => 'written', (error) => error.message)"
OPEN = json.dumps({"type": "officeOpen", "theme": "dark"})
REFUSAL = ".kiss-notification[data-notification-id='office-open-error']"
A_RELEASE_IS_ASKED = """
import json, threading
from kiss.core import singularity
from kiss.server.json_printer import JsonPrinter
from kiss.server.server import AgentServer


class Told(JsonPrinter):
    def __init__(self):
        super().__init__()
        self.events = []

    def broadcast(self, event):
        self.events.append(dict(event))
        super().broadcast(event)


assert not singularity.installed()
printer = Told()
server = AgentServer(printer=printer)
server._cmd_connect_open({"type": "connectOpen", "connId": "page-1", "theme": "dark"})
server._cmd_connect_sync({"type": "connectSync", "connId": "page-2"})
for thread in threading.enumerate():
    if thread.name == "connect":
        thread.join(60)
told = [event for event in printer.events if event["type"].startswith("connect")]
print(json.dumps(sorted([event["type"], event["connId"], event["error"]] for event in told)))
"""
"""What a daemon without the private package answers to the two commands of the Connect tab."""


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _wait_for_office(url: str) -> None:
    deadline = time.monotonic() + 20
    while True:
        try:
            urllib.request.urlopen(url + "/healthz", timeout=5).close()
            return
        except OSError:
            assert time.monotonic() < deadline, "kiss-office did not start behind kiss-relay"
            time.sleep(0.05)


@pytest.fixture
def login() -> Iterator[Path]:
    """The file of this machine's sign-in to a tunnel server: absent before the test and after."""
    path = machine_home() / "relay" / "credentials.json"
    # The suite's own KISS home, never the user's: a real sign-in is not written over.
    assert os.environ.get("KISS_HOME") == str(machine_home()) and not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    yield path
    path.unlink(missing_ok=True)
    pins_path().unlink(missing_ok=True)


def _sign_in(login: Path, monkeypatch: pytest.MonkeyPatch, relay: str, token: str) -> None:
    """Save a sign-in of this machine to *relay* in *login*; its office is ``<relay>/office``."""
    login.write_text(json.dumps({"relay": relay, "name": "alpha", "email": USER, "token": token}))
    monkeypatch.setenv("KISS_RELAY_URL", relay)
    monkeypatch.delenv("KISS_RELAY_NAME", raising=False)
    monkeypatch.delenv("KISS_OFFICE_URL", raising=False)


@contextlib.contextmanager
def office_behind_relay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, login: Path, *more: str
) -> Iterator[str]:
    """Sign this machine in to a real relay that fronts a real office; the office's URL.

    *more* are further arguments of ``kiss-office``: ``--capture`` for an office whose
    pages may hear the microphone.
    """
    relay_bin, data = str(Path(BIN) / "kiss-relay"), tmp_path / "relay"
    url, backend = f"http://127.0.0.1:{_free_port()}", f"127.0.0.1:{_free_port()}"
    added = subprocess.run(
        [relay_bin, "admin", "-data", str(data), "add", "alpha"],
        capture_output=True, text=True, check=True,
    )
    relay_args = [
        "server", "-zone", "office.test", "-api-listen", url.removeprefix("http://"),
        "-sni-listen", f"127.0.0.1:{_free_port()}", "-frps-vhost", "", "-data", str(data),
        "-allowed-users", str(data / "none"), "-office", f"http://{backend}",
    ]
    office_args = ["--listen", backend, "--relay", url, "--data", str(tmp_path / "office"), *more]
    env = {**os.environ, "CLOUDFLARE_DNS_API_TOKEN": "none", "CLOUDFLARE_DNS_ZONE_ID": "none"}
    quiet = subprocess.DEVNULL
    procs = [
        subprocess.Popen([relay_bin, *relay_args], env=env, stdout=quiet, stderr=quiet),
        subprocess.Popen(
            [str(Path(BIN) / "kiss-office"), *office_args, "--web", str(WEB)],
            stdout=quiet, stderr=quiet,
        ),
    ]
    try:
        _wait_for_office(url + "/office")
        _sign_in(login, monkeypatch, url, added.stdout.strip())
        yield url + "/office"
    finally:
        for proc in procs:
            proc.terminate()
            proc.wait(10)


@pytest.fixture
def office(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, login: Path) -> Iterator[str]:
    """Sign this machine in to a real relay that fronts a real office; the office's URL."""
    with office_behind_relay(tmp_path, monkeypatch, login) as url:
        yield url


def _saving_the_pins(held: dict[str, object]) -> bool:
    return held["target"] == pins_path()


def test_keys_of_two_offices_saved_at_once_are_both_kept() -> None:
    """An office's key saved while another worker saves the key of another office is not lost."""
    assert os.environ.get("KISS_HOME") == str(machine_home()) and not pins_path().exists()
    pins = {f"https://{name}.example/office": name * 96 for name in "ab"}
    workers = [threading.Thread(target=_pin, args=pin) for pin in pins.items()]
    try:
        with Pause(atomic_write_text.__code__, _saving_the_pins) as first_save:
            workers[0].start()
            assert first_save.paused.wait(30)
            workers[1].start()
            workers[1].join(1)  # ends at once where nothing makes it wait for the first
        for worker in workers:
            worker.join(30)
        assert json.loads(pins_path().read_text()) == pins
    finally:
        pins_path().unlink(missing_ok=True)


def test_the_kiss_connect_of_this_machines_office_is_a_token_endpoint(
    login: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sign-in made at the office's KISS Connect renews there, and at no address like it."""
    endpoint = "https://relay.example/office/connect/oauth/token"
    # A machine that is signed in to no tunnel server has no office.
    assert not is_connect_token_endpoint(endpoint)
    assert not valid_token_endpoint("github", endpoint)
    _sign_in(login, monkeypatch, "https://relay.example", "kr_none")
    for spelled in (endpoint, "HTTPS://RELAY.example:443/office/connect/oauth/token"):
        assert is_connect_token_endpoint(spelled)
        assert valid_token_endpoint("github", spelled) and valid_token_endpoint("gmail", spelled)
    for other in (
        "https://relay.example/office/oauth/token",
        "https://relay.example/connect/oauth/token",
        "https://elsewhere.example/office/connect/oauth/token",
        "http://relay.example/office/connect/oauth/token",
    ):
        assert not is_connect_token_endpoint(other)
        assert not valid_token_endpoint("github", other), other
    # The hosts a service pins are endpoints as before.
    assert valid_token_endpoint("msteams", "https://login.microsoftonline.com/t/x")
    # An office this machine is told of by its address is the one.
    monkeypatch.setenv("KISS_OFFICE_URL", "https://files.example/office")
    assert valid_token_endpoint("github", "https://files.example/office/connect/oauth/token")
    assert not valid_token_endpoint("github", endpoint)


def test_a_release_has_no_kiss_connect_and_says_so(tmp_path: Path) -> None:
    """Without the private package the commands of the Connect tab are answered with why not."""
    env = {
        **os.environ, "KISS_SINGULARITY": "0", "KISS_HOME": str(tmp_path),
        "PYTHONPATH": str(Path(singularity.__file__).parents[2]),
    }
    done = subprocess.run(
        [sys.executable, "-c", A_RELEASE_IS_ASKED], env=env, capture_output=True, text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    why = "This installation has no KISS Connect."
    assert json.loads(done.stdout.splitlines()[-1]) == [
        ["connectLink", "page-1", why], ["connectSynced", "page-2", why],
    ]


@the_tile_opens_the_office
def test_office_button_without_a_sign_in_says_why(browser, harness: ExplorerHarness) -> None:  # noqa: F811
    context, page = _open_page(browser, harness)
    try:
        _show_view(page, "launcher")
        page.click("#office-btn")
        toast = page.locator(REFUSAL)
        toast.wait_for(timeout=30000)
        assert "needs this machine to be signed in to a KISS tunnel server" in toast.inner_text()
        assert page.locator("iframe.office-frame").count() == 0
    finally:
        context.close()


@the_tile_opens_the_office
@pytest.mark.skipif(not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries")
def test_office_button_opens_the_office_in_a_sandboxed_frame(
    browser, harness: ExplorerHarness, office: str,  # noqa: F811
) -> None:
    context, page = _open_page(browser, harness)
    try:
        light = page.evaluate("document.body.classList.contains('light-theme')")
        _show_view(page, "launcher")
        page.click("#office-btn")
        frame = page.locator("#content-tab-area .office-tab-view > iframe.office-frame")
        frame.wait_for(state="visible", timeout=30000)
        assert "Office" in page.locator("#content-tab-list .active").inner_text()
        assert frame.get_attribute("sandbox") == SANDBOX
        assert frame.get_attribute("allow") == ALLOW
        assert frame.get_attribute("referrerpolicy") == "no-referrer"
        # The daemon's link, and the nonce of the AI bridge the page adds (test_office_ai.py).
        link = re.escape(office) + r"/#t=[\w-]+&k=[0-9a-f]{96}&theme="
        link += ("light" if light else "dark") + "&ai=[0-9a-f]{32}"
        assert re.fullmatch(link, frame.get_attribute("src") or "")
        # The frame fills the tab's view.
        view = page.locator("#content-tab-area .office-tab-view").bounding_box()
        assert frame.bounding_box() == view and view["width"] > 300 and view["height"] > 300
        # The office's own page redeemed the ticket: it names the daemon's user and the machine.
        inside = page.frame_locator("iframe.office-frame")
        inside.locator("body[data-status='online']").wait_for(timeout=30000)
        assert f"ada <{USER}> on alpha" in inside.locator("#status").inner_text()
        # What the office does for its user works inside the frame: after a click of the user
        # it writes to the clipboard (Copy as Markdown), and its Print is not ignored.  A
        # browser lets a page that its user clicked write; this one has to be told so.  The
        # frame is another matter: without its `allow` the page's policy refuses the write.
        context.grant_permissions(["clipboard-write"])
        said: list[str] = []
        page.on("console", lambda message: said.append(message.text))
        inside.get_by_label("Search in Drive").click()
        framed = next(one for one in page.frames if one.url.startswith(office))
        assert framed.evaluate(COPY) == "written"
        framed.evaluate("window.print()")
        page.evaluate("() => new Promise(requestAnimationFrame)")
        assert [text for text in said if "print()" in text] == []
    finally:
        context.close()


async def _carry(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Hand *writer* what *reader* gets until one of the two ends."""
    with contextlib.suppress(OSError):
        while data := await reader.read(1 << 16):
            writer.write(data)
            await writer.drain()
    writer.close()


async def _front(
    relay: int, daemon: int, reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
) -> None:
    """Serve a browser's connection: ``/office`` from the port *relay*, the rest from *daemon*.

    What a reverse proxy does that gives a self-hosted office and the Sorcar page one origin.
    A request that is no WebSocket handshake goes on with ``Connection: close``: a connection
    then carries one request, and one of the two serves it.
    """
    with contextlib.suppress(asyncio.IncompleteReadError):  # a connection the browser did not use
        head = await reader.readuntil(b"\r\n\r\n")
        if b"\r\nupgrade: websocket" not in head.lower():
            head = re.sub(rb"(?i)\r\nconnection:[^\r]*", b"", head)
            head = head.replace(b"\r\n\r\n", b"\r\nConnection: close\r\n\r\n")
        port = relay if head.split(b" ")[1].startswith(b"/office") else daemon
        back_reader, back_writer = await asyncio.open_connection("127.0.0.1", port)
        back_writer.write(head)
        await asyncio.gather(_carry(reader, back_writer), _carry(back_reader, writer))
    writer.close()


@the_tile_opens_the_office
@pytest.mark.skipif(not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries")
def test_an_office_of_the_pages_own_origin_is_not_framed(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    relay = urlsplit(office).port
    assert relay is not None
    serve = functools.partial(_front, relay, harness.port)
    front = harness.run(asyncio.start_server(serve, "127.0.0.1", 0))
    origin = f"http://127.0.0.1:{front.sockets[0].getsockname()[1]}"
    monkeypatch.setenv("KISS_OFFICE_URL", origin + "/office")
    context = browser.new_context(viewport={"width": 1300, "height": 800})
    page = context.new_page()
    try:
        page.goto(origin + "/")
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        _show_view(page, "launcher")
        page.click("#office-btn")
        page.locator(f"iframe.office-frame, {REFUSAL}").first.wait_for(timeout=30000)
        assert page.locator("iframe.office-frame").count() == 0
        assert "must be served from another origin" in page.locator(REFUSAL).inner_text()
    finally:
        context.close()
        harness.loop.call_soon_threadsafe(front.close)


async def _heard(page: ClientConnection) -> str:
    """Return the error of the daemon's next answer to an ``officeOpen`` of *page*."""
    while True:
        event = json.loads(await asyncio.wait_for(page.recv(), 10))
        if event.get("type") == "officeLink":
            return str(event.get("error"))


async def _crowd(ws_url: str, silent: socket.socket) -> list[str]:
    """Open the office of *silent* from nine pages; return what they hear, in order."""
    async with contextlib.AsyncExitStack() as stack:
        pages = [
            await stack.enter_async_context(connect(ws_url, ssl=no_verify_ssl())) for _ in range(9)
        ]
        heard = []
        for page in pages[:8]:  # two clicks each: one waits for the office, the other is told so
            await page.send(json.dumps({"type": "auth", "password": ""}))
            await page.send(OPEN)
            await page.send(OPEN)
            heard.append(await _heard(page))
        await pages[8].send(json.dumps({"type": "auth", "password": ""}))
        await pages[8].send(OPEN)  # a ninth page at the same time
        heard.append(await _heard(pages[8]))
        silent.close()  # the office hangs up: the eight that wait hear of it
        heard += [await _heard(page) for page in pages[:8]]
        await pages[0].send(OPEN)  # their places are free again
        heard.append(await _heard(pages[0]))
        return heard


def test_the_daemon_asks_the_office_for_one_page_at_a_time_and_eight_in_all(
    harness: ExplorerHarness, login: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    _sign_in(login, monkeypatch, "http://127.0.0.1:1", "kr_none")
    with socket.create_server(("127.0.0.1", 0)) as silent:  # takes connections, never answers
        office = f"http://127.0.0.1:{silent.getsockname()[1]}/office"
        monkeypatch.setenv("KISS_OFFICE_URL", office)
        heard = harness.run(_crowd(harness.ws_url, silent))
    assert heard[:8] == ["KISS Office is already opening"] * 8
    assert heard[8] == "KISS Office is opening in too many windows; try again in a moment"
    assert [answer.partition(": ")[0] for answer in heard[9:]] == [
        f"KISS Office at {office} cannot be reached"
    ] * 9

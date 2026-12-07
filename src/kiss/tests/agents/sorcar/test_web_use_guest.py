# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the browser of a guest of the machine is the guest's own.

One process serves the owner and two guests, each with a real Chromium
of their own: the real guard proxy, real servers and listeners of this
machine, the real profiles on disk.  A guest's browser reaches public
addresses only and opens web pages only, its profiles are in the
guest's store, its driver has none of the machine's keys, its display
and clipboard are not the owner's, and the tools that drive the owner's
Chrome, Browser tab and display neither are offered to a guest nor work
for one, nor does the note about a bot check send a guest's run to one.
The owner's browser is the control in each test: it does what it did.

Every browser is driven from the thread of its task, as in the daemon
(Playwright's sync API serves one driver per thread).

Not covered here, and why:

* A guest's launch that finds every profile of the family busy (99 live
  Chromiums) falls back to a browser without a profile folder of its
  own: the same launch is made here by asking for no profile.
* ``_guard_proxy_switches`` when the proxy does not start, and the
  ``OSError`` of a driver temp folder that cannot be made: both need a
  machine that is out of processes or disk.
* The names a guest's browser resolves itself (``--host-resolver-rules``
  maps every name to "not found"): Chromium's network log shows that it
  resolves none, and no caller can give a guest's launch the switch
  that writes that log.
* The note about a semanticscholar.org page that was looked up on
  Crossref instead, which ends without its ``show_browser()`` sentence
  for a guest: only those two sites lead to it and a guest's browser
  reaches no server of this machine in their place.  It was read once
  from a guest's browser whose requests to both sites a script answered.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import chrome_bridge, my_chrome, web_stealth
from kiss.agents.sorcar.web_use_tool import WebUseTool
from kiss.core import guard_proxy, guest, sandbox, user_context
from kiss.core.browser_handoff import NOT_OPENED
from kiss.core.user_config import API_KEY_ENV_VARS

pytestmark = pytest.mark.skipif(
    sandbox.available() != "", reason=f"no sandbox on this machine: {sandbox.available()}"
)

CANARY = "canary-of-the-test-process"
MACHINE_PAGE = "MACHINE-PAGE"
A_PAGE = "data:text/html,<h1>a page</h1>"
WEB_ONLY = (
    "a guest of this machine opens web pages only "
    "(http:, https:, data:, blob: and about:blank)"
)
PUBLIC_ONLY = "guests reach public addresses only"
OWNERS_TOOLS = {
    "attach_to_chrome": "it drives a Chrome that runs on this machine",
    "use_my_chrome": "it drives the Chrome of the machine's owner",
    "show_browser": "the Browser tab and the machine's display are its owner's",
}
GUESTS_TOOLS = [
    "go_to_url", "click", "type_text", "press_key", "scroll", "screenshot", "get_page_content",
    "evaluate_script", "list_console_messages", "list_network_requests", "wait_for",
    "close_browser",
]
REFUSED_ADDRESSES = [
    "file:///etc/passwd",
    "chrome://version",
    "view-source:https://example.com",
    "about:version",
    "javascript:alert(1)",
    "ftp://example.com/",
    "devtools://devtools/bundled/inspector.html",
    "chrome-extension://abcdefghijklmnopabcdefghijklmnop/page.html",
    " FILE:///etc/passwd",
    "fi\tle:///etc/passwd",
    "example.com",
]
# Pages behind a bot check no browser passes, worded as their sites word them
# (Reddit's refusal of a network, AWS WAF's puzzle, Stack Overflow's CAPTCHA
# box with its picture puzzle open), and how the tool's note ends for a guest.
BOT_CHECKS = {
    "data:text/html,<p>You've been blocked by network security.</p>": (
        "which no browser setting changes. Use another source for the same information."
    ),
    "data:text/html,<h1>Let's confirm you are human</h1>Complete the security check "
    "before continuing.": "s. Use another source for the same information.",
    "data:text/html,<title>Human verification - Stack Overflow</title>Check the CAPTCHA box"
    "<iframe src='data:,/recaptcha/api2/bframe'></iframe>": (
        "which only a person solves. "
        "Search the web with site:stackoverflow.com for the same questions."
    ),
}
TEXT_BOX = "data:text/html,<textarea id=t>{}</textarea>"
DOWNLOAD = b"WHAT-A-PAGE-DOWNLOADS"
DOWNLOAD_PAGE = (
    f"data:text/html,<a download='it' href='data:text/plain,{DOWNLOAD.decode()}'>get</a>"
)
# What a page's script asks of a server of this machine without navigating.
IMAGE = (
    "() => new Promise(done => { const image = new Image(); image.onload = image.onerror = "
    "() => done('answered'); image.src = 'http://127.0.0.1:%d/image'; })"
)
WEB_SOCKET = (
    "() => new Promise(done => { const ws = new WebSocket('ws://127.0.0.1:%d/socket'); "
    "ws.onopen = ws.onerror = () => done('answered'); })"
)
# WebRTC asks the servers a page names: a STUN server by UDP, a TURN server by TCP.
ICE = """async () => {
  const peer = new RTCPeerConnection({iceServers: [
    {urls: 'stun:127.0.0.1:%d'},
    {urls: 'turn:127.0.0.1:%d?transport=tcp', username: 'u', credential: 'p'},
  ]});
  peer.createDataChannel('x');
  const candidates = [];
  peer.onicecandidate = found => { if (found.candidate) candidates.push(found.candidate); };
  await peer.setLocalDescription(await peer.createOffer());
  await new Promise(done => setTimeout(done, 3000));
  peer.close();
  return candidates.length;
}"""
# WebTransport is QUIC, which is UDP.  Only a page of a secure origin has it.
WEB_TRANSPORT = """async () => {
  if (typeof WebTransport === 'undefined') return 'none';
  try {
    const transport = new WebTransport('https://127.0.0.1:%d/x');
    const late = new Promise((_, fail) => setTimeout(() => fail(new Error('no answer')), 3000));
    await Promise.race([transport.ready, late]);
    return 'ready';
  } catch (error) { return 'failed: ' + error; }
}"""


class _Site(ThreadingHTTPServer):
    """A web server of this machine that remembers the path of every request."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _MachinePage)
        self.hits: list[str] = []
        self.port = self.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"


class _MachinePage(BaseHTTPRequestHandler):
    """Answers every request with the machine's page."""

    def do_GET(self) -> None:  # noqa: N802 - the name the base class calls
        assert isinstance(self.server, _Site)
        self.server.hits.append(self.path)
        body = f"<title>machine</title><h1>{MACHINE_PAGE}</h1>".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - the base's name
        """Keep the server's request log out of the test output."""


@dataclass
class Task:
    """A task of a user of the machine: its thread and the browser its run got."""

    ctx: user_context.UserContext | None  # None: the machine's owner
    work: Path
    thread: ThreadPoolExecutor
    tool: WebUseTool

    def do[T](self, call: Callable[..., T], *args: Any) -> T:
        """Return ``call(*args)`` as the task makes it: on its thread, in its user's context."""
        return self.thread.submit(user_context.run_in, self.ctx, call, *args).result(300)

    def go(self, url: str) -> str:
        """``go_to_url`` of the task's browser."""
        return self.do(self.tool.go_to_url, url)

    def run(self, script: str) -> str:
        """``evaluate_script`` of the task's browser."""
        return self.do(self.tool.evaluate_script, script)


@contextmanager
def _task(ctx: user_context.UserContext | None, work: Path, **options: Any) -> Iterator[Task]:
    """Run a task of *ctx* whose browser is made with *options*; close the browser at the end."""
    with ThreadPoolExecutor(1) as thread:
        make = partial(WebUseTool, work_dir=str(work), **options)
        task = Task(ctx, work, thread, thread.submit(user_context.run_in, ctx, make).result(60))
        try:
            yield task
        finally:
            task.do(task.tool.close)


@pytest.fixture(scope="module", autouse=True)
def daemon() -> Iterator[None]:
    """Make the process a daemon that serves guests, with a machine key in its environment."""
    environment = pytest.MonkeyPatch()
    environment.setenv("ANTHROPIC_API_KEY", CANARY)
    guest.install()
    guard_proxy.start()
    try:
        yield
    finally:
        environment.undo()
        web_stealth.stop_virtual_display()
        guard_proxy._stop()


@pytest.fixture(scope="module")
def machine(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return the folder the users' stores, homes and profiles of this module are in."""
    return tmp_path_factory.mktemp("machine").resolve()


def _admit(machine: Path, name: str) -> tuple[user_context.UserContext, Path]:
    """Return the new guest *name* of the machine and the folder the guest works in."""
    store, home = machine / name / "store", machine / name / "home"
    store.mkdir(parents=True)
    home.mkdir()
    ctx = user_context.UserContext(f"{name}@example.com", store, home)
    return ctx, Path(user_context.run_in(ctx, guest.work_dir, ""))


@pytest.fixture(scope="module")
def ada(machine: Path) -> Iterator[Task]:
    """Yield a task of the guest ``ada`` with its browser, shared by the module's tests."""
    with _task(*_admit(machine, "ada")) as task:
        yield task


@pytest.fixture(scope="module")
def bob(machine: Path) -> Iterator[Task]:
    """Yield a task of the guest ``bob`` with its browser."""
    with _task(*_admit(machine, "bob")) as task:
        yield task


@pytest.fixture(scope="module")
def owner(machine: Path) -> Iterator[Task]:
    """Yield a task of the machine's owner with its browser."""
    folder = machine / "owner"
    with _task(None, folder, user_data_dir=str(folder / "profile")) as task:
        yield task


@pytest.fixture
def site() -> Iterator[_Site]:
    """Yield a running web server of this machine."""
    server = _Site()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture(scope="module")
def network() -> None:
    """Skip the test on a machine that cannot reach a public site."""
    try:
        socket.create_connection(("example.com", 443), 10).close()
    except OSError as error:
        pytest.skip(f"no network: {error}")


def _command_line(tool: WebUseTool) -> str:
    """Return the command line the Chromium of *tool* runs with (asked for as the owner)."""
    asked = subprocess.run(
        ["ps", "-ww", "-o", "args=", "-p", str(tool._browser_pid)],
        capture_output=True, text=True, check=True,
    )
    return asked.stdout.strip() + " "


def _profile_folder(tool: WebUseTool) -> str:
    """Return the profile folder the Chromium of *tool* was started on."""
    return _command_line(tool).split("--user-data-dir=")[1].split()[0]


def _driver_environment(tool: WebUseTool) -> dict[str, str]:
    """Return the environment of the driver of *tool*: the process that started its Chromium."""
    status = Path(f"/proc/{tool._browser_pid}/status").read_text()
    driver = next(line.split()[1] for line in status.splitlines() if line.startswith("PPid:"))
    assert "driver" in Path(f"/proc/{driver}/cmdline").read_text()
    variables = Path(f"/proc/{driver}/environ").read_text().split("\0")
    return dict(variable.split("=", 1) for variable in variables if "=" in variable)


def _temp_profiles() -> set[str]:
    """Return the browser profiles and driver folders in the machine's temp folder."""
    return {
        name for name in os.listdir(tempfile.gettempdir())
        if name.startswith(("kiss_web_profile_", "playwright"))
    }


def test_guest_browser_reaches_no_address_of_this_machine(
    ada: Task, owner: Task, site: _Site, machine: Path
) -> None:
    for address in (f"{site.url}/number", f"http://localhost:{site.port}/name"):
        answer = ada.go(address)
        assert PUBLIC_ONLY in answer and MACHINE_PAGE not in answer, answer
    # The address cloud machines answer with their own credentials on.
    assert "link-local address: " + PUBLIC_ONLY in ada.go("http://169.254.169.254/")
    # What a page asks for itself goes the same way as a navigation.
    ada.go(A_PAGE)
    assert "answered" in ada.run(IMAGE % site.port)
    assert "answered" in ada.run(WEB_SOCKET % site.port)
    assert site.hits == []

    # The owner's browser opens the machine's servers and files, as ever.
    assert MACHINE_PAGE in owner.go(f"{site.url}/owner")
    assert "answered" in owner.run(IMAGE % site.port)
    assert {"/owner", "/image"} <= set(site.hits)
    note = machine / "note.html"
    note.write_text("<h1>A FILE OF THE MACHINE</h1>")
    assert "A FILE OF THE MACHINE" in owner.go(note.as_uri())


def test_guest_reaches_a_public_site_through_the_proxy(ada: Task, network: None) -> None:
    assert "Example Domain" in ada.go("https://example.com/")


def test_guest_browser_opens_web_addresses_only(ada: Task) -> None:
    assert "a page of the web" in ada.go("data:text/html,<h1>a page of the web</h1>")
    for address in REFUSED_ADDRESSES:
        answer = ada.go(address)
        assert answer.startswith(f"Error navigating to {address}: {WEB_ONLY}, not "), answer
        assert "\n" not in answer, "one sentence"
    # No refused address moved the page.
    assert "a page of the web" in ada.do(ada.tool.get_page_content)
    assert "about:blank" in ada.go("about:blank")


def _go_where_no_tool_goes(tool: WebUseTool) -> None:
    """Take the browser of *tool* to refused addresses with its driver; the tool leaves them."""
    left = f"{WEB_ONLY}; the page had gone to a %s: address and was left"
    tool.go_to_url("data:text/html,<h1>before</h1>")
    tool._page.goto("file:///etc/passwd")
    assert "root:" in tool._page.inner_text("body"), "the browser itself can read the file"
    assert tool.get_page_content(text_only=True) == f"Error getting page content: {left % 'file'}"
    assert "about:blank" in tool.get_page_content(text_only=True)
    # A tab the tool switches to is judged before its tree is taken.
    other = tool._context.new_page()
    other.goto("chrome://version")
    assert "chrome://version" in tool.go_to_url("tab:list")
    assert tool.go_to_url("tab:1") == f"Error navigating to tab:1: {left % 'chrome'}"
    assert "chrome://" not in tool.go_to_url("tab:list")
    tool.go_to_url("tab:0")
    other.close()


def test_guest_page_that_went_to_a_refused_address_is_left(ada: Task) -> None:
    """Where the browser went by itself is judged before the page is read."""
    ada.do(_go_where_no_tool_goes, ada.tool)


def _downloads(folder: Path) -> list[Path]:
    """Return the files under *folder* that hold what :data:`DOWNLOAD_PAGE` downloads."""
    return [file for file in folder.rglob("*") if file.is_file() and file.read_bytes() == DOWNLOAD]


def test_guest_profiles_are_in_the_guests_store(ada: Task, machine: Path) -> None:
    assert ada.ctx is not None
    store = ada.ctx.store
    temp_profiles = _temp_profiles()
    ada.go(DOWNLOAD_PAGE)
    assert _profile_folder(ada.tool) == f"{store}/browser_profile"
    assert (store / "browser_profile.lock").exists()
    # What a page downloads is kept by the driver, with the guest's profiles.
    ada.do(ada.tool.click, 1)
    deadline = time.monotonic() + 30
    while not _downloads(store / "browser_profile_tmp") and time.monotonic() < deadline:
        time.sleep(0.1)
    assert _downloads(store / "browser_profile_tmp"), "the download is in the guest's store"
    # A second run of the guest finds the profile busy and takes its sibling;
    # a sub-agent's throwaway profile; a browser that was given no profile.
    with (
        _task(ada.ctx, ada.work) as second,
        _task(ada.ctx, ada.work, ephemeral=True) as throwaway,
        _task(ada.ctx, ada.work, user_data_dir=None) as unnamed,
    ):
        tasks = (second, throwaway, unnamed)
        assert all("a page" in task.go(A_PAGE) for task in tasks)
        folders = [_profile_folder(task.tool) for task in tasks]
    temp = f"{store}/browser_profile_tmp/"
    assert folders[0] == f"{store}/browser_profile_1"
    assert folders[1].startswith(temp + "kiss_web_profile_") and not os.path.exists(folders[1])
    assert folders[2].startswith(temp + "playwright")
    assert _temp_profiles() == temp_profiles, "nothing in the machine's temp folder"
    # A profile the run names is one of the store, whatever leads to it.
    (store / "elsewhere").symlink_to(machine)
    with user_context.use(ada.ctx):
        for outside in (machine / "profile", store / "elsewhere" / "profile", store):
            with pytest.raises(guest.Refused, match="outside the store of the guest"):
                WebUseTool(user_data_dir=str(outside))
        WebUseTool(user_data_dir=str(store / "profiles" / "work")).close()


def _browse(
    ctx: user_context.UserContext | None,
    options: dict[str, Any],
    name: str,
    url: str,
    together: threading.Barrier,
    seen: dict[str, tuple[str, str, str]],
) -> None:
    """Browse as *ctx* in this thread: open *url*, leave a cookie, read the cookies there are."""
    with user_context.use(ctx):
        tool = WebUseTool(**options)
        try:
            together.wait(120)
            page = tool.go_to_url(url)
            tool.evaluate_script(f"() => {{ document.cookie = 'who={name}; max-age=600'; }}")
            together.wait(120)
            cookies = tool.evaluate_script("() => document.cookie")
            seen[name] = (page, cookies, user_context.run_in(None, _profile_folder, tool))
        finally:
            tool.close()


def test_two_guests_and_the_owner_browse_side_by_side(machine: Path, site: _Site) -> None:
    """Three users at once, each in a thread: one address, three cookie jars, three profiles."""
    cy, cy_work = _admit(machine, "cy")
    di, di_work = _admit(machine, "di")
    owners = {"user_data_dir": str(machine / "eve" / "profile"), "work_dir": str(machine / "eve")}
    users: dict[str, tuple[user_context.UserContext | None, dict[str, Any]]] = {
        "cy": (cy, {"work_dir": str(cy_work)}),
        "di": (di, {"work_dir": str(di_work)}),
        "owner": (None, owners),
    }
    together = threading.Barrier(len(users))
    seen: dict[str, tuple[str, str, str]] = {}
    threads = [
        threading.Thread(target=_browse, args=(ctx, options, name, site.url, together, seen))
        for name, (ctx, options) in users.items()
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(300)
    assert sorted(seen) == ["cy", "di", "owner"]
    for name in users:
        assert f"who={name}" in seen[name][1]
        others = [other for other in users if other != name and f"who={other}" in seen[name][1]]
        assert not others, f"{name} got the cookie of {others}"
    for name, ctx in (("cy", cy), ("di", di)):
        assert PUBLIC_ONLY in seen[name][0] and MACHINE_PAGE not in seen[name][0]
        assert seen[name][2] == f"{ctx.store}/browser_profile"
        assert (ctx.store / "browser_profile" / "Default").is_dir()
    assert MACHINE_PAGE in seen["owner"][0] and seen["owner"][2] == owners["user_data_dir"]
    assert site.hits.count("/") == 1, "the owner's request only"


def test_owners_tools_are_neither_offered_to_a_guest_nor_work_for_one(
    ada: Task, bob: Task, owner: Task, tmp_path: Path
) -> None:
    offered = [tool.__name__ for tool in owner.tool.get_tools()]
    assert offered == GUESTS_TOOLS[:-1] + list(OWNERS_TOOLS) + GUESTS_TOOLS[-1:], "as ever"
    not_for_a_guest = "Error: {} is not for a guest of this machine: {}."
    with user_context.use(ada.ctx):
        assert [tool.__name__ for tool in ada.tool.get_tools()] == GUESTS_TOOLS
        # Not offered, and of no use to a run that calls them all the same:
        # on the guest's browser and on one that was made for the owner.
        for tool in (ada.tool, owner.tool):
            assert not {offer.__name__ for offer in tool.get_tools()} & set(OWNERS_TOOLS)
            answers = {
                "attach_to_chrome": tool.attach_to_chrome(),
                "use_my_chrome": tool.use_my_chrome("list_tabs"),
                "show_browser": tool.show_browser(),
            }
            for name, why in OWNERS_TOOLS.items():
                assert answers[name] == not_for_a_guest.format(name, why)
        # A browser is its user's: the owner's and another guest's answer nothing.
        another = "Error navigating to about:blank: this browser is another user's"
        assert owner.tool.go_to_url("about:blank") == another
        assert bob.tool.go_to_url("about:blank") == another
        # The owner's Chrome behind the tool, whoever asks for it in a guest's name.
        for call in (my_chrome.call, my_chrome.call_here):
            with pytest.raises(guest.Refused, match="my Chrome is not for a guest"):
                call("list_tabs", {}, 1.0)
        assert my_chrome.open_here("https://example.com/") == (NOT_OPENED, 0)
        answer = my_chrome.run_action("list_tabs", 0, "", "", 0, "", 1.0, str(tmp_path))
        assert answer == not_for_a_guest.format("use_my_chrome", OWNERS_TOOLS["use_my_chrome"])
        bridge = chrome_bridge.ChromeBridge._instance
        chrome_bridge.start_if_enabled(True)
        assert chrome_bridge.ChromeBridge._instance is bridge, "no bridge started for a guest"
        with pytest.raises(chrome_bridge.ChromeBridgeError, match="not for a guest"):
            chrome_bridge.ChromeBridge.instance()
    assert not os.listdir(tmp_path)


def test_guest_behind_a_bot_check_is_not_told_to_call_show_browser(
    ada: Task, owner: Task
) -> None:
    """The note about a page that stays behind a bot check names the tools its run has."""
    for page, way_out in BOT_CHECKS.items():
        note = ada.go(page).splitlines()[0]
        assert note.startswith("Note:  answered with a bot-protection page ("), note
        assert note.endswith(way_out) and "show_browser" not in note, note
    # The owner's run is told to show the page to the user, as ever.
    note = owner.go(next(iter(BOT_CHECKS))).splitlines()[0]
    assert note.endswith(
        "changes. Call show_browser() so the user can log in to Reddit, "
        "or use another source for the same information."
    )


def test_guest_screenshot_is_written_in_the_guests_folders_only(
    ada: Task, bob: Task, owner: Task, machine: Path
) -> None:
    refused = (
        "is outside the folders a guest of this machine may write "
        "(the work folder and the guest's own home folder)"
    )
    assert ada.ctx is not None and bob.ctx is not None
    outside = machine / "shots"
    (ada.work / "way-out").symlink_to(machine)
    ada.go("data:text/html,<h1>a picture</h1>")
    for path in (
        outside / "new-folder" / "a.png",
        bob.ctx.home / "a.png",
        ada.ctx.store / "a.png",
        ada.work / "way-out" / "shots" / "a.png",
    ):
        answer = ada.do(ada.tool.screenshot, str(path))
        assert answer.startswith("Error taking screenshot: ") and answer.endswith(refused), answer
    assert not outside.exists(), "no folder was made for a refused picture"
    assert not (bob.ctx.home / "a.png").exists() and not (ada.ctx.store / "a.png").exists()
    # A relative path is one of the work folder.
    picture = ada.work / "pictures" / "a.png"
    assert ada.do(ada.tool.screenshot, "pictures/a.png") == f"Screenshot saved to {picture}"
    assert picture.read_bytes().startswith(b"\x89PNG")
    # The owner's picture goes where the owner says, as ever.
    owner.go("data:text/html,<h1>a picture</h1>")
    saved = owner.do(owner.tool.screenshot, str(outside / "new-folder" / "a.png"))
    assert saved.startswith("Screenshot saved to ")
    assert (outside / "new-folder" / "a.png").read_bytes().startswith(b"\x89PNG")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_guest_driver_has_no_machine_keys_and_its_temp_folder_is_in_the_store(
    ada: Task, owner: Task
) -> None:
    assert ada.ctx is not None
    ada.go("about:blank")
    owner.go("about:blank")
    owners, guests = _driver_environment(owner.tool), _driver_environment(ada.tool)
    assert owners["ANTHROPIC_API_KEY"] == CANARY, "the owner's driver has the daemon's environment"
    assert not set(guests) & API_KEY_ENV_VARS and CANARY not in "\n".join(guests.values())
    assert guests["TMPDIR"] == str(ada.ctx.store / "browser_profile_tmp")
    assert guests["KISS_HOME"] == str(ada.ctx.store)
    # The guest's Chromium: one way out, and a debugging channel that is no port.
    line, owners_line = _command_line(ada.tool), _command_line(owner.tool)
    assert f"--proxy-server=http://127.0.0.1:{guard_proxy.start()} " in line
    assert "--proxy-bypass-list=<-loopback> " in line
    assert "--remote-debugging-pipe " in line and "--remote-debugging-port" not in line
    assert "--proxy-server" not in owners_line and "--remote-debugging-pipe " in owners_line
    # Both were started although nothing a guest's run starts itself is.
    with user_context.use(ada.ctx), pytest.raises(guest.SpawnRefused):
        subprocess.run(["true"], check=False)


def _copy(tool: WebUseTool, text: str) -> None:
    """Copy *text* in the browser of *tool*: select all of a text box and press Control+C."""
    tool.go_to_url(TEXT_BOX.format(text))
    tool.click(1)
    tool.press_key("Control+a")
    tool.press_key("Control+c")


def _paste(tool: WebUseTool) -> str:
    """Return what Control+V puts into an empty text box in the browser of *tool*."""
    tool.go_to_url(TEXT_BOX.format(""))
    tool.click(1)
    tool.press_key("Control+v")
    return tool.evaluate_script("() => document.getElementById('t').value")


@pytest.mark.skipif(shutil.which("Xvfb") is None, reason="no Xvfb: browsers run headless")
def test_guest_display_is_not_the_owners_and_clipboards_are_apart(
    ada: Task, bob: Task, owner: Task
) -> None:
    owner.do(_copy, owner.tool, "COPIED-BY-THE-OWNER")
    assert "COPIED-BY-THE-OWNER" in owner.do(_paste, owner.tool), "copying works on a display"
    assert "COPIED" not in ada.do(_paste, ada.tool)
    ada.do(_copy, ada.tool, "COPIED-BY-ADA")
    assert "COPIED-BY-ADA" in ada.do(_paste, ada.tool)
    assert "COPIED" not in bob.do(_paste, bob.tool)
    assert "COPIED-BY-THE-OWNER" in owner.do(_paste, owner.tool)
    displays = [task.do(web_stealth.virtual_display) for task in (ada, bob, owner)]
    assert None not in displays and len(set(displays)) == 3


def _note_connections(listener: socket.socket, seen: list[str], done: threading.Event) -> None:
    """Note every TCP connection *listener* gets until *done*."""
    while not done.is_set():
        try:
            connection, _address = listener.accept()
        except TimeoutError:
            continue
        seen.append("tcp")
        connection.close()


def _note_datagrams(listener: socket.socket, seen: list[str], done: threading.Event) -> None:
    """Note every UDP datagram *listener* gets until *done*."""
    while not done.is_set():
        try:
            listener.recvfrom(4096)
        except TimeoutError:
            continue
        seen.append("udp")


def test_guest_webrtc_sends_no_udp_around_the_proxy(ada: Task, owner: Task) -> None:
    """Neither a datagram nor a TCP connection of WebRTC reaches a listener of this machine."""
    tcp, udp = socket.socket(), socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    seen: list[str] = []
    done = threading.Event()
    threads = []
    try:
        for listener, note in ((tcp, _note_connections), (udp, _note_datagrams)):
            listener.bind(("127.0.0.1", 0))
            listener.settimeout(0.1)
            threads.append(threading.Thread(target=note, args=(listener, seen, done)))
        tcp.listen()
        for thread in threads:
            thread.start()
        script = ICE % (udp.getsockname()[1], tcp.getsockname()[1])
        ada.go(A_PAGE)
        assert ada.run(script).strip() == "0", "no candidate: no address was learned"
        time.sleep(0.5)
        guests = list(seen)
        owner.go(A_PAGE)
        owner.run(script)
        time.sleep(0.5)
    finally:
        done.set()
        for thread in threads:
            thread.join(5)
        tcp.close()
        udp.close()
    assert guests == []
    assert {"tcp", "udp"} <= set(seen), "the owner's browser reaches both listeners, as ever"


def test_guest_webtransport_sends_no_udp_around_the_proxy(
    ada: Task, owner: Task, site: _Site, network: None
) -> None:
    """No datagram of a WebTransport a guest's page opens reaches a listener of this machine."""
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    seen: list[str] = []
    done = threading.Event()
    udp.bind(("127.0.0.1", 0))
    udp.settimeout(0.1)
    thread = threading.Thread(target=_note_datagrams, args=(udp, seen, done))
    thread.start()
    try:
        script = WEB_TRANSPORT % udp.getsockname()[1]
        ada.go("https://example.com/")
        assert "failed: " in ada.run(script), "the page has WebTransport, and it does not open"
        time.sleep(0.5)
        guests = list(seen)
        # A page of this machine is of a secure origin too; the owner's browser opens it.
        owner.go(f"http://localhost:{site.port}/")
        owner.run(script)
        time.sleep(0.5)
    finally:
        done.set()
        thread.join(5)
        udp.close()
    assert guests == []
    assert seen, "the owner's browser sends its handshake to the listener, as ever"


def test_no_browser_is_installed_for_a_guest(
    ada: Task, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a machine without a browser a guest's run is told so; installing is the owner's."""
    if web_stealth.chrome_channel() != "chromium":
        pytest.skip("Google Chrome is installed: the browser is not Playwright's own")
    browsers = tmp_path / "browsers"
    browsers.mkdir()
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(browsers))
    with _task(ada.ctx, ada.work, ephemeral=True) as task:
        answer = task.go("about:blank")
    assert answer == (
        "Error navigating to about:blank: no browser is installed on this machine, and none "
        "is installed for a guest: the first browser use of the machine's owner installs it"
    )
    assert not list(browsers.iterdir())


def test_without_the_proxy_a_guest_browser_reaches_nothing(ada: Task, site: _Site) -> None:
    """The proxy is the browser's one way out: without it nothing is reached directly instead.

    The last test of the module: the proxy comes back on the port it had
    while that port is free, which the module's other browsers count on.
    """
    with _task(ada.ctx, ada.work, ephemeral=True) as task:
        assert PUBLIC_ONLY in task.go(site.url)
        guard_proxy._stop()
        try:
            answer = task.go(site.url)
        finally:
            guard_proxy.start()
    assert "ERR_PROXY_CONNECTION_FAILED" in answer and site.hits == []

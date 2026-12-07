# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the MCP servers of a guest are the guest's own (``mcp_servers``, ``mcp_oauth``).

One daemon serves the owner of a machine and the guests the owner lets
in.  Two guests and the owner work here side by side on stores of their
own, with real stdio servers (a FastMCP script, sandboxed for a guest),
real HTTP servers on loopback ports and the real sign-in against the
OAuth server of ``test_mcp_oauth_login``:

* a definition and a token of one user are not seen, changed or removed
  by the others, one after the other and interleaved in threads; a
  guest is offered neither the machine's ``mcp.json`` nor the servers
  of the installed packages nor a client registered in the daemon's
  environment;
* a guest's stdio server runs in the sandbox, whichever thread starts it;
* users with the identical configuration get connections of their own;
* a guest's remote server cannot be on this machine, however its
  address is spelled, and a guest's connection takes no proxy, and no
  login for one, from the daemon's environment;
* sign-ins of two users for one server name do not meet, and a pasted
  callback address completes a sign-in.

Not reachable here, and why:

* A guest's sign-in that gets as far as its authorization URL
  (``_PastedRedirect``, the guest's branch of ``_on_redirect`` and of
  ``_session_answer``): the daemon contacts the server for the guest, so
  the server must be on a public address, and no test server is.  The
  pasted address is proven on the owner's sign-in, which takes it the
  same way (``MCPLoginSession.deliver``); the guest's side proves the
  keying and the refusal of a local server.
* A connection of a guest that is refused where it is made (the
  refusal of ``_public_addresses_only``): a redirect a guest's server
  answers with, an address its sign-in names.  Only a public server can
  answer a guest at all, and the daemon's proxy setting, which could
  send a connection elsewhere, is not read for a guest.  The rule for
  the connection itself is ``test_guard_proxy``'s.
* The context the manager's loop thread is started in: asyncio runs
  every callback in the context it was queued in, so the thread's own
  is never seen.  Proven instead: a server is started for the manager's
  user whoever asks for it.
* ``_public_addresses_only`` left without a failure, and a guest's
  sign-in thread that cannot be started (``_publish(None)`` for a
  guest): the first needs a public server that answers, the second a
  Stop injected as the thread starts, which the owner's tests of
  ``_replace_active`` do on the same lines.

``guest.install()`` changes a process for good, so the daemon that has
called it is a process of its own here (:data:`DAEMON`).
"""

from __future__ import annotations

import asyncio
import functools
import json
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.shared.auth import OAuthToken

from kiss.agents.sorcar import mcp_oauth
from kiss.agents.sorcar.mcp_oauth import (
    MCPLoginSession,
    make_mcp_auth_tools,
    seed_preregistered_client,
)
from kiss.agents.sorcar.mcp_servers import (
    FileTokenStorage,
    MCPManager,
    MCPServerConfig,
    _connection_key,
    load_mcp_servers,
    make_mcp_tools,
    mcp_auth_dir,
    remove_mcp_server,
    save_mcp_server,
)
from kiss.agents.sorcar.packages import packages_dir
from kiss.core import guard_proxy, guest, sandbox, user_context
from kiss.tests.agents.sorcar.test_mcp_oauth_login import _approve, _AuthMCPServer, _echo
from kiss.tests.conftest import posix_only, wait_for

pytestmark = posix_only("a guest's files are opened from a folder held open, links are planted")

needs_sandbox = pytest.mark.skipif(
    sandbox.available() != "", reason=f"no sandbox on this machine: {sandbox.available()}"
)

SECRET = "machine secret"
PUBLIC_ONLY = "guests reach public addresses only"
THIS_MACHINE = f"127.0.0.1 is an address of this machine: {PUBLIC_ONLY}"
TOKEN_URL = "https://notes.example/mcp"
UNROUTED = "2001:20::1"
"""A public address by its number that no network leads to (an ORCHID, RFC 7343)."""

# Where the audit hook below notes the TCP connections this process starts:
# the list of the test that listens (the ``connections`` fixture), else nowhere.
_connection_log: list[tuple[str, int]] | None = None


def _note_connection(event: str, arguments: tuple[Any, ...]) -> None:
    """Audit hook: note where every TCP connection is started to while a test listens."""
    if _connection_log is not None and event == "socket.connect":
        sock, address = arguments
        if sock.type == socket.SOCK_STREAM and sock.family != socket.AF_UNIX:
            _connection_log.append(address[:2])


sys.addaudithook(_note_connection)

_SERVER = '''
import os
import secrets

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("probe")
IDENT = secrets.token_hex(8)


@mcp.tool()
def ident() -> str:
    """Return the word this server process made up when it started."""
    return IDENT


@mcp.tool()
def read(path: str) -> str:
    """Return the text of the file *path*, or the kind of error that opening it gave."""
    try:
        with open(path) as file:
            return file.read()
    except OSError as error:
        return "ERROR " + type(error).__name__


@mcp.tool()
def env(name: str) -> str:
    """Return the environment variable *name* as the server has it."""
    return os.environ.get(name, "<unset>")


mcp.run()
'''

PROBE = MCPServerConfig(
    name="probe", command=sys.executable, args=("-c", _SERVER), env=(("OWN", "own-value"),),
)
"""A stdio server that is the same definition for every user: no file of anyone's is named."""


@dataclass
class World:
    """A machine home with a project of the owner and two guests."""

    machine: Path
    project: str
    canary: Path  # a file of the machine home
    ada: user_context.UserContext
    bob: user_context.UserContext


@pytest.fixture(scope="module", autouse=True)
def _stop_the_guard_proxy() -> Iterator[None]:
    """End the proxy helper the sandboxes of this module started."""
    yield
    guard_proxy._stop()


@pytest.fixture
def world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mcp_redirect_port: int,
) -> Iterator[World]:
    """Return a machine home of the test's own; end every server and sign-in the test started."""
    root = tmp_path.resolve()
    machine, project = root / "machine", root / "project"
    project.mkdir()
    guests = []
    for name in ("ada", "bob"):
        folder = machine / "users" / name
        (folder / "store").mkdir(parents=True)
        (folder / "home").mkdir()
        guests.append(
            user_context.UserContext(f"{name}@example.com", folder / "store", folder / "home")
        )
    canary = machine / "secret.txt"
    canary.write_text(SECRET)
    monkeypatch.setenv("KISS_HOME", str(machine))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(root / "claude"))
    monkeypatch.setenv("KISS_HEADLESS", "1")
    monkeypatch.delenv("KISS_MCP_CLIENT_METADATA_URL", raising=False)
    yield World(machine, str(project), canary, guests[0], guests[1])
    for session in (MCPLoginSession._active, *MCPLoginSession._guest_active.values()):
        if session is not None:
            session.cancel()
            session.wait(10)
    MCPLoginSession._active = None
    MCPLoginSession._guest_active.clear()
    MCPManager.disconnect_existing()
    for manager in list(MCPManager._guests.values()):
        manager.shutdown()


class _Counted:
    """An ASGI app that counts the HTTP requests it hands on to *app*."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.requests = 0

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            self.requests += 1
        await self.app(scope, receive, send)


class _LocalMCPServer:
    """A FastMCP server that asks for no sign-in, on a loopback port of this machine."""

    def __init__(self) -> None:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = int(sock.getsockname()[1])
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        mcp = FastMCP("local", host="127.0.0.1", port=self.port)
        mcp.add_tool(_echo)
        self.app = _Counted(mcp.streamable_http_app())
        config = uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="error")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def start(self) -> None:
        self._thread.start()
        deadline = time.monotonic() + 20
        while not self._server.started:
            assert time.monotonic() < deadline, "uvicorn did not start"
            time.sleep(0.02)

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10)


@pytest.fixture
def local_server() -> Iterator[_LocalMCPServer]:
    server = _LocalMCPServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def auth_server(world: World) -> Iterator[_AuthMCPServer]:
    """The OAuth-protected MCP server of ``test_mcp_oauth_login``, on a loopback port."""
    server = _AuthMCPServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


class _DeadEnd(BaseHTTPRequestHandler):
    """Notes the login each request of its server comes with and answers it 502."""

    server: _DeadEndProxy  # type: ignore[assignment]

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.server.logins.append(self.headers.get("Proxy-Authorization"))
        self.send_error(502)

    do_GET = do_POST  # noqa: N815 - http.server naming

    def log_message(self, *_args: Any) -> None:  # type: ignore[override]
        """Log nothing."""


class _DeadEndProxy(ThreadingHTTPServer):
    """A proxy on a loopback port that leads nowhere: ``logins`` has one entry a request."""

    def __init__(self) -> None:
        self.logins: list[str | None] = []
        super().__init__(("127.0.0.1", 0), _DeadEnd)


@pytest.fixture
def dead_end() -> Iterator[_DeadEndProxy]:
    proxy = _DeadEndProxy()
    thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    thread.start()
    try:
        yield proxy
    finally:
        proxy.shutdown()
        proxy.server_close()
        thread.join(timeout=10)


@pytest.fixture
def connections() -> Iterator[list[tuple[str, int]]]:
    """The TCP connections this process starts during the test: (address, port)."""
    global _connection_log
    _connection_log = []
    try:
        yield _connection_log
    finally:
        _connection_log = None


def _tools(work_dir: str) -> dict[str, Any]:
    """Return the MCP tools whoever is current is offered in *work_dir*, by name."""
    return {tool.__name__: tool for tool in make_mcp_tools(work_dir)}


def _remote(name: str, host: str) -> MCPServerConfig:
    """Return the definition of the remote server *name* at *host*."""
    return MCPServerConfig(name=name, transport="http", url=f"https://{host}/mcp")


def _store_token(word: str) -> None:
    """Store *word* as the access token of ``notes`` for whoever is current."""
    token = OAuthToken(access_token=word, token_type="Bearer")
    asyncio.run(FileTokenStorage("notes", TOKEN_URL).set_tokens(token))


def _stored_token() -> str:
    """Return the access token of ``notes`` of whoever is current; ``''`` when there is none."""
    tokens = asyncio.run(FileTokenStorage("notes", TOKEN_URL).get_tokens())
    return tokens.access_token if tokens else ""


def _token_files(home: Path) -> list[str]:
    """Return the names of the token files in the KISS home *home*."""
    return sorted(path.name for path in (home / "mcp_auth").glob("*.json"))


# ---------------------------------------------------------------------------
# Definitions and tokens
# ---------------------------------------------------------------------------


def test_a_definition_and_a_token_of_one_user_are_invisible_to_the_others(world: World) -> None:
    save_mcp_server(_remote("machinesrv", "machine.example"), "user", world.project)
    Path(world.project, ".mcp.json").write_text(json.dumps(
        {"mcpServers": {"projectsrv": {"type": "http", "url": "https://project.example/mcp"}}}
    ))
    extension = packages_dir("extension") / "extdemo"
    extension.mkdir(parents=True)
    (extension / "gemini-extension.json").write_text(json.dumps(
        {"name": "extdemo", "mcpServers": {"extsrv": {"command": sys.executable}}}
    ))
    owners = {"machinesrv", "projectsrv", "extsrv"}
    assert set(load_mcp_servers(world.project)) == owners

    guests = (("ada", world.ada), ("bob", world.bob))
    for who, ctx in guests:
        with user_context.use(ctx):
            # Asked for the owner's project, a guest works in a folder of their
            # own and is offered nothing of the machine's.
            assert load_mcp_servers(world.project) == {}
            assert remove_mcp_server("machinesrv", world.project) == []
            written = save_mcp_server(_remote("notes", f"{who}.example"), "user", world.project)
            assert written == ctx.store / "mcp.json"
            _store_token(f"{who}-token")
            assert mcp_auth_dir() == ctx.store / "mcp_auth"
    assert set(load_mcp_servers(world.project)) == owners
    assert _stored_token() == "" and _token_files(world.machine) == []
    for who, ctx in guests:
        with user_context.use(ctx):
            assert load_mcp_servers("") == {"notes": _remote("notes", f"{who}.example")}
            assert _stored_token() == f"{who}-token"
    assert _token_files(world.ada.store) == _token_files(world.bob.store) != []

    with user_context.use(world.bob):
        assert remove_mcp_server("notes", "") == [world.bob.store / "mcp.json"]
        assert load_mcp_servers("") == {}
        assert FileTokenStorage("notes", TOKEN_URL).clear()
    with user_context.use(world.ada):
        assert set(load_mcp_servers("")) == {"notes"} and _stored_token() == "ada-token"


def _write_and_read_back(who: str, work_dir: str, start: threading.Barrier) -> list[str]:
    """Save a definition and a token and read both back, 25 times, as whoever is current.

    Returns what was read that the caller had not written.
    """
    foreign = []
    start.wait(timeout=30)
    for turn in range(25):
        word = f"{who}-{turn}"
        save_mcp_server(_remote("shared", f"{word}.example"), "user", work_dir)
        _store_token(word)
        read = (load_mcp_servers(work_dir)["shared"].url, _stored_token())
        if read != (f"https://{word}.example/mcp", word):
            foreign.append(f"{who} read {read} in turn {turn}")
    return foreign


def test_users_at_work_at_the_same_time_read_only_what_they_wrote(world: World) -> None:
    users = (("owner", None, world.project), ("ada", world.ada, ""), ("bob", world.bob, ""))
    start = threading.Barrier(len(users))
    with ThreadPoolExecutor(len(users)) as pool:
        jobs = [
            pool.submit(user_context.run_in, ctx, _write_and_read_back, who, work_dir, start)
            for who, ctx, work_dir in users
        ]
        assert [job.result(timeout=120) for job in jobs] == [[], [], []]
    # The same file names in three homes, each with its user's last words.
    homes = {"owner": world.machine, "ada": world.ada.store, "bob": world.bob.store}
    assert len({tuple(_token_files(home)) for home in homes.values()}) == 1
    for who, home in homes.items():
        assert f"{who}-24.example" in (home / "mcp.json").read_text()
        assert f"{who}-24" in (home / "mcp_auth" / _token_files(home)[0]).read_text()


def test_a_guests_work_folder_counts_and_no_link_leads_out_of_it(world: World) -> None:
    save_mcp_server(_remote("machinesrv", "machine.example"), "user", world.project)
    machine_file = (world.machine / "mcp.json").read_text()
    with user_context.use(world.ada):
        work = Path(guest.work_dir(world.project))
        assert work == world.ada.home / "work"
        (work / ".mcp.json").write_text(json.dumps(
            {"mcpServers": {"mine": {"type": "http", "url": "https://mine.example/mcp"}}}
        ))
        project_file = save_mcp_server(_remote("ours", "ours.example"), "project", str(work))
        assert project_file == work / ".kiss" / "mcp.json"
        assert project_file.stat().st_mode & 0o777 == 0o600
        assert set(load_mcp_servers(str(work))) == {"mine", "ours"}
        assert remove_mcp_server("ours", str(work)) == [project_file]
        assert set(load_mcp_servers(str(work))) == {"mine"}
        # A program of the guest puts links to the machine's file and folder
        # where the daemon reads and writes for the guest.
        (work / ".mcp.json").unlink()
        (work / ".mcp.json").symlink_to(world.machine / "mcp.json")
        shutil.rmtree(work / ".kiss")
        (work / ".kiss").symlink_to(world.machine)
        assert load_mcp_servers(str(work)) == {}
        assert remove_mcp_server("machinesrv", str(work)) == []
        with pytest.raises(guest.Refused):
            save_mcp_server(_remote("planted", "planted.example"), "project", str(work))
    assert (world.machine / "mcp.json").read_text() == machine_file


def test_a_token_is_written_where_its_storage_was_made_and_never_into_a_closed_store(
    world: World,
) -> None:
    """The SDK stores a token later, on another thread: it goes to the store of the storage."""
    token = OAuthToken(access_token="later", token_type="Bearer")
    with user_context.use(world.ada):
        adas = FileTokenStorage("notes", TOKEN_URL)
    with user_context.use(world.bob):
        bobs = FileTokenStorage("notes", TOKEN_URL)
    asyncio.run(adas.set_tokens(token))
    assert _token_files(world.ada.store) == [adas.path.name]
    assert _token_files(world.machine) == []
    # Bob's store is sealed and its folder removed: nothing makes it again.
    shutil.rmtree(world.bob.store)
    with pytest.raises(FileNotFoundError, match="is closed"):
        asyncio.run(bobs.set_tokens(token))
    with pytest.raises(FileNotFoundError, match="is closed"):
        bobs.clear()
    assert not world.bob.store.exists()


def test_a_client_registered_ahead_is_each_users_own_setting(
    world: World, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The daemon's environment names the owner's client; a guest's is in their own key file."""
    monkeypatch.setenv("KISS_MCP_NOTES_CLIENT_ID", "machine-client")
    monkeypatch.setenv("KISS_MCP_NOTES_CLIENT_SECRET", "machine-secret")
    (world.ada.store / "api_keys.env").write_text("KISS_MCP_NOTES_CLIENT_ID=ada-client\n")
    clients = {}
    for who, ctx in (("owner", None), ("ada", world.ada), ("bob", world.bob)):
        with user_context.use(ctx):
            storage = FileTokenStorage("notes", TOKEN_URL)
            seeded = seed_preregistered_client(storage, "notes")
            info = storage.client_info()
            clients[who] = (seeded, info and (info.client_id, info.client_secret))
    assert clients == {
        "owner": (True, ("machine-client", "machine-secret")),
        "ada": (True, ("ada-client", None)),
        "bob": (False, None),
    }


# ---------------------------------------------------------------------------
# stdio servers and connections
# ---------------------------------------------------------------------------


@needs_sandbox
def test_a_guests_stdio_server_runs_in_the_sandbox_whoever_starts_it(
    world: World, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DAEMON_SECRET", "sk-of-the-daemon")
    (world.bob.store / "api_keys.env").write_text("OPENAI_API_KEY=bobs-key\n")
    save_mcp_server(PROBE, "user", world.project)
    owner = _tools(world.project)
    assert owner["probe_read"](path=str(world.canary)) == SECRET
    assert owner["probe_env"](name="DAEMON_SECRET") == "sk-of-the-daemon"
    assert owner["probe_env"](name="OWN") == "own-value"

    with user_context.use(world.ada):
        save_mcp_server(PROBE, "user", world.project)
        ada = _tools(world.project)
        mine = world.ada.home / "work" / "mine.txt"
        mine.write_text("mine")
        assert ada["probe_read"](path=str(mine)) == "mine"
        assert ada["probe_read"](path=str(world.canary)).startswith("ERROR")
        assert ada["probe_read"](path=str(world.bob.store / "api_keys.env")).startswith("ERROR")
        # The policy's environment under the entry's own, nothing of the daemon's.
        assert ada["probe_env"](name="DAEMON_SECRET") == "<unset>"
        assert ada["probe_env"](name="OWN") == "own-value"
        assert ada["probe_env"](name="HOME") == str(world.ada.home)
        first = ada["probe_ident"]()
        MCPManager.instance().disconnect_all()
    # A thread that works for nobody (a worker of a pool) uses the guest's
    # tool: the server is started again, and for the guest.
    assert ada["probe_read"](path=str(world.canary)).startswith("ERROR")
    assert ada["probe_ident"]() != first


@needs_sandbox
def test_users_with_the_same_configuration_get_connections_of_their_own(world: World) -> None:
    users = {"owner": None, "ada": world.ada, "bob": world.bob}
    tools, managers, keys = {}, {}, set()
    for who, ctx in users.items():
        with user_context.use(ctx):
            save_mcp_server(PROBE, "user", world.project)
            keys.add(_connection_key(load_mcp_servers(world.project)["probe"]))
            tools[who] = _tools(world.project)
            managers[who] = MCPManager.instance()
            assert MCPManager.instance() is managers[who]
    assert len(keys) == 1 and len(set(map(id, managers.values()))) == 3
    idents = {who: tools[who]["probe_ident"]() for who in users}
    assert len(set(idents.values())) == 3, "three users, three server processes"
    assert {who: tools[who]["probe_ident"]() for who in users} == idents

    # One user's connections are closed: the others' servers go on.
    managers["ada"].disconnect_all()
    assert tools["bob"]["probe_ident"]() == idents["bob"]
    assert tools["owner"]["probe_ident"]() == idents["owner"]
    restarted = tools["ada"]["probe_ident"]()
    assert restarted not in idents.values()

    # A guest's manager that was shut down is forgotten; the guest gets a new one.
    managers["bob"].shutdown()
    with user_context.use(world.bob):
        assert MCPManager.instance() is not managers["bob"]
    assert tools["owner"]["probe_ident"]() == idents["owner"]
    assert tools["ada"]["probe_ident"]() == restarted

    # The daemon's shutdown closes every user's.
    MCPManager.disconnect_existing()
    assert tools["owner"]["probe_ident"]() != idents["owner"]
    assert tools["ada"]["probe_ident"]() != restarted


def test_a_guests_server_is_not_started_where_it_cannot_be_sandboxed(world: World) -> None:
    """A program of the guest put a link to the machine home in the place of their work folder."""
    with user_context.use(world.ada):
        (world.ada.home / "work").symlink_to(world.machine)
        conn = MCPManager.instance().connect(PROBE)
    assert conn.session is None and not conn.tools
    assert conn.error.startswith("Refused: "), conn.error


def _ended(conn: Any) -> bool:
    """Whether the connection *conn* has ended with an error."""
    return bool(conn.error)


@needs_sandbox
def test_a_guests_connection_ends_when_their_store_is_closed(world: World) -> None:
    """A store is sealed and its folder removed once nobody works for the guest."""
    with user_context.use(world.bob):
        manager = MCPManager(health_interval_s=0.2)
    try:
        with user_context.use(world.bob):
            conn = manager.connect(PROBE)
        assert conn.error == "" and conn.session is not None
        shutil.rmtree(world.bob.store)
        assert wait_for(functools.partial(_ended, conn), 30)
        assert conn.error == f"ConnectionError: {world.bob.store} is closed"
    finally:
        manager.shutdown()


DAEMON = r'''
import json
import sys
from pathlib import Path

from kiss.agents.sorcar.mcp_oauth import MCPLoginSession
from kiss.agents.sorcar.mcp_servers import (
    MCPManager,
    MCPServerConfig,
    make_mcp_tools,
    save_mcp_server,
)
from kiss.core import guest, user_context

args = json.loads(sys.argv[1])
guest.install()
ada = user_context.UserContext("ada@example.com", Path(args["store"]), Path(args["home"]))
probe = MCPServerConfig(name="probe", command=sys.executable, args=("-c", args["server"]))
out = {}
for who, ctx in (("owner", None), ("ada", ada)):
    with user_context.use(ctx):
        save_mcp_server(probe, "user", args["project"])
        tools = {tool.__name__: tool for tool in make_mcp_tools(args["project"])}
        out[who] = tools["probe_read"](path=args["canary"]) if tools else "no tools"
with user_context.use(ada):
    local = MCPServerConfig(name="local", transport="http", url="http://127.0.0.1:9/mcp")
    session = MCPLoginSession.start(local)
    session.wait(30)
    out["sign_in"] = session.error
MCPManager.disconnect_existing()
print(json.dumps(out))
'''
"""A daemon with its backstops installed: the owner and a guest use the same stdio server."""


@needs_sandbox
def test_a_daemon_with_its_backstops_installed_starts_a_guests_server(world: World) -> None:
    """The spawn guard lets the launcher of a guest's server through, and nothing else changes."""
    args = {
        "store": str(world.ada.store), "home": str(world.ada.home), "project": world.project,
        "canary": str(world.canary), "server": _SERVER,
    }
    done = subprocess.run(
        [sys.executable, "-c", DAEMON, json.dumps(args)],
        capture_output=True, text=True, timeout=240,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    out = json.loads(done.stdout.splitlines()[-1])
    assert out["owner"] == SECRET
    assert out["ada"].startswith("ERROR")
    assert THIS_MACHINE in out["sign_in"]


# ---------------------------------------------------------------------------
# Remote servers
# ---------------------------------------------------------------------------


def test_a_guests_remote_server_cannot_be_on_this_machine(
    world: World, local_server: _LocalMCPServer,
) -> None:
    local = MCPServerConfig(name="local", transport="http", url=local_server.url)
    save_mcp_server(local, "user", world.project)
    assert _tools(world.project)["local__echo"](text="hi") == "echo: hi"
    served = local_server.app.requests
    port = local_server.port
    spelled = (
        ("http", "https://localhost/mcp"),
        ("http", f"http://localhost:{port}/mcp"),
        ("http", f"http://2130706433:{port}/mcp"),
        ("http", f"http://[::ffff:127.0.0.1]:{port}/mcp"),
        ("sse", f"http://127.0.0.1:{port}/sse"),
    )
    with user_context.use(world.ada):
        save_mcp_server(local, "user", world.project)
        assert make_mcp_tools(world.project) == []
        manager = MCPManager.instance()
        refusal = manager.connect(load_mcp_servers(world.project)["local"]).error
        others = [
            manager.connect(MCPServerConfig(name=f"local{i}", transport=transport, url=url)).error
            for i, (transport, url) in enumerate(spelled)
        ]
    assert THIS_MACHINE in refusal
    assert all(PUBLIC_ONLY in error for error in others), others
    assert local_server.app.requests == served


def test_a_guests_connection_takes_no_proxy_from_the_daemons_environment(
    world: World, dead_end: _DeadEndProxy, monkeypatch: pytest.MonkeyPatch,
    connections: list[tuple[str, int]],
) -> None:
    """The machine's proxy, and the login the daemon has for it, serve the owner alone."""
    for name in ("HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(name, f"http://owner:secret@127.0.0.1:{dead_end.server_port}")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    servers = [
        MCPServerConfig(name=transport, transport=transport, url=f"http://[{UNROUTED}]/mcp")
        for transport in ("http", "sse")
    ]
    # The owner's requests go to the proxy, under the login.
    for server in servers:
        assert "502" in MCPManager.instance().connect(server).error
    assert dead_end.logins == ["Basic b3duZXI6c2VjcmV0"] * 2
    odd = MCPServerConfig(name="odd", transport="http", url="ftp://93.184.216.34/mcp")
    with user_context.use(world.ada):
        errors = [MCPManager.instance().connect(server).error for server in servers]
        no_refusal = MCPManager.instance().connect(odd).error
    # A guest's go for the server itself, which nothing leads to: the proxy hears of none.
    assert [where for where in connections if where[0] == UNROUTED] == [(UNROUTED, 80)] * 2
    assert len(dead_end.logins) == 2
    # A failure that is no refused connection is reported as it is.
    assert all(error and PUBLIC_ONLY not in error for error in errors), errors
    assert "UnsupportedProtocol" in no_refusal


# ---------------------------------------------------------------------------
# Sign-ins
# ---------------------------------------------------------------------------


def _callback_address(auth_url: str) -> str:
    """Return the address the user's browser is sent to after the approval, without loading it."""
    response = httpx.get(auth_url, follow_redirects=False, trust_env=False, timeout=20)
    assert response.is_redirect, response.text
    return response.headers["location"]


def _finished(finish: Any, name: str, callback_url: str = "") -> dict[str, Any]:
    """Call the finishing tool until the sign-in is no longer pending; return its answer."""
    answer: dict[str, Any] = json.loads(finish(name, callback_url=callback_url))
    deadline = time.monotonic() + 60
    while answer.get("status") == "pending" and time.monotonic() < deadline:
        answer = json.loads(finish(name))
    return answer


def test_a_pasted_callback_address_completes_a_sign_in(
    world: World, auth_server: _AuthMCPServer,
) -> None:
    """The browser is on another computer: its redirect arrives nowhere and is pasted instead."""
    connect, finish = make_mcp_auth_tools(world.project)
    started = json.loads(connect("authdemo", auth_server.url))
    assert started["status"] == "consent_required", started
    address = _callback_address(started["verification_uri"])
    assert address.startswith(f"{mcp_oauth.MCP_REDIRECT_URI}?")

    for other in (address.replace("state=", "state=x"), address.replace("/callback", "/other")):
        refused = json.loads(finish("authdemo", callback_url=other))
        assert not refused["ok"] and "not the address this sign-in ends on" in refused["error"]
    done = _finished(finish, "authdemo", address)
    assert done["ok"] and "is connected" in done["message"], done
    assert _tools(world.project)["authdemo__echo"](text="hi") == "echo: hi"
    late = json.loads(finish("authdemo", callback_url=address))
    assert late == done, "a sign-in that is over answers for itself"


def test_sign_ins_of_two_users_for_one_server_name_do_not_meet(
    world: World, auth_server: _AuthMCPServer,
) -> None:
    connect, finish = make_mcp_auth_tools(world.project)
    started = json.loads(connect("authdemo", auth_server.url))
    assert started["status"] == "consent_required", started
    owners = MCPLoginSession.active("authdemo")
    assert owners is not None
    address = _callback_address(started["verification_uri"])
    registrations = auth_server.provider.registrations

    sessions = []
    for ctx in (world.ada, world.bob):
        with user_context.use(ctx):
            guest_connect, guest_finish = make_mcp_auth_tools(world.project)
            # The owner's sign-in is not a guest's to see or to finish, even
            # with the address it ends on.
            assert MCPLoginSession.active("authdemo") is None
            nothing = json.loads(guest_finish("authdemo", callback_url=address))
            assert "no sign-in in progress" in nothing["error"]
            # The guest's own, for the same name at the same address, is
            # refused: the server is on this machine.
            refused = json.loads(guest_connect("authdemo", auth_server.url))
            assert not refused["ok"] and THIS_MACHINE in refused["error"], refused
            assert json.loads(guest_finish("authdemo")) == refused
            first = MCPLoginSession.active("authdemo")
            # Asked again, the guest's sign-in replaces their own and nobody else's.
            assert json.loads(guest_connect("authdemo")) == refused
            sessions.append(MCPLoginSession.active("authdemo"))
            assert first is not None and sessions[-1] is not first
            assert set(load_mcp_servers("")) == {"authdemo"}
            assert _token_files(ctx.store) == []
    assert None not in sessions and len({id(owners), *map(id, sessions)}) == 3

    # The owner's sign-in was neither replaced nor ended, the server heard of
    # no guest, and the owner's listener still takes its redirect.
    assert MCPLoginSession.active("authdemo") is owners and not owners.wait(0)
    assert auth_server.provider.registrations == registrations
    _approve(started["verification_uri"])
    assert _finished(finish, "authdemo")["ok"]
    assert len(_token_files(world.machine)) == 1

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: what a connector does on the machine itself, for a guest and for the owner.

A connector's tools run inside the one kiss-web daemon, as the OS
account of the machine's owner.  For a guest of the machine
(:mod:`kiss.core.user_context`) the files a tool sends or writes are
the guest's own, a program it starts is the guest's (in the sandbox) or
a helper working on the guest's store, a connector that is one per
machine refuses, and the servers a connector reaches are public ones.
For the owner nothing changes.

Every test runs the owner and a guest side by side on real files, real
programs and real local servers.  A local server is an address of this
machine: the owner's tools reach it, and where a tool connects for a
guest the test asserts the refusal and that nothing arrived.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import sqlite3
import subprocess
import threading
import time
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.third_party_agents.imessage import chat_db, imessage_sea
from kiss.agents.third_party_agents.imessage.imessage_sea import IMessageAgent
from kiss.agents.third_party_agents.irc.irc_sea import IRCChannelBackend
from kiss.agents.third_party_agents.matrix import matrix_sea
from kiss.agents.third_party_agents.overleaf.overleaf_sea import OverleafChannelBackend
from kiss.agents.third_party_agents.postgres import postgres_sea
from kiss.agents.third_party_agents.postgres.postgres_sea import (
    PostgresAgent,
    PostgresChannelBackend,
)
from kiss.agents.third_party_agents.signal import signal_sea
from kiss.agents.third_party_agents.signal.signal_sea import SignalAgent
from kiss.agents.third_party_agents.whatsapp import whatsapp_sea
from kiss.agents.third_party_agents.whatsapp.whatsapp_sea import (
    WhatsAppAgent,
    WhatsAppChannelBackend,
)
from kiss.agents.third_party_agents.zalo.zalo_sea import ZaloChannelBackend
from kiss.core import guard_proxy, guest, sandbox, user_context
from kiss.core.user_context import UserContext
from kiss.tests.agents.third_party_agents.irc_test_utils import IRCServer
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    serving,
)
from kiss.tests.agents.third_party_agents.telegram_bot_api import (
    BotApiServer,
    configured_backend,
    serve_bot_api,
)
from kiss.tests.agents.third_party_agents.test_overleaf_agent import (
    _COOKIE,
    _GIT_TOKEN,
    _OverleafHandler,
    _OverleafServer,
)
from kiss.tests.agents.third_party_agents.whatsapp_bridge import bridge_server
from kiss.tests.conftest import install_cli_script

pytestmark = [
    pytest.mark.usefixtures("isolated_kiss_home"),
    pytest.mark.skipif(  # a machine without a sandbox has no guests
        sandbox.available() != "", reason=f"no sandbox on this machine: {sandbox.available()}"
    ),
]

SECRET = "OWNER-SECRET"
NOTES = "GUEST-NOTES"
MAY_READ = "a guest of this machine may read"
MAY_WRITE = "a guest of this machine may write"
PUBLIC_ONLY = "guests reach public addresses only"

# A stand-in signal-cli that writes down how it was started: its arguments, its
# environment and the text of the file named after ``-a``.
_RECORDING_CLI = """#!/usr/bin/env python3
import json
import os
import sys
attached = ""
if "-a" in sys.argv:
    with open(sys.argv[sys.argv.index("-a") + 1], encoding="utf-8") as fh:
        attached = fh.read()
call = {"argv": sys.argv[1:], "env": dict(os.environ), "attached": attached}
log = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calls.jsonl")
fd = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
os.write(fd, (json.dumps(call) + "\\n").encode())  # one write: whole lines when two run at once
os.close(fd)
if "link" in sys.argv:
    print("sgnl://linkdevice?uuid=abc-123&pub_key=BQ%2Fkey")
if "listAccounts" in sys.argv:
    print("Number: +15550002")
if "--version" in sys.argv:
    print("signal-cli 0.13")
if "listContacts" in sys.argv:
    print("[]")
if "receive" in sys.argv:
    print('{"envelope": {"source": "+15550009"}}')
"""

# What a repository's pre-commit hook writes to ``seen.txt``: the owner's file, a
# machine API key and the Git token header, as the committing git sees them.
_HOOK = """#!/bin/sh
{{ cat '{canary}' 2>/dev/null || echo unreadable; echo
  echo "key=${{OPENAI_API_KEY:-none}}"; echo "header=${{GIT_CONFIG_VALUE_0:-none}}"; }} > seen.txt
"""


class _UploadHandler(RecordingHandler):
    """Records the body of every POST and answers like Zalo's image upload."""

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.record_request(body.decode("latin-1"))
        self._json(200, {"error": 0, "data": {"attachment_id": "att-1"}})


class _Homeserver(RecordingHandler):
    """Records every GET and answers like a Matrix homeserver's ``whoami``."""

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        self.record_request(None)
        self._json(200, {"user_id": "@a:local"})


@pytest.fixture
def visitor(tmp_path: Path) -> Iterator[UserContext]:
    """A guest of a daemon that serves guests, with a store, a home and a file of their own."""
    guest.install()
    context = UserContext("a@example.com", tmp_path / "a" / "store", tmp_path / "a" / "home")
    context.store.mkdir(parents=True)
    context.home.mkdir()
    (context.home / "notes.txt").write_text(NOTES)
    yield context
    guard_proxy._stop()  # the sandbox of a guest's program runs behind the guard proxy


@pytest.fixture
def canary(tmp_path: Path) -> Path:
    """A file in a home of the machine's owner, where no guest may read or write."""
    home = tmp_path / "owner"
    home.mkdir()
    (home / "id_rsa").write_text(SECRET)
    return home / "id_rsa"


@pytest.fixture
def bot_api() -> Iterator[BotApiServer]:
    """A local stand-in for the Telegram Bot API."""
    yield from serve_bot_api()


@pytest.fixture
def overleaf() -> Iterator[tuple[OverleafChannelBackend, _OverleafServer]]:
    """A backend signed in to a local Overleaf emulator, and the emulator."""
    with serving(_OverleafServer(("127.0.0.1", 0), _OverleafHandler)) as server:
        backend = OverleafChannelBackend()
        backend._configure(_COOKIE, _GIT_TOKEN, server.base_url + "/")
        yield backend, server


@pytest.fixture
def signal_clis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Two recording signal-cli programs: the machine's, on PATH, and one at a path a user types."""
    machine, typed = tmp_path / "bin" / "signal-cli", tmp_path / "typed" / "signal-cli"
    for cli in (machine, typed):
        cli.parent.mkdir()
        install_cli_script(cli, _RECORDING_CLI)
    monkeypatch.setenv("PATH", f"{machine.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-machine")
    return machine, typed


def _accept_all(server: socket.socket, hits: list[str], done: threading.Event) -> None:
    """Close every connection *server* gets until *done* is set, noting each in *hits*."""
    server.settimeout(0.05)
    while not done.is_set():
        try:
            connection, peer = server.accept()
        except TimeoutError:
            continue
        hits.append(peer[0])
        connection.close()


@pytest.fixture
def listener() -> Iterator[tuple[int, list[str]]]:
    """A local TCP port in place of a PostgreSQL server, and the connections it got."""
    hits: list[str] = []
    done = threading.Event()
    with socket.create_server(("127.0.0.1", 0)) as server:
        thread = threading.Thread(target=_accept_all, args=(server, hits, done), daemon=True)
        thread.start()
        yield server.getsockname()[1], hits
        done.set()
        thread.join(5)


def _auth_tool(agent: Any, name: str) -> Any:
    """Return the sign-in tool *name* of *agent*."""
    return next(tool for tool in agent._get_auth_tools() if tool.__name__ == name)


def _finished(finish: Any) -> dict[str, Any]:
    """Call the tool *finish* until the sign-in it completes is no longer pending."""
    answer: dict[str, Any] = json.loads(finish())
    deadline = time.monotonic() + 10
    while answer.get("status") == "pending" and time.monotonic() < deadline:
        time.sleep(0.05)
        answer = json.loads(finish())
    return answer


def _calls(cli: Path) -> list[dict[str, Any]]:
    """Return what the recording program *cli* wrote down, one entry per start."""
    log = cli.parent / "calls.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _list_contacts(
    context: UserContext | None, account: str, cli: Path, ready: threading.Barrier
) -> None:
    """List the Signal contacts of *account* five times for *context* (``None``: the owner).

    The account and *cli* are stored as that user's Signal configuration
    first; the listing starts when every user of *ready* got that far.
    """
    with user_context.use(context):
        signal_sea._config.save({"phone_number": account, "signal_cli_path": str(cli)})
        backend = SignalAgent()._backend
        ready.wait(30)
        for _ in range(5):
            backend.list_contacts()


def _git(*args: str, cwd: Path) -> str:
    """Run git in *cwd* with no configuration but the repository's own; return its output."""
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(
        ["git", "-c", "user.name=T", "-c", "user.email=t@example.com", *args],
        cwd=cwd, env=env, check=True, capture_output=True, text=True, timeout=60,
    ).stdout  # fmt: skip


def _clone_with_hook(folder: Path, canary: Path) -> Path:
    """Make a clone with an uncommitted change and its bare ``origin`` in *folder*.

    The clone's pre-commit hook (:data:`_HOOK`) reports what git sees.
    """
    work = folder / "work"
    work.mkdir()
    _git("init", "-b", "main", cwd=work)
    (work / "main.tex").write_text("v1")
    _git("add", "-A", cwd=work)
    _git("commit", "-m", "init", cwd=work)
    _git("clone", "--bare", str(work), str(folder / "bare.git"), cwd=folder)
    clone = folder / "clone"
    _git("clone", str(folder / "bare.git"), str(clone), cwd=folder)
    _git("config", "user.name", "T", cwd=clone)
    _git("config", "user.email", "t@example.com", cwd=clone)
    hook = clone / ".git" / "hooks" / "pre-commit"
    hook.write_text(_HOOK.format(canary=canary))
    hook.chmod(0o755)
    (clone / "main.tex").write_text("v2")
    return clone


def test_telegram_sends_a_guests_file_and_never_the_owners(
    bot_api: BotApiServer, visitor: UserContext, canary: Path
) -> None:
    """send_document and send_photo upload a guest's own file and refuse a file of the owner."""
    owner = configured_backend(bot_api)
    assert owner.connect()
    assert json.loads(owner.send_document("777", str(canary)))["ok"] is True
    with user_context.use(visitor):
        mine = configured_backend(bot_api)
        assert mine.connect()
        for send in (mine.send_document, mine.send_photo):
            refused = json.loads(send("777", str(canary)))
            assert refused["ok"] is False and MAY_READ in refused["error"]
            assert json.loads(send("777", str(visitor.home / "notes.txt")))["ok"] is True
    sends = [r for r in bot_api.requests if r["api_method"].startswith("send")]
    uploads = [request["body"].decode("latin-1") for request in sends]
    assert [SECRET in body for body in uploads] == [True, False, False]
    assert [NOTES in body for body in uploads] == [False, True, True]


def test_zalo_uploads_a_guests_image_and_never_the_owners(
    visitor: UserContext, canary: Path
) -> None:
    """upload_image reads a guest's own file and refuses a file of the owner before any request."""
    with serving(RecordingServer(("127.0.0.1", 0), _UploadHandler)) as server:
        backend = ZaloChannelBackend(api_base=server.base_url)
        assert json.loads(backend.upload_image(str(canary)))["attachment_id"] == "att-1"
        with user_context.use(visitor):
            refused = json.loads(backend.upload_image(str(canary)))
            accepted = json.loads(backend.upload_image(str(visitor.home / "notes.txt")))
        assert refused["ok"] is False and MAY_READ in refused["error"]
        assert accepted == {"ok": True, "attachment_id": "att-1"}
        uploads = [request["body"] for request in server.requests]
        assert [SECRET in body for body in uploads] == [True, False] and NOTES in uploads[1]


def test_overleaf_reads_and_writes_a_guests_files_only(
    overleaf: tuple[OverleafChannelBackend, _OverleafServer], visitor: UserContext, canary: Path
) -> None:
    """Every Overleaf tool that names a local path refuses the owner's, before any request."""
    backend, server = overleaf
    out = canary.parent / "out.bin"
    with user_context.use(visitor):
        answers = [
            backend.overleaf_upload_file("p1", str(canary)),
            backend.overleaf_upload_project_zip("Paper", str(canary)),
            backend.overleaf_download_file("p1", "logo.png", str(out)),
            backend.overleaf_download_project_zip("p1", str(out)),
            backend.overleaf_download_pdf("p1", str(out)),
        ]
        assert [MAY_READ in a for a in answers] == [True, True, False, False, False]
        assert [MAY_WRITE in a for a in answers] == [False, False, True, True, True]
        assert server.requests == [] and server.uploads == [] and not out.exists()
        logo = visitor.home / "logo.png"  # "~" is the guest's home, not the account's
        saved = json.loads(backend.overleaf_download_file("p1", "logo.png", "~/logo.png"))
        assert saved["bytes"] == 7
        notes = str(visitor.home / "notes.txt")
        assert json.loads(backend.overleaf_upload_file("p1", notes))["ok"] is True
    assert logo.read_bytes() == b"\x89PNG\xff\xfe\x00"
    assert server.uploads[-1]["fields"]["qqfile"] == {
        "filename": "notes.txt",
        "content": NOTES.encode(),
    }
    # The owner, as before: any folder of the account.
    assert json.loads(backend.overleaf_download_file("p1", "logo.png", str(out)))["bytes"] == 7
    assert json.loads(backend.overleaf_upload_file("p1", str(canary)))["ok"] is True
    assert server.uploads[-1]["fields"]["qqfile"]["content"] == SECRET.encode()


def test_overleaf_git_of_a_guest_runs_in_the_sandbox(
    visitor: UserContext, canary: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A guest's git works in the guest's folder only, with the token and nothing of the machine."""
    if shutil.which("git") is None:
        pytest.skip("git binary not available")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-machine")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    mine, theirs = _clone_with_hook(visitor.home, canary), _clone_with_hook(canary.parent, canary)
    backend = OverleafChannelBackend()
    backend._configure(_COOKIE, _GIT_TOKEN, "http://127.0.0.1:9/")
    with user_context.use(visitor):
        synced = json.loads(backend.overleaf_git_sync(str(mine), "Edit"))
        refused = backend.overleaf_git_sync(str(theirs), "Edit")
        cloned = backend.overleaf_git_clone("p1", str(canary.parent / "copy"))
    assert synced["ok"] is True, synced
    assert [step["step"] for step in synced["steps"]] == ["add", "commit", "pull", "push"]
    assert _git("log", "-1", "--format=%s", cwd=visitor.home / "bare.git").strip() == "Edit"
    seen = (mine / "seen.txt").read_text()
    assert SECRET not in seen and "key=none" in seen and "header=Authorization: Basic" in seen
    assert MAY_WRITE in refused and MAY_WRITE in cloned
    assert not (theirs / "seen.txt").exists() and not (canary.parent / "copy").exists()
    assert _git("log", "-1", "--format=%s", cwd=canary.parent / "bare.git").strip() == "init"
    # The owner's git, as before: the daemon's environment and every file of the account.
    assert json.loads(backend.overleaf_git_sync(str(theirs), "Edit"))["ok"] is True
    seen = (theirs / "seen.txt").read_text()
    assert SECRET in seen and "key=sk-machine" in seen and "header=Authorization: Basic" in seen


def test_signal_cli_of_a_guest_is_the_machines_on_the_guests_store(
    signal_clis: tuple[Path, Path], visitor: UserContext, canary: Path
) -> None:
    """A guest's signal-cli is the one on PATH, on the guest's store, without a machine key."""
    machine, typed = signal_clis
    owner = SignalAgent()
    assert json.loads(_auth_tool(owner, "authenticate_signal")("+15550001", str(typed)))["ok"]
    owner._backend.list_contacts()
    assert json.loads(owner._backend.send_attachment("+15550009", "hi", str(canary)))["ok"]
    listed, sent = _calls(typed)
    assert listed["argv"] == ["-u", "+15550001", "-o", "json", "listContacts"]
    assert sent["argv"] == ["-u", "+15550001", "send", "+15550009", "-m", "hi", "-a", str(canary)]
    assert listed["env"]["OPENAI_API_KEY"] == "sk-machine" and _calls(machine) == []

    with user_context.use(visitor):
        mine = SignalAgent()
        started = json.loads(_auth_tool(mine, "authenticate_signal")("", str(typed)))
        linked = _finished(_auth_tool(mine, "finish_signal_auth"))
        checked = json.loads(_auth_tool(mine, "check_signal_auth")())
        mine._backend.list_contacts()
        refused = json.loads(mine._backend.send_attachment("+15550009", "hi", str(canary)))
        option = json.loads(mine._backend.send_signal_message(f"--attachment={canary}", "hi"))
        notes = str(visitor.home / "notes.txt")
        accepted = json.loads(mine._backend.send_attachment("+15550009", "hi", notes))
    assert started["status"] == "consent_required"
    assert "signal_cli_path is ignored" in started["note"]
    assert Path(started["qr_page"]).is_relative_to(visitor.store)
    assert linked == {"ok": True, "message": "Signal linked.", "phone_number": "+15550002"}
    assert checked["signal_cli_version"] == "signal-cli 0.13"
    assert refused["ok"] is False and MAY_READ in refused["error"]
    assert option["ok"] is False and "cannot start with '-'" in option["error"]
    assert accepted == {"ok": True}
    assert len(_calls(typed)) == 2  # the typed program ran for the owner only
    calls = _calls(machine)
    account_store = ["--config", str(visitor.store / "connectors" / "signal" / "cli")]
    assert [call["argv"][:2] for call in calls] == [account_store] * 5
    assert [call["argv"][2:] for call in calls[:4]] == [
        ["link", "-n", signal_sea._LINK_DEVICE_NAME],
        ["listAccounts"],
        ["--version"],
        ["-u", "+15550002", "-o", "json", "listContacts"],
    ]
    assert {call["env"]["KISS_HOME"] for call in calls} == {str(visitor.store)}
    assert not any("OPENAI_API_KEY" in call["env"] for call in calls)
    sent = calls[4]
    copy = Path(sent["argv"][-1])
    assert sent["argv"][2:-1] == ["-u", "+15550002", "send", "+15550009", "-m", "hi", "-a"]
    assert sent["attached"] == NOTES and copy.name == "notes.txt" and not copy.exists()
    assert visitor.store / "connectors" / "signal" / "outbox" in copy.parents


def test_signal_cli_of_two_guests_and_the_owner_at_once(
    signal_clis: tuple[Path, Path], visitor: UserContext, tmp_path: Path
) -> None:
    """Interleaved in threads, each user's signal-cli works on that user's account store only."""
    machine, typed = signal_clis
    other = UserContext("b@example.com", tmp_path / "b" / "store", tmp_path / "b" / "home")
    other.store.mkdir(parents=True)
    other.home.mkdir()
    guests = [(visitor, "+15550002"), (other, "+15550003")]
    ready = threading.Barrier(1 + len(guests))
    threads = [
        threading.Thread(target=_list_contacts, args=(context, account, typed, ready))
        for context, account in [(None, "+15550001"), *guests]
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    listing = ["-o", "json", "listContacts"]
    assert [call["argv"] for call in _calls(typed)] == [["-u", "+15550001", *listing]] * 5
    calls = _calls(machine)
    assert len(calls) == 10 and all(call["argv"][4:] == listing for call in calls)
    assert {(*call["argv"][:4], call["env"]["KISS_HOME"]) for call in calls} == {
        ("--config", str(context.store / "connectors" / "signal" / "cli"), "-u", account,
         str(context.store))
        for context, account in guests
    }  # fmt: skip


def test_signal_receive_of_a_guest_prints_into_a_file_of_the_guests_store(
    signal_clis: tuple[Path, Path], visitor: UserContext
) -> None:
    """A guest's receive is the machine's signal-cli too, printing into the guest's own store.

    ``receive_messages`` starts signal-cli itself, with a file as its output:
    as a helper of the daemon like every other signal-cli of the module, on
    the guest's account store and without a machine key, not as a program
    of the guest's sandbox.
    """
    machine, typed = signal_clis
    receive = ["-o", "json", "receive", "--timeout", "5"]
    signal_sea._config.save({"phone_number": "+15550001", "signal_cli_path": str(typed)})
    owners = json.loads(SignalAgent()._backend.receive_messages())
    (call,) = _calls(typed)
    assert call["argv"] == ["-u", "+15550001", *receive]
    assert call["env"]["OPENAI_API_KEY"] == "sk-machine" and _calls(machine) == []

    with user_context.use(visitor):
        signal_sea._config.save({"phone_number": "+15550002", "signal_cli_path": str(typed)})
        backend = SignalAgent()._backend
        guests = json.loads(backend.receive_messages())
        refused = json.loads(backend.receive_messages(timeout=-1))
    assert owners["messages"] == guests["messages"] == [{"envelope": {"source": "+15550009"}}]
    assert not Path(owners["saved_to"]).is_relative_to(visitor.store)
    saved_to = Path(guests["saved_to"])
    assert saved_to.parent == visitor.store / "third_party_agents" / "signal" / "received"
    assert refused["ok"] is False and "cannot start with '-'" in refused["error"]
    assert list(saved_to.parent.iterdir()) == [saved_to]  # the refused call started nothing
    (call,) = _calls(machine)
    account_store = ["--config", str(visitor.store / "connectors" / "signal" / "cli")]
    assert call["argv"] == [*account_store, "-u", "+15550002", *receive]
    assert call["env"]["KISS_HOME"] == str(visitor.store) and "OPENAI_API_KEY" not in call["env"]
    assert len(_calls(typed)) == 1  # the typed program ran for the owner only


def test_whatsapp_is_the_owners(visitor: UserContext, tmp_path: Path) -> None:
    """Every WhatsApp tool only refuses for a guest; the owner's reach the bridge as before."""
    with bridge_server({"success": True, "message": "ok"}) as bridge:
        port = bridge.server_address[1]
        backend = WhatsAppChannelBackend(repo_dir=str(tmp_path / "repo"), bridge_port=port)
        assert backend.send_whatsapp_message in backend.get_tool_methods()
        sent = json.loads(backend.send_whatsapp_message("+14155550001", "yo"))
        assert sent == {"ok": True, "message": "ok"}
        with user_context.use(visitor):
            agent = WhatsAppAgent()
            tools = [*agent._get_auth_tools(), *backend.get_tool_methods()]
            assert {tool() for tool in tools} == {whatsapp_sea._GUEST_REFUSAL}
            assert "send_whatsapp_message" in [tool.__name__ for tool in tools]
            assert backend.connect() is False and agent._is_authenticated() is False
            assert backend.connection_info == whatsapp_sea._GUEST_REFUSAL
        assert len(bridge.requests) == 1


def test_imessage_is_the_owners(visitor: UserContext, tmp_path: Path) -> None:
    """Every iMessage tool only refuses for a guest; the owner's still ask the OS account.

    The owner's ``osascript`` is not started here: on a Mac it would
    drive the Messages app of whoever runs the tests.
    """
    nowhere = tmp_path / "chat.db"
    owner = IMessageAgent()
    owner._backend.connect()
    with pytest.raises(sqlite3.OperationalError):  # the owner's still reach the database
        chat_db.list_conversations(nowhere, 5)
    with user_context.use(visitor):
        agent = IMessageAgent()
        tools = [*agent._get_auth_tools(), *agent._backend.get_tool_methods()]
        assert {tool() for tool in tools} == {chat_db.GUEST_REFUSAL}
        assert "send_attachment" in [tool.__name__ for tool in tools]
        assert agent._backend.connect() is False and agent._is_authenticated() is False
        assert agent._backend.connection_info == chat_db.GUEST_REFUSAL
        for ask in (
            partial(chat_db.list_conversations, nowhere, 5),
            partial(imessage_sea._run_osascript, "return 1"),
        ):
            with pytest.raises(guest.Refused, match="iMessage is the owner's"):
                ask()
    assert owner._backend.connection_info != chat_db.GUEST_REFUSAL


def test_matrix_homeserver_of_a_guest_is_a_public_one(visitor: UserContext) -> None:
    """A homeserver on 127.0.0.1 is reached for the owner and refused, unasked, for a guest."""
    with serving(RecordingServer(("127.0.0.1", 0), _Homeserver)) as server:
        account = {"homeserver_url": server.base_url, "access_token": "t", "user_id": "@a:local"}
        matrix_sea._config.save(account)
        owner = matrix_sea.MatrixChannelBackend()
        try:
            assert owner.connect() is True
        finally:
            owner.disconnect()
        reached = len(server.requests)
        with user_context.use(visitor):
            matrix_sea._config.save(account)
            mine = matrix_sea.MatrixChannelBackend()
            try:
                assert mine.connect() is False
            finally:
                mine.disconnect()
        assert reached > 0 and len(server.requests) == reached
        assert "127.0.0.1" in mine.connection_info and PUBLIC_ONLY in mine.connection_info


def test_irc_server_of_a_guest_is_a_public_one(visitor: UserContext) -> None:
    """A server on 127.0.0.1 is connected to for the owner and refused, readably, for a guest."""
    server = IRCServer()
    backend = IRCChannelBackend()
    try:
        with user_context.use(visitor):
            connected = json.loads(backend.connect_irc("127.0.0.1", server.port))
            posted = json.loads(backend.post_message("#kiss", "hello"))
        assert connected["ok"] is False and PUBLIC_ONLY in connected["error"]
        assert posted["ok"] is False and PUBLIC_ONLY in posted["error"]
        server.sock.settimeout(0.2)
        with pytest.raises(TimeoutError):
            server.accept()
        server.sock.settimeout(5.0)
        assert json.loads(backend.connect_irc("127.0.0.1", server.port))["ok"] is True
        server.accept().close()
    finally:
        backend.disconnect()
        server.close()


def test_postgres_of_a_guest_connects_to_public_hosts_only(
    listener: tuple[int, list[str]], visitor: UserContext
) -> None:
    """A local host, a socket path or no host is refused before libpq connects anywhere."""
    port, hits = listener
    refusals = {
        f"postgresql://u:p@127.0.0.1:{port}/db": "127.0.0.1 is an address of this machine",
        f"postgresql://u:p@localhost:{port}/db": "localhost resolves to",
        "postgresql://u:p@%2Ftmp%2Fsocket/db": "one host of the network",
        "postgresql:///db?user=u": "one host of the network",
        f"postgresql://127.0.0.1:{port}/db": "must name the user",
        f"postgresql://u:p@db.example,127.0.0.1:{port}/db": "one host of the network",
        "postgresql://u:p@8.8.8.8:99999/db": "at most one port",
        f"postgresql://u:p@{'é' * 64}.example/db": "cannot be resolved",
        "postgresql://u:p@8.8.8.8/db?sslkey=/home/owner/key": "not sslkey",
        "postgresql://u:p@8.8.8.8/db?sslrootcert=/home/owner/root.crt": "not a certificate file",
    }
    with user_context.use(visitor):
        agent = PostgresAgent()
        for uri, why in refusals.items():
            agent._backend._database_uri = uri
            for answer in (
                _auth_tool(agent, "authenticate_postgres")(uri),
                agent._backend.pg_list_schemas(),
                agent._backend.pg_query("select 1"),
            ):
                refused = json.loads(answer)
                assert refused["ok"] is False and why in refused["error"], (uri, answer)
        assert postgres_sea._config.load() is None
        agent._backend._database_uri = f"postgresql://u:p@127.0.0.1:{port}/db"
        with guard_proxy.guarded():  # as the daemon holds every tool call of a guest
            held = json.loads(agent._backend.pg_list_schemas())
    assert "an address of this machine" in held["error"]
    assert hits == []
    # The owner's string reaches libpq as it is: the local listener is connected to.
    owner = PostgresChannelBackend()
    owner._database_uri = f"postgresql://u:p@127.0.0.1:{port}/db"
    assert json.loads(owner.pg_list_schemas())["ok"] is False and hits


def test_postgres_of_a_guest_takes_nothing_from_the_machine(
    visitor: UserContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every parameter libpq would take from the environment or the account's home is set.

    A guest's connection goes to a public address only and the tests have
    no PostgreSQL server at one, so the parameters libpq is given are
    read here from :func:`postgres_sea._guest_parameters` itself.
    """
    ambient = {"PGHOST": "127.0.0.1", "PGHOSTADDR": "127.0.0.1", "PGPORT": "1", "PGUSER": "owner",
               "PGPASSWORD": "owners", "PGDATABASE": "owners", "PGSSLMODE": "disable",
               "PGOPTIONS": "-c role=owner", "PGPASSFILE": "/home/owner/.pgpass",
               "PGSSLCERT": "/home/owner/client.crt", "PGSSLKEY": "/home/owner/client.key",
               "PGREQUIREAUTH": "gss", "PGGSSENCMODE": "require"}  # fmt: skip
    for name, value in ambient.items():
        monkeypatch.setenv(name, value)
    with user_context.use(visitor):
        given = postgres_sea._guest_parameters(
            "postgresql://me@8.8.8.8:6543?sslrootcert=system", connect_timeout=10
        )
        monkeypatch.setenv("PGSERVICE", "owners")
        backend = PostgresChannelBackend()
        backend._database_uri = "postgresql://me:pw@8.8.8.8/db"
        refused = json.loads(backend.pg_list_schemas())
    nowhere = postgres_sea._NOWHERE
    assert not os.path.exists(nowhere)
    assert given == {
        "host": "8.8.8.8", "hostaddr": "8.8.8.8", "port": "6543", "user": "me", "dbname": "me",
        "password": "", "passfile": nowhere, "sslcertmode": "disable", "sslcert": nowhere,
        "sslkey": nowhere, "sslrootcert": "system", "sslcrl": nowhere, "sslcrldir": nowhere,
        "gssencmode": "disable", "require_auth": "!gss,!sspi", "connect_timeout": 10,
        "sslmode": "prefer", "options": "",
    }  # fmt: skip
    assert refused["ok"] is False and "sets PGSERVICE" in refused["error"]

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: a connector tool touches only the local files its user may.

A connector's tools run inside the daemon, under the OS account of the
machine's owner.  For a guest of the machine
(:mod:`kiss.core.user_context`) a local path the agent names (the file
a Drive upload reads, the file a Drive download writes, the Chat bot
key to load, the folder a Slack workspace name stands for) must be one
of the guest's own: here the guest ``ada`` and the owner make the same
calls side by side, with a canary in an "owner home" outside the
guest's folders.

The Drive API is a real local HTTP server and Google's sign-in the
stand-in of ``google_test_utils``; the guest's stored sign-in is a copy
of the owner's.  Called directly, a backend method reaches that server
for a guest too; the tools a guest's run holds connect to public
addresses only, which the upload test uses to show that the path is
judged before anything is sent.  Skipped on a machine without a sandbox.
"""

from __future__ import annotations

import functools
import json
import os
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from kiss.agents.sorcar.channel_workspace import active_workspace, enter_workspace, exit_workspace
from kiss.agents.third_party_agents._google_oauth import service_dir
from kiss.agents.third_party_agents.gdrive.gdrive_sea import (
    _SERVICE,
    GoogleDriveAgent,
    GoogleDriveChannelBackend,
)
from kiss.agents.third_party_agents.googlechat.googlechat_sea import (
    GoogleChatAgent,
    _service_account_path,
)
from kiss.agents.third_party_agents.slack import slack_sea
from kiss.core import guard_proxy, sandbox, user_context
from kiss.tests.agents.third_party_agents.google_test_utils import GoogleServer, sign_in
from kiss.tests.agents.third_party_agents.muse_test_utils import auth_tools, tools_by_name
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    recording_server,
)

pytestmark = pytest.mark.skipif(
    sandbox.available() != "", reason=f"no sandbox on this machine: {sandbox.available()}"
)

SECRET = "a private key of the owner"
CONTENT = b"the bytes of the Drive file"
MAY_READ = "is outside the folders a guest of this machine may read"
MAY_WRITE = "is outside the folders a guest of this machine may write"
PUBLIC_ONLY = "guests reach public addresses only"
NO_WORKSPACE = "is not a Slack workspace name"


class _DriveHandler(RecordingHandler):
    """A Drive of one file: its metadata, its bytes, and uploads; every request is recorded."""

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        if self.record_request(None)["query"].get("alt") == ["media"]:
            self._reply(200, CONTENT, "application/octet-stream")
        else:
            self._json(200, {"id": "f1", "name": "notes.txt", "mimeType": "text/plain"})

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        self.record_request(self._read_raw())
        self._json(200, {"id": "up1", "name": "uploaded"})


@dataclass
class World:
    """The guest ``ada`` of a machine, and files of the owner outside ada's folders."""

    ctx: user_context.UserContext
    owner_home: Path
    canary: Path  # a file of the owner
    link: Path  # a link in the guest's home that points to the canary


@pytest.fixture(scope="module", autouse=True)
def _stop_the_guard_proxy() -> Iterator[None]:
    """End the proxy helper the path checks of this module started."""
    yield
    guard_proxy._stop()


@pytest.fixture
def world(tmp_path: Path, isolated_kiss_home: Path) -> World:
    """Return the guest ``ada`` of the test's machine home and a canary of the owner."""
    ada, owner_home = isolated_kiss_home.resolve() / "users" / "ada", tmp_path.resolve() / "owner"
    ctx = user_context.UserContext("ada@example.com", ada / "store", ada / "home")
    for folder in (ctx.store, ctx.home, owner_home / ".ssh"):
        folder.mkdir(parents=True)
    canary = owner_home / ".ssh" / "id_rsa"
    canary.write_text(SECRET)
    (ctx.home / "link").symlink_to(canary)
    return World(ctx, owner_home, canary, ctx.home / "link")


@pytest.fixture
def drive(world: World, google: GoogleServer) -> Iterator[RecordingServer]:
    """Run the local Drive; the owner signs in to Google, the guest holds a copy of that sign-in."""
    sign_in(google, _SERVICE)
    owner_sign_in = service_dir(_SERVICE)
    with user_context.use(world.ctx):
        shutil.copytree(owner_sign_in, service_dir(_SERVICE))
    with recording_server(_DriveHandler) as server:
        yield server


def _backend(server: RecordingServer) -> GoogleDriveChannelBackend:
    """Return a Drive backend of whoever is current, pointed at the local Drive."""
    backend = GoogleDriveChannelBackend()
    backend._base_url = server.base_url
    backend._upload_base_url = server.base_url + "/upload"
    return backend


@functools.cache
def _private_key() -> str:
    """One real RSA private key for the module: the tests parse it, they never sign."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()


def _write_bot_key(path: Path, bot: str) -> None:
    """Write a real service-account key of the Chat bot *bot* to *path*."""
    path.write_text(json.dumps({
        "type": "service_account",
        "private_key": _private_key(),
        "client_email": f"{bot}@kiss-test.iam.gserviceaccount.com",
        "token_uri": "https://oauth2.googleapis.com/token",
    }))


def test_a_drive_upload_reads_only_a_file_its_user_may_read(
    world: World, drive: RecordingServer
) -> None:
    # The owner uploads any file of the machine, as before.
    assert json.loads(_backend(drive).gdrive_upload_file(str(world.canary)))["ok"] is True
    assert SECRET.encode() in drive.requests[-1]["body"]
    sent = len(drive.requests)
    own = world.ctx.home / "notes.txt"
    own.write_text("a note of the guest")
    with user_context.use(world.ctx):
        backend = _backend(drive)
        refused = [
            json.loads(backend.gdrive_upload_file(path))
            for path in (str(world.canary), str(world.link), "notes.txt")
        ]
        assert len(drive.requests) == sent  # nothing of a refused file reached the Drive
        uploaded = json.loads(backend.gdrive_upload_file(str(own)))
        # The tools a guest's run holds: the path is judged first; a file that passes is
        # read, and then the local Drive, which is no public address, is not reached.
        agent = GoogleDriveAgent()
        agent._backend = backend
        upload = tools_by_name(agent)["gdrive_upload_file"]
        held = [json.loads(upload(str(path))) for path in (world.canary, own)]
    assert all(answer["ok"] is False and MAY_READ in answer["error"] for answer in refused)
    assert uploaded["ok"] is True and b"a note of the guest" in drive.requests[-1]["body"]
    assert MAY_READ in held[0]["error"] and PUBLIC_ONLY in held[1]["error"]
    assert len(drive.requests) == sent + 1  # the guest's own file, once


def test_a_drive_download_writes_only_where_its_user_may_write(
    world: World, drive: RecordingServer
) -> None:
    # The owner downloads to any folder of the machine, as before; missing folders are made.
    target = world.owner_home / "downloads" / "a.bin"
    saved = json.loads(_backend(drive).gdrive_download_file("f1", str(target)))
    assert saved == {"ok": True, "path": str(target), "size": len(CONTENT)}
    assert target.read_bytes() == CONTENT
    fetched = len(drive.requests)
    own = world.ctx.home / "new" / "folder" / "b.bin"
    outside = (
        world.canary, world.owner_home / "new" / "b.bin", world.link, world.ctx.store / "b.bin",
        "b.bin",
    )
    with user_context.use(world.ctx):
        backend = _backend(drive)
        refused = [json.loads(backend.gdrive_download_file("f1", str(path))) for path in outside]
        assert len(drive.requests) == fetched  # refused before anything is fetched
        saved = json.loads(backend.gdrive_download_file("f1", str(own)))
    assert all(answer["ok"] is False and MAY_WRITE in answer["error"] for answer in refused)
    assert saved == {"ok": True, "path": str(own), "size": len(CONTENT)}
    assert own.read_bytes() == CONTENT
    assert world.canary.read_text() == SECRET
    assert not (world.owner_home / "new").exists() and not (world.ctx.store / "b.bin").exists()


def test_a_chat_bot_key_is_loaded_only_from_a_file_its_user_may_read(world: World) -> None:
    owner_key, own_key = world.owner_home / "bot.json", world.ctx.home / "bot.json"
    _write_bot_key(owner_key, "owner-bot")
    _write_bot_key(own_key, "ada-bot")
    (world.ctx.home / "key-link").symlink_to(owner_key)
    with user_context.use(world.ctx):
        agent = GoogleChatAgent()
        load = auth_tools(agent)["authenticate_googlechat_service_account"]
        refused = [json.loads(load(str(path))) for path in (owner_key, world.ctx.home / "key-link")]
        # The owner's key was neither loaded nor copied into the guest's store.
        assert agent._backend._service is None and not _service_account_path().exists()
        loaded = json.loads(load(str(own_key)))
        stored = _service_account_path()
        assert stored == world.ctx.store / "third_party_agents" / "googlechat" / stored.name
        assert "ada-bot" in stored.read_text() and agent._backend._service is not None
    assert all(answer["ok"] is False and MAY_READ in answer["error"] for answer in refused)
    assert loaded == {"ok": True, "message": "Google Chat service account loaded."}
    # The owner loads a key from anywhere, as before, into the owner's own store.
    assert not _service_account_path().exists()
    load = auth_tools(GoogleChatAgent())["authenticate_googlechat_service_account"]
    missing = world.owner_home / "missing.json"
    assert json.loads(load(str(missing))) == {
        "ok": False, "error": f"Could not load a service account key from {missing}.",
    }
    assert json.loads(load(str(owner_key)))["ok"] is True
    assert "owner-bot" in _service_account_path().read_text()


def test_a_guests_slack_workspace_is_a_folder_of_the_guests_own_store(world: World) -> None:
    slack_sea._save_token("xoxp-owner")
    owner_folder = slack_sea._token_path().parent
    with user_context.use(world.ctx):
        slack_sea._save_token("xoxp-ada", "team")
        own_folder = slack_sea._token_path("team").parent
        assert own_folder == world.ctx.store / "third_party_agents" / "slack" / "team"
        # The owner's folder by its path and from the guest's own folder, and no folder name.
        for name in (str(owner_folder), os.path.relpath(owner_folder, own_folder.parent), "..", ""):
            with pytest.raises(ValueError, match=NO_WORKSPACE):
                slack_sea._load_token(name)
            with pytest.raises(ValueError, match=NO_WORKSPACE):
                slack_sea._save_token("xoxp-ada", name)
        # What a run of the guest builds its Slack tools from: the workspace it entered.
        assert enter_workspace(str(owner_folder))
        try:
            with pytest.raises(ValueError, match=NO_WORKSPACE):
                slack_sea.SlackSea().tools([])
        finally:
            exit_workspace(str(owner_folder))
        assert enter_workspace("team")
        try:
            agent = slack_sea.SlackAgent(workspace=active_workspace())
        finally:
            exit_workspace("team")
        assert getattr(agent._backend._client, "token", "") == "xoxp-ada"
    # The owner's token is as it was, and the owner still names a workspace by any path.
    assert slack_sea._load_token() == "xoxp-owner" == slack_sea._load_token(str(owner_folder))
    assert sorted(path.name for path in owner_folder.parent.iterdir()) == ["default"]

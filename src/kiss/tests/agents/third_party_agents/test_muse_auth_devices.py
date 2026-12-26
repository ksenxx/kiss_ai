# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for Muse-auth on Discord, Home Assistant, ntfy, and Govee.

SEA style, mirroring ``test_muse_auth_channels.py``: a REAL Muse-auth
daemon subprocess plus a REAL local HTTP server (stdlib
``RecordingServer``) emulating the Discord / Home Assistant / ntfy /
Govee REST APIs — no mocks, patches, or fakes.  The emulated API
asserts every request arriving at the "network" carries the REAL
credential in the right header and scheme (proving the boundary swap
for the two non-Bearer schemes: Discord's ``Authorization: Bot`` and
Govee's ``Govee-API-Key``), while the agent side only ever holds
``muse-sgt.*`` surrogates.

The Home Assistant tests additionally exercise the consent-scoped
*insecure host* mechanism: plain-HTTP egress to a non-loopback host is
allowed only when that host was enrolled from an ``http://`` base URL,
and refused when the host is merely allowlisted.

Branch-coverage notes (unreachable without test doubles, so documented
instead of mocked):

* ``homeassistant_sea``/``ntfy_sea``'s ``MuseAuthError`` handlers in
  their authenticate tools need the daemon to die between the
  enrollment and the validation call (a cross-process race).
* ``ntfy_sea._wire_muse``'s empty-surrogate return after
  ``bearer_surrogate`` needs the vault cleared between the store and
  the mint (a cross-process race); the tokenless return is covered.
* ``govee._muse_session``'s cached-return branch is covered, but the
  process-lifetime cache means the "no key and no vault" exit can only
  fire on the first call of a process; both are exercised by resetting
  the module cache between tests.
* ``vault._payload``'s missing-file return is guarded by the daemon
  (surrogate binding is validated before hosts are consulted, so the
  vault file exists).
* ``vault.resolve_token``'s Google refresh branch (including its
  ``trust_env=False`` session) contacts ``oauth2.googleapis.com``;
  exercising it needs Google's real token endpoint (pre-existing note
  in ``test_muse_auth``).  The unrefreshable-credential branch IS
  covered there.
* ``daemon._boundary``'s post-generation-read surrogate re-check and
  ``_execute``'s header-name-change abort and 6-deep-redirect final
  ``return resp`` need the vault cleared/re-kinded between two hops of
  one in-flight request (cross-process races).
* ``govee._muse_request``'s second-attempt raise needs two consecutive
  stale-surrogate rejections (a daemon that keeps rejecting across a
  remint) — a cross-process timing race.
* ``channel_main``'s single call into ``channel_override_config`` sits
  on the poll-runner startup path, which no suite drives end-to-end
  (pre-existing); the helper itself is covered in both directions here.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import requests

from kiss.agents.sorcar.channel_workspace import use_workspace
from kiss.agents.third_party_agents import govee
from kiss.agents.third_party_agents._channel_agent_utils import (
    channel_override_config,
    write_private_file,
)
from kiss.agents.third_party_agents.discord.discord_sea import (
    DiscordAgent,
    DiscordChannelBackend,
    _make_backend,
)
from kiss.agents.third_party_agents.discord.discord_sea import _config as discord_config
from kiss.agents.third_party_agents.firecrawl.firecrawl_sea import (
    FirecrawlAgent,
    FirecrawlChannelBackend,
)
from kiss.agents.third_party_agents.firecrawl.firecrawl_sea import _config as firecrawl_config
from kiss.agents.third_party_agents.homeassistant.homeassistant_sea import (
    HomeAssistantAgent,
    HomeAssistantChannelBackend,
    _read_base_url,
)
from kiss.agents.third_party_agents.homeassistant.homeassistant_sea import (
    _config as ha_config,
)
from kiss.agents.third_party_agents.muse_auth import __main__ as muse_cli
from kiss.agents.third_party_agents.muse_auth._common import (
    builtin_hosts,
    canonical_host,
    canonical_host_entry,
    host_port_entry,
    muse_auth_dir,
    url_origin_entry,
    valid_hostname,
    valid_http_url,
)
from kiss.agents.third_party_agents.muse_auth.client import (
    MuseAuthError,
    MuseBoundarySession,
    clear_credentials,
    enrolled_services,
    grant,
    mint_surrogate,
    store_credentials,
    vault_has_credentials,
)
from kiss.agents.third_party_agents.muse_auth.daemon import MuseAuthDaemon, _invalid_hosts_reason
from kiss.agents.third_party_agents.muse_auth.vault import CredentialVault
from kiss.agents.third_party_agents.ntfy.ntfy_sea import NtfyAgent, NtfyChannelBackend
from kiss.agents.third_party_agents.ntfy.ntfy_sea import _config as ntfy_config
from kiss.server.web_server import _get_local_ips
from kiss.tests.agents.third_party_agents.muse_test_utils import (
    MuseApiHandler,
    auth_tools,
    held_at_config_lock,
    loopback_policy,
    teardown_muse_env,
    tools_by_name,
)
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    serve_recording,
    serving,
)

_REAL_DISCORD_TOKEN = "discord-real-secret"
_REAL_HA_TOKEN = "ha-real-secret"
_REAL_NTFY_TOKEN = "tk_real_ntfy_secret"
_REAL_GOVEE_KEY = "govee-real-secret"


class _DeviceApiHandler(MuseApiHandler):
    """Emulated REST API recording every request's method/path/headers."""

    def _serve(self) -> None:
        self.record_full_request()
        auth = self.authorization()
        path = self.path.split("?", 1)[0]
        if path in self.server.drop_after_recording:
            # Simulate an ambiguous failure: the request was received
            # (and any side effect applied) but the connection dies
            # before a response, so the client cannot know the outcome.
            self.close_connection = True
            self.connection.close()
            return
        if self.server.rotate_before_redirect and self.command == "POST" and path == "/t-rotate":
            # The vault is rotated (new generation) between the initial
            # request and the redirect hop the daemon is about to follow.
            self.server.rotate_before_redirect()
            self.redirect(302, "/t-redirect-target")
            return
        if path.endswith(("/t302", "/t307")) and self.command == "POST":
            # Same-host redirects: 302 downgrades the POST to GET, 307
            # keeps the method and body.
            self.redirect(302 if path.endswith("/t302") else 307, "/t-redirect-target")
            return
        if self.command == "DELETE" or "/reactions/" in path:
            # Discord's delete_message / add_reaction contract: 204,
            # no body.
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        content_type = "application/json; charset=utf-8"
        if auth.endswith("-invalid"):
            payload = json.dumps({"message": "401: Unauthorized", "code": 0}).encode()
        elif path.endswith("/users/@me/guilds"):
            payload = json.dumps([{"id": "G1", "name": "kiss-guild"}]).encode()
        elif path.endswith("/users/@me"):
            payload = json.dumps({"id": "B1", "username": "kissbot", "discriminator": "0"}).encode()
        elif "/channels/" in path and path.endswith("/messages"):
            payload = json.dumps({"id": "M1", "content": "sent"}).encode()
        elif path.endswith("/api/states"):
            payload = json.dumps([{"entity_id": "light.kitchen", "state": "on"}]).encode()
        elif "/api/services/" in path:
            payload = json.dumps([{"entity_id": "light.kitchen", "state": "off"}]).encode()
        elif path.endswith("/json"):
            content_type = "application/x-ndjson"
            events = [
                {"event": "open", "id": "o1"},
                {
                    "event": "message",
                    "id": "m1",
                    "time": 1700000001,
                    "topic": "t1",
                    "message": "hello from ntfy",
                    "tags": [],
                },
            ]
            payload = ("\n".join(json.dumps(e) for e in events) + "\n").encode()
        elif path.endswith("/user/devices"):
            payload = json.dumps(
                {
                    "data": [
                        {"sku": "H6008", "device": "AA:BB", "deviceName": "Desk lamp"},
                        {"sku": "H705E", "device": "CC:DD", "deviceName": "String lights"},
                    ]
                }
            ).encode()
        elif path.endswith("/device/state"):
            payload = json.dumps(
                {"data": {"device": "AA:BB", "capabilities": [{"state": {"value": 1}}]}}
            ).encode()
        elif path.endswith("/device/control"):
            payload = json.dumps({"code": 200, "data": {}}).encode()
        else:
            payload = json.dumps({"id": "m1", "ok": True}).encode()
        self._reply(200, payload, content_type)

    do_GET = do_POST = do_DELETE = do_PATCH = do_PUT = _serve  # noqa: N815


class _DeviceApiServer(RecordingServer):
    """Recording server with per-test behaviour knobs."""

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        # Paths that record the request then kill the connection with no
        # response (ambiguous-failure / replay-safety tests).
        self.drop_after_recording: set[str] = set()
        # Optional callback invoked before a POST /t-rotate redirect, to
        # rotate the vault mid-request (generation-abort tests).
        self.rotate_before_redirect: Any = None


@pytest.fixture()
def api_server() -> Any:
    """Run the emulated device REST API on a loopback port."""
    yield from serve_recording(_DeviceApiHandler, _DeviceApiServer)


def _local_ip() -> str:
    """Return a non-loopback IPv4 address of this machine (``""`` on an offline box)."""
    ips = sorted(_get_local_ips())
    return ips[0] if ips else ""


@pytest.fixture()
def lan_api_server() -> Any:
    """Run the emulated API reachable via the machine's non-loopback IP."""
    ip = _local_ip()
    if not ip:
        pytest.skip("machine has no non-loopback IPv4 address")
    server = _DeviceApiServer((ip, 0), _DeviceApiHandler)
    server.lan_ip = ip  # type: ignore[attr-defined]
    with serving(server):
        yield server


# Discord and Govee get a loopback ``extra_hosts`` policy entry
# (their real hosts are fixed); Home Assistant and ntfy deliberately
# get none, so their tests prove the enrollment-time host extension.
MUSE_POLICY = loopback_policy("discord", "govee")


def _discord_backend(api_server: _DeviceApiServer) -> DiscordChannelBackend:
    """Build a Discord backend pointed at the emulator.

    Args:
        api_server: The emulated Discord API.

    Returns:
        An unconnected backend with the emulator as its API base.
    """
    return DiscordChannelBackend(api_base=f"{api_server.base_url}/api/v10")


def test_discord_bot_scheme_boundary_swap(muse_env: Path, api_server: _DeviceApiServer) -> None:
    """The Discord surrogate bearer becomes a real ``Authorization: Bot``."""
    discord_config.save(
        {"bot_token": _REAL_DISCORD_TOKEN, "application_id": "app1", "guild_ids": ""}
    )
    backend = _discord_backend(api_server)
    assert backend.connect()
    assert backend._token.startswith("muse-sgt.discord.")
    assert vault_has_credentials("discord")
    # connect() validated /users/@me (a read) through the boundary with
    # the REAL Bot-scheme header; the surrogate never hit the network.
    assert api_server.requests[-1]["path"].endswith("/users/@me")
    assert api_server.header("Authorization") == f"Bot {_REAL_DISCORD_TOKEN}"
    # Migration scrubbed the plaintext token but kept the metadata.
    assert json.loads(discord_config.path.read_text()) == {"application_id": "app1"}

    # Reads (guild list) pass without grants.
    guilds = json.loads(backend.list_guilds())
    assert guilds["ok"] is True
    assert guilds["guilds"] == [{"id": "G1", "name": "kiss-guild"}]

    # The typing indicator is an ephemeral POST classified as a read,
    # so it can never burn the write grant meant for the message send.
    backend.send_typing("C1")
    assert api_server.requests[-1]["path"].endswith("/typing")

    # A write (post_message) is asked; the network never saw the attempt.
    before = len(api_server.requests)
    denied = json.loads(backend.post_message("C1", "hello"))
    assert denied["ok"] is False
    assert "MUSE_AUTH_DENIED" in denied["error"]
    assert "grant discord write" in denied["error"]
    assert len(api_server.requests) == before

    # A once-grant admits exactly one write.
    grant("discord", "write", "once")
    sent = json.loads(backend.post_message("C1", "hello"))
    assert sent["ok"] is True
    assert api_server.header("Authorization") == f"Bot {_REAL_DISCORD_TOKEN}"
    assert json.loads(backend.post_message("C1", "again"))["ok"] is False

    # Discord's 204-no-body DELETE contract survives the boundary.
    grant("discord", "write", "once")
    deleted = json.loads(backend.delete_message("C1", "M1"))
    assert deleted == {"ok": True}

    # PATCH (edit) and PUT (react, 204 no body) also run at the boundary.
    grant("discord", "write", "once")
    assert json.loads(backend.edit_message("C1", "M1", "edited"))["ok"] is True
    assert api_server.requests[-1]["method"] == "PATCH"
    grant("discord", "write", "once")
    assert json.loads(backend.add_reaction("C1", "M1", "👍")) == {"ok": True}
    assert api_server.requests[-1]["method"] == "PUT"
    assert api_server.header("Authorization") == f"Bot {_REAL_DISCORD_TOKEN}"

    # The surrogate never crossed the network boundary.
    for request in api_server.requests:
        assert "muse-sgt." not in json.dumps(request["headers"])


def test_discord_vault_first_and_make_backend(
    muse_env: Path, api_server: _DeviceApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Vault-first connects survive config removal; poll mode is vault-aware."""

    monkeypatch.setenv("DISCORD_API_BASE", f"{api_server.base_url}/api/v10")
    # Token-only config: the scrub deletes the whole file.
    discord_config.save({"bot_token": _REAL_DISCORD_TOKEN})
    backend = _discord_backend(api_server)
    assert backend.connect()
    assert not discord_config.path.exists()

    # The vault alone still connects (mint path, no config anywhere).
    backend2 = _discord_backend(api_server)
    assert backend2.connect()
    assert backend2._token.startswith("muse-sgt.discord.")

    # Poll-mode backends wire the same surrogate.
    polled = _make_backend()
    assert polled._muse and polled._token.startswith("muse-sgt.discord.")

    # Without vault or config there is nothing to connect with.
    clear_credentials("discord")
    backend3 = _discord_backend(api_server)
    assert not backend3.connect()
    assert "No Discord credential" in backend3._connection_info
    with pytest.raises(SystemExit):
        _make_backend()


def test_discord_authenticate_rotation_rollback_clear(
    muse_env: Path, api_server: _DeviceApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """authenticate_discord probes, enrolls and rotates; a rejected token changes nothing."""

    monkeypatch.setenv("DISCORD_API_BASE", f"{api_server.base_url}/api/v10")
    agent = DiscordAgent()
    assert agent._backend._token == ""
    tools = auth_tools(agent)
    assert "Not authenticated" in tools["check_discord_auth"]()

    # Enrollment probes Discord directly before storing, and never
    # writes the token to disk (no metadata was given, so no config
    # file at all); the check then goes through the audited boundary.
    result = json.loads(tools["authenticate_discord"]("tok-first"))
    assert result["ok"] is True and result["username"] == "kissbot"
    assert not discord_config.path.exists()
    assert api_server.header("Authorization") == "Bot tok-first"
    assert json.loads(tools["check_discord_auth"]())["ok"] is True
    assert api_server.header("Authorization") == "Bot tok-first"
    audit = (muse_auth_dir() / "audit.jsonl").read_text()
    assert any(json.loads(line)["service"] == "discord" for line in audit.splitlines())

    # Rotation: the second token replaces the first at the boundary.
    assert json.loads(tools["authenticate_discord"]("tok-second", "app2", "G1,G2"))["ok"] is True
    assert json.loads(discord_config.path.read_text()) == {
        "application_id": "app2",
        "guild_ids": "G1,G2",
    }
    json.loads(tools["check_discord_auth"]())
    assert api_server.header("Authorization") == "Bot tok-second"

    # A token Discord rejects changes nothing: the working token stays
    # enrolled with its metadata, and the backend keeps using it.
    surrogate = agent._backend._token
    failed = json.loads(tools["authenticate_discord"]("tok-invalid"))
    assert failed["ok"] is False
    assert "Discord rejected the token" in failed["error"]
    assert "401: Unauthorized" in failed["error"]
    assert vault_has_credentials("discord")
    assert agent._backend._token == surrogate
    assert json.loads(discord_config.path.read_text()) == {
        "application_id": "app2",
        "guild_ids": "G1,G2",
    }
    assert json.loads(tools["check_discord_auth"]())["ok"] is True
    assert api_server.header("Authorization") == "Bot tok-second"

    # A malformed token (embedded newline) never leaves the process:
    # the probe cannot build the request, and again nothing changes.
    requests_before = len(api_server.requests)
    failed = json.loads(tools["authenticate_discord"]("bad\ntoken"))
    assert failed["ok"] is False
    assert "InvalidHeader" in failed["error"]
    assert len(api_server.requests) == requests_before
    assert vault_has_credentials("discord")
    assert agent._backend._token == surrogate

    # A token Discord accepts but the vault refuses (doubled space)
    # fails at the store, before the working enrollment is replaced.
    failed = json.loads(tools["authenticate_discord"]("tok  spaced"))
    assert failed["ok"] is False
    assert "invalid credential token value" in failed["error"]
    assert vault_has_credentials("discord")
    assert agent._backend._token == surrogate
    assert json.loads(tools["check_discord_auth"]())["ok"] is True
    assert api_server.header("Authorization") == "Bot tok-second"

    # Clearing wipes both the config metadata and the vault enrollment.
    assert json.loads(tools["authenticate_discord"]("tok-third"))["ok"] is True
    assert "cleared" in tools["clear_discord_auth"]()
    assert not vault_has_credentials("discord")
    assert mint_surrogate("discord") is None


def test_homeassistant_insecure_host_consent(muse_env: Path, lan_api_server: Any) -> None:
    """Plain-HTTP egress needs the consent-scoped insecure enrollment."""
    ip = lan_api_server.lan_ip
    base_url = f"http://{ip}:{lan_api_server.server_address[1]}"

    # An allowlisted-but-not-insecure host refuses plaintext: enroll the
    # host WITHOUT the insecure flag and watch the Sentinel deny http.
    store_credentials("homeassistant", {"kind": "bearer", "token": _REAL_HA_TOKEN}, [], hosts=(ip,))
    handle = mint_surrogate("homeassistant")
    assert handle is not None
    session = MuseBoundarySession("homeassistant")
    resp = session.get(
        f"{base_url}/api/states",
        headers={"Authorization": f"Bearer {handle.token}"},
    )
    assert resp.status_code == 403
    assert "non-HTTPS" in resp.text
    assert not lan_api_server.requests
    clear_credentials("homeassistant")

    # The same host enrolled from an http:// base URL is allowed.
    ha_config.save({"base_url": base_url, "token": _REAL_HA_TOKEN})
    backend = HomeAssistantChannelBackend()
    assert backend.connect()
    assert backend._token.startswith("muse-sgt.homeassistant.")
    assert "(Muse-auth)" in backend._connection_info
    # Migration scrubbed the token, keeping the non-secret base_url.
    assert json.loads(ha_config.path.read_text()) == {"base_url": base_url}

    states = json.loads(backend.ha_get_states())
    assert states["ok"] is True
    assert lan_api_server.requests[-1]["path"] == "/api/states"
    assert lan_api_server.header("Authorization") == f"Bearer {_REAL_HA_TOKEN}"

    # Writes (service calls) are asked, then admitted by a grant.
    denied = json.loads(backend.ha_call_service("light", "turn_off", "light.kitchen"))
    assert denied["ok"] is False and "grant homeassistant write" in denied["error"]
    grant("homeassistant", "write", "once")
    called = json.loads(backend.ha_call_service("light", "turn_off", "light.kitchen"))
    assert called["ok"] is True
    assert lan_api_server.requests[-1]["path"] == "/api/services/light/turn_off"

    # Vault-first: with the token scrubbed, a fresh backend reconnects.
    backend2 = HomeAssistantChannelBackend()
    assert backend2.connect()
    assert json.loads(backend2.ha_get_states("light.kitchen"))["ok"] is True

    # The surrogate never crossed the network boundary.
    for request in lan_api_server.requests:
        assert "muse-sgt." not in json.dumps(request["headers"])


def test_homeassistant_authenticate_and_clear_tools(
    muse_env: Path, api_server: _DeviceApiServer
) -> None:
    """authenticate_homeassistant re-enrolls rotated tokens; clear wipes."""

    base_url = api_server.base_url
    agent = HomeAssistantAgent()
    tools = auth_tools(agent)
    assert "Not configured" in tools["check_homeassistant_auth"]()
    assert "cannot be empty" in tools["authenticate_homeassistant"]("", "")

    assert json.loads(tools["authenticate_homeassistant"](base_url, "ha-first"))["ok"] is True
    assert json.loads(ha_config.path.read_text()) == {"base_url": base_url}
    assert json.loads(tools["check_homeassistant_auth"]())["ok"] is True
    assert json.loads(agent._backend.ha_get_states())["ok"] is True
    assert api_server.header("Authorization") == "Bearer ha-first"

    # Rotation: the second token must actually be used.
    assert json.loads(tools["authenticate_homeassistant"](base_url, "ha-second"))["ok"] is True
    assert json.loads(agent._backend.ha_get_states())["ok"] is True
    assert api_server.header("Authorization") == "Bearer ha-second"

    # A fresh agent exposes the tools without touching the daemon; its
    # first request wires the vault surrogate.
    agent2 = HomeAssistantAgent()
    assert agent2._is_authenticated() and agent2._backend._token == ""
    # The status tool reports the configured endpoint before any request.
    requests_before = len(api_server.requests)
    status = json.loads(auth_tools(agent2)["check_homeassistant_auth"]())
    assert status == {"ok": True, "base_url": base_url}
    assert len(api_server.requests) == requests_before
    # First use through a cached tool wires; the retry reuses the wiring.
    get_states = tools_by_name(agent2)["ha_get_states"]
    for _ in range(2):
        assert json.loads(get_states())["ok"] is True
        assert api_server.header("Authorization") == "Bearer ha-second"
    assert len(api_server.requests) == requests_before + 2
    assert agent2._backend._token.startswith("muse-sgt.homeassistant.")

    assert "cleared" in tools["clear_homeassistant_auth"]()
    assert not vault_has_credentials("homeassistant")
    backend = HomeAssistantChannelBackend()
    assert not backend.connect()
    assert "No Home Assistant config found." in backend._connection_info


def test_homeassistant_clear_that_cannot_ask_the_vault_keeps_the_sign_in(
    muse_env: Path, api_server: _DeviceApiServer
) -> None:
    """A clear that fails before the vault is asked leaves settings and credential as they were.

    With a file where the daemon's folder belongs no daemon can be
    started, so the request to clear the credential is never sent.
    """
    base_url = api_server.base_url
    tools = auth_tools(HomeAssistantAgent())
    assert json.loads(tools["authenticate_homeassistant"](base_url, "ha-kept"))["ok"] is True
    teardown_muse_env()  # the daemon is down: the clear has to start one
    folder = muse_auth_dir()
    held = folder.rename(folder.with_name("muse_auth.held"))
    folder.write_text("")
    try:
        with pytest.raises(OSError):
            tools["clear_homeassistant_auth"]()
    finally:
        folder.unlink()
        held.rename(folder)
    assert json.loads(ha_config.path.read_text()) == {"base_url": base_url}
    assert json.loads(HomeAssistantAgent()._backend.ha_get_states())["ok"] is True
    assert api_server.header("Authorization") == "Bearer ha-kept"


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="directory modes bind neither root nor Windows"
)
def test_homeassistant_clear_that_cannot_remove_the_settings_keeps_the_sign_in(
    muse_env: Path, api_server: _DeviceApiServer
) -> None:
    """A clear whose settings file cannot be removed leaves the vault's credential too."""
    base_url = api_server.base_url
    tools = auth_tools(HomeAssistantAgent())
    assert json.loads(tools["authenticate_homeassistant"](base_url, "ha-kept"))["ok"] is True
    folder = ha_config.path.parent
    mode = folder.stat().st_mode
    folder.chmod(0o500)  # the lock file is there and opens; nothing can be removed
    try:
        with pytest.raises(PermissionError):
            tools["clear_homeassistant_auth"]()
    finally:
        folder.chmod(mode)
    assert json.loads(ha_config.path.read_text()) == {"base_url": base_url}
    assert vault_has_credentials("homeassistant")
    assert json.loads(HomeAssistantAgent()._backend.ha_get_states())["ok"] is True
    assert api_server.header("Authorization") == "Bearer ha-kept"


def test_homeassistant_migration_waits_for_an_enrollment(
    muse_env: Path, api_server: _DeviceApiServer
) -> None:
    """A backend migrating a legacy file and a sign-in elsewhere do not mix their halves.

    The test is the sign-in of another process: holding the config lock,
    as ``enroll_credential`` does, it writes the new address and stores
    the new token (in the vault, then as a legacy file of its own).  A
    backend that connects meanwhile must wait and then migrate what that
    sign-in left, not the legacy file it could read before, whose
    address it would otherwise write back over the new one.
    """
    base_url = api_server.base_url
    assert not vault_has_credentials("homeassistant")  # the daemon is up
    for token, in_file in (("ha-new", False), ("ha-newer", True)):
        ha_config.save({"base_url": "https://old.example", "token": "ha-old"})
        backend = HomeAssistantChannelBackend()
        with held_at_config_lock(ha_config.path, backend.connect) as connecting:
            stored = {"base_url": base_url, "token": token} if in_file else {"base_url": base_url}
            write_private_file(ha_config.path, json.dumps(stored))
            if not in_file:
                store_credentials(
                    "homeassistant",
                    {"kind": "bearer", "token": token},
                    [],
                    hosts=(url_origin_entry(base_url),),
                )
        assert connecting.result(timeout=30) is True
        assert json.loads(ha_config.path.read_text()) == {"base_url": base_url}
        assert json.loads(backend.ha_get_states())["ok"] is True
        assert api_server.header("Authorization") == f"Bearer {token}"


def _after(start: threading.Barrier, errors: list[Exception], call: Any, *args: str) -> None:
    """Run ``call(*args)`` once every thread of *start* is ready; an error goes to *errors*."""
    try:
        start.wait()
        call(*args)
    except Exception as error:  # the test's to report: a thread's own error is only printed
        errors.append(error)


def test_homeassistant_sign_ins_and_a_clear_at_once_leave_one_of_them(
    muse_env: Path, api_server: _DeviceApiServer
) -> None:
    """Concurrent sign-ins and a clear end as one of them, whichever came last.

    Each agent enrolls an address and a token of its own.  After every
    round the stored address and the vault's token are the same agent's
    (a request goes to that address with that token), or both are gone.
    """
    tools = [auth_tools(HomeAssistantAgent()) for _ in range(4)]
    for _ in range(25):
        start = threading.Barrier(len(tools), timeout=30)
        errors: list[Exception] = []
        clear = tools[0]["clear_homeassistant_auth"]
        threads = [threading.Thread(target=_after, args=(start, errors, clear), daemon=True)]
        for number, agent_tools in enumerate(tools[1:]):
            sign_in = agent_tools["authenticate_homeassistant"]
            address, token = f"{api_server.base_url}/w{number}", f"ha-w{number}"
            call = (start, errors, sign_in, address, token)
            threads.append(threading.Thread(target=_after, args=call, daemon=True))
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        assert not any(thread.is_alive() for thread in threads) and not errors
        if not ha_config.path.exists():
            assert not vault_has_credentials("homeassistant")
            continue
        assert json.loads(HomeAssistantAgent()._backend.ha_get_states())["ok"] is True
        writer = api_server.requests[-1]["path"].removesuffix("/api/states")
        assert api_server.header("Authorization") == f"Bearer ha-{writer.strip('/')}"


def test_ntfy_token_enrollment_and_scrub(muse_env: Path, api_server: _DeviceApiServer) -> None:
    """A configured ntfy token is enrolled with the self-hosted server host."""
    server_url = api_server.base_url
    ntfy_config.save({"topic": "t1", "server": server_url, "token": _REAL_NTFY_TOKEN})
    backend = NtfyChannelBackend()
    assert backend.connect()
    assert backend._muse and backend._token.startswith("muse-sgt.ntfy.")
    assert "(Muse-auth)" in backend._connection_info
    # The scrub kept the non-secret config so load() still works.
    assert json.loads(ntfy_config.path.read_text()) == {"topic": "t1", "server": server_url}

    # Polling is a read: allowed unattended, with the REAL token at the
    # network (the host came from the enrollment, not from any policy).
    polled = json.loads(backend.poll_topic())
    assert polled["ok"] is True
    assert polled["messages"][0]["text"] == "hello from ntfy"
    assert api_server.header("Authorization") == f"Bearer {_REAL_NTFY_TOKEN}"

    # Publishing is a write: asked, then admitted by a grant.
    denied = json.loads(backend.publish_notification("build done"))
    assert denied["ok"] is False and "HTTP 403" in denied["error"]
    grant("ntfy", "write", "once")
    published = json.loads(backend.publish_notification("build done", title="CI"))
    assert published == {"ok": True, "id": "m1"}
    assert api_server.header("X-Title") == "CI"
    assert api_server.header("Authorization") == f"Bearer {_REAL_NTFY_TOKEN}"

    # send_message (the channel-runner path) also runs at the boundary.
    grant("ntfy", "write", "once")
    backend.send_message("t1", "channel text")
    assert api_server.requests[-1]["body"] == "channel text"

    # Vault-first reconnect after the scrub.
    backend2 = NtfyChannelBackend()
    assert backend2.connect() and backend2._muse

    for request in api_server.requests:
        assert "muse-sgt." not in json.dumps(request["headers"])


def test_ntfy_tokenless_stays_legacy_and_rotation(
    muse_env: Path, api_server: _DeviceApiServer
) -> None:
    """Tokenless ntfy has no credential to protect and skips the boundary."""

    server_url = api_server.base_url
    agent = NtfyAgent()
    tools = auth_tools(agent)
    assert "Not configured" in tools["check_ntfy_auth"]()

    # Tokenless configuration: legacy direct path, no vault, no grants.
    assert json.loads(tools["authenticate_ntfy"]("t1", server_url))["ok"] is True
    assert not agent._backend._muse
    assert not vault_has_credentials("ntfy")
    assert json.loads(agent._backend.publish_notification("open topic"))["ok"] is True
    assert api_server.header("Authorization") == ""

    # Adding a token moves the backend onto the boundary.
    assert json.loads(tools["authenticate_ntfy"]("t1", server_url, "tk-first"))["ok"] is True
    assert agent._backend._muse
    grant("ntfy", "write", "once")
    assert json.loads(agent._backend.publish_notification("with token"))["ok"] is True
    assert api_server.header("Authorization") == "Bearer tk-first"

    # Rotation: the second token must actually be used.
    assert json.loads(tools["authenticate_ntfy"]("t1", server_url, "tk-second"))["ok"] is True
    grant("ntfy", "write", "once")
    assert json.loads(agent._backend.publish_notification("rotated"))["ok"] is True
    assert api_server.header("Authorization") == "Bearer tk-second"

    # Re-configuring tokenless drops the stale vault credential.  It is the one
    # enrollment step of a token (``enroll_credential``), whose rollback the
    # daemon's refusal of a malformed token exercises
    # (test_failed_enrollment_is_transactional); the daemon refuses no clear, and
    # a reply lost after one landed needs a daemon that dies mid-answer.
    assert json.loads(tools["authenticate_ntfy"]("t1", server_url))["ok"] is True
    assert not vault_has_credentials("ntfy")
    assert not agent._backend._muse

    # Clearing resets the backend to the legacy direct path.
    assert json.loads(tools["authenticate_ntfy"]("t1", server_url, "tk-third"))["ok"] is True
    assert "cleared" in tools["clear_ntfy_auth"]()
    assert not vault_has_credentials("ntfy")
    assert agent._backend._http is requests


def test_govee_header_kind_credential_and_action_classes(
    muse_env: Path, api_server: _DeviceApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Govee surrogate bearer becomes a real ``Govee-API-Key`` header."""
    monkeypatch.setattr(govee, "API", f"{api_server.base_url}/router/api/v1")
    monkeypatch.setattr(govee, "_MUSE_SESSION", None)
    monkeypatch.setenv("GOVEE_API_KEY", _REAL_GOVEE_KEY)

    # Govee is the one API key of this machine: for another account nothing is
    # enrolled and nothing is asked, in a call and from the command line.
    refusal = f"error: {govee.ONE_ACCOUNT}"
    with use_workspace("work"), pytest.raises(SystemExit) as refused:
        govee.list_devices()
    assert str(refused.value) == refusal
    for flag in ("--workspace", "--list-workspaces", "--delete-workspace"):
        # Wherever the flag stands: before the command, after it, with its value attached.
        for words in ([flag, "work"], ["list", flag, "work"], ["list", f"{flag}=work"]):
            with pytest.raises(SystemExit) as refused:
                govee.main(["govee.py", *words])
            assert str(refused.value) == refusal
    assert enrolled_services() == [] and api_server.requests == []

    # Device listing (GET) is a read; the excluded-name filter applies.
    devices = govee.list_devices()
    assert [d["deviceName"] for d in devices] == ["Desk lamp"]
    assert vault_has_credentials("govee")
    assert api_server.header("Govee-API-Key") == _REAL_GOVEE_KEY
    assert api_server.header("Authorization") == ""
    # Any other word on the command line is still a command.
    listed = len(api_server.requests)
    govee.main(["govee.py", "list"])
    assert len(api_server.requests) == listed + 1

    # The state query is a POST but classifies as a read.
    state = govee.state(devices[0])
    assert state["data"]["device"] == "AA:BB"
    assert api_server.requests[-1]["method"] == "POST"
    assert api_server.requests[-1]["path"].endswith("/device/state")

    # Actuation is a write: refused without a grant (the CLI exits with
    # the grant instructions), admitted with one.
    before = len(api_server.requests)
    with pytest.raises(SystemExit, match="grant govee write"):
        govee.control(devices[0], "devices.capabilities.on_off", "powerSwitch", 1)
    assert len(api_server.requests) == before
    grant("govee", "write", "once")
    result = govee.control(devices[0], "devices.capabilities.on_off", "powerSwitch", 1)
    assert result["code"] == 200
    assert api_server.header("Govee-API-Key") == _REAL_GOVEE_KEY
    # The session this process holds by now is the default account's, and stays that.
    with use_workspace("work"), pytest.raises(SystemExit, match="one account"):
        govee.state(devices[0])

    # The real key was dropped from this process's environment at
    # enrollment, and the vault alone keeps the CLI working.
    assert "GOVEE_API_KEY" not in os.environ
    monkeypatch.setattr(govee, "_MUSE_SESSION", None)
    assert [d["deviceName"] for d in govee.list_devices()] == ["Desk lamp"]

    # Surrogates die with the daemon; the CLI re-mints and retries once.
    teardown_muse_env()
    state_after_restart = govee.state({"sku": "H6008", "device": "AA:BB"})
    assert state_after_restart["data"]["device"] == "AA:BB"
    assert api_server.header("Govee-API-Key") == _REAL_GOVEE_KEY

    # Without the env var and the vault there is nothing to enroll.
    clear_credentials("govee")
    monkeypatch.setattr(govee, "_MUSE_SESSION", None)
    with pytest.raises(SystemExit, match="GOVEE_API_KEY"):
        govee.list_devices()

    for request in api_server.requests:
        assert "muse-sgt." not in json.dumps(request["headers"])


def test_cli_import_devices(
    muse_env: Path,
    api_server: _DeviceApiServer,
    lan_api_server: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``muse_auth import`` migrates each device connector's credential."""
    # Discord: the stored header credential carries the Bot prefix, and
    # the import itself scrubs the plaintext (keeping the metadata,
    # which stays readable through load_metadata despite the missing
    # required bot_token key).
    assert muse_cli.main(["import", "discord"]) == 1  # no legacy config
    discord_config.save({"bot_token": _REAL_DISCORD_TOKEN, "application_id": "app9"})
    assert muse_cli.main(["import", "discord"]) == 0
    assert json.loads(discord_config.path.read_text()) == {"application_id": "app9"}
    assert discord_config.load() is None
    assert discord_config.load_metadata() == {"application_id": "app9"}
    backend = _discord_backend(api_server)
    assert backend.connect()
    assert api_server.header("Authorization") == f"Bot {_REAL_DISCORD_TOKEN}"

    # Home Assistant: the http:// base URL host imports as insecure.
    # The settings that survive the scrub keep their values and types,
    # the false, zero and empty ones included.
    ip = lan_api_server.lan_ip
    base_url = f"http://{ip}:{lan_api_server.server_address[1]}"
    kept: dict[str, Any] = {"base_url": base_url, "verify_tls": False, "retries": 0, "areas": []}
    ha_config.save({**kept, "token": _REAL_HA_TOKEN})
    assert muse_cli.main(["import", "homeassistant"]) == 0
    assert json.loads(ha_config.path.read_text()) == kept
    ha_backend = HomeAssistantChannelBackend()
    assert ha_backend.connect()
    assert json.loads(ha_backend.ha_get_states())["ok"] is True
    assert lan_api_server.header("Authorization") == f"Bearer {_REAL_HA_TOKEN}"

    # ntfy: the self-hosted server host is enrolled with the token.
    server_url = api_server.base_url
    ntfy_config.save({"topic": "t1", "server": server_url, "token": _REAL_NTFY_TOKEN})
    assert muse_cli.main(["import", "ntfy"]) == 0
    assert json.loads(ntfy_config.path.read_text()) == {"topic": "t1", "server": server_url}
    ntfy_backend = NtfyChannelBackend()
    assert ntfy_backend.connect() and ntfy_backend._muse
    assert json.loads(ntfy_backend.poll_topic())["ok"] is True
    assert api_server.header("Authorization") == f"Bearer {_REAL_NTFY_TOKEN}"

    # Firecrawl cloud-only import (no base_url) must still enroll the
    # cloud origin, or the migrated key cannot reach api.firecrawl.dev.

    firecrawl_config.save({"api_key": "fc-cloud-key"})
    assert muse_cli.main(["import", "firecrawl"]) == 0
    assert not firecrawl_config.path.exists()
    daemon = MuseAuthDaemon()
    assert daemon.sentinel.origin_allowed("firecrawl", "https://api.firecrawl.dev/v2/scrape")
    clear_credentials("firecrawl")

    # A userinfo-bearing self-hosted URL is refused (no password
    # migrated, nothing stored).
    firecrawl_config.save({"api_key": "fc-secret", "base_url": "https://alice:pw@fc.example"})
    assert muse_cli.main(["import", "firecrawl"]) == 1
    assert not vault_has_credentials("firecrawl")
    assert firecrawl_config.path.exists()  # plaintext left for the user to fix
    firecrawl_config.clear()

    # Govee: imported from the environment, not from a config file.
    monkeypatch.delenv("GOVEE_API_KEY", raising=False)
    assert muse_cli.main(["import", "govee"]) == 1
    monkeypatch.setenv("GOVEE_API_KEY", _REAL_GOVEE_KEY)
    assert muse_cli.main(["import", "govee"]) == 0
    assert vault_has_credentials("govee")

    # A config missing its token key is rejected.
    ha_config.save({"base_url": base_url, "token": ""})
    assert muse_cli.main(["import", "homeassistant"]) == 1
    out = capsys.readouterr()
    assert "no 'token' key" in out.err

    # Firecrawl plain-HTTP self-host bases enroll their consent-scoped
    # insecure host through the same import path.
    from kiss.agents.third_party_agents.firecrawl.firecrawl_sea import _insecure_extra_hosts

    assert _insecure_extra_hosts("http://firecrawl.lan:3002") == ("firecrawl.lan:3002",)
    assert _insecure_extra_hosts("https://firecrawl.lan:3002") == ()
    assert _insecure_extra_hosts("http://127.0.0.1:3002") == ()
    assert muse_cli._import_hosts("firecrawl", {"base_url": "http://firecrawl.lan:3002"}) == (
        ("firecrawl.lan:3002",),
        ("firecrawl.lan:3002",),
    )


def test_scrub_helpers_tolerate_malformed_configs(isolated_kiss_home: Path) -> None:
    """The metadata readers and scrubbers never crash on odd files."""

    # Absent files: every helper is a no-op.
    ha_config.scrub_secrets(("token",))
    ntfy_config.scrub_secrets(("token",))
    assert _read_base_url() == ""

    # Non-dict JSON: tolerated everywhere.
    for config in (ha_config, ntfy_config):
        config.path.parent.mkdir(parents=True, exist_ok=True)
        config.path.write_text("[1, 2]")
    ha_config.scrub_secrets(("token",))
    ntfy_config.scrub_secrets(("token",))
    assert _read_base_url() == ""

    # Files without the secret key are left alone.
    ha_config.path.write_text(json.dumps({"base_url": "https://ha.example"}))
    ha_config.scrub_secrets(("token",))
    assert _read_base_url() == "https://ha.example"
    ntfy_config.path.write_text(json.dumps({"topic": "t1"}))
    ntfy_config.scrub_secrets(("token",))
    assert json.loads(ntfy_config.path.read_text()) == {"topic": "t1"}

    # A token-only Home Assistant config is deleted outright.
    ha_config.path.write_text(json.dumps({"token": "x"}))
    ha_config.scrub_secrets(("token",))
    assert not ha_config.path.exists()

    # The CLI's import finds nothing to migrate in a config without the
    # token, or without a config, and leaves the file as it was.
    ha_config.path.write_text(json.dumps({"base_url": "https://ha.example"}))
    assert muse_cli.main(["import", "homeassistant"]) == 1
    assert json.loads(ha_config.path.read_text()) == {"base_url": "https://ha.example"}
    ha_config.path.unlink()
    assert muse_cli.main(["import", "homeassistant"]) == 1
    assert not ha_config.path.exists()

    # load_metadata tolerates missing, malformed, and non-dict files.
    assert ha_config.load_metadata() is None
    ha_config.path.write_text("{not json")
    assert ha_config.load_metadata() is None
    ha_config.path.write_text("[1, 2]")
    assert ha_config.load_metadata() is None
    ha_config.path.write_text(json.dumps({"base_url": "https://ha.example"}))
    assert ha_config.load_metadata() == {"base_url": "https://ha.example"}

    # Poll-mode startup resolves model/budget overrides from a scrubbed
    # config through the same tolerant reader.

    overrides = {"application_id": "app9", "channel_model_name": "model-x"}
    discord_config.path.parent.mkdir(parents=True, exist_ok=True)
    discord_config.path.write_text(json.dumps(overrides))
    assert discord_config.load() is None
    assert channel_override_config(DiscordAgent) == overrides
    assert channel_override_config(_DeviceApiServer) is None  # module has no _config


def test_discord_legacy_mode_unchanged(
    isolated_kiss_home: Path, api_server: _DeviceApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With Muse-auth off, Discord keeps its plaintext-config behavior."""
    assert os.environ.get("KISS_MUSE_AUTH") == "0"  # pinned by tests/conftest.py
    monkeypatch.setenv("DISCORD_API_BASE", f"{api_server.base_url}/api/v10")
    backend = _discord_backend(api_server)
    assert not backend.connect()
    assert backend._connection_info == "No Discord token found."

    agent = DiscordAgent()
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_discord"](_REAL_DISCORD_TOKEN))["ok"] is True
    # Legacy mode stores the plaintext token and sends it directly.
    assert json.loads(discord_config.path.read_text())["bot_token"] == _REAL_DISCORD_TOKEN
    assert api_server.header("Authorization") == f"Bot {_REAL_DISCORD_TOKEN}"
    assert not (muse_auth_dir() / "vault").exists()

    agent2 = DiscordAgent()
    assert agent2._backend._token == _REAL_DISCORD_TOKEN
    polled = _make_backend()
    assert polled._token == _REAL_DISCORD_TOKEN and not polled._muse
    backend2 = _discord_backend(api_server)
    assert backend2.connect()
    assert backend2._connection_info == "Authenticated as kissbot#0 (bot)"

    assert "cleared" in tools["clear_discord_auth"]()
    assert not discord_config.path.exists()


def test_discord_muse_connect_failure_paths(muse_env: Path, api_server: _DeviceApiServer) -> None:
    """A vault-enrolled but invalid token fails connect() with the API error."""
    discord_config.save({"bot_token": "tok-invalid"})
    backend = _discord_backend(api_server)
    assert not backend.connect()
    assert "Discord auth failed" in backend._connection_info
    # The enrollment itself stays: connect() only validates, it is the
    # authenticate tool that rolls back bad tokens.
    assert vault_has_credentials("discord")


def test_homeassistant_no_credential_and_bad_host(
    muse_env: Path, api_server: _DeviceApiServer
) -> None:
    """Vault-less connects fail cleanly; malformed hosts fail enrollment."""

    base_url = api_server.base_url
    # A base_url without any token (config or vault) cannot connect.
    ha_config.path.parent.mkdir(parents=True, exist_ok=True)
    ha_config.path.write_text(json.dumps({"base_url": base_url}))
    backend = HomeAssistantChannelBackend()
    assert not backend.connect()
    assert "No Home Assistant credential" in backend._connection_info

    # A base_url whose host is syntactically invalid is rejected up
    # front (before any vault or config change), not after a partial
    # migration.
    agent = HomeAssistantAgent()
    tools = auth_tools(agent)
    result = tools["authenticate_homeassistant"]("http://bad!:1", "tok")
    assert "http(s):// URL with a hostname" in result
    assert not vault_has_credentials("homeassistant")


def test_ntfy_enrollment_host_helpers_and_bad_host(muse_env: Path) -> None:
    """Host helpers skip the public server; bad hosts surface cleanly."""
    from kiss.agents.third_party_agents.muse_auth._common import (
        insecure_origin_hosts as _insecure_extra_hosts,
    )
    from kiss.agents.third_party_agents.muse_auth._common import origin_hosts as _extra_hosts

    # An ntfy token is origin-bound: exactly the configured server's
    # origin (host AND port) is enrolled (there is no built-in
    # allowlist, so a private token can never be spent against public
    # ntfy.sh), and only plain-HTTP non-loopback servers are insecure.
    assert builtin_hosts("ntfy") == ()
    assert _extra_hosts("https://ntfy.sh") == ("ntfy.sh:443",)
    assert _extra_hosts("not a url") == ()
    assert _extra_hosts("https://ntfy.example.com") == ("ntfy.example.com:443",)
    assert _extra_hosts("http://ntfy.example.com:8080") == ("ntfy.example.com:8080",)
    assert _insecure_extra_hosts("http://ntfy.example.com") == ("ntfy.example.com:80",)
    assert _insecure_extra_hosts("http://ntfy.example.com:8080") == ("ntfy.example.com:8080",)
    assert _insecure_extra_hosts("https://ntfy.example.com") == ()
    assert _insecure_extra_hosts("http://127.0.0.1:99") == ()

    agent = NtfyAgent()
    tools = auth_tools(agent)
    result = tools["authenticate_ntfy"]("t1", "http://bad!:1", "tok")
    assert "http(s):// URL with a hostname" in result
    assert not vault_has_credentials("ntfy")


def test_vault_direct_reads(muse_env: Path) -> None:
    """The daemon-side vault reads tolerate absent entries and no generation.

    Exercises ``CredentialVault`` directly (it is the daemon's own
    object, not a test double): a real credential is enrolled through
    the daemon, then read back by a fresh vault instance pointed at the
    same ``KISS_HOME``.
    """

    store_credentials("govee", {"kind": "header", "header": "Govee-API-Key", "token": "gk"}, [])
    vault = CredentialVault()
    # No generation pin: the header credential resolves without a check.
    assert vault.resolve_credential("govee") == ("header", "Govee-API-Key", "gk")
    # A fresh generation nonce was written and is stable across reads.
    assert vault.generation("govee") == vault.generation("govee") != ""
    # Absent entries fail closed: no hosts, empty generation, no error.
    assert vault.generation("not-enrolled") == ""
    assert vault.enrolled_hosts("not-enrolled") == ()
    assert vault.enrolled_insecure_hosts("not-enrolled") == ()


def test_pre_generation_entry_reads_unlike_a_cleared_one(muse_env: Path) -> None:
    """A clear of an entry stored before generations existed changes its reading.

    The enrollment transaction puts a connector's config back when the
    vault generation reads the same after a failed clear; an entry
    without a nonce used to read ``""`` like no entry, so a clear that
    committed with its reply lost restored the config.
    """
    store_credentials("govee", {"kind": "header", "header": "Govee-API-Key", "token": "gk"}, [])
    vault = CredentialVault()
    entry = vault._entry_path("govee")
    payload = json.loads(entry.read_text())
    del payload["generation"]
    entry.write_text(json.dumps(payload))
    legacy = vault.generation("govee")
    assert legacy == vault.generation("govee") != ""
    # A request pinned to the legacy entry still resolves its credential.
    assert vault.resolve_credential("govee", legacy) == ("header", "Govee-API-Key", "gk")
    # A clear pinned to another generation leaves the entry alone.
    vault.clear("govee", "another-generation")
    assert vault.generation("govee") == legacy
    vault.clear("govee", legacy)
    assert vault.generation("govee") == "" != legacy
    # An entry that holds no JSON object reads as none, and a clear removes it.
    for damaged in ("null", "[" * 100_000):
        entry.write_text(damaged)
        assert vault.generation("govee") == ""
        vault.clear("govee", legacy)
        assert entry.exists()
        vault.clear("govee")
        assert not entry.exists()


class _TokenEndpoint(RecordingServer):
    """A token endpoint whose answers wait until the test opens the gate."""

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        self.arrived = threading.Event()
        self.gate = threading.Event()
        # (status, body) of every answer; None: a numbered access token.
        self.answer: tuple[int, Any] | None = None


class _TokenEndpointHandler(RecordingHandler):
    """Answer a grant with a numbered access token, or with the endpoint's set answer."""

    def do_POST(self) -> None:  # noqa: N802
        endpoint: Any = self.server
        self.record_request(self._read_raw())
        count = len(endpoint.requests)
        endpoint.arrived.set()
        endpoint.gate.wait(10.0)
        if endpoint.answer is None:
            self._json(200, {"access_token": f"access-{count}", "expires_in": 3600})
        elif isinstance(endpoint.answer[1], str):
            status, text = endpoint.answer
            self._reply(status, text, "text/plain")
        else:
            self._json(*endpoint.answer)


def _expired_entry(endpoint: _TokenEndpoint) -> dict[str, Any]:
    """Return a refresh-token credential whose access token has run out."""
    return {
        "kind": "oauth2_refresh_token",
        "token_url": f"{endpoint.base_url}/token",
        "client_id": "app",
        "refresh_token": "refresh-1",
        "access_token": "access-0",
        "expires_at": 0,
    }


def _collect(out: list[Any], target: Callable[..., Any], *args: Any) -> None:
    """Append what *target* returns, or the exception it raises, to *out*."""
    try:
        out.append(target(*args))
    except Exception as e:
        out.append(e)


def _use_other_service(vault: CredentialVault) -> str:
    """Store, mint for and resolve a second service; return its token."""
    vault.store("svc-b", {"kind": "bearer", "token": "token-b"}, [])
    assert vault.surrogate_service(vault.mint_surrogate("svc-b")) == "svc-b"
    return vault.resolve_token("svc-b")


def test_vault_refresh_waits_for_its_endpoint_without_the_vault_lock(muse_env: Path) -> None:
    """A token refresh that waits for its endpoint holds up no other vault work.

    The refresh ran under the vault lock, so one stalled endpoint blocked
    the stores, clears, mints and requests of every service.
    """
    vault = CredentialVault()
    with serving(_TokenEndpoint(("127.0.0.1", 0), _TokenEndpointHandler)) as endpoint:
        vault.store("svc-a", _expired_entry(endpoint), [])
        first: list[Any] = []
        second: list[Any] = []
        resolvers = [
            threading.Thread(target=_collect, args=(out, vault.resolve_token, "svc-a"), daemon=True)
            for out in (first, second)
        ]
        for resolver in resolvers:
            resolver.start()
        assert endpoint.arrived.wait(10.0)
        other: list[Any] = []
        work = threading.Thread(
            target=_collect, args=(other, _use_other_service, vault), daemon=True
        )
        work.start()
        work.join(5.0)
        assert other == ["token-b"]  # done while the exchange still waits
        endpoint.gate.set()
        for resolver in resolvers:
            resolver.join(10.0)
        # One refresh served both requests of the unchanged entry.
        assert first == second == ["access-1"] and len(endpoint.requests) == 1

        # A refresh under way for an entry that is replaced meanwhile is dropped.
        entry_file = vault._entry_path("svc-a")
        payload = json.loads(entry_file.read_text())
        payload["authorized_user_info"]["expires_at"] = 0
        entry_file.write_text(json.dumps(payload))
        endpoint.gate.clear()
        endpoint.arrived.clear()
        pinned: list[Any] = []
        stale = threading.Thread(
            target=_collect,
            args=(pinned, vault.resolve_token, "svc-a", vault.generation("svc-a")),
            daemon=True,
        )
        stale.start()
        assert endpoint.arrived.wait(10.0)
        waited: list[Any] = []
        waiter = threading.Thread(
            target=_collect, args=(waited, vault.resolve_token, "svc-a"), daemon=True
        )
        waiter.start()
        waiter.join(0.3)  # it waits for the refresh under way
        assert waited == []
        replaced: list[Any] = []
        replace = threading.Thread(
            target=_collect,
            args=(replaced, vault.store, "svc-a", {"kind": "bearer", "token": "token-a2"}, []),
            daemon=True,
        )
        replace.start()
        replace.join(5.0)
        assert replaced == [True]
        # The request that waited is let go by the store, not by the old entry's endpoint.
        waiter.join(5.0)
        assert waited == ["token-a2"]
        # The old entry's refusal is not the answer for the entry that replaced it.
        endpoint.answer = (401, "refresh-1 is not known here")
        endpoint.gate.set()
        stale.join(10.0)
        assert isinstance(pinned[0], RuntimeError) and "replaced" in str(pinned[0])
        assert vault.resolve_token("svc-a") == "token-a2"
        vault.store("svc-a", _expired_entry(endpoint), [])
        endpoint.gate.clear()
        endpoint.arrived.clear()
        status: list[Any] = []
        asking = threading.Thread(
            target=_collect, args=(status, vault.token_status, "svc-a"), daemon=True
        )
        asking.start()
        assert endpoint.arrived.wait(10.0)
        vault.store("svc-a", {"kind": "bearer", "token": "token-a3"}, [])
        endpoint.gate.set()
        asking.join(10.0)
        assert status == ["ACTIVE"]
        endpoint.answer = None

        # A clear lets it go as well, and a refresh of a new entry does not wait for the old one.
        vault.store("svc-a", _expired_entry(endpoint), [])
        endpoint.gate.clear()
        endpoint.arrived.clear()
        outcomes: list[list[Any]] = [[], [], []]
        old, waiter, new = (
            threading.Thread(target=_collect, args=(out, vault.resolve_token, "svc-a"), daemon=True)
            for out in outcomes
        )
        old.start()
        assert endpoint.arrived.wait(10.0)
        waiter.start()
        waiter.join(0.3)
        vault.clear("svc-a")
        waiter.join(5.0)
        assert isinstance(outcomes[1][0], KeyError)
        vault.store("svc-a", _expired_entry(endpoint), [])
        endpoint.arrived.clear()
        new.start()
        assert endpoint.arrived.wait(10.0)  # its own exchange, begun while the old one waits
        endpoint.gate.set()
        old.join(10.0)
        new.join(10.0)
        # What the old exchange answered is dropped: both have the new entry's token.
        assert outcomes[0] == outcomes[2] and outcomes[2][0].startswith("access-")


class _EndlessTokenHandler(RecordingHandler):
    """A token endpoint whose answer comes a byte every 0.2s and is never whole."""

    def do_POST(self) -> None:  # noqa: N802
        self.record_request(self._read_raw())
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "100000")
        self.end_headers()
        try:
            for _ in range(150):  # half a minute, unless the vault hangs up
                self.wfile.write(b" ")
                self.wfile.flush()
                time.sleep(0.2)
        except OSError:
            pass


def test_vault_refresh_ends_with_its_budget_whatever_the_endpoint_sends(
    muse_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A token endpoint that never finishes its answer costs a resolution its budget, no more.

    The exchange's timeout bounded each read, and every byte of this
    answer comes in time: the refresh never ended, nor did any request
    that waited for it, though the entry was neither stored nor cleared.
    """
    monkeypatch.setattr("kiss.agents.third_party_agents.muse_auth.vault.REFRESH_SECONDS", 1.5)
    vault = CredentialVault()
    with serving(_TokenEndpoint(("127.0.0.1", 0), _EndlessTokenHandler)) as endpoint:
        vault.store("svc-a", _expired_entry(endpoint), [])
        outcomes: list[list[Any]] = [[], []]
        owner, waiter = (
            threading.Thread(target=_collect, args=(out, vault.resolve_token, "svc-a"), daemon=True)
            for out in outcomes
        )
        started = time.monotonic()
        owner.start()
        while not endpoint.requests and time.monotonic() - started < 10.0:
            time.sleep(0.01)
        waiter.start()  # it waits for the refresh under way
        owner.join(8.0)
        waiter.join(8.0)
        assert not owner.is_alive() and not waiter.is_alive()
        assert time.monotonic() - started < 6.0
        assert isinstance(outcomes[0][0], RuntimeError), outcomes
        assert "Timeout during the 'svc-a' token refresh" in str(outcomes[0][0])
        assert isinstance(outcomes[1][0], RuntimeError), outcomes
        # Whether it still yields a token cannot be told, and asking takes no longer.
        started = time.monotonic()
        assert vault.token_status("svc-a") == "UNKNOWN"
        assert time.monotonic() - started < 4.0
        # The wait for the vault lock is spent from the same budget.
        late: list[Any] = []
        blocked = threading.Thread(
            target=_collect, args=(late, vault.resolve_token, "svc-a"), daemon=True
        )
        with vault.locked():
            blocked.start()
            blocked.join(4.0)
            assert late and isinstance(late[0], RuntimeError), late
            assert "not refreshed within 1.5s" in str(late[0])


def test_vault_refusal_without_json_and_huge_expiries(muse_env: Path) -> None:
    """A 400/401 without a JSON body is a refusal; an expiry beyond a float is no expiry."""
    vault = CredentialVault()
    with serving(_TokenEndpoint(("127.0.0.1", 0), _TokenEndpointHandler)) as endpoint:
        endpoint.gate.set()
        vault.store("svc-a", _expired_entry(endpoint), [])
        for status, body, expected in (
            (401, "refresh-1 is not known here", "EXPIRED"),
            (400, "", "EXPIRED"),
            (400, {"error": "invalid_grant"}, "EXPIRED"),
            (429, "slow down, refresh-1", "UNKNOWN"),
            (500, "<html>refresh-1</html>", "UNKNOWN"),
        ):
            endpoint.answer = (status, body)
            assert vault.token_status("svc-a") == expected
            with pytest.raises(RuntimeError) as refused:
                vault.resolve_token("svc-a")
            assert "refresh-1" not in str(refused.value)
        # A JSON integer beyond a float's range is no lifetime on the write path ...
        endpoint.answer = (200, {"access_token": "access-big", "expires_in": 10**400})
        assert vault.resolve_token("svc-a") == "access-big"
        entry_file = vault._entry_path("svc-a")
        stored = json.loads(entry_file.read_text())
        assert 3500 < stored["authorized_user_info"]["expires_at"] - time.time() <= 3600
        # ... and an expired token on the read path.
        stored["authorized_user_info"]["expires_at"] = 10**400
        entry_file.write_text(json.dumps(stored))
        endpoint.answer = None
        refreshed = vault.resolve_token("svc-a")
        assert refreshed == f"access-{len(endpoint.requests)}" != "access-big"


def test_vault_keeps_no_record_per_minted_surrogate(muse_env: Path) -> None:
    """A surrogate per opened backend does not grow the vault; a rotation still ends them all."""
    vault = CredentialVault()
    vault.store("svc-a", {"kind": "bearer", "token": "token-a"}, [])
    vault.store("svc-b", {"kind": "bearer", "token": "token-b"}, [])
    in_use = vault.mint_surrogate("svc-a")
    other = vault.mint_surrogate("svc-b")
    retired = {vault.mint_surrogate("svc-a") for _ in range(2000)}
    assert len(retired) == 2000 and in_use not in retired
    kept = sum(len(value) for value in vars(vault).values() if isinstance(value, dict))
    assert kept <= 2  # one entry per service, none per surrogate
    assert vault.surrogate_service(in_use) == "svc-a"
    assert vault.surrogate_service(other) == "svc-b"
    # A surrogate is bound to its service and cannot be made up.
    assert vault.surrogate_service(in_use.replace("svc-a", "svc-b")) is None
    assert vault.surrogate_service(in_use[:-1] + ("1" if in_use[-1] == "0" else "0")) is None
    assert vault.surrogate_service(in_use.rsplit(".", 1)[0] + ".") is None
    # A rotation ends every surrogate minted before it, and a clear the later ones.
    vault.store("svc-a", {"kind": "bearer", "token": "token-a2"}, [])
    assert vault.surrogate_service(in_use) is None
    assert not any(vault.surrogate_service(surrogate) for surrogate in retired)
    fresh = vault.mint_surrogate("svc-a")
    assert vault.surrogate_service(fresh) == "svc-a"
    vault.clear("svc-a")
    assert vault.surrogate_service(fresh) is None
    assert vault.surrogate_service(other) == "svc-b"


def test_store_rejects_invalid_insecure_hosts(muse_env: Path) -> None:
    """The daemon validates insecure enrollment hosts like regular ones."""

    with pytest.raises(MuseAuthError, match="invalid enrollment host"):
        store_credentials(
            "homeassistant",
            {"kind": "bearer", "token": "x"},
            [],
            insecure_hosts=("bad host!",),
        )
    assert not vault_has_credentials("homeassistant")


def test_failed_enrollment_is_transactional(muse_env: Path, api_server: _DeviceApiServer) -> None:
    """A rejected enrollment leaves the old credential and config intact."""

    base_url = api_server.base_url
    ha_agent = HomeAssistantAgent()
    ha_tools = auth_tools(ha_agent)
    assert json.loads(ha_tools["authenticate_homeassistant"](base_url, "ha-good"))["ok"] is True

    # The daemon rejects a malformed token (embedded newline) at the
    # SAME valid base URL: the prior credential survives, no plaintext
    # reaches disk, and the config still points at the same origin.
    failed = json.loads(ha_tools["authenticate_homeassistant"](base_url, "ha\nevil"))
    assert failed["ok"] is False
    assert json.loads(ha_config.path.read_text()) == {"base_url": base_url}
    assert json.loads(ha_agent._backend.ha_get_states())["ok"] is True
    assert api_server.header("Authorization") == "Bearer ha-good"
    # Rejected at ANOTHER address, the file still names the instance the
    # vault's token is enrolled for; a legacy file keeps its only token.
    for stored in (json.dumps({"base_url": base_url}), '{"base_url": "x", "token": "only"}'):
        ha_config.path.write_text(stored)
        failed = json.loads(ha_tools["authenticate_homeassistant"]("https://ha.example", "h\nevil"))
        assert failed["ok"] is False
        assert ha_config.path.read_text() == stored

    ntfy_agent_obj = NtfyAgent()
    ntfy_tools = auth_tools(ntfy_agent_obj)
    assert json.loads(ntfy_tools["authenticate_ntfy"]("t1", base_url, "tk-good"))["ok"] is True
    failed = json.loads(ntfy_tools["authenticate_ntfy"]("t1", base_url, "tk\nevil"))
    assert failed["ok"] is False
    # No plaintext token reached disk, the old enrollment still works,
    # and the backend was not downgraded to a direct-secret transport.
    assert "token" not in json.loads(ntfy_config.path.read_text())
    grant("ntfy", "write", "once")
    assert json.loads(ntfy_agent_obj._backend.publish_notification("still good"))["ok"] is True
    assert ntfy_agent_obj._backend._muse
    assert api_server.header("Authorization") == "Bearer tk-good"
    # Rejected with ANOTHER topic, the file still names the topic the vault's token is for.
    stored = ntfy_config.path.read_text()
    assert json.loads(ntfy_tools["authenticate_ntfy"]("t2", base_url, "tk\nevil"))["ok"] is False
    assert ntfy_config.path.read_text() == stored


def test_ntfy_deferred_wiring_works_on_the_stored_config(
    muse_env: Path, api_server: _DeviceApiServer
) -> None:
    """A wiring deferred to the first request does not undo a sign-in made since."""
    from kiss.agents.third_party_agents.ntfy.ntfy_sea import _make_backend as make_ntfy_backend

    server_url = api_server.base_url
    # A token removed while Muse was off: the agent built on it would drop the vault entry.
    ntfy_config.save({"topic": "t1", "server": server_url, "token": ""})
    stale, polling, ticking = NtfyAgent(), NtfyAgent(), NtfyAgent()
    tools = auth_tools(NtfyAgent())
    assert json.loads(tools["authenticate_ntfy"]("t2", server_url, "tk-new"))["ok"] is True
    grant("ntfy", "write", "once")
    assert json.loads(stale._backend.publish_notification("first use"))["ok"] is True
    assert vault_has_credentials("ntfy")
    assert stale._backend._topic == "t2"
    assert api_server.header("Authorization") == "Bearer tk-new"
    # A poll that is an agent's first request asks for the topic stored now, too.
    assert json.loads(polling._backend.poll_topic())["ok"] is True
    assert api_server.requests[-1]["path"].startswith("/t2/json")
    ticking._backend.poll_messages("t1", "")
    assert api_server.requests[-1]["path"].startswith("/t2/json")
    assert api_server.header("Authorization") == "Bearer tk-new"

    # A gateway's backend is wired by its tick's connect(), once, not when it is made.
    made = make_ntfy_backend()
    assert not made._muse
    assert made.connect() and made._muse

    # Signed out since the agent was built: its first request says so and sends nothing.
    stale = NtfyAgent()
    assert "cleared" in tools["clear_ntfy_auth"]()
    sent = len(api_server.requests)
    result = json.loads(stale._backend.publish_notification("too late"))
    assert result["ok"] is False and "signed out" in result["error"]
    assert len(api_server.requests) == sent and not ntfy_config.path.exists()


def test_boundary_ignores_ambient_proxy_env(
    muse_env: Path,
    api_server: _DeviceApiServer,
    refusing_port: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The daemon must not route credentialed requests via HTTP(S)_PROXY.

    The proxy variables point at a port that refuses every connection
    and are set BEFORE the daemon spawns (``muse_env`` only writes the
    policy; the daemon starts lazily on the first client call below and
    inherits this process's environment), so a ``trust_env`` regression
    would fail the request instead of reaching the API host directly.
    """
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(var, raising=False)
    for var in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(var, f"http://127.0.0.1:{refusing_port}")
    server_url = api_server.base_url
    ntfy_config.save({"topic": "t1", "server": server_url, "token": _REAL_NTFY_TOKEN})
    backend = NtfyChannelBackend()
    assert backend.connect() and backend._muse
    polled = json.loads(backend.poll_topic())
    assert polled["ok"] is True
    assert api_server.header("Authorization") == f"Bearer {_REAL_NTFY_TOKEN}"


def test_rotation_invalidates_old_surrogates(
    muse_env: Path, api_server: _DeviceApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replacing a credential kills surrogates minted for the old one."""

    monkeypatch.setenv("DISCORD_API_BASE", f"{api_server.base_url}/api/v10")
    discord_config.save({"bot_token": "tok-old"})
    old_backend = _discord_backend(api_server)
    assert old_backend.connect()

    agent = DiscordAgent()
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_discord"]("tok-new"))["ok"] is True

    # The old backend's surrogate is from the previous generation: it
    # can no longer spend the new credential.
    before = len(api_server.requests)
    stale = json.loads(old_backend.list_guilds())
    assert stale["ok"] is False and "stale" in stale["error"]
    assert len(api_server.requests) == before

    # A fresh connect uses the new token.
    new_backend = _discord_backend(api_server)
    assert new_backend.connect()
    assert api_server.header("Authorization") == "Bot tok-new"


def test_discord_config_token_replaces_stale_vault_entry(
    muse_env: Path, api_server: _DeviceApiServer
) -> None:
    """A token written while Muse was off wins over the vault on re-enable."""
    discord_config.save({"bot_token": "tok-vault"})
    backend = _discord_backend(api_server)
    assert backend.connect()
    assert api_server.header("Authorization") == "Bot tok-vault"

    # Simulate a legacy-mode rotation: a newer plaintext token appears
    # in config.json while the vault still holds the old one.
    discord_config.save({"bot_token": "tok-legacy-rotated"})
    backend2 = _discord_backend(api_server)
    assert backend2.connect()
    assert api_server.header("Authorization") == "Bot tok-legacy-rotated"
    # The newer token was migrated (and scrubbed), not discarded.
    assert not discord_config.path.exists()
    backend3 = _discord_backend(api_server)
    assert backend3.connect()
    assert api_server.header("Authorization") == "Bot tok-legacy-rotated"


def test_ntfy_private_token_never_reaches_public_server(
    muse_env: Path, api_server: _DeviceApiServer
) -> None:
    """A self-hosted enrollment is origin-bound: ntfy.sh is not allowed."""
    server_url = api_server.base_url
    ntfy_config.save({"topic": "t1", "server": server_url, "token": _REAL_NTFY_TOKEN})
    backend = NtfyChannelBackend()
    assert backend.connect() and backend._muse

    # Re-point the (non-secret) metadata at the public server: Sentinel
    # refuses before any network contact because only the enrolled host
    # is in the allowlist.
    saved = json.loads(ntfy_config.path.read_text())
    saved["server"] = "https://ntfy.sh"
    ntfy_config.path.write_text(json.dumps(saved))
    backend2 = NtfyChannelBackend()
    assert backend2.connect() and backend2._muse
    before = len(api_server.requests)
    polled = json.loads(backend2.poll_topic())
    assert polled["ok"] is False and "HTTP 403" in polled["error"]
    assert len(api_server.requests) == before
    audit = (muse_auth_dir() / "audit.jsonl").read_text().splitlines()
    last = json.loads(audit[-1])
    assert last["host"] == "ntfy.sh" and last["verdict"] == "deny"


def test_store_rejects_malformed_credential_values(muse_env: Path) -> None:
    """Control characters or stray whitespace never enter the vault."""

    for bad in (" leading-space", "trail ", "new\nline", "tab\tchar", ""):
        with pytest.raises(MuseAuthError, match="invalid credential token value"):
            store_credentials(
                "govee", {"kind": "header", "header": "Govee-API-Key", "token": bad}, []
            )
        with pytest.raises(MuseAuthError, match="invalid credential token value"):
            store_credentials("ntfy", {"kind": "bearer", "token": bad}, [])
    assert not vault_has_credentials("govee")
    assert not vault_has_credentials("ntfy")
    # A scheme-prefixed value with one internal space stays valid.
    store_credentials(
        "discord",
        {"kind": "header", "header": "Authorization", "token": "Bot tok"},
        [],
    )
    assert vault_has_credentials("discord")


def test_redirect_hops_reauthorized_per_generation(
    muse_env: Path, api_server: _DeviceApiServer
) -> None:
    """Redirect hops re-run Sentinel and re-resolve the credential."""
    server_url = api_server.base_url
    store_credentials(
        "ntfy", {"kind": "bearer", "token": _REAL_NTFY_TOKEN}, [], hosts=("127.0.0.1",)
    )
    handle = mint_surrogate("ntfy")
    assert handle is not None
    session = MuseBoundarySession("ntfy")
    headers = {"Authorization": f"Bearer {handle.token}"}

    # A 302 downgrades the granted POST to a GET, which re-authorizes
    # as a read and carries a freshly resolved real token to the hop.
    grant("ntfy", "write", "once")
    resp = session.post(f"{server_url}/t302", headers=headers, data=b"payload")
    assert resp.status_code == 200
    assert [r["method"] for r in api_server.requests[-2:]] == ["POST", "GET"]
    assert api_server.requests[-1]["path"] == "/t-redirect-target"
    assert api_server.header("Authorization") == f"Bearer {_REAL_NTFY_TOKEN}"

    # A 307 keeps the POST: the same-host hop is re-decided as a write,
    # and with the once-grant already consumed it is refused before the
    # body can leave again.
    grant("ntfy", "write", "once")
    resp = session.post(f"{server_url}/t307", headers=headers, data=b"payload")
    assert resp.status_code == 403
    assert "grant ntfy write" in resp.text
    assert api_server.requests[-1]["path"].endswith("/t307")


def test_ntfy_credential_is_port_origin_bound(muse_env: Path, api_server: _DeviceApiServer) -> None:
    """A token enrolled for one port is refused on another port of the host."""
    server_url = api_server.base_url
    ntfy_config.save({"topic": "t1", "server": server_url, "token": _REAL_NTFY_TOKEN})
    backend = NtfyChannelBackend()
    assert backend.connect() and backend._muse

    # Re-point the metadata at the SAME host on a different port: a
    # different server, so the origin-bound credential is refused with
    # no network contact.
    other_port = api_server.server_address[1] + 1
    saved = json.loads(ntfy_config.path.read_text())
    saved["server"] = f"http://127.0.0.1:{other_port}"
    ntfy_config.path.write_text(json.dumps(saved))
    backend2 = NtfyChannelBackend()
    assert backend2.connect() and backend2._muse
    polled = json.loads(backend2.poll_topic())
    assert polled["ok"] is False and "HTTP 403" in polled["error"]

    # The original port still works.
    backend3 = NtfyChannelBackend()
    saved["server"] = server_url
    ntfy_config.path.write_text(json.dumps(saved))
    assert backend3.connect()
    assert json.loads(backend3.poll_topic())["ok"] is True


@pytest.mark.parametrize(
    ("service", "credential", "rotated"),
    [
        (
            "ntfy",
            {"kind": "bearer", "token": _REAL_NTFY_TOKEN},
            {"kind": "bearer", "token": "rotated-token"},
        ),
        (
            "discord",
            {"kind": "header", "header": "Authorization", "token": "Bot tok-old"},
            {"kind": "header", "header": "Authorization", "token": "Bot tok-new"},
        ),
    ],
    ids=["bearer", "header"],
)
def test_rotation_mid_request_aborts_redirect_hop(
    muse_env: Path,
    api_server: _DeviceApiServer,
    service: str,
    credential: dict[str, str],
    rotated: dict[str, str],
) -> None:
    """A credential (bearer or header kind) replaced between hops aborts the request."""
    server_url = api_server.base_url
    store_credentials(service, credential, [], hosts=("127.0.0.1",))
    handle = mint_surrogate(service)
    assert handle is not None
    session = MuseBoundarySession(service)

    def rotate() -> None:
        store_credentials(service, rotated, [], hosts=("127.0.0.1",))

    api_server.rotate_before_redirect = rotate
    grant(service, "write", "session")
    resp = session.post(
        f"{server_url}/t-rotate",
        headers={"Authorization": f"Bearer {handle.token}"},
        data=b"payload",
    )
    # The redirect hop re-resolves the credential pinned to the original
    # generation, sees the rotation, and aborts before contacting the
    # redirect target; neither token reaches the target path.
    assert resp.status_code == 403
    assert "changed mid-request" in resp.text
    assert not [r for r in api_server.requests if r["path"] == "/t-redirect-target"]


def test_authenticate_rejects_malformed_ports(muse_env: Path) -> None:
    """A non-numeric or out-of-range port is refused before any state change."""

    ha_tools = auth_tools(HomeAssistantAgent())
    assert "valid port" in ha_tools["authenticate_homeassistant"](
        "http://localhost:not-a-port", "tok"
    )
    assert not vault_has_credentials("homeassistant")

    ntfy_tools = auth_tools(NtfyAgent())
    assert "valid port" in ntfy_tools["authenticate_ntfy"]("t1", "http://localhost:99999", "tok")
    assert not vault_has_credentials("ntfy")

    # Firecrawl rejects the bad port BEFORE writing any plaintext key or
    # clearing a prior vault entry (no destructive partial migration).

    store_credentials("firecrawl", {"kind": "bearer", "token": "fc-old"}, [])
    fc_tools = auth_tools(FirecrawlAgent())
    assert "valid port" in fc_tools["authenticate_firecrawl"]("fc-new", "http://host:not-a-port")
    assert vault_has_credentials("firecrawl")
    assert not firecrawl_config.path.exists()

    # A malformed api_key value (daemon-rejected) surfaces as a JSON
    # error from the Muse enrollment path.  The refused rotation leaves
    # the prior enrollment as it was (its cloud key, no config file), so
    # the vault credential and the base_url stay paired, and the
    # plaintext key never reaches disk.
    failed = json.loads(fc_tools["authenticate_firecrawl"]("fc\nnew", "https://fc.example"))
    assert failed["ok"] is False and "invalid credential token value" in failed["error"]
    assert vault_has_credentials("firecrawl")
    assert not firecrawl_config.path.exists()


def test_govee_legacy_mode_unchanged(
    isolated_kiss_home: Path, api_server: _DeviceApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With Muse-auth off, Govee sends the real key directly via urllib."""
    assert os.environ.get("KISS_MUSE_AUTH") == "0"  # pinned by tests/conftest.py
    monkeypatch.setattr(govee, "API", f"{api_server.base_url}/router/api/v1")
    monkeypatch.setenv("GOVEE_API_KEY", _REAL_GOVEE_KEY)
    devices = govee.list_devices()
    assert [d["deviceName"] for d in devices] == ["Desk lamp"]
    # Legacy path: the real key travels directly (no surrogate, no vault).
    assert api_server.header("Govee-API-Key") == _REAL_GOVEE_KEY
    assert not (muse_auth_dir() / "vault").exists()
    # The words of a subcommand are read before its device is looked up: a
    # missing or malformed one is a usage error that makes no request.
    listed = len(api_server.requests)
    for words in (
        ["state"],
        ["on"],
        ["off"],
        ["brightness", "desk"],
        ["brightness", "desk", "x"],
        ["color", "desk"],
        ["color", "desk", "notRGB"],
        ["kelvin", "desk", "4k"],
    ):
        with pytest.raises(SystemExit, match=f"usage: govee.py {words[0]} <device>"):
            govee.main(["govee.py", *words])
    assert len(api_server.requests) == listed
    for words, instance, value in (
        (["color", "desk", "#ff8800"], "colorRgb", 0xFF8800),
        (["brightness", "desk", "40"], "brightness", 40),
        (["kelvin", "desk", "4000"], "colorTemperatureK", 4000),
    ):
        govee.main(["govee.py", *words])
        capability = json.loads(api_server.requests[-1]["body"])["payload"]["capability"]
        assert (capability["instance"], capability["value"]) == (instance, value)
    assert len(api_server.requests) == listed + 6  # the device list and one control each
    with use_workspace("work"), pytest.raises(SystemExit, match="one account"):
        govee.list_devices()


def test_fqdn_enrollment_entries_match(muse_env: Path) -> None:
    """A trailing-dot, port-pinned FQDN enrollment host matches the request origin."""

    # A port-pinned FQDN enrollment host validates and canonicalizes.
    assert _invalid_hosts_reason(["localhost.:8123"]) == ""
    store_credentials(
        "homeassistant",
        {"kind": "bearer", "token": _REAL_HA_TOKEN},
        [],
        hosts=("localhost.:8123",),
    )
    daemon = MuseAuthDaemon()
    assert daemon.sentinel.origin_allowed("homeassistant", "http://localhost.:8123/api/states")
    assert daemon.sentinel.origin_allowed("homeassistant", "http://localhost:8123/api/states")


def test_govee_daemon_reply_loss_not_replayed(
    muse_env: Path, api_server: _DeviceApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lost daemon reply after egress is surfaced, not replayed as a write."""

    monkeypatch.setattr(govee, "API", f"{api_server.base_url}/router/api/v1")
    monkeypatch.setattr(govee, "_MUSE_SESSION", None)
    monkeypatch.setenv("GOVEE_API_KEY", _REAL_GOVEE_KEY)
    assert govee.list_devices()
    grant("govee", "write", "session")
    # The endpoint records the control POST then the daemon's reply is
    # lost (drop_after_recording kills the connection): a "daemon
    # transport failure" is NOT provably pre-egress, so it must surface.
    api_server.drop_after_recording = {"/router/api/v1/device/control"}
    before = len(api_server.requests)
    with pytest.raises((SystemExit, MuseAuthError)):
        govee.control(
            {"sku": "H6008", "device": "AA:BB"}, "devices.capabilities.on_off", "powerSwitch", 1
        )
    controls = [r for r in api_server.requests[before:] if r["path"].endswith("/device/control")]
    assert len(controls) == 1


def test_ntfy_wiring_failure_hides_backend_tools(
    muse_env: Path, api_server: _DeviceApiServer
) -> None:
    """A failed Muse wiring hides the backend tools (no tokenless egress)."""

    base_url = api_server.base_url
    ntfy_config.save({"topic": "t1", "server": base_url, "token": "bad\ntoken"})
    agent = NtfyAgent()
    # Wiring is deferred to the first request, which fails closed
    # before anything reaches the server on the direct transport.
    before = len(api_server.requests)
    failed = json.loads(agent._backend.publish_notification("x"))
    assert failed["ok"] is False and "wiring failed" in failed["error"]
    assert len(api_server.requests) == before
    assert agent._backend._muse_error
    # Not authenticated any more: the backend tools (publish/poll) are
    # no longer exposed.
    assert agent._is_authenticated() is False
    tool_names = {t.__name__ for t in agent._get_tools()}
    assert "publish_notification" not in tool_names
    assert "poll_topic" not in tool_names


def test_valid_http_url_rejects_userinfo_and_accepts_ipv4_mapped(muse_env: Path) -> None:
    """URL validation rejects userinfo and accepts IPv4-mapped IPv6 end to end."""

    # Userinfo is refused before any state change: no password reaches
    # config.json and nothing is enrolled.
    assert not valid_http_url("http://alice:secret@127.0.0.1:9")
    tools = auth_tools(HomeAssistantAgent())
    result = tools["authenticate_homeassistant"]("http://alice:secret@127.0.0.1:9", "tok")
    assert "http(s):// URL" in result
    assert not ha_config.path.exists()
    assert not vault_has_credentials("homeassistant")

    # An IPv4-mapped IPv6 literal is valid at BOTH the URL validator and
    # the daemon's enrollment-host parser (no cross-layer mismatch).
    assert valid_http_url("http://[::ffff:127.0.0.1]:8124")
    assert _invalid_hosts_reason(["[::ffff:127.0.0.1]:8124"]) == ""

    # A zone/scoped link-local IPv6 URL is consistent across layers: the
    # validator, the generated enrollment origin, and the daemon parser
    # all accept it, and the request-side origin matches the enrollment.

    # ZoneIDs with RFC-6874 unreserved chars (-, _, ~) are accepted too.
    for scoped in (
        "http://[fe80::1%25eth0]:8123",
        "http://[fe80::1%25eth-0]:8123",
        "http://[fe80::1%25eth_0]:8123",
    ):
        assert valid_http_url(scoped)
        entry = url_origin_entry(scoped)
        assert _invalid_hosts_reason([entry]) == ""
        clear_credentials("homeassistant")
        store_credentials(
            "homeassistant", {"kind": "bearer", "token": _REAL_HA_TOKEN}, [], hosts=(entry,)
        )
        daemon = MuseAuthDaemon()
        assert daemon.sentinel.origin_allowed("homeassistant", f"{scoped}/api/states")

    # Malformed DNS labels (empty label) are rejected at both layers,
    # and a bracketed non-IP is refused as an enrollment host.
    assert not valid_http_url("http://bad..example:8080")
    assert _invalid_hosts_reason(["bad..example:80"]) != ""
    assert _invalid_hosts_reason(["[not-an-ip]:80"]) != ""


def test_firecrawl_is_origin_bound(muse_env: Path) -> None:
    """A self-hosted Firecrawl key is never authorized for the cloud API."""
    from kiss.agents.third_party_agents.firecrawl.firecrawl_sea import _extra_hosts

    # No built-in host: the credential is bound only to its one origin.
    assert builtin_hosts("firecrawl") == ()
    assert _extra_hosts("https://firecrawl.private.example:7443") == (
        "firecrawl.private.example:7443",
    )
    assert _extra_hosts("https://api.firecrawl.dev") == ("api.firecrawl.dev:443",)

    store_credentials(
        "firecrawl",
        {"kind": "bearer", "token": "selfhost-key"},
        [],
        hosts=("firecrawl.private.example:7443",),
    )
    daemon = MuseAuthDaemon()
    assert daemon.sentinel.origin_allowed(
        "firecrawl", "https://firecrawl.private.example:7443/v2/scrape"
    )
    # The self-host key can NOT be spent against the public cloud API.
    assert not daemon.sentinel.origin_allowed("firecrawl", "https://api.firecrawl.dev/v2/scrape")


def test_ntfy_explicit_tokenless_overrides_stale_vault(
    muse_env: Path, api_server: _DeviceApiServer
) -> None:
    """A deliberate tokenless rotation is not revived from the vault."""
    server_url = api_server.base_url
    # Enroll a token, then simulate a legacy-mode tokenless rotation:
    # config.json carries an explicit empty token while the vault still
    # holds the old one.
    ntfy_config.save({"topic": "t1", "server": server_url, "token": _REAL_NTFY_TOKEN})
    assert NtfyChannelBackend().connect()
    assert vault_has_credentials("ntfy")
    ntfy_config.path.write_text(json.dumps({"topic": "t1", "server": server_url, "token": ""}))

    backend = NtfyChannelBackend()
    assert backend.connect()
    # The explicit removal wins: the backend is tokenless/legacy, the
    # stale vault entry is gone, and no revived token is sent.
    assert not backend._muse
    assert not vault_has_credentials("ntfy")
    assert json.loads(backend.poll_topic())["ok"] is True
    assert api_server.header("Authorization") == ""


@pytest.mark.parametrize("policy_host", ["Example.COM.", "Example.COM.:443"])
def test_leading_zero_and_fqdn_port_entries_match(muse_env: Path, policy_host: str) -> None:
    """Leading-zero and FQDN policy entries (port-pinned or not) match the request origin."""

    assert _invalid_hosts_reason(["h:00080"]) == ""
    store_credentials(
        "homeassistant",
        {"kind": "bearer", "token": _REAL_HA_TOKEN},
        [],
        hosts=("127.0.0.1:00080",),
    )
    daemon = MuseAuthDaemon()
    # The leading-zero enrollment entry matches a request whose parsed
    # port is 80.
    assert daemon.sentinel.origin_allowed("homeassistant", "http://127.0.0.1/api/states")

    # An FQDN-spelled policy extra_hosts entry, with or without a pinned
    # port, matches a request host canonicalized the same way, whatever
    # its spelling (was a round-2 regression).
    policy = muse_auth_dir() / "policy.json"
    policy.write_text(json.dumps({"services": {"govee": {"extra_hosts": [policy_host]}}}))
    assert daemon.sentinel.origin_allowed("govee", "https://example.com/x")
    assert daemon.sentinel.origin_allowed("govee", "https://example.com./x")
    assert daemon.sentinel.origin_allowed("govee", "https://example.com.:443/x")


def test_ipv6_origin_helpers(muse_env: Path) -> None:
    """Origin helpers bracket IPv6 literals and validate host:port entries."""

    assert host_port_entry("::1", 8080) == "[::1]:8080"
    assert host_port_entry("127.0.0.1", 80) == "127.0.0.1:80"
    assert url_origin_entry("http://[::1]:8123") == "[::1]:8123"
    assert url_origin_entry("https://[2001:db8::1]") == "[2001:db8::1]:443"
    # An IPv6 literal is a valid hostname/URL, and a malformed port is
    # treated as absent by url_origin_entry (validation happens up front).
    assert valid_hostname("::1") and valid_http_url("http://[::1]:8080")
    assert not valid_http_url("http://[::1]:notaport")
    assert url_origin_entry("http://h:99999") == "h:80"
    # The daemon accepts both bare and port-pinned IPv6 enrollment hosts.
    assert _invalid_hosts_reason(["[::1]:8123"]) == ""
    assert _invalid_hosts_reason(["::1"]) == ""
    assert _invalid_hosts_reason(["[::1]:99999"]) != ""
    # A port-pinned enrollment is honored end-to-end for a loopback
    # IPv6 Home Assistant origin.
    store_credentials(
        "homeassistant",
        {"kind": "bearer", "token": _REAL_HA_TOKEN},
        [],
        hosts=("[::1]:8123",),
    )
    handle = mint_surrogate("homeassistant")
    assert handle is not None

    daemon = MuseAuthDaemon()
    assert daemon.sentinel.origin_allowed("homeassistant", "http://[::1]:8123/api/states")
    assert not daemon.sentinel.origin_allowed("homeassistant", "http://[::1]:9999/api/states")


def test_authenticate_accepts_terminal_dot_host(
    muse_env: Path, api_server: _DeviceApiServer
) -> None:
    """A fully-qualified hostname with a trailing dot is canonicalized."""

    # 127.0.0.1. is the loopback address written fully-qualified; it
    # must be accepted (canonicalized to 127.0.0.1), not rejected.
    port = api_server.server_address[1]
    agent = HomeAssistantAgent()
    tools = auth_tools(agent)
    result = json.loads(tools["authenticate_homeassistant"](f"http://127.0.0.1.:{port}", "ha-fqdn"))
    assert result["ok"] is True
    assert vault_has_credentials("homeassistant")


def test_wiring_failure_leaves_agents_constructible(
    muse_env: Path, api_server: _DeviceApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A daemon-rejected config token fails closed but keeps tools alive."""

    base_url = api_server.base_url
    monkeypatch.setenv("DISCORD_API_BASE", f"{base_url}/api/v10")
    # A token the daemon rejects at enrollment (embedded newline).
    discord_config.save({"bot_token": "bad\ntoken"})
    agent = DiscordAgent()
    # Wiring is deferred to the first request, which reports the
    # daemon's rejection as a tool error and leaves the backend tokenless.
    assert agent._backend._token == ""
    # The cached tool fails closed on the first use and on every retry:
    # nothing ever reaches the server on the direct transport.
    before = len(api_server.requests)
    list_guilds = tools_by_name(agent)["list_guilds"]
    for _ in range(2):
        failed = json.loads(list_guilds())
        assert failed["ok"] is False and "invalid credential token" in failed["error"]
    assert agent._backend._token == "" and not agent._backend._muse
    assert not vault_has_credentials("discord")

    ha_config.save({"base_url": base_url, "token": "bad\ntoken"})
    ha_agent = HomeAssistantAgent()
    assert ha_agent._backend._token == ""
    for _ in range(2):
        ha_failed = json.loads(ha_agent._backend.ha_get_states())
        assert ha_failed["ok"] is False and "invalid credential token" in ha_failed["error"]
    assert ha_agent._backend._token == "" and not vault_has_credentials("homeassistant")

    ntfy_config.save({"topic": "t1", "server": base_url, "token": "bad\ntoken"})
    ntfy_agent_obj = NtfyAgent()
    # The first request runs the deferred wiring, which fails closed;
    # a retry must not slip out tokenless on the direct transport.
    publish = tools_by_name(ntfy_agent_obj)["publish_notification"]
    for _ in range(2):
        assert "wiring failed" in json.loads(publish("x"))["error"]
    assert len(api_server.requests) == before
    assert ntfy_agent_obj._backend._token == ""
    assert not ntfy_agent_obj._backend._muse
    assert "wiring failed" in ntfy_agent_obj._backend._connection_info
    # The check tool is honest about the broken credential rather than
    # reporting the topic as authenticated, and connect() fails closed.
    ntfy_tools = auth_tools(ntfy_agent_obj)
    checked = json.loads(ntfy_tools["check_ntfy_auth"]())
    assert checked["ok"] is False and "wiring failed" in checked["error"]
    assert not NtfyChannelBackend().connect()


def test_authenticate_rejects_malformed_urls(muse_env: Path) -> None:
    """Base URLs without an http(s) scheme or hostname are refused early."""

    ha_tools = auth_tools(HomeAssistantAgent())
    result = ha_tools["authenticate_homeassistant"]("homeassistant.local:8123", "tok")
    assert "http(s):// URL with a hostname" in result
    assert not vault_has_credentials("homeassistant")

    ntfy_tools = auth_tools(NtfyAgent())
    result = ntfy_tools["authenticate_ntfy"]("t1", "ntfy.local:8080", "tok")
    assert "http(s):// URL with a hostname" in result
    assert not vault_has_credentials("ntfy")


def test_govee_boundary_transport_failure_raises(
    muse_env: Path, refusing_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A persistent transport failure surfaces after the single retry."""

    monkeypatch.setattr(govee, "API", f"http://127.0.0.1:{refusing_port}/router/api/v1")
    monkeypatch.setattr(govee, "_MUSE_SESSION", None)
    monkeypatch.setenv("GOVEE_API_KEY", _REAL_GOVEE_KEY)
    with pytest.raises(MuseAuthError, match="network boundary request failed"):
        govee.list_devices()


def test_network_failure_error_is_redacted(muse_env: Path, refusing_port: int) -> None:
    """Transport errors cross the boundary without the real credential."""
    store_credentials(
        "homeassistant",
        {"kind": "bearer", "token": _REAL_HA_TOKEN},
        [],
        hosts=("127.0.0.1",),
    )
    handle = mint_surrogate("homeassistant")
    assert handle is not None
    session = MuseBoundarySession("homeassistant")

    with pytest.raises(MuseAuthError, match="network boundary request failed") as info:
        session.get(
            f"http://127.0.0.1:{refusing_port}/api/states",
            headers={"Authorization": f"Bearer {handle.token}"},
        )
    assert _REAL_HA_TOKEN not in str(info.value)


def test_corrupted_vault_entry_fails_closed(muse_env: Path, api_server: _DeviceApiServer) -> None:
    """A corrupted vault file yields no enrolled hosts: requests are denied."""
    server_url = api_server.base_url
    ntfy_config.save({"topic": "t1", "server": server_url, "token": _REAL_NTFY_TOKEN})
    backend = NtfyChannelBackend()
    assert backend.connect() and backend._muse

    # Corrupt the daemon-side vault entry while its surrogate is live.
    vault_file = muse_auth_dir() / "vault" / "ntfy.json"
    vault_file.write_text("{not json")
    polled = json.loads(backend.poll_topic())
    assert polled["ok"] is False
    assert "HTTP 403" in polled["error"]
    assert not [r for r in api_server.requests if r["path"].startswith("/t1/json")]
    # The Sentinel recorded the denial: the enrolled host list was gone.
    audit = (muse_auth_dir() / "audit.jsonl").read_text().splitlines()
    last = json.loads(audit[-1])
    assert last["verdict"] == "deny" and "allowlist" in last["reason"]


def test_multiple_trailing_dot_hosts_rejected(
    muse_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Hosts with more than one terminal dot are malformed at every layer.

    ``example.com.`` is the fully-qualified spelling of ``example.com``,
    but a second terminal dot is an empty DNS label: canonicalization
    must strip exactly one dot so the malformed spelling cannot collapse
    into a valid name and reach urllib3 (where it fails unparseably).
    """

    assert canonical_host("Example.COM.") == "example.com"
    assert canonical_host("example.com..") == "example.com."
    assert canonical_host_entry("localhost.:8123") == "localhost:8123"
    assert valid_hostname("localhost.") and valid_hostname("127.0.0.1.")
    for bad in ("localhost..", "example.com..", "127.0.0.1.."):
        assert not valid_hostname(bad)
        assert not valid_http_url(f"http://{bad}:8123")
    assert _invalid_hosts_reason(["localhost..:8123"]) != ""

    # The CLI import refuses the malformed URL outright: nothing is
    # stored and the plaintext config is left for the user to fix.
    ha_config.path.parent.mkdir(parents=True, exist_ok=True)
    ha_config.path.write_text(
        json.dumps({"base_url": "http://localhost..:8123", "token": _REAL_HA_TOKEN})
    )
    assert muse_cli.main(["import", "homeassistant"]) == 1
    assert "not a valid http(s):// URL" in capsys.readouterr().err
    assert not vault_has_credentials("homeassistant")
    assert json.loads(ha_config.path.read_text())["token"] == _REAL_HA_TOKEN


def test_cli_import_url_requirements(muse_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Null/absent URLs default only where a default exists; falsy junk fails.

    A null/absent server for the optional ntfy URL selects the public
    ntfy.sh default (and must enroll its origin, or the migrated token
    is unusable); Home Assistant's base_url is required; non-string
    falsy JSON values (false, 0, []) are malformed configs, not "use
    the default".
    """

    # ntfy with a null server: import succeeds and enrolls ntfy.sh:443,
    # the same origin the connector loader defaults to.
    assert muse_cli._import_hosts("ntfy", {}) == (("ntfy.sh:443",), ())
    assert muse_cli._import_hosts("ntfy", {"server": None}) == (("ntfy.sh:443",), ())
    ntfy_config.path.parent.mkdir(parents=True, exist_ok=True)
    ntfy_config.path.write_text(
        json.dumps({"topic": "t1", "server": None, "token": _REAL_NTFY_TOKEN})
    )
    assert muse_cli.main(["import", "ntfy"]) == 0
    assert vault_has_credentials("ntfy")
    daemon = MuseAuthDaemon()
    assert daemon.sentinel.origin_allowed("ntfy", "https://ntfy.sh/t1/json")
    # The scrubbed config (null server dropped) still wires in Muse
    # mode against the defaulted server.
    backend = NtfyChannelBackend()
    assert backend.connect() and backend._muse
    assert backend._server == "https://ntfy.sh"
    clear_credentials("ntfy")

    # Home Assistant requires base_url: null and absent are rejected
    # before any credential state changes.
    for cfg in ({"base_url": None, "token": _REAL_HA_TOKEN}, {"token": _REAL_HA_TOKEN}):
        ha_config.path.parent.mkdir(parents=True, exist_ok=True)
        ha_config.path.write_text(json.dumps(cfg))
        assert muse_cli.main(["import", "homeassistant"]) == 1
        assert "required" in capsys.readouterr().err
        assert not vault_has_credentials("homeassistant")
        assert json.loads(ha_config.path.read_text())["token"] == _REAL_HA_TOKEN

    # Non-string falsy values are rejected, not silently defaulted.
    falsy: Any
    for falsy in (False, 0, []):
        firecrawl_config.path.parent.mkdir(parents=True, exist_ok=True)
        firecrawl_config.path.write_text(json.dumps({"api_key": "fc-secret", "base_url": falsy}))
        assert muse_cli.main(["import", "firecrawl"]) == 1
        assert "not a valid http(s):// URL" in capsys.readouterr().err
        assert not vault_has_credentials("firecrawl")
        assert json.loads(firecrawl_config.path.read_text())["api_key"] == "fc-secret"


def test_connect_rejects_malformed_legacy_urls(muse_env: Path) -> None:
    """Muse-mode auto-migration validates the base URL before any change.

    A malformed legacy URL must not enroll the credential into a host
    scope Sentinel can never match, and must not scrub the plaintext
    copy: the backend fails closed with an actionable message instead.
    """

    ha_config.path.parent.mkdir(parents=True, exist_ok=True)
    ha_config.path.write_text(
        json.dumps({"base_url": "http://localhost..:8123", "token": _REAL_HA_TOKEN})
    )
    ha_backend = HomeAssistantChannelBackend()
    assert not ha_backend.connect()
    assert "not a valid http(s):// URL" in ha_backend._connection_info
    assert not vault_has_credentials("homeassistant")
    assert json.loads(ha_config.path.read_text())["token"] == _REAL_HA_TOKEN

    firecrawl_config.path.parent.mkdir(parents=True, exist_ok=True)
    firecrawl_config.path.write_text(
        json.dumps({"api_key": "fc-secret", "base_url": "http://bad..example"})
    )
    fc_backend = FirecrawlChannelBackend()
    assert not fc_backend.connect()
    assert "not a valid http(s):// URL" in fc_backend._connection_info
    assert not vault_has_credentials("firecrawl")
    assert json.loads(firecrawl_config.path.read_text())["api_key"] == "fc-secret"

    ntfy_config.path.parent.mkdir(parents=True, exist_ok=True)
    ntfy_config.path.write_text(
        json.dumps({"topic": "t1", "server": "http://bad..example:8080", "token": _REAL_NTFY_TOKEN})
    )
    ntfy_backend = NtfyChannelBackend()
    assert not ntfy_backend.connect()
    assert "not a valid http(s):// URL" in ntfy_backend._muse_error
    assert not vault_has_credentials("ntfy")
    assert json.loads(ntfy_config.path.read_text())["token"] == _REAL_NTFY_TOKEN

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for Meta-Muse-style connector authentication.

SEA style: a REAL Muse-auth daemon subprocess and a REAL local HTTP
server (stdlib ``ThreadedHTTPServer``) emulating Drive-shaped and
GitHub REST APIs — no mocks, patches, or fakes.  The emulated
API asserts that every request arriving at the "network" carries the
REAL bearer token (proving the boundary swap), while the agent-side
clients only ever hold ``muse-sgt.*`` surrogates.

The daemon runs in a subprocess, so coverage of ``daemon.py``,
``vault.py``, and ``sentinel.py`` is captured via coverage's
subprocess support (``COVERAGE_PROCESS_START`` + the repo's
``a1_coverage.pth``).  Across a full run's many short-lived daemons the
combined report can undercount a few branches that individual tests
demonstrably execute (their assertions only pass if the code ran); run
a single test with ``--cov`` to see the per-test truth.

Branch-coverage notes (unreachable without test doubles, so documented
instead of mocked):

* ``vault.resolve_token``'s Google refresh branch contacts
  ``oauth2.googleapis.com``; exercising it needs Google's real token
  endpoint.  The unrefreshable-credential error branch IS covered.
* ``vault``'s defensive ``KeyError`` raises are guarded by the daemon
  (it validates enrollment/surrogate binding before calling them), so
  they cannot fire end-to-end.
* ``daemon._peer_uid`` mismatch requires a second OS user; the
  ``daemon`` foreground CLI command and ``client.ensure_daemon``'s 15s
  startup-failure branch require a blocking/broken environment.
* ``_common.recv_frame``'s 64 MiB overflow branch: triggering it
  end-to-end means shipping a ~48 MiB response body (the documented
  Muse-mode response-size cap) through the daemon, which is too slow
  for the suite.
"""

from __future__ import annotations

import errno
import functools
import gzip
import inspect
import json
import os
import queue
import shlex
import socket
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import requests

from kiss.agents.third_party_agents.github.github_sea import GitHubChannelBackend
from kiss.agents.third_party_agents.muse_auth import __main__ as muse_cli
from kiss.agents.third_party_agents.muse_auth import bounded_http
from kiss.agents.third_party_agents.muse_auth import client as muse_client
from kiss.agents.third_party_agents.muse_auth._common import (
    MAX_FRAME_BYTES,
    action_class,
    builtin_hosts,
    listener_alive,
    muse_auth_dir,
    muse_auth_enabled,
    recv_frame,
    socket_path,
)
from kiss.agents.third_party_agents.muse_auth.client import (
    MuseAuthError,
    MuseBoundarySession,
    SurrogateCredentials,
    bearer_surrogate,
    mint_surrogate,
    store_credentials,
    vault_has_credentials,
)
from kiss.agents.third_party_agents.muse_auth.daemon import MuseAuthDaemon
from kiss.agents.third_party_agents.muse_auth.sentinel import Decision, Sentinel
from kiss.agents.third_party_agents.muse_auth.vault import CredentialVault
from kiss.core import user_context
from kiss.tests.agents.third_party_agents.muse_test_utils import (
    MuseApiHandler,
    _daemon_pid,
    bearer_of,
    loopback_policy,
    set_policy,
    teardown_muse_env,
    wait_until,
)
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingServer,
    recording_server,
    serve_recording,
)
from kiss.tests.conftest import posix_only, source_pinned_env, thread_start_can_be_starved
from kiss.tests.server.pause import Pause, logged, on_thread

_REAL_DRIVE_TOKEN = "real-secret-token-drive"
_REAL_GITHUB_TOKEN = "ghp_real_secret_token"


def _google_info(token: str) -> dict[str, str]:
    """Build a valid, non-expired Google authorized-user info dict.

    Args:
        token: The access token the emulated API expects.

    Returns:
        Info dict accepted by ``Credentials.from_authorized_user_info``.
    """
    return {
        "token": token,
        "refresh_token": "refresh-1",
        "client_id": "client-1",
        "client_secret": "secret-1",
        # Real token.json files (creds.to_json()) always carry expiry;
        # without it google-auth assumes the token is already expired.
        "expiry": "2099-12-31T23:59:59Z",
    }


class _ApiHandler(MuseApiHandler):
    """Emulated REST API recording every request's method/path/headers."""

    def _serve(self) -> None:
        self.record_full_request()
        self._json(200, {"ok": True, "path": self.path})

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _serve  # noqa: N815


@pytest.fixture()
def api_server() -> Iterator[RecordingServer]:
    """Run the emulated REST API on a loopback port."""
    yield from serve_recording(_ApiHandler)


MUSE_POLICY = loopback_policy("google_drive", "gmail", "github")


class _DriveClient:
    """Minimal Drive-shaped client spending a Muse surrogate at the boundary.

    Mints a ``google_drive`` surrogate and sends every request through
    :class:`MuseBoundarySession`, returning ``{"ok": ..., ...}`` dicts
    the way the channel backends do.
    """

    def __init__(self, base_url: str) -> None:
        handle = mint_surrogate("google_drive")
        assert isinstance(handle, SurrogateCredentials)
        self.token = handle.token
        self.base_url = base_url + "/drive/v3"
        self.session = MuseBoundarySession("google_drive")

    def _call(self, method: str, payload: dict[str, str] | None = None) -> dict[str, Any]:
        """Send one request to ``/files``; errors become ``ok: false``."""
        try:
            resp = self.session.request(
                method,
                self.base_url + "/files",
                json=payload,
                timeout=10,
                headers={"Authorization": f"Bearer {self.token}"},
            )
        except MuseAuthError as e:
            return {"ok": False, "error": str(e)}
        if resp.status_code >= 400:
            return {"ok": False, "error": resp.text}
        return {"ok": True, "data": resp.json()}

    def search(self) -> dict[str, Any]:
        """List files (a read)."""
        return self._call("GET")

    def create_folder(self, name: str) -> dict[str, Any]:
        """Create a folder (a write)."""
        return self._call("POST", {"name": name, "mimeType": "application/vnd.google-apps.folder"})


def test_surrogate_swap_read_allowed(muse_env: Path, api_server: RecordingServer) -> None:
    """Reads run without approval and the API sees only the real token."""
    store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
    base_url = api_server.base_url
    backend = _DriveClient(base_url)
    assert backend.token.startswith("muse-sgt.google_drive.")
    assert _REAL_DRIVE_TOKEN not in backend.token

    result = backend.search()
    assert result["ok"] is True
    assert api_server.requests, "the emulated API saw no traffic"
    seen = api_server.requests[-1]
    assert bearer_of(seen) == f"Bearer {_REAL_DRIVE_TOKEN}"
    # The surrogate never crossed the network boundary.
    assert all("muse-sgt." not in bearer_of(r) for r in api_server.requests)
    # No plaintext token.json exists anywhere under KISS_HOME's agent dirs.
    legacy = muse_env / "third_party_agents" / "google_drive" / "token.json"
    assert not legacy.exists()


def test_write_needs_grant_once_consumed(muse_env: Path, api_server: RecordingServer) -> None:
    """Writes ask for approval; a once grant allows exactly one write."""
    store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
    base_url = api_server.base_url
    backend = _DriveClient(base_url)

    denied = backend.create_folder("blocked")
    assert denied["ok"] is False
    assert "muse_auth grant google_drive write" in json.dumps(denied)
    assert not any(r["method"] == "POST" for r in api_server.requests)

    # The command the denial names is one the user can run as it is.
    reason = json.loads((muse_auth_dir() / "audit.jsonl").read_text().splitlines()[-1])["reason"]
    command = shlex.split(reason.split("Ask the user to run: ", 1)[1])
    assert command[:5] == ["uv", "run", "python", "-m", muse_cli.__package__]
    assert muse_cli.main(command[5:]) == 0
    # A write already out of time is not sent, and leaves the once grant to the next one.
    late = muse_client._op(
        {
            "op": "http_request",
            "service": "google_drive",
            "method": "POST",
            "url": backend.base_url + "/files",
            "headers": {"Authorization": f"Bearer {backend.token}"},
            "timeout": 30.0,
            "deadline": time.monotonic() - 1.0,
        }
    )
    assert late["ok"] is False and "out of time" in late["error"]
    assert not any(r["method"] == "POST" for r in api_server.requests)
    allowed = backend.create_folder("allowed")
    assert allowed["ok"] is True
    assert any(r["method"] == "POST" for r in api_server.requests)

    denied_again = backend.create_folder("blocked-again")
    assert denied_again["ok"] is False

    muse_client.grant("google_drive", "write", "perpetual")
    assert backend.create_folder("ok1")["ok"] is True
    assert backend.create_folder("ok2")["ok"] is True

    assert muse_client.revoke("google_drive", "write") >= 1
    assert backend.create_folder("blocked-3")["ok"] is False


def test_ttl_and_session_grants(muse_env: Path, api_server: RecordingServer) -> None:
    """TTL grants expire; session grants die with the daemon."""
    store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
    base_url = api_server.base_url
    backend = _DriveClient(base_url)

    # Allow side: a generous TTL that cannot expire between grant and use
    # (a tiny TTL here can lapse across the two IPC round trips under load).
    muse_client.grant("google_drive", "write", "ttl", ttl=30.0)
    assert backend.create_folder("in-ttl")["ok"] is True
    assert muse_client.revoke("google_drive", "write") >= 1
    # Expiry side: sleeping PAST the deadline is deterministic.
    muse_client.grant("google_drive", "write", "ttl", ttl=0.2)
    time.sleep(0.4)
    assert backend.create_folder("post-ttl")["ok"] is False

    muse_client.grant("google_drive", "write", "session")
    assert backend.create_folder("in-session")["ok"] is True
    teardown_muse_env()
    # New daemon: the session grant is gone and the old surrogate is stale.
    backend2 = _DriveClient(base_url)
    assert backend2.create_folder("new-session")["ok"] is False


def test_host_acl_blocks_unlisted_host(muse_env: Path, api_server: RecordingServer) -> None:
    """A Drive surrogate cannot be spent against a non-Drive host."""
    store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
    port = api_server.server_address[1]
    # "localhost" resolves to the same server but is not in the allowlist.
    backend = _DriveClient(f"http://localhost:{port}")
    result = backend.search()
    assert result["ok"] is False
    assert "allowlist" in json.dumps(result)
    assert not api_server.requests


def test_stale_surrogate_raises(muse_env: Path, api_server: RecordingServer) -> None:
    """A surrogate from a dead daemon is rejected, not silently honored."""
    store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
    handle = mint_surrogate("google_drive")
    assert handle is not None
    teardown_muse_env()
    session = MuseBoundarySession("google_drive")
    port = api_server.server_address[1]
    with pytest.raises(MuseAuthError, match="stale"):
        session.get(
            f"http://127.0.0.1:{port}/drive/v3/files",
            headers={"Authorization": f"Bearer {handle.token}"},
        )


def test_missing_surrogate_and_service_mismatch(
    muse_env: Path, api_server: RecordingServer
) -> None:
    """Requests without a surrogate, or claiming the wrong service, fail."""
    store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
    port = api_server.server_address[1]
    url = f"http://127.0.0.1:{port}/drive/v3/files"
    session = MuseBoundarySession("google_drive")
    with pytest.raises(MuseAuthError, match="no surrogate"):
        session.get(url, headers={"Authorization": "Bearer not-a-surrogate"})
    handle = mint_surrogate("google_drive")
    assert handle is not None
    mismatched = MuseBoundarySession("gmail")
    with pytest.raises(MuseAuthError, match="bound to"):
        mismatched.get(url, headers={"Authorization": f"Bearer {handle.token}"})


def test_github_bearer_service(muse_env: Path, api_server: RecordingServer) -> None:
    """A bearer-token connector auto-enrolls and swaps at the boundary."""
    config_dir = muse_env / "third_party_agents" / "github"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "config.json").write_text(json.dumps({"token": _REAL_GITHUB_TOKEN}))
    backend = GitHubChannelBackend()
    backend._base_url = api_server.base_url
    assert backend.connect()
    assert backend._token.startswith("muse-sgt.github.")
    assert vault_has_credentials("github")

    result = json.loads(backend.gh_get_me())
    assert result["ok"] is True
    assert bearer_of(api_server.requests[-1]) == f"Bearer {_REAL_GITHUB_TOKEN}"

    # connect() scrubbed the token-only legacy config automatically;
    # the vault alone still connects.
    assert not (config_dir / "config.json").exists()
    backend2 = GitHubChannelBackend()
    backend2._base_url = backend._base_url
    assert backend2.connect()

    # Without vault or config there is nothing to connect with.
    muse_client.clear_credentials("github")
    backend3 = GitHubChannelBackend()
    assert not backend3.connect()
    assert "No GitHub credential" in backend3._connection_info
    assert bearer_surrogate("github", "") == ""


def test_audit_log_and_no_secrets(muse_env: Path, api_server: RecordingServer) -> None:
    """Every decision is audited and the audit never leaks tokens."""
    store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
    backend = _DriveClient(api_server.base_url)
    backend.search()
    backend.create_folder("denied")
    audit = (muse_auth_dir() / "audit.jsonl").read_text()
    records = [json.loads(line) for line in audit.splitlines()]
    verdicts = {r["verdict"] for r in records}
    assert "allow" in verdicts
    assert "ask" in verdicts
    assert _REAL_DRIVE_TOKEN not in audit
    assert all(r["service"] == "google_drive" for r in records)


def test_unrefreshable_vault_credential_errors(muse_env: Path, api_server: RecordingServer) -> None:
    """A vault credential without token or refresh_token fails clearly."""
    store_credentials(
        "google_drive", {"refresh_token": "", "client_id": "c", "client_secret": "s"}, []
    )
    backend = _DriveClient(api_server.base_url)
    result = backend.search()
    assert result["ok"] is False
    assert "credential resolution failed" in result["error"]


def test_cli_status_grant_import_audit(muse_env: Path, capsys: pytest.CaptureFixture) -> None:
    """The muse_auth CLI covers status/import/grant/revoke/clear/audit/stop."""
    # Bearer import from a notion config.json (token key stays put).
    notion_dir = muse_env / "third_party_agents" / "notion"
    notion_dir.mkdir(parents=True, exist_ok=True)
    (notion_dir / "config.json").write_text(json.dumps({"token": "ntn_real"}))
    assert muse_cli.main(["import", "notion"]) == 0
    assert vault_has_credentials("notion")

    capsys.readouterr()  # drain earlier import output
    assert muse_cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert '"notion"' in out

    assert muse_cli.main(["grant", "notion", "write", "--scope", "perpetual"]) == 0
    assert muse_cli.main(["revoke", "notion", "write"]) == 0
    assert muse_cli.main(["audit", "--tail", "5"]) == 0
    # --tail counts records from the end: 1 is the last one, 0 none (it
    # printed them all), and a negative count is refused.
    with open(muse_auth_dir() / "audit.jsonl", "a", encoding="utf-8") as log:
        log.write('{"n": 1}\n{"n": 2}\n')
    capsys.readouterr()
    assert muse_cli.main(["audit", "--tail", "1"]) == 0
    assert capsys.readouterr().out == '{"n": 2}\n'
    assert muse_cli.main(["audit", "--tail", "0"]) == 0
    assert capsys.readouterr().out == ""
    # A count larger than any log shows every record (it raised OverflowError).
    assert muse_cli.main(["audit", "--tail", str(2**63)]) == 0
    assert capsys.readouterr().out.endswith('{"n": 1}\n{"n": 2}\n')
    with pytest.raises(SystemExit):
        muse_cli.main(["audit", "--tail", "-1"])
    assert muse_cli.main(["clear", "notion"]) == 0
    assert not vault_has_credentials("notion")
    # A guest has no daemon to stop: the owner's keeps running and the
    # CLI says so.  The owner's stop returns once the socket is gone.
    guest = user_context.UserContext("g@example.com", muse_env / "g", muse_env / "g")
    with user_context.use(guest):
        assert muse_cli.main(["stop"]) == 1
    assert socket_path().exists()
    assert muse_cli.main(["stop"]) == 0
    assert not socket_path().exists()

    # Import failures: Google services (no importer: they sign in through
    # their own tools), missing files / keys.
    assert muse_cli.main(["import", "google_docs"]) == 1
    assert muse_cli.main(["import", "github"]) == 1
    github_dir = muse_env / "third_party_agents" / "github"
    github_dir.mkdir(parents=True, exist_ok=True)
    (github_dir / "config.json").write_text(json.dumps({"other": "x"}))
    assert muse_cli.main(["import", "github"]) == 1
    assert muse_cli.main(["import", "unknown_service"]) == 1


def test_action_class_ignores_method_case() -> None:
    """GET/HEAD/OPTIONS in any case classify as read; every other method as write."""
    assert [action_class(m) for m in ("get", "Head", "OPTIONS")] == ["read"] * 3
    assert [action_class(m) for m in ("Post", "put", "DELETE", "patch")] == ["write"] * 4


def test_muse_auth_enabled_by_default(
    isolated_kiss_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Muse-auth defaults on where the daemon can run, unless explicitly off.

    The platform default is ``platform_supports_muse_daemon()``: True on
    Linux (``SO_PEERCRED`` exists), False on Windows and macOS, so both
    branches are exercised for real by running the suite on each OS.
    """
    from kiss.agents.third_party_agents.muse_auth._common import platform_supports_muse_daemon

    default_on = platform_supports_muse_daemon()
    assert default_on == hasattr(socket, "SO_PEERCRED")

    # Unset (the production default when nobody exports the var).
    monkeypatch.delenv("KISS_MUSE_AUTH", raising=False)
    assert muse_auth_enabled() == default_on

    # Empty and unrecognized values keep the platform default.
    for value in ("", "definitely"):
        monkeypatch.setenv("KISS_MUSE_AUTH", value)
        assert muse_auth_enabled() == default_on, value

    # Explicit truthy strings force Muse-auth on everywhere.
    for value in ("1", "true", " YES ", "on"):
        monkeypatch.setenv("KISS_MUSE_AUTH", value)
        assert muse_auth_enabled(), value

    # Only the explicit falsy strings restore legacy mode.
    for value in ("0", "false", "no", " OFF ", "No"):
        monkeypatch.setenv("KISS_MUSE_AUTH", value)
        assert not muse_auth_enabled(), value


def test_export_cli_recovers_vault_credential(
    muse_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`export` prints the vault credential so legacy configs can be rebuilt."""
    assert muse_cli.main(["export", "../evil"]) == 1
    assert muse_cli.main(["export", "google_drive"]) == 1
    store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
    capsys.readouterr()
    assert muse_cli.main(["export", "google_drive"]) == 0
    assert json.loads(capsys.readouterr().out)["token"] == _REAL_DRIVE_TOKEN


def test_bearer_connect_scrubs_plaintext_config(muse_env: Path) -> None:
    """notion/brave connects move the token to the vault and scrub the config."""
    from kiss.agents.third_party_agents.brave.brave_sea import BraveSearchChannelBackend
    from kiss.agents.third_party_agents.brave.brave_sea import _config as brave_config
    from kiss.agents.third_party_agents.notion.notion_sea import NotionChannelBackend
    from kiss.agents.third_party_agents.notion.notion_sea import _config as notion_config

    notion_config.save({"token": "ntn_scrub_me", "workspace_hint": "acme"})
    backend = NotionChannelBackend()
    assert backend.connect()
    assert backend._token.startswith("muse-sgt.notion.")
    assert vault_has_credentials("notion")
    # Non-secret metadata survives the scrub; the token does not.
    assert notion_config.load_metadata() == {"workspace_hint": "acme"}

    brave_config.save({"api_key": "brave_scrub_me"})
    brave = BraveSearchChannelBackend()
    assert brave.connect()
    assert vault_has_credentials("brave_search")
    # A key-only config is deleted outright.
    assert not brave_config.path.exists()


def _storing_notion(frame_locals: dict[str, Any]) -> bool:
    """Match the ``store_credentials`` call that enrolls the ``notion`` credential."""
    return frame_locals.get("service") == "notion"


def test_notion_rotation_is_one_enrollment(muse_env: Path) -> None:
    """A Notion token rotation never leaves the agent without a credential.

    The rotation saved the token to the config, cleared the vault and
    connected: a token the vault refused lost the working one, and a
    backend connecting meanwhile scrubbed the config the rotation was
    about to enroll from.
    """
    from kiss.agents.third_party_agents.notion.notion_sea import NotionAgent, NotionChannelBackend
    from kiss.agents.third_party_agents.notion.notion_sea import _config as notion_config
    from kiss.tests.agents.third_party_agents.muse_test_utils import auth_tools

    agent = NotionAgent()
    authenticate = auth_tools(agent)["authenticate_notion"]
    assert json.loads(authenticate("ntn_first"))["ok"] is True
    assert json.loads(authenticate("ntn\nrefused"))["ok"] is False
    assert vault_has_credentials("notion") and not notion_config.path.exists()

    other = NotionChannelBackend()
    rotation = threading.Thread(target=authenticate, args=("ntn_second",), daemon=True)
    connecting = threading.Thread(target=other.connect, daemon=True)
    with Pause(store_credentials.__code__, _storing_notion) as pause:
        rotation.start()
        assert pause.paused.wait(10.0)
        connecting.start()
        connecting.join(0.5)
        assert connecting.is_alive()  # it waits for the rotation's one write
        pause.release()
        rotation.join(10.0)
        connecting.join(10.0)
    assert not rotation.is_alive() and not connecting.is_alive()
    assert vault_has_credentials("notion") and other._muse and agent._backend._muse


def test_notion_failed_clear_keeps_the_wired_backend(muse_env: Path) -> None:
    """A Notion sign-out that cannot reach the vault leaves the backend sending its surrogate.

    With a file where the daemon's folder belongs no daemon can be
    started; the sign-in stays, so the backend must keep its token.
    A clear that succeeds retires the backend: its next request wires
    afresh and finds no credential.
    """
    from kiss.agents.third_party_agents.notion.notion_sea import NotionAgent
    from kiss.tests.agents.third_party_agents.muse_test_utils import auth_tools

    agent = NotionAgent()
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_notion"]("ntn_kept"))["ok"] is True
    surrogate = agent._backend._token
    assert surrogate.startswith("muse-sgt.notion.")
    teardown_muse_env()
    folder = muse_auth_dir()
    held = folder.rename(folder.with_name("muse_auth.held"))
    folder.write_text("")
    try:
        with pytest.raises(OSError):
            tools["clear_notion_auth"]()
    finally:
        folder.unlink()
        held.rename(folder)
    assert agent._backend._token == surrogate and agent._backend._muse
    assert "cleared" in tools["clear_notion_auth"]()
    assert agent._backend._token == "" and not agent._backend._muse
    assert "No Notion credential" in json.loads(agent._backend.notion_list_users())["error"]


def _innermost_frame_is(thread: threading.Thread, name: str) -> bool:
    """Whether *thread* runs (or blocks in a C call made by) a function called *name*."""
    frame = sys._current_frames().get(thread.ident or -1)
    return frame is not None and frame.f_code.co_name == name


def test_notion_clear_and_sign_in_of_one_agent_end_consistent(
    isolated_kiss_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clear and a sign-in of the same agent run whole, one after the other.

    The test holds the backend's wiring lock while both start: a clear
    that removed the config before taking it would blank the token of
    the sign-in that lands meanwhile, leaving a stored config the agent
    does not use.
    """
    from kiss.agents.third_party_agents.notion.notion_sea import NotionAgent, _config
    from kiss.tests.agents.third_party_agents.muse_test_utils import auth_tools

    monkeypatch.setenv("KISS_MUSE_AUTH", "0")
    agent = NotionAgent()
    tools = auth_tools(agent)
    assert json.loads(tools["authenticate_notion"]("ntn_old"))["ok"] is True
    with agent._backend._wire_lock:
        clearing = threading.Thread(target=tools["clear_notion_auth"], daemon=True)
        clearing.start()
        # Its own frame innermost: the clear waits on the lock (a clear that
        # removed the config first gets there only after the removal).
        innermost = functools.partial(_innermost_frame_is, clearing, "clear_notion_auth")
        assert wait_until(innermost, timeout=10.0)
        signing_in = threading.Thread(
            target=tools["authenticate_notion"], args=("ntn_new",), daemon=True
        )
        signing_in.start()
        innermost = functools.partial(_innermost_frame_is, signing_in, "authenticate_notion")
        assert wait_until(innermost, timeout=10.0)
    clearing.join(10.0)
    signing_in.join(10.0)
    assert not clearing.is_alive() and not signing_in.is_alive()
    assert (_config.load() or {}).get("token", "") == agent._backend._token


def test_channel_main_loads_api_keys_env_first(
    isolated_kiss_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KISS_MUSE_AUTH=0 in the canonical key store reaches channel CLIs.

    A direct CLI invocation does not inherit the kiss-web daemon's
    environment, so ``channel_main`` must import the canonical
    ``$KISS_HOME/api_keys.env`` before any connector code can check
    ``muse_auth_enabled()`` or migrate credentials.
    """
    from kiss.agents.third_party_agents._channel_agent_utils import channel_main
    from kiss.agents.third_party_agents.notion.notion_sea import NotionAgent

    monkeypatch.delenv("KISS_MUSE_AUTH", raising=False)
    isolated_kiss_home.mkdir(parents=True, exist_ok=True)
    (isolated_kiss_home / "api_keys.env").write_text("export KISS_MUSE_AUTH=0\n")
    monkeypatch.setattr(sys, "argv", ["kiss-notion"])
    with pytest.raises(SystemExit):
        channel_main(NotionAgent, "kiss-notion")
    assert os.environ.get("KISS_MUSE_AUTH") == "0"
    assert not muse_auth_enabled()


def test_govee_cli_loads_api_keys_env_first(
    isolated_kiss_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The standalone Govee CLI honors KISS_MUSE_AUTH=0 from api_keys.env."""
    from kiss.agents.third_party_agents import govee

    monkeypatch.delenv("KISS_MUSE_AUTH", raising=False)
    isolated_kiss_home.mkdir(parents=True, exist_ok=True)
    (isolated_kiss_home / "api_keys.env").write_text("export KISS_MUSE_AUTH=0\n")
    govee.main(["govee.py"])  # usage path: no network, no daemon
    capsys.readouterr()
    assert os.environ.get("KISS_MUSE_AUTH") == "0"
    assert not muse_auth_enabled()

    # A read-only $KISS_HOME (load_api_keys cannot create its lock
    # file) still honors the canonical opt-out via the lock-free
    # fallback import, which also refreshes the in-memory config so
    # model keys from the store are not silently blanked.
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root ignores directory modes, so the read-only home cannot be simulated")
    from kiss.core import config as core_config

    monkeypatch.setenv("KISS_MUSE_AUTH", "1")  # forced on, so the file must switch it off
    # setenv first: a delenv of an absent variable records no undo, and
    # govee.main sets it below, so it would leak into later tests.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setattr(core_config.DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "")
    assert muse_auth_enabled()
    (isolated_kiss_home / "api_keys.env").write_text(
        "export KISS_MUSE_AUTH=0\nexport ANTHROPIC_API_KEY=ro-model-key\n"
    )
    isolated_kiss_home.chmod(0o500)
    try:
        govee.main(["govee.py"])
    finally:
        isolated_kiss_home.chmod(0o700)
    capsys.readouterr()
    assert os.environ.get("KISS_MUSE_AUTH") == "0"
    assert not muse_auth_enabled()
    assert os.environ.get("ANTHROPIC_API_KEY") == "ro-model-key"
    assert core_config.DEFAULT_CONFIG.ANTHROPIC_API_KEY == "ro-model-key"


def test_cli_entrypoints_survive_missing_fcntl(isolated_kiss_home: Path) -> None:
    """The govee CLI keeps working where fcntl is unavailable (Windows).

    Every file lock goes through ``kiss.core.file_lock``, which falls
    back from ``fcntl`` to ``msvcrt`` (or to a no-op), so the
    canonical-env import in the CLI entry points must not die with
    ModuleNotFoundError before argument parsing.  Emulated by halting
    the ``fcntl`` import in a fresh interpreter (the standard
    platform-equivalence probe).
    """
    import subprocess

    code = (
        "import sys\n"
        "sys.modules['fcntl'] = None\n"
        "from kiss.agents.third_party_agents import govee\n"
        "govee.main(['govee.py'])\n"
        "print('govee-usage-ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=source_pinned_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "govee-usage-ok" in result.stdout


def test_boundary_hardening(muse_env: Path, api_server: RecordingServer) -> None:
    """Traversal names, userinfo URLs, plaintext hosts, and bad TTLs fail."""
    with pytest.raises(MuseAuthError, match="invalid service name"):
        store_credentials("../evil", {"kind": "bearer", "token": "x"}, [])
    store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
    handle = mint_surrogate("google_drive")
    assert handle is not None
    session = MuseBoundarySession("google_drive")
    port = api_server.server_address[1]
    auth = {"Authorization": f"Bearer {handle.token}"}

    # Userinfo in the URL is refused even for an allowlisted host.
    # (Driven via _boundary_call so the raw URI reaches the daemon; the
    # requests-style session would fold userinfo into a Basic header.)
    reply = muse_client._boundary_call(
        "google_drive", "GET", f"http://user:pw@127.0.0.1:{port}/drive/v3/files", auth, b"", 10
    )
    assert reply["ok"] is False and reply["denied"]
    assert "userinfo" in reply["error"]

    # Plaintext HTTP to a non-loopback allowlisted host is refused.
    resp = session.get("http://www.googleapis.com/drive/v3/files", headers=auth)
    assert resp.status_code == 403
    assert "non-HTTPS" in resp.text
    assert not api_server.requests

    # Non-finite TTL grants are rejected.
    with pytest.raises(MuseAuthError, match="finite"):
        muse_client.grant("google_drive", "write", "ttl", ttl=float("nan"))
    with pytest.raises(MuseAuthError, match="finite"):
        muse_client.grant("google_drive", "write", "ttl", ttl=float("inf"))

    # Duplicate case-variant Authorization headers cannot smuggle a
    # value past the swap: exactly one real header reaches the API.
    reply = muse_client._boundary_call(
        "google_drive",
        "GET",
        f"http://127.0.0.1:{port}/drive/v3/files",
        {"Authorization": f"Bearer {handle.token}", "authorization": "Bearer evil"},
        b"",
        10,
    )
    assert reply["ok"] is True and reply["status"] == 200
    assert bearer_of(api_server.requests[-1]) == f"Bearer {_REAL_DRIVE_TOKEN}"

    # Reconstructed responses stream their body via iter_content.
    resp = session.get(f"http://127.0.0.1:{port}/drive/v3/files", headers=auth)
    assert b"".join(resp.iter_content(5)) == resp.content


def test_github_read_only_survives_token_migration(
    muse_env: Path, api_server: RecordingServer
) -> None:
    """read_only from config.json is honored after the token moves to the vault."""
    config_dir = muse_env / "third_party_agents" / "github"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.json"
    config_path.write_text(json.dumps({"token": _REAL_GITHUB_TOKEN, "read_only": "true"}))
    backend = GitHubChannelBackend()
    assert backend.connect()
    assert backend._read_only is True
    # connect() finished the migration itself: the token key is scrubbed
    # from the config, read_only is kept.
    assert json.loads(config_path.read_text()) == {"read_only": "true"}
    backend2 = GitHubChannelBackend()
    assert backend2.connect()
    assert backend2._read_only is True
    assert backend2._token.startswith("muse-sgt.github.")


def _run_recording(run: Callable[[], Any], outcome: dict[str, Any]) -> None:
    """Thread target: call *run*; record ``ok`` or the exception it died with."""
    try:
        run()
        outcome["ok"] = True
    except BaseException as exc:  # noqa: BLE001 (surfaced on the test thread)
        outcome["exc"] = exc


def test_reachable_edge_paths(muse_env: Path, api_server: RecordingServer) -> None:
    """Exercise reachable daemon/client/sentinel/vault edge branches.

    Covers the requests-style verb wrappers, unknown ops, malformed
    URLs, stale-service surrogate minting, empty revokes, clearing an
    absent service, and loopback classification — all against the real
    daemon and emulated API (no doubles).
    """
    from kiss.agents.third_party_agents.muse_auth import _common
    from kiss.agents.third_party_agents.muse_auth import client as mc
    from kiss.agents.third_party_agents.muse_auth.daemon import MuseAuthDaemon

    store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
    port = api_server.server_address[1]
    base = f"http://127.0.0.1:{port}/drive/v3"
    handle = mint_surrogate("google_drive")
    assert handle is not None
    auth = {"Authorization": f"Bearer {handle.token}"}
    session = MuseBoundarySession("google_drive")

    # Verb wrappers all reach the boundary; writes need a grant.
    assert session.get(f"{base}/files", headers=auth).status_code == 200
    muse_client.grant("google_drive", "write", "perpetual")
    for verb in (session.post, session.put, session.patch, session.delete):
        assert verb(f"{base}/files", headers=auth, json={"x": 1}).status_code == 200

    # Unknown op is surfaced as an error.
    with pytest.raises(MuseAuthError, match="unknown op"):
        mc._checked({"op": "does-not-exist"})
    # A URL the daemon cannot prepare (no scheme) hits its malformed
    # branch — driven via _boundary_call so the raw URI reaches the daemon.
    reply = mc._boundary_call("google_drive", "GET", "not-a-valid-url", auth, b"", 10)
    assert reply["ok"] is False and "malformed request URL" in reply["error"]

    # Minting for an unenrolled service returns None (daemon error path).
    assert mint_surrogate("google_docs") is None

    # Clearing an absent service and empty revokes are no-ops.
    muse_client.clear_credentials("google_sheets")
    assert muse_client.revoke("google_docs") == 0
    assert muse_client.revoke("google_docs", "write") == 0

    # Loopback classification helper.
    assert _common.is_loopback_host("localhost") is True
    assert _common.is_loopback_host("127.0.0.1") is True
    assert _common.is_loopback_host("www.googleapis.com") is False

    # A second daemon instance detects the running one and returns
    # (a thread that died of an exception is "not alive" too, so the
    # outcome is recorded).
    outcome: dict[str, Any] = {}
    second = threading.Thread(
        target=_run_recording, args=(MuseAuthDaemon().run, outcome), daemon=True
    )
    second.start()
    second.join(timeout=30)
    assert not second.is_alive(), "a second daemon did not detect the running one"
    assert outcome == {"ok": True}, f"the second daemon died: {outcome.get('exc')!r}"

    # CLI audit before any records.
    assert muse_cli.main(["audit"]) == 0

    # An unknown grant scope reaching the daemon is reported, not crashed.
    reply = mc._op({"op": "grant", "service": "google_drive", "action": "write", "scope": "bogus"})
    assert reply["ok"] is False
    assert "unknown grant scope" in reply["error"]


def test_policy_deny_and_malformed_policy(muse_env: Path, api_server: RecordingServer) -> None:
    """An explicit deny rule blocks reads; a malformed policy falls back safely."""
    store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
    base_url = api_server.base_url
    backend = _DriveClient(base_url)

    # Deny reads for google_drive (policy is re-read on every decision).
    policy_file = muse_auth_dir() / "policy.json"
    policy_file.write_text(
        json.dumps(
            {
                "defaults": {"read": "allow", "write": "ask"},
                "services": {"google_drive": {"read": "deny", "extra_hosts": ["127.0.0.1"]}},
            }
        )
    )
    denied = backend.search()
    assert denied["ok"] is False
    assert "policy denies" in json.dumps(denied)
    assert not api_server.requests

    # A malformed policy is ignored (fall back to allow-read defaults),
    # but the built-in host allowlist still applies, so 127.0.0.1 needs
    # to be re-added via a valid policy to reach the emulated server.
    policy_file.write_text("{ not valid json")
    result = backend.search()
    # Default read=allow, but 127.0.0.1 is no longer allowlisted.
    assert result["ok"] is False
    assert "allowlist" in json.dumps(result)


def _decide_write(sentinel: Sentinel, out: list[Decision]) -> None:
    """Decide one Drive write to the loopback API into *out*."""
    out.append(sentinel.decide("google_drive", "POST", "http://127.0.0.1:1/drive/v3/files"))


def _held_decision(sentinel: Sentinel, code: Any, meanwhile: Callable[[], object]) -> str:
    """Decide a write held at the entry of *code* while *meanwhile* runs; return the verdict."""
    out: list[Decision] = []
    worker = threading.Thread(target=_decide_write, args=(sentinel, out), daemon=True)
    with Pause(code, functools.partial(on_thread, worker)) as pause:
        worker.start()
        assert pause.paused.wait(10.0)
        meanwhile()
    worker.join(10.0)
    return out[0].verdict


def test_sentinel_decides_on_one_snapshot_and_keeps_unreadable_grants(muse_env: Path) -> None:
    """A decision reads one policy and the grants as they are when read; bad grants stay.

    A policy saved during a decision gave it the old policy's hosts and the
    new one's rule; a TTL was told against the time before the grants lock
    was waited for; and an unreadable grants file read as none, so the next
    grant overwrote every approval in it.
    """
    vault = CredentialVault()
    sentinel = Sentinel(vault.enrolled_hosts, vault.enrolled_insecure_hosts)
    policy_file = muse_auth_dir() / "policy.json"
    loopback = json.dumps({"services": {"google_drive": {"extra_hosts": ["127.0.0.1"]}}})
    policy_file.write_text(loopback)
    allow_writes_elsewhere = functools.partial(
        policy_file.write_text, json.dumps({"services": {"google_drive": {"write": "allow"}}})
    )
    assert _held_decision(sentinel, builtin_hosts.__code__, allow_writes_elsewhere) == "ask"

    policy_file.write_text(loopback)
    sentinel.add_grant("google_drive", "write", "ttl", ttl=1.0)
    lapse = functools.partial(time.sleep, 1.2)
    assert _held_decision(sentinel, Sentinel._load_grants.__code__, lapse) == "ask"
    grants_file = muse_auth_dir() / "grants.json"
    assert json.loads(grants_file.read_text()) == {"grants": []}  # the lapsed grant is purged

    sentinel.add_grant("google_drive", "write", "perpetual")
    for damaged in (grants_file.read_text()[:-3], '{"grants": [{"id": "g1"}]}', "null"):
        grants_file.write_text(damaged)
        for change in (
            functools.partial(sentinel.add_grant, "google_drive", "read", "once"),
            functools.partial(sentinel.revoke_grants, "google_drive"),
        ):
            with pytest.raises(ValueError, match="grants"):
                change()
        out: list[Decision] = []
        _decide_write(sentinel, out)
        assert out[0].verdict == "ask" and grants_file.read_text() == damaged


def test_caller_headers_preserved_at_boundary(muse_env: Path, api_server: RecordingServer) -> None:
    """Non-Authorization request headers survive the surrogate swap."""
    store_credentials("notion", {"kind": "bearer", "token": "ntn_real_secret"}, [])
    handle = mint_surrogate("notion")
    assert handle is not None
    # Notion's allowlist is api.notion.com; add the loopback host so the
    # emulated server is reachable for this test.
    set_policy("notion", read="allow", extra_hosts=["127.0.0.1"])
    session = MuseBoundarySession("notion")
    port = api_server.server_address[1]
    resp = session.get(
        f"http://127.0.0.1:{port}/v1/search",
        headers={
            "Authorization": f"Bearer {handle.token}",
            "Notion-Version": "2022-06-28",
            "Content-Type": "application/json",
        },
    )
    assert resp.status_code == 200
    seen = api_server.requests[-1]
    assert bearer_of(seen) == "Bearer ntn_real_secret"
    # Case-insensitive: the daemon re-serialises the header names.
    headers = {k.lower(): v for k, v in seen["headers"].items()}
    assert headers["notion-version"] == "2022-06-28"
    assert headers["content-type"] == "application/json"


class _RedirectHandler(MuseApiHandler):
    """Emulated API that 302-redirects /start to a final location."""

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        """Serve a redirect or a final body, recording the request."""
        self.record_full_request()
        if self.path == "/start":
            self.redirect(302, self.server.redirect_to)
            return
        self._json(200, {"ok": True, "final": True})


class _RedirectServer(RecordingServer):
    """Redirect-capable emulated server recording requests."""

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        self.redirect_to = "/final"


def test_boundary_follows_same_host_redirect_with_token(muse_env: Path) -> None:
    """A same-host redirect is followed and still carries the real token."""
    with recording_server(_RedirectHandler, _RedirectServer) as server:
        store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
        handle = mint_surrogate("google_drive")
        assert handle is not None
        session = MuseBoundarySession("google_drive")
        port = server.server_address[1]
        resp = session.get(
            f"http://127.0.0.1:{port}/start",
            headers={"Authorization": f"Bearer {handle.token}"},
        )
        assert resp.status_code == 200
        assert json.loads(resp.content)["final"] is True
        # Both hops saw the real token (same allowlisted host).
        assert [r["path"] for r in server.requests] == ["/start", "/final"]
        assert all(bearer_of(r) == f"Bearer {_REAL_DRIVE_TOKEN}" for r in server.requests)


def test_boundary_strips_token_on_cross_host_redirect(muse_env: Path) -> None:
    """A cross-host redirect is followed WITHOUT leaking the real token."""
    with (
        recording_server(_RedirectHandler, _RedirectServer) as downstream,
        recording_server(_RedirectHandler, _RedirectServer) as upstream,
    ):
        upstream.redirect_to = f"http://localhost:{downstream.server_address[1]}/final"
        store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
        handle = mint_surrogate("google_drive")
        assert handle is not None
        session = MuseBoundarySession("google_drive")
        port = upstream.server_address[1]
        resp = session.get(
            f"http://127.0.0.1:{port}/start",
            headers={"Authorization": f"Bearer {handle.token}"},
        )
        assert resp.status_code == 200
        # The upstream (allowlisted) host saw the real token; the
        # cross-host (localhost, not allowlisted) target did NOT.
        assert bearer_of(upstream.requests[0]) == f"Bearer {_REAL_DRIVE_TOKEN}"
        assert bearer_of(downstream.requests[-1]) == ""


class _SlowRedirectHandler(MuseApiHandler):
    """Emulated API whose every hop takes 0.4s and redirects to the next one."""

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        """Record the hop, wait, then redirect ``/hop/<n>`` to ``/hop/<n+1>`` (five times)."""
        self.record_full_request()
        time.sleep(0.4)
        hop = int(self.path.rsplit("/", 1)[1])
        if hop < 5:
            self.redirect(307, f"/hop/{hop + 1}")
            return
        self._json(200, {"ok": True})


def test_boundary_redirect_chain_shares_one_timeout(muse_env: Path) -> None:
    """The request's timeout bounds the whole redirect chain, not each hop.

    Each of the six 0.4s hops fits a 1s timeout on its own: followed with
    a fresh timeout per hop the chain ran for 2.4s, and its last hops
    started after the caller's deadline had passed.
    """
    with recording_server(_SlowRedirectHandler) as server:
        store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
        handle = mint_surrogate("google_drive")
        assert handle is not None
        session = MuseBoundarySession("google_drive")
        started = time.monotonic()
        with pytest.raises(MuseAuthError, match="network boundary request failed"):
            session.get(
                f"http://127.0.0.1:{server.server_address[1]}/hop/0",
                headers={"Authorization": f"Bearer {handle.token}"},
                timeout=1.0,
            )
        assert time.monotonic() - started < 2.0
        # Hops start at 0s, 0.4s and 0.8s; none starts after the deadline.
        assert len(server.requests) <= 3

        # A request whose caller's time was up before a worker took it is not sent:
        # the daemon started the timeout anew when it took the request.
        asked = len(server.requests)
        reply = muse_client._op(
            {
                "op": "http_request",
                "service": "google_drive",
                "method": "GET",
                "url": f"http://127.0.0.1:{server.server_address[1]}/hop/5",
                "headers": {"Authorization": f"Bearer {handle.token}"},
                "timeout": 30.0,
                "deadline": time.monotonic() - 0.1,
            }
        )
        assert reply["ok"] is False and "network boundary request failed" in reply["error"]
        assert len(server.requests) == asked


class _TrickleHandler(MuseApiHandler):
    """Emulated API whose ten-byte answer comes a byte every 0.3s, or (``/stall``) stops coming.

    Three more paths send for nine seconds or more what the daemon reads
    without looking at its clock in between: ``/slow-head`` a header, ``/slow-redirect``
    the body of a redirect, ``/slow-gzip`` an encoded body.
    """

    # Seconds from a ``/stall`` or ``/slow-...`` request to the daemon hanging up on it.
    hung_up_after: queue.SimpleQueue[float] = queue.SimpleQueue()

    def _trickle(self, data: bytes, started: float) -> None:
        """Send *data* a byte every 0.3s until the daemon hangs up; time the hang-up."""
        self.connection.settimeout(0.3)
        for at in range(len(data)):
            try:
                if not self.connection.recv(1):  # the daemon closed its end
                    break
            except TimeoutError:  # it still waits
                pass
            except OSError:
                break
            try:
                self.wfile.write(data[at : at + 1])
                self.wfile.flush()
            except OSError:
                break
        self.hung_up_after.put(time.monotonic() - started)

    def _stall(self) -> None:
        """Send the first byte after 2.5s and nothing more; time the daemon's hang-up."""
        started = time.monotonic()
        time.sleep(2.5)
        self.wfile.write(b"x")
        self.wfile.flush()
        self.connection.settimeout(20.0)
        try:
            self.connection.recv(1)  # returns once the daemon closes its end
        except OSError:
            pass
        self.hung_up_after.put(time.monotonic() - started)

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        """Record the request and send the body over three seconds, or stall."""
        self.record_full_request()
        started = time.monotonic()
        if self.path == "/slow-head":
            self.wfile.write(b"HTTP/1.1 200 OK\r\nX-Slow: ")
            self._trickle(b"x" * 30, started)
            return
        if self.path == "/slow-redirect":
            self.send_response(302)
            self.send_header("Location", "/slow")
            self.send_header("Content-Length", "30")
            self.end_headers()
            self._trickle(b"x" * 30, started)
            return
        if self.path == "/slow-gzip":
            # Stored, not deflated: the first byte of the body comes after the
            # ten of the gzip header and the five of the block's.
            packed = gzip.compress(b"x" * 15, compresslevel=0)
            self.send_response(200)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(packed)))
            self.end_headers()
            self._trickle(packed, started)
            return
        self.send_response(200)
        self.send_header("Content-Length", "10")
        self.end_headers()
        if self.path == "/stall":
            self._stall()
            return
        for _ in range(10):
            time.sleep(0.3)
            try:
                self.wfile.write(b"x")
                self.wfile.flush()
            except OSError:  # the daemon has hung up
                return


def test_boundary_answer_is_read_within_the_timeout(muse_env: Path) -> None:
    """An answer that arrives a little at a time does not outlast the request's timeout.

    The timeout bounded each read of the answer, and every byte of this
    one comes in time: the 1s request was served for the 3s the body
    took, its worker kept all the while.  An answer that stops coming
    after its first byte got a whole timeout more from that byte on.
    """
    with recording_server(_TrickleHandler) as server:
        store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
        handle = mint_surrogate("google_drive")
        assert handle is not None
        session = MuseBoundarySession("google_drive")
        url = f"http://127.0.0.1:{server.server_address[1]}/slow"
        headers = {"Authorization": f"Bearer {handle.token}"}
        with pytest.raises(MuseAuthError, match="network boundary request failed"):
            session.get(url, headers=headers, timeout=1.0)
        # With time for it the same answer is read whole.
        assert session.get(url, headers=headers, timeout=30.0).content == b"x" * 10
        # The first byte comes 2.5s into a 3s request and the rest never: the daemon hangs
        # up when the 3s are over, not a whole timeout after that byte (5.5s).
        with pytest.raises(MuseAuthError, match="network boundary request failed"):
            session.get(url.replace("/slow", "/stall"), headers=headers, timeout=3.0)
        assert _TrickleHandler.hung_up_after.get(timeout=10.0) < 4.5
        # Nor does what the daemon reads without a look at its clock outlast the request:
        # a head that trickles, the body of a redirect, the start of an encoded body.
        # Each kept the worker of its 1s request until it had come, or had ended.
        for slow in ("/slow-head", "/slow-redirect", "/slow-gzip"):
            started = time.monotonic()
            with pytest.raises(MuseAuthError, match="network boundary request failed"):
                session.get(url.replace("/slow", slow), headers=headers, timeout=1.0)
            assert time.monotonic() - started < 3.0, slow
            assert _TrickleHandler.hung_up_after.get(timeout=15.0) < 2.5, slow


@functools.cache
def _huge_gzip() -> bytes:
    """Return a gzip body that decodes to a whole frame's worth of bytes."""
    return gzip.compress(bytes(MAX_FRAME_BYTES), compresslevel=1)


class _HugeGzipHandler(MuseApiHandler):
    """Emulated API whose small gzip answer decodes to more than a reply frame can carry."""

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        """Record the request and send the packed answer."""
        self.record_full_request()
        packed = _huge_gzip()
        self.send_response(200)
        self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(packed)))
        self.end_headers()
        self.wfile.write(packed)


def test_boundary_refuses_an_answer_too_large_for_its_reply(muse_env: Path) -> None:
    """An answer larger than a reply frame can carry is refused by the daemon, in so many words.

    The daemon decoded all of it, encoded it and sent a frame the client
    then refused to read: a transport failure, after the daemon had held
    several times the answer's size.
    """
    with recording_server(_HugeGzipHandler) as server:
        store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
        handle = mint_surrogate("google_drive")
        assert handle is not None
        with pytest.raises(MuseAuthError, match="larger than the .* bytes a reply can carry"):
            MuseBoundarySession("google_drive").get(
                f"http://127.0.0.1:{server.server_address[1]}/huge",
                headers={"Authorization": f"Bearer {handle.token}"},
                timeout=30.0,
            )


_STALLED_HOST = "lookup-that-stalls.invalid"


def _is_the_stalled_lookup(frame_locals: dict[str, Any]) -> bool:
    """Match the resolver's lookup of :data:`_STALLED_HOST` (not the numeric-address check)."""
    return frame_locals["host"] == _STALLED_HOST and not frame_locals["flags"]


def _get_within(url: str, seconds: float) -> None:
    """GET *url* with a session that has *seconds* for it in all."""
    with bounded_http.session_within(seconds) as session:
        session.get(url, timeout=30.0)


def test_session_within_ends_a_stalled_name_lookup_at_its_deadline() -> None:
    """A name lookup that hangs ends with the session's time, not with the resolver's.

    The connection was urllib3's own, whose ``getaddrinfo`` takes no
    timeout: the request waited for as long as the resolver did.
    """
    started = time.monotonic()
    with Pause(socket.getaddrinfo.__code__, _is_the_stalled_lookup) as lookup:
        with ThreadPoolExecutor(1) as pool:
            try:
                request = pool.submit(_get_within, f"http://{_STALLED_HOST}/", 0.3)
                assert lookup.paused.wait(10.0)
                with pytest.raises(requests.Timeout):
                    request.result(5.0)
                assert time.monotonic() - started < 3.0
            finally:
                lookup.release()


def _any_call(_frame_locals: dict[str, Any]) -> bool:
    """Match every call: a *matching* of :class:`Pause`."""
    return True


def test_boundary_request_out_of_time_at_the_gate_is_not_sent(muse_env: Path) -> None:
    """A request whose time ran out before its head could be written is not sent.

    The time was checked when the hop started, before the connection was
    set up and the vault's lock taken: a head written after those reached
    the API though the caller had given up, and may have tried again.
    """
    teardown_muse_env()  # the daemon of this test runs here, where its thread can be held
    daemon = MuseAuthDaemon()
    runner = threading.Thread(target=daemon.run, daemon=True)
    runner.start()
    try:
        assert wait_until(functools.partial(listener_alive, socket_path()), timeout=10.0)
        with recording_server(_SlowRedirectHandler) as server:
            store_credentials("google_drive", _google_info(_REAL_DRIVE_TOKEN), [])
            handle = mint_surrogate("google_drive")
            assert handle is not None
            session = MuseBoundarySession("google_drive")
            gate = inspect.unwrap(MuseAuthDaemon._generation_gate).__code__
            with ThreadPoolExecutor(1) as pool, Pause(gate, _any_call) as pause:
                request = pool.submit(
                    session.get,
                    f"http://127.0.0.1:{server.server_address[1]}/hop/5",
                    headers={"Authorization": f"Bearer {handle.token}"},
                    timeout=0.5,
                )
                assert pause.paused.wait(10.0)
                time.sleep(0.6)
                pause.release()
                with pytest.raises(MuseAuthError, match="network boundary request failed"):
                    request.result(10.0)
            assert server.requests == []
    finally:
        daemon._stop.set()
        runner.join(10.0)


def _read_set_after(reads: list[dict[str, Any]], start: float) -> bool:
    """Whether a logged ``recv_frame`` call got a deadline set after *start*."""
    return any((r["deadline"] or 0.0) > start + 120.0 for r in reads)


def _connect_when_listening(path: Path, timeout: float) -> socket.socket:
    """Return a client socket connected to *path* once its listener accepts."""
    deadline = time.monotonic() + timeout
    while True:
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.settimeout(30.0)
        try:
            client.connect(str(path))
            return client
        except (FileNotFoundError, ConnectionRefusedError):
            client.close()
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)


def _reread_within_deadline(reads: list[dict[str, Any]], sent: float) -> bool:
    """Whether a logged read waits less than its deadline left at *sent*: a read after it."""
    return any(r["deadline"] and r["sock"].gettimeout() < r["deadline"] - sent for r in reads)


def test_daemon_reads_a_frame_against_one_deadline(muse_env: Path) -> None:
    """A frame that comes in pieces has 120s in all, not 120s again for each piece.

    The daemon left every read to the connection's timeout, which a
    sender trickling its frame restarted with each piece: it could keep
    a worker, and one of the 64 slots, for as long as it liked.
    """
    teardown_muse_env()  # the daemon of this test runs here, where its reads can be watched
    daemon = MuseAuthDaemon()
    runner = threading.Thread(target=daemon.run, daemon=True)
    runner.start()
    reads: list[dict[str, Any]] = []
    try:
        # The client is the only connection: a readiness probe's worker could
        # be the one whose read is logged after the client connects.
        connected = time.monotonic()
        with (
            Pause(recv_frame.__code__, functools.partial(logged, reads)),
            _connect_when_listening(socket_path(), timeout=10.0) as client,
        ):
            assert wait_until(functools.partial(_read_set_after, reads, connected), timeout=30.0)
            sent = time.monotonic()
            client.sendall(b'{"op": ')
            # The read of the rest has only what was left of the deadline then.
            assert wait_until(functools.partial(_reread_within_deadline, reads, sent))
            client.sendall(b'"status"}\n')
            assert recv_frame(client)["ok"] is True
    finally:
        daemon._stop.set()
        runner.join(10.0)


@pytest.mark.skipif(
    not thread_start_can_be_starved(), reason="Thread.start cannot be starved on this host"
)
def test_daemon_serves_on_when_it_has_no_thread_for_a_connection(muse_env: Path) -> None:
    """A connection the daemon cannot start a worker for is turned away; the daemon serves on.

    The failed thread start ended the serve loop, and the daemon that
    every connector of the home shares exited with it.
    """
    import resource  # POSIX only, like the daemon

    muse_client.ensure_daemon()
    pid = _daemon_pid()
    assert pid is not None
    try:  # another process's limit: prlimit is Linux-only and may be denied
        limits = resource.prlimit(pid, resource.RLIMIT_NPROC)
        resource.prlimit(pid, resource.RLIMIT_NPROC, (0, limits[1]))  # no new thread
    except AttributeError as exc:
        pytest.skip(f"no prlimit on this host: {exc!r}")
    except OSError as exc:
        # Unsupported or denied is the host; ESRCH (a daemon gone) is a failure.
        if not isinstance(exc, PermissionError) and exc.errno not in (
            errno.ENOSYS,
            errno.EOPNOTSUPP,
        ):
            raise
        pytest.skip(f"cannot lower the daemon's RLIMIT_NPROC: {exc!r}")
    try:
        assert muse_client._raw_op({"op": "status"}, timeout=5.0) is None
    finally:
        resource.prlimit(pid, resource.RLIMIT_NPROC, limits)
    reply = muse_client._raw_op({"op": "status"}, timeout=5.0)
    assert reply is not None and reply["ok"] is True
    assert _daemon_pid() == pid


_LEGACY_GITHUB_TOKEN = "ghp_legacy_token_from_config"


def _storing_legacy_token(frame_locals: dict[str, Any]) -> bool:
    """Match the ``store_credentials`` call that carries the legacy token."""
    creds = frame_locals.get("creds")
    return isinstance(creds, dict) and creds.get("token") == _LEGACY_GITHUB_TOKEN


def test_legacy_token_migration_keeps_an_enrollment_made_meanwhile(
    muse_env: Path, api_server: RecordingServer
) -> None:
    """A legacy token is enrolled only if the vault is still empty when it is stored.

    ``bearer_surrogate`` looks for an enrollment and then stores the
    legacy token: an enrollment that landed between the two was replaced
    by the older legacy copy.
    """
    migrator = threading.Thread(
        target=bearer_surrogate, args=("github", _LEGACY_GITHUB_TOKEN), daemon=True
    )
    with Pause(store_credentials.__code__, _storing_legacy_token) as pause:
        migrator.start()
        assert pause.paused.wait(10.0)
        store_credentials("github", {"kind": "bearer", "token": _REAL_GITHUB_TOKEN}, [])
        pause.release()
        migrator.join(10.0)
    assert not migrator.is_alive()
    surrogate = bearer_surrogate("github", _LEGACY_GITHUB_TOKEN)
    MuseBoundarySession("github").get(
        api_server.base_url + "/user", headers={"Authorization": f"Bearer {surrogate}"}
    )
    assert bearer_of(api_server.requests[-1]) == f"Bearer {_REAL_GITHUB_TOKEN}"


@posix_only("the daemon socket is an AF_UNIX socket")
def test_socket_path_of_a_home_with_multibyte_names_can_be_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The socket path limit is in bytes: a home of few characters but many bytes moves to /tmp.

    The length was counted in characters, so the path under such a home
    passed the check and the daemon's ``bind`` failed with "AF_UNIX path
    too long".
    """
    with tempfile.TemporaryDirectory(dir="/tmp") as root:
        monkeypatch.setenv("KISS_HOME", os.path.join(root, "é" * 36))
        natural = muse_auth_dir() / "authd.sock"
        assert len(str(natural)) <= 90 < 108 <= len(os.fsencode(natural))
        path = socket_path()
        assert path.parent == Path("/tmp")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(str(path))
        path.unlink()

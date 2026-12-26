# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the OpenAI-compatible API channel agent — no mocks.

Every HTTP test starts the REAL embedded server on an ephemeral port and
speaks real HTTP with ``requests``.  ``KISS_HOME`` is pointed at a fresh
temp dir per test (and ``KISS_SORCAR_LOCAL`` is cleared), so config state
never touches the user's real ``~/.kiss`` and ``kiss.server.sorcar.run``
deterministically fails fast (no daemon endpoint file under the fresh
``KISS_HOME``) — exercising the honest 502 no-daemon path.
"""

from __future__ import annotations

import functools
import json
import signal
import socket
import stat
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import requests

from kiss.agents.sorcar.channel_workspace import use_workspace
from kiss.agents.third_party_agents import auth_status
from kiss.agents.third_party_agents._channel_agent_utils import (
    config_lock_path,
    write_private_file,
)
from kiss.agents.third_party_agents.oai.oai_sea import (
    _MAX_BODY_BYTES,
    OpenAICompatAgent,
    OpenAICompatChannelBackend,
    _chat_map_path,
    _config,
    _conversation_key,
    _lookup_chat_id,
    _store_chat_id,
    _stored_sign_in,
    _system_prompt_text,
)
from kiss.tests.agents.third_party_agents.muse_test_utils import auth_tools, held_at_config_lock
from kiss.tests.agents.third_party_agents.recording_http import raw_post, trickle
from kiss.tests.conftest import source_pinned_env

_API_KEY = "test-secret-key"


@pytest.fixture()
def isolated_home(isolated_kiss_home: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Per-test ``KISS_HOME`` isolation with no daemon endpoint configured."""
    monkeypatch.delenv("KISS_SORCAR_LOCAL", raising=False)
    return isolated_kiss_home


@pytest.fixture()
def api_server(isolated_home: Path) -> Iterator[tuple[str, OpenAICompatChannelBackend]]:
    """Authenticate on an ephemeral port and start the real API server."""
    agent = OpenAICompatAgent()
    result = auth_tools(agent)["authenticate_openai_compat"](_API_KEY, port="0")
    assert json.loads(result)["ok"] is True
    backend = OpenAICompatChannelBackend()
    assert backend.connect() is True
    assert backend._server is not None
    port = backend._server.server_address[1]
    try:
        yield f"http://127.0.0.1:{port}", backend
    finally:
        backend.disconnect()


def test_authenticate_persists_config_and_clear(isolated_home: Path) -> None:
    """authenticate persists config with 0600 mode; clear removes it.

    The fresh-agent auth-trio contract is pinned for every channel by
    test_base_channel_agent.py; only the name and the unconfigured
    check wording are channel-specific.
    """
    agent = OpenAICompatAgent()
    assert agent.name == "OpenAI-compatible API Agent"
    tools = auth_tools(agent)
    assert "Not configured" in tools["check_openai_compat_auth"]()
    result = tools["authenticate_openai_compat"](
        _API_KEY, port="18099", bind_host="127.0.0.1", model_name="some-model"
    )
    assert json.loads(result)["ok"] is True

    cfg_path = isolated_home / "third_party_agents" / "openai_compat" / "config.json"
    assert cfg_path.exists()
    if sys.platform != "win32":
        assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg == {
        "api_key": _API_KEY,
        "port": "18099",
        "bind_host": "127.0.0.1",
        "model_name": "some-model",
    }

    check = json.loads(tools["check_openai_compat_auth"]())
    assert check["ok"] is True
    assert check["port"] == 18099
    assert check["model_name"] == "some-model"

    assert agent._is_authenticated() is True
    tool_names = [fn.__name__ for fn in agent._get_tools()]
    assert "openai_compat_status" in tool_names

    assert "cleared" in tools["clear_openai_compat_auth"]()
    assert not cfg_path.exists()
    assert agent._is_authenticated() is False


def test_authenticate_rejects_bad_input(isolated_home: Path) -> None:
    """Empty api_key and invalid ports are rejected without persisting."""
    tools = auth_tools(OpenAICompatAgent())
    assert tools["authenticate_openai_compat"]("") == "api_key cannot be empty."
    assert "Invalid port" in tools["authenticate_openai_compat"](_API_KEY, port="abc")
    assert "Invalid port" in tools["authenticate_openai_compat"](_API_KEY, port="70000")
    assert not (isolated_home / "third_party_agents" / "openai_compat" / "config.json").exists()


def test_models_endpoint_requires_no_auth(
    api_server: tuple[str, OpenAICompatChannelBackend],
) -> None:
    """GET /v1/models returns the model list without a bearer token."""
    url, _ = api_server
    resp = requests.get(f"{url}/v1/models", timeout=10)
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "list"
    assert data["data"] == [{"id": "kiss-sorcar", "object": "model", "owned_by": "kiss"}]


def test_unknown_paths_return_404(
    api_server: tuple[str, OpenAICompatChannelBackend],
) -> None:
    """Unknown GET and POST paths return OpenAI-style 404 errors."""
    url, _ = api_server
    for resp in (
        requests.get(f"{url}/v1/nope", timeout=10),
        requests.post(f"{url}/v1/nope", json={}, timeout=10),
    ):
        assert resp.status_code == 404
        assert resp.json()["error"]["type"] == "invalid_request_error"


def test_chat_completions_requires_bearer_token(
    api_server: tuple[str, OpenAICompatChannelBackend],
) -> None:
    """POST without or with a wrong bearer token returns 401."""
    url, _ = api_server
    body = {"messages": [{"role": "user", "content": "hi"}]}
    no_auth = requests.post(f"{url}/v1/chat/completions", json=body, timeout=10)
    assert no_auth.status_code == 401
    assert no_auth.json()["error"]["type"] == "invalid_request_error"

    wrong = requests.post(
        f"{url}/v1/chat/completions",
        json=body,
        headers={"Authorization": "Bearer wrong-key"},
        timeout=10,
    )
    assert wrong.status_code == 401
    assert "error" in wrong.json()


def test_malformed_json_returns_400(
    api_server: tuple[str, OpenAICompatChannelBackend],
) -> None:
    """A non-JSON body, a number past Python's digit limit or deep nesting returns 400."""
    url, _ = api_server
    for body in (b"{not json", b"1" * 5000, b"[" * 100_000):
        resp = requests.post(
            f"{url}/v1/chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {_API_KEY}"},
            timeout=10,
        )
        assert resp.status_code == 400, body[:10]
        assert resp.json()["error"]["type"] == "invalid_request_error"


def test_missing_or_empty_messages_returns_400(
    api_server: tuple[str, OpenAICompatChannelBackend],
) -> None:
    """Missing, empty, user-less, or blank-user messages return 400."""
    url, _ = api_server
    headers = {"Authorization": f"Bearer {_API_KEY}"}
    bad_bodies = [
        {},
        {"messages": []},
        {"messages": "nope"},
        {"messages": [{"role": "system", "content": "no user here"}]},
        {"messages": [{"role": "user", "content": "   "}]},
    ]
    for body in bad_bodies:
        resp = requests.post(f"{url}/v1/chat/completions", json=body, headers=headers, timeout=10)
        assert resp.status_code == 400, body
        assert resp.json()["error"]["type"] == "invalid_request_error"


def test_no_daemon_returns_502_fast(
    api_server: tuple[str, OpenAICompatChannelBackend],
) -> None:
    """With no kiss-web daemon, every valid request shape gets a fast JSON 502.

    A plain request, ``stream: true`` and a leading system message all
    reach the daemon call (accepted and forwarded, not a crash or a 400)
    and come back as the OpenAI-style 502.
    """
    url, _ = api_server
    user = {"role": "user", "content": "hello"}
    for body in (
        {"messages": [user]},
        {"messages": [user], "stream": True},
        {"messages": [{"role": "system", "content": "You are terse."}, user]},
    ):
        start = time.monotonic()
        resp = requests.post(
            f"{url}/v1/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {_API_KEY}"},
            timeout=30,
        )
        elapsed = time.monotonic() - start
        assert resp.status_code == 502, body
        error = resp.json()["error"]
        assert error["type"] == "api_error"
        assert "daemon" in error["message"]
        assert error["param"] is None
        assert error["code"] is None
        assert elapsed < 10.0
        # No chat mapping is stored for a failed run.
        assert not _chat_map_path().exists()


def test_conversation_key_is_deterministic_and_canonical(isolated_home: Path) -> None:
    """Keys are stable, ignore metadata fields, and flatten content parts."""
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
    ]
    assert _conversation_key(messages) == _conversation_key(messages)
    assert _conversation_key(messages) != _conversation_key(messages[:1])
    assert _conversation_key([]) == _conversation_key([])

    with_meta = [
        {"role": "user", "content": "hello", "name": "alice"},
        {"role": "assistant", "content": "hi there", "extra": 1},
    ]
    assert _conversation_key(with_meta) == _conversation_key(messages)

    split_content = [{"type": "text", "text": "hel"}, {"type": "text", "text": "lo"}]
    parts = [
        {"role": "user", "content": split_content},
        {"role": "assistant", "content": "hi there"},
    ]
    assert _conversation_key(parts) == _conversation_key(messages)


def test_chat_map_store_and_lookup_persist(isolated_home: Path) -> None:
    """_store_chat_id persists into chat_map.json under KISS_HOME."""
    key1 = _conversation_key([{"role": "user", "content": "q1"}])
    key2 = _conversation_key([{"role": "user", "content": "q2"}])
    assert _lookup_chat_id(key1) == ""

    _store_chat_id(key1, "chat-abc")
    _store_chat_id(key2, "chat-def")
    assert _lookup_chat_id(key1) == "chat-abc"
    assert _lookup_chat_id(key2) == "chat-def"

    map_path = isolated_home / "third_party_agents" / "openai_compat" / "chat_map.json"
    assert map_path == _chat_map_path()
    assert map_path.exists()
    if sys.platform != "win32":
        assert stat.S_IMODE(map_path.stat().st_mode) == 0o600
    assert json.loads(map_path.read_text(encoding="utf-8"))[key1] == "chat-abc"

    # Another account has a map of its own, in its folder.
    with use_workspace("work"):
        assert _lookup_chat_id(key1) == ""
        _store_chat_id(key1, "chat-work")
        work_map = _chat_map_path()
    assert work_map == map_path.parent / "accounts" / "work" / "chat_map.json"
    assert _lookup_chat_id(key1) == "chat-abc"
    if sys.platform != "win32":  # where creating a symlink needs no privilege
        # No file beside the map is written through: with a link there, the map is stored
        # all the same and the file the link leads to is as it was.
        work_map.with_name("chat_map.json.tmp").symlink_to(map_path)
        with use_workspace("work"):
            _store_chat_id(key2, "chat-work-2")
            assert (_lookup_chat_id(key1), _lookup_chat_id(key2)) == ("chat-work", "chat-work-2")
        assert (_lookup_chat_id(key1), _lookup_chat_id(key2)) == ("chat-abc", "chat-def")
        # A link in the map's place is not read: the default account's chats stay its own.
        work_map.unlink()
        work_map.symlink_to(map_path)
        with use_workspace("work"), pytest.raises(ValueError, match="chat_map.json is a link"):
            _lookup_chat_id(key2)

    # Overwriting a key keeps a single up-to-date entry.
    _store_chat_id(key1, "chat-xyz")
    assert _lookup_chat_id(key1) == "chat-xyz"


def test_openai_compat_status_tool(
    api_server: tuple[str, OpenAICompatChannelBackend], refusing_port: int
) -> None:
    """openai_compat_status reports the serving socket and probes it from elsewhere.

    The serving backend answers from its own socket; a backend that is not
    serving connects to the configured port and reports ``bound`` True
    while the server listens there and False on a refused port.
    """
    url, backend = api_server
    running = json.loads(backend.openai_compat_status())
    assert running["ok"] is True
    assert running["bound"] is True
    port = running["port"]
    assert url == f"http://127.0.0.1:{port}"

    configure = auth_tools(OpenAICompatAgent())["authenticate_openai_compat"]
    assert json.loads(configure(_API_KEY, port=str(port)))["ok"] is True
    probed = json.loads(OpenAICompatChannelBackend().openai_compat_status())
    assert probed == {"ok": True, "bind_host": "127.0.0.1", "port": port, "bound": True}

    assert json.loads(configure(_API_KEY, port=str(refusing_port)))["ok"] is True
    refused = json.loads(OpenAICompatChannelBackend().openai_compat_status())
    assert refused == {
        "ok": True,
        "bind_host": "127.0.0.1",
        "port": refusing_port,
        "bound": False,
    }


def test_status_tool_unconfigured(isolated_home: Path) -> None:
    """openai_compat_status without config reports not configured."""
    status = json.loads(OpenAICompatChannelBackend().openai_compat_status())
    assert status["ok"] is False
    assert "Not configured" in status["error"]


def test_connect_fails_without_config(isolated_home: Path) -> None:
    """connect() returns False with a helpful message when unconfigured."""
    backend = OpenAICompatChannelBackend()
    assert backend.connect() is False
    assert "No OpenAI-compatible API config" in backend.connection_info


def test_system_prompt_text_collects_system_and_developer_messages() -> None:
    """System/developer messages become the system_prompt, in order.

    The handler passes ``_system_prompt_text(messages)`` as the
    ``system_prompt=`` argument of ``kiss.server.sorcar.run``; this
    exercises that collection directly.
    """
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "developer", "content": [{"type": "text", "text": "Use JSON."}]},
        {"role": "assistant", "content": "ok"},
        "not-a-dict",
        {"role": "system", "content": "   "},
        {"role": "system", "content": "Second rule."},
    ]
    assert _system_prompt_text(messages) == "Be brief.\n\nUse JSON.\n\nSecond rule."
    assert _system_prompt_text([{"role": "user", "content": "hi"}]) == ""
    assert _system_prompt_text([]) == ""


def _raw_post_chat(port: int, extra_headers: list[str]) -> tuple[int, dict]:
    """POST /v1/chat/completions with hand-built headers over a raw socket.

    Args:
        port: The API server's TCP port on 127.0.0.1.
        extra_headers: Extra raw header lines (e.g. a hostile
            ``Content-Length``); no body is sent.

    Returns:
        Tuple of (HTTP status code, decoded JSON response body).
    """
    headers = "".join(
        f"{line}\r\n" for line in [f"Authorization: Bearer {_API_KEY}", *extra_headers]
    )
    status, payload = raw_post(port, headers, "/v1/chat/completions")
    return status, json.loads(payload)


def test_bad_content_length_is_rejected_without_hanging(
    api_server: tuple[str, OpenAICompatChannelBackend],
) -> None:
    """Negative, non-decimal, missing, and oversized Content-Length.

    Each gets an immediate OpenAI-style 400 (or 413 for oversized)
    without the server trying to read a body — a negative value used
    to reach ``rfile.read(-1)``, which blocks until EOF.
    """
    _, backend = api_server
    assert backend._server is not None
    port = backend._server.server_address[1]
    cases: list[tuple[list[str], int]] = [
        (["Content-Length: -1"], 400),
        (["Content-Length: nope"], 400),
        ([], 400),  # missing Content-Length entirely
        ([f"Content-Length: {_MAX_BODY_BYTES + 1}"], 413),
    ]
    for extra_headers, expected_status in cases:
        start = time.monotonic()
        status, body = _raw_post_chat(port, extra_headers)
        assert time.monotonic() - start < 10.0, extra_headers
        assert status == expected_status, extra_headers
        assert body["error"]["type"] == "invalid_request_error"
    # A client that sends the whole oversized body gets its 413, not a reset connection.
    oversized = _MAX_BODY_BYTES + 1
    head = f"Authorization: Bearer {_API_KEY}\r\nContent-Length: {oversized}\r\n"
    status, _ = raw_post(port, head, "/v1/chat/completions", b"x" * oversized)
    assert status == 413


def _chat_request(length_claim: int, body: bytes) -> bytes:
    """Return a raw, authorized chat request that declares *length_claim* body bytes."""
    head = (
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
        f"Authorization: Bearer {_API_KEY}\r\nContent-Length: {length_claim}\r\n\r\n"
    )
    return head.encode() + body


def test_stalled_client_is_dropped(api_server: tuple[str, OpenAICompatChannelBackend]) -> None:
    """A client that stalls or trickles its headers or body is dropped at the request deadline."""
    _, backend = api_server
    assert backend._server is not None
    port = backend._server.server_address[1]
    handler: Any = backend._server.RequestHandlerClass  # typed as a factory
    assert handler.timeout is not None and handler.timeout <= 60
    handler.timeout = 1.0  # the deadline of this server only: the class is made per connect
    for stalled in (_chat_request(50, b"")[:30], _chat_request(50, b'{"messages"')):
        with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
            sock.sendall(stalled)
            assert sock.recv(1024) == b""  # closed by the server: no 500, no task
    # No pause of this client is as long as the deadline (also the timeout of each read);
    # its whole request, a byte every 0.1 s after the head, takes 1.7 s.
    body = b'{"messages": []}'
    pieces = [_chat_request(len(body), b""), *(body[n : n + 1] for n in range(len(body)))]
    assert trickle(port, pieces, handler.timeout, gap=0.1) == b""
    assert trickle(port, pieces, handler.timeout).split()[1] == b"400"  # sent at once: answered


def test_short_body_starts_no_task(api_server: tuple[str, OpenAICompatChannelBackend]) -> None:
    """A body that ends before its declared length is refused, complete JSON or not."""
    _, backend = api_server
    assert backend._server is not None
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
    address = ("127.0.0.1", backend._server.server_address[1])
    with socket.create_connection(address, timeout=10) as sock:
        sock.sendall(_chat_request(len(body) + 100, body))
        sock.shutdown(socket.SHUT_WR)
        reply = b""
        while chunk := sock.recv(65536):
            reply += chunk
    assert reply.split(b"\r\n", 1)[0].split()[1] == b"400"
    assert b"Incomplete request body." in reply


def test_store_chat_id_is_atomic_and_survives_corrupt_map(isolated_home: Path) -> None:
    """A pre-existing corrupt chat_map.json is replaced atomically.

    The corrupt map (bad JSON, bad UTF-8) reads as empty, the store
    rewrites it via a temp file + ``os.replace`` (0600, no leftover
    temp file), and the result reloads as valid JSON.  A map that
    cannot be read at all is left as it is.
    """
    map_path = _chat_map_path()
    map_path.parent.mkdir(parents=True, exist_ok=True)
    key = _conversation_key([{"role": "user", "content": "q"}])
    kept = {map_path, config_lock_path(map_path), *map_path.parent.iterdir()}
    for corrupt in (b"{corrupt json", b"\xfe", b"[1]", b"[" * 100_000):
        map_path.write_bytes(corrupt)
        assert _lookup_chat_id(key) == ""  # corrupt map treated as empty

        _store_chat_id(key, "chat-1")
        assert _lookup_chat_id(key) == "chat-1"
        assert json.loads(map_path.read_text(encoding="utf-8")) == {key: "chat-1"}
        if sys.platform != "win32":
            assert stat.S_IMODE(map_path.stat().st_mode) == 0o600
        assert set(map_path.parent.iterdir()) <= kept  # no staging file is left

    map_path.unlink()
    map_path.mkdir()  # reading it fails with an OSError that is not "missing"
    assert _lookup_chat_id(key) == ""
    _store_chat_id(key, "chat-2")
    assert map_path.is_dir()


def test_chat_map_updates_of_two_servers_are_both_kept(isolated_home: Path) -> None:
    """A store waits for the map's file lock, so another server's update is not overwritten."""
    map_path = _chat_map_path()
    store = functools.partial(_store_chat_id, "B", "chat-B", "B2")
    with held_at_config_lock(map_path, store) as storing:  # another server's update
        write_private_file(map_path, json.dumps({"A": "chat-A"}))
    storing.result(timeout=10)
    assert json.loads(map_path.read_text(encoding="utf-8")) == {
        "A": "chat-A",
        "B": "chat-B",
        "B2": "chat-B",
    }


def test_chat_of_a_task_that_outlasted_its_account_is_not_stored(isolated_home: Path) -> None:
    """A deleted account's folder is not made anew; a new sign-in under its name gets no entry."""
    agent = OpenAICompatAgent()
    authenticate = auth_tools(agent)["authenticate_openai_compat"]
    with use_workspace("work"):
        assert json.loads(authenticate("work-key", port="0"))["ok"] is True
        backend = agent._backend
        assert backend.connect() is True
        try:
            served = backend._sign_in  # what a request is bound to as it comes in
            backend._keep_chat(served, "K1", "chat-1", "K1b")
            assert (_lookup_chat_id("K1"), _lookup_chat_id("K1b")) == ("chat-1", "chat-1")
            folder = _chat_map_path().parent
            assert not auth_status.forget_account(OpenAICompatAgent, "work")
            assert not folder.exists()
            backend._keep_chat(served, "K2", "chat-2")
            assert not folder.exists()
            # The account is added again with the same key, through the backend that serves:
            # the task of the earlier sign-in still stores nothing, one of the new sign-in does.
            assert json.loads(authenticate("work-key", port="0"))["ok"] is True
            backend._keep_chat(served, "K2", "chat-2")
            assert not _chat_map_path().exists()
            backend._keep_chat(backend._sign_in, "K3", "chat-3")
            assert (_lookup_chat_id("K2"), _lookup_chat_id("K3")) == ("", "chat-3")
            # A map that cannot be written is no error of the task that ran: its answer is sent.
            config_lock_path(_chat_map_path()).unlink()
            config_lock_path(_chat_map_path()).mkdir()
            backend._keep_chat(backend._sign_in, "K4", "chat-4")
            assert _lookup_chat_id("K4") == ""
        finally:
            backend.disconnect()


def _run_during_a_save(target: Any, save: dict[str, str]) -> Any:
    """Run *target* while another process holds the config's lock and saves *save*.

    The save is written once *target* asks for the lock; returns what *target* returned.
    """
    path = _config.path
    with held_at_config_lock(path, target) as worker:
        write_private_file(path, json.dumps(save))
    return worker.result(timeout=10)


def test_sign_in_saved_during_a_connect_or_a_chat_store_is_seen(isolated_home: Path) -> None:
    """connect and the chat-map store read the sign-in under the config's lock.

    A sign-in saved while either looks is either wholly before it or
    wholly after it: connect does not pair the new key with the old
    file's identity, and the store does not keep a chat of the old
    sign-in once the new one is saved.
    """
    agent = OpenAICompatAgent()
    assert json.loads(auth_tools(agent)["authenticate_openai_compat"]("old", port="0"))["ok"]
    backend = OpenAICompatChannelBackend()
    new_cfg = {"api_key": "new", "port": "0", "bind_host": "127.0.0.1", "model_name": ""}
    try:
        assert _run_during_a_save(backend.connect, new_cfg) is True
        served = backend._sign_in
        assert (backend._api_key, served) == ("new", _stored_sign_in())
        store = functools.partial(backend._keep_chat, served, "K", "chat-1")
        assert _run_during_a_save(store, dict(new_cfg, api_key="newer")) is None
        assert _lookup_chat_id("K") == ""
    finally:
        backend.disconnect()


@pytest.mark.skipif(sys.platform == "win32", reason="the server is stopped with SIGINT")
def test_serve_runs_the_named_account(isolated_home: Path) -> None:
    """``kiss-oai --workspace WS --serve`` serves the account WS, not ``default``."""
    authenticate = auth_tools(OpenAICompatAgent())["authenticate_openai_compat"]
    assert json.loads(authenticate("default-key", port="0"))["ok"] is True
    with use_workspace("work"):
        assert json.loads(authenticate("work-key", port="0"))["ok"] is True
    cli = [sys.executable, "-u", "-m", "kiss.agents.third_party_agents.oai.oai_sea"]
    printed = isolated_home / "serve.out"  # a file, so that the wait for its first line can end
    with printed.open("w") as sink:
        server = subprocess.Popen(
            [*cli, "--workspace", "work", "--serve"], stdout=sink, env=source_pinned_env()
        )
    try:
        deadline = time.monotonic() + 60
        while "\n" not in (started := printed.read_text()):
            assert server.poll() is None and time.monotonic() < deadline, started
            time.sleep(0.05)
        assert "serving on 127.0.0.1:" in started, started
        url = f"http://127.0.0.1:{started.split()[4].rsplit(':', 1)[1]}/v1/chat/completions"
        statuses = [
            requests.post(
                url, json={}, headers={"Authorization": f"Bearer {key}"}, timeout=10
            ).status_code
            for key in ("work-key", "default-key")
        ]
        assert statuses == [400, 401]
        server.send_signal(signal.SIGINT)
        server.wait(timeout=30)
        assert "Stopping..." in printed.read_text()
    finally:
        server.kill()
        server.wait(timeout=30)

    # A name that is no account, and an argument the server does not know, start nothing.
    for bad_args in (["--workspace", "../work", "--serve"], ["--serve", "--no-such-flag"]):
        refused = subprocess.run(
            [*cli, *bad_args], capture_output=True, text=True, timeout=60, env=source_pinned_env()
        )
        assert refused.returncode != 0, bad_args
        assert "serving on" not in refused.stdout

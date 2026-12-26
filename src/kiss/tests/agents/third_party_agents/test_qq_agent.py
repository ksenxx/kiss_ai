# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the official QQ bot channel agent.

No mocks or test doubles: a real in-process HTTP server emulates the
QQ open-platform API (token + group/C2C message endpoints), and the
backend's embedded webhook server is exercised with real HTTP requests
signed with the same Ed25519 key the backend derives from the secret.
Config state is isolated per test by ``isolated_kiss_home``.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import sys
import threading
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pytest
import requests
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from kiss.agents.third_party_agents import _kiss_web_launcher
from kiss.agents.third_party_agents._channel_agent_utils import ChannelRunner
from kiss.agents.third_party_agents.qq.qq_sea import (
    QQAgent,
    QQChannelBackend,
    _config,
    _derive_signing_key,
    _make_backend,
)
from kiss.tests.agents.third_party_agents.conftest import connect_on_ephemeral_port
from kiss.tests.agents.third_party_agents.muse_test_utils import tools_by_name
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    raw_post_status,
    recording_server,
    send_pieces,
    trickle,
)
from kiss.tests.server.pause import Pause, any_call

_SECRET = "kiss-qq-test-secret"


def _derive_key(secret: str) -> Ed25519PrivateKey:
    """Derive the Ed25519 key exactly as the official QQ scheme does."""
    seed = secret.encode()
    while len(seed) < 32:
        seed += secret.encode()
    return Ed25519PrivateKey.from_private_bytes(seed[:32])


_TEST_KEY = _derive_key(_SECRET)


def _signed_headers(ts: str, raw: bytes) -> dict[str, str]:
    """Build valid Ed25519 webhook signature headers for a raw body."""
    return {
        "X-Signature-Ed25519": _TEST_KEY.sign(ts.encode() + raw).hex(),
        "X-Signature-Timestamp": ts,
        "Content-Type": "application/json",
    }


_TOKEN_PATH = "/getAppAccessToken"
_BOT_TOKENS = {"qq_app": "QQTOKEN", "qq_app2": "QQTOKEN2"}


class _QQApiHandler(RecordingHandler):
    """Emulates the QQ open-platform token and message endpoints.

    Every request is recorded by :meth:`RecordingHandler.record_request`
    with its parsed JSON body; see :func:`_sent`.  Wrong
    credentials are answered like the real API (an error body naming
    what arrived) so the test body, not a handler-thread traceback,
    reports the mismatch.
    """

    def do_POST(self) -> None:  # noqa: N802
        """Serve the token endpoint and the v2 message endpoints."""
        body = json.loads(self._read_raw().decode("utf-8"))
        authorization = self.headers.get("Authorization", "")
        if self.record_request(body)["path"] == _TOKEN_PATH:
            token = _BOT_TOKENS.get(body.get("appId"))
            if token is None or body.get("clientSecret") != _SECRET:
                self._json(400, {"code": 100007, "message": f"bad credentials: {body}"})
                return
            self._json(200, {"access_token": token, "expires_in": "7200"})
            return
        if authorization.removeprefix("QQBot ") not in _BOT_TOKENS.values():
            self._json(401, {"code": 11244, "message": f"bad token: {authorization!r}"})
            return
        self._json(200, {"id": "msg1", "timestamp": 1712345678})


class _StoppedInFirstSend(_QQApiHandler):
    """Stops the process as Ctrl-C does, a real SIGINT, while its first message request is open."""

    def record_request(self, body: Any, **extra: Any) -> dict[str, Any]:
        """Record the request, then interrupt the sender of the first message request.

        The signal follows the record, body and all, so the interrupted
        request is counted however long this handler waits to answer it
        (sent sooner, the sender recovered and sent the two later replies
        before this one was recorded: two sends counted where the test
        expects three).

        That it was the first is marked before the signal, not read from
        the requests served: on a busy machine the interrupted sender's
        next message request arrived while this handler waited and was
        interrupted too, outside the test's ``pytest.raises`` (which ended
        the whole pytest process).
        """
        entry = super().record_request(body, **extra)
        marks = vars(self.server)
        if entry["path"] != _TOKEN_PATH and not marks.get("interrupted"):
            marks["interrupted"] = True
            os.kill(os.getpid(), signal.SIGINT)
        return entry


def _token_hits(api: RecordingServer) -> int:
    """Count the token-endpoint requests the emulated API received."""
    return sum(r["path"] == _TOKEN_PATH for r in api.requests)


def _sent(api: RecordingServer) -> list[tuple[str, str, dict[str, Any]]]:
    """Return ``(path, authorization, body)`` of every message request received."""
    return [
        (r["path"], r["authorization"], r["body"]) for r in api.requests if r["path"] != _TOKEN_PATH
    ]


def _raw_event(msg_id: str, extra_length: int = 0) -> list[bytes]:
    """Return a signed C2C event as raw request pieces: the head, then the body in five cuts.

    Args:
        msg_id: The event's id.
        extra_length: Bytes the head declares beyond the body it is followed by.
    """
    raw = json.dumps({"op": 0, "t": "C2C_MESSAGE_CREATE", "d": _c2c(msg_id)}).encode()
    signed = _signed_headers("1712345002", raw)
    head = f"POST / HTTP/1.1\r\nContent-Length: {len(raw) + extra_length}\r\n"
    head += "".join(f"{name}: {value}\r\n" for name, value in signed.items()) + "\r\n"
    cut = len(raw) // 5
    return [head.encode(), *(raw[n * cut : (n + 1) * cut] for n in range(4)), raw[4 * cut :]]


def _post_event(port: int, event_type: str, data: dict[str, Any]) -> requests.Response:
    """POST a signed dispatch event to the backend's webhook."""
    raw = json.dumps({"op": 0, "t": event_type, "d": data}).encode()
    return requests.post(
        f"http://127.0.0.1:{port}/",
        data=raw,
        headers=_signed_headers("1712345002", raw),
        timeout=10,
    )


def _post_into(answers: list[int], port: int, msg_id: str) -> None:
    """Post a C2C event and note the status it is answered with: the target of a thread."""
    answers.append(_post_event(port, "C2C_MESSAGE_CREATE", _c2c(msg_id)).status_code)


def _c2c(msg_id: str) -> dict[str, Any]:
    """Return the data of a C2C event from user U9; every one has the same timestamp."""
    return {
        "id": msg_id,
        "content": msg_id,
        "timestamp": "1712345001",
        "author": {"user_openid": "U9"},
    }


def _authenticated_agent(api_base: str = "", token_url: str = "", port: str = "") -> QQAgent:
    """Authenticate a fresh agent against the given endpoints."""
    agent = QQAgent()
    tools = tools_by_name(agent)
    result = tools["authenticate_qq"](
        appid="qq_app",
        secret=_SECRET,
        port=port,
        api_base=api_base,
        token_url=token_url,
    )
    assert json.loads(result)["ok"] is True
    return agent


def test_auth_trio_persistence() -> None:
    """authenticate persists 0600 config; check reports it; clear removes it.

    The fresh-agent auth-trio contract is pinned for every channel by
    test_base_channel_agent.py; only the name and the unconfigured check
    wording (checked after clear) are channel-specific.
    """
    agent = _authenticated_agent(api_base="http://127.0.0.1:1/")
    assert agent.name == "QQ Agent"
    assert _config.path.exists()
    if sys.platform != "win32":
        assert _config.path.stat().st_mode & 0o777 == 0o600
    saved = json.loads(_config.path.read_text())
    assert saved["appid"] == "qq_app"
    assert saved["api_base"] == "http://127.0.0.1:1"

    tools = tools_by_name(agent)
    check = json.loads(tools["check_qq_auth"]())
    assert check["ok"] is True and check["appid"] == "qq_app"
    assert {"send_group_message", "send_c2c_message"} <= set(tools)

    assert "cleared" in tools["clear_qq_auth"]().lower()
    assert not _config.path.exists()
    assert agent._is_authenticated() is False
    assert "not configured" in tools["check_qq_auth"]().lower()


def test_send_messages_with_cached_token() -> None:
    """Group and C2C sends use QQBot auth and share one cached token."""
    with recording_server(_QQApiHandler) as api:
        agent = _authenticated_agent(api_base=api.base_url, token_url=api.base_url + _TOKEN_PATH)
        backend = agent._backend
        assert json.loads(backend.send_group_message("G1", "hi group"))["ok"] is True
        assert json.loads(backend.send_c2c_message("U1", "hi user"))["ok"] is True
        assert _token_hits(api) == 1
        assert api.requests[0]["body"] == {"appId": "qq_app", "clientSecret": _SECRET}
        assert _sent(api) == [
            ("/v2/groups/G1/messages", "QQBot QQTOKEN", {"content": "hi group", "msg_type": 0}),
            ("/v2/users/U1/messages", "QQBot QQTOKEN", {"content": "hi user", "msg_type": 0}),
        ]

        # Signing the same agent in as another bot drops the first bot's token.
        result = tools_by_name(agent)["authenticate_qq"](
            appid="qq_app2",
            secret=_SECRET,
            api_base=api.base_url,
            token_url=api.base_url + _TOKEN_PATH,
        )
        assert json.loads(result)["ok"] is True
        assert json.loads(backend.send_c2c_message("U1", "one"))["ok"] is True
        assert json.loads(backend.send_c2c_message("U1", "two"))["ok"] is True
        assert [authorization for _, authorization, _ in _sent(api)[2:]] == ["QQBot QQTOKEN2"] * 2
        assert _token_hits(api) == 2


def test_webhook_validation_challenge() -> None:
    """The op-13 challenge response verifies with the derived public key."""
    _authenticated_agent(api_base="http://127.0.0.1:1/")
    backend = QQChannelBackend()
    port = connect_on_ephemeral_port(_config, backend, "_webhook_server")
    try:
        challenge = json.dumps(
            {"op": 13, "d": {"plain_token": "PT0kEn", "event_ts": "1712345678"}}
        ).encode()
        resp = requests.post(
            f"http://127.0.0.1:{port}/",
            data=challenge,
            headers=_signed_headers("1712345678", challenge),
            timeout=10,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["plain_token"] == "PT0kEn"
        public_key = _TEST_KEY.public_key()
        public_key.verify(bytes.fromhex(body["signature"]), b"1712345678PT0kEn")
        assert _derive_signing_key(_SECRET).public_key().public_bytes_raw() == (
            public_key.public_bytes_raw()
        )
        unsigned = requests.post(f"http://127.0.0.1:{port}/", data=challenge, timeout=10)
        assert unsigned.status_code == 401
    finally:
        backend.disconnect()


def test_webhook_signed_events_and_bad_signature() -> None:
    """Signed events are queued and polled; bad signatures get 401."""
    _authenticated_agent(api_base="http://127.0.0.1:1/")
    backend = QQChannelBackend()
    port = connect_on_ephemeral_port(_config, backend, "_webhook_server")
    try:
        url = f"http://127.0.0.1:{port}/"

        group_event = json.dumps(
            {
                "op": 0,
                "t": "GROUP_AT_MESSAGE_CREATE",
                "d": {
                    "id": "MSG_G1",
                    "group_openid": "G42",
                    "content": "  hello from group  ",
                    "timestamp": "1712345001",
                    "author": {"member_openid": "M7"},
                },
            }
        ).encode()
        resp = requests.post(
            url, data=group_event, headers=_signed_headers("1712345002", group_event), timeout=10
        )
        assert resp.status_code == 200 and resp.json() == {"op": 12}

        c2c_event = json.dumps(
            {
                "op": 0,
                "t": "C2C_MESSAGE_CREATE",
                "d": {
                    "id": "MSG_C1",
                    "content": "hi bot",
                    "timestamp": "1712345003",
                    "author": {"user_openid": "U9"},
                },
            }
        ).encode()
        resp = requests.post(
            url, data=c2c_event, headers=_signed_headers("1712345004", c2c_event), timeout=10
        )
        assert resp.status_code == 200 and resp.json() == {"op": 12}

        bad = requests.post(
            url,
            data=c2c_event,
            headers={
                "X-Signature-Ed25519": "ab" * 64,
                "X-Signature-Timestamp": "1712345004",
                "Content-Type": "application/json",
            },
            timeout=10,
        )
        assert bad.status_code == 401

        missing = requests.post(url, data=c2c_event, timeout=10)
        assert missing.status_code == 401

        garbage = requests.post(url, data=b"{not json", timeout=10)
        assert garbage.status_code == 401

        signed_garbage = requests.post(
            url, data=b"{not json", headers=_signed_headers("1712345005", b"{not json"), timeout=10
        )
        assert signed_garbage.status_code == 400

        signed_non_dict = requests.post(
            url, data=b"[1, 2]", headers=_signed_headers("1712345006", b"[1, 2]"), timeout=10
        )
        assert signed_non_dict.status_code == 400

        messages, _ = backend.poll_messages("", "0")
        assert messages == [
            {
                "ts": "1712345001",
                "thread_ts": "group:MSG_G1",
                "user": "M7",
                "text": "hello from group",
                "channel_id": "G42",
                "msg_id": "MSG_G1",
            },
            {
                "ts": "1712345003",
                "thread_ts": "MSG_C1",
                "user": "U9",
                "text": "hi bot",
                "channel_id": "U9",
                "msg_id": "MSG_C1",
            },
        ]
        assert "G42" in backend._group_ids
    finally:
        backend.disconnect()


def test_acknowledged_events_reach_a_later_backend() -> None:
    """An acknowledged event waits in the account's inbox for the poll of any backend."""
    with recording_server(_QQApiHandler) as api:
        agent = _authenticated_agent(api_base=api.base_url, token_url=api.base_url + _TOKEN_PATH)
        first = QQChannelBackend()
        port = connect_on_ephemeral_port(_config, first, "_webhook_server")
        try:
            assert first.poll_messages("", "0") == ([], "0")
            for msg_id in ("C1", "C2", "C2", "C3"):  # C2 is delivered twice
                assert _post_event(port, "C2C_MESSAGE_CREATE", _c2c(msg_id)).status_code == 200
            group = {**_c2c("G1"), "group_openid": "G42", "author": {"member_openid": "M7"}}
            assert _post_event(port, "GROUP_AT_MESSAGE_CREATE", group).status_code == 200
            polled, cursor = first.poll_messages("", "0", limit=2)
            assert [m["msg_id"] for m in polled] == ["C1", "C2"] and cursor == "0"
        finally:
            first.disconnect()

        second = QQChannelBackend()
        port = connect_on_ephemeral_port(_config, second, "_webhook_server")
        try:
            # QQ delivers C2 again after the poll that took it, and the tick passes the id
            # of C2 as its cursor: neither settles the events that no poll has returned.
            assert _post_event(port, "C2C_MESSAGE_CREATE", _c2c("C2")).status_code == 200
            polled, cursor = second.poll_messages("", "C2")
            # Events of the same second have a chat each; a group event says it is one.
            assert [(m["msg_id"], m.get("thread_ts")) for m in polled] == [
                ("C3", "C3"),
                ("G1", "group:G1"),
                ("C2", "C2"),
            ]
            assert second.poll_messages("", cursor) == ([], "C2")
            assert not _config.account_path("inbox.json").exists()

            # A reply that a later process retries goes where the event came from.
            retrying = QQAgent()._backend
            retrying.send_message("G42", "to group", "group:G1")
            retrying.send_message("U9", "to user", "C3")
            assert [path for path, _, _ in _sent(api)] == [
                "/v2/groups/G42/messages",
                "/v2/users/U9/messages",
            ]

            # A full inbox takes no more: the event is not acknowledged.
            inbox = _config.account_path("inbox.json")
            kept = [
                {"msg_id": str(n), "thread_ts": str(n), "channel_id": "U9"} for n in range(1000)
            ]
            inbox.write_text(json.dumps(kept))
            assert _post_event(port, "C2C_MESSAGE_CREATE", _c2c("C4")).status_code == 503
            assert second.poll_messages("U9", "0", limit=1000) == (kept, "0")
            assert not inbox.exists()

            # Signing out drops the inbox; an event that comes after it is refused.
            assert _post_event(port, "C2C_MESSAGE_CREATE", _c2c("C5")).status_code == 200
            assert inbox.exists()
            assert "cleared" in tools_by_name(agent)["clear_qq_auth"]().lower()
            assert not inbox.exists()
            assert _post_event(port, "C2C_MESSAGE_CREATE", _c2c("C6")).status_code == 503
            assert not inbox.exists()
            with pytest.raises(FileNotFoundError):  # the sign-in of ``second`` is gone
                second.poll_messages("", "0")
        finally:
            second.disconnect()


def test_event_is_kept_for_the_sign_in_that_verified_it() -> None:
    """An event verified with one bot's key is not kept once the agent is signed in as another."""
    agent = _authenticated_agent(api_base="http://127.0.0.1:1/")
    backend = agent._backend
    port = connect_on_ephemeral_port(_config, backend, "_webhook_server")
    answers: list[int] = []
    poster = threading.Thread(target=_post_into, args=(answers, port, "A1"), daemon=True)
    try:
        with Pause(QQChannelBackend._queue_event.__code__, any_call) as verified:
            poster.start()
            assert verified.paused.wait(10)
            authenticate = tools_by_name(agent)["authenticate_qq"]
            assert json.loads(authenticate(appid="qq_app2", secret=_SECRET))["ok"] is True
        poster.join(10)
        assert answers == [503]
        assert backend.poll_messages("", "0") == ([], "0")
        assert _post_event(port, "C2C_MESSAGE_CREATE", _c2c("B1")).status_code == 200
        assert [m["msg_id"] for m in backend.poll_messages("", "0")[0]] == ["B1"]
    finally:
        backend.disconnect()


@pytest.mark.skipif(sys.platform == "win32", reason="the tick is stopped with SIGINT")
def test_tick_stopped_in_its_reply_runs_no_second_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tick stopped while it sends a reply has the reply sent again, not the task run again.

    No daemon runs, so each task ends with the product's own connection
    error, which is the reply.  The save that records the first reply
    takes its event out of the batch the poll parked in the gateway's
    state; the second event is still parked there for the next tick.
    """
    if threading.current_thread() is not threading.main_thread():  # pragma: no cover
        pytest.skip("a SIGINT interrupts the main thread only")
    monkeypatch.setattr(_kiss_web_launcher, "_ENDPOINT_FILE_OVERRIDE", str(tmp_path / "none"))
    state_path = tmp_path / "state.json"
    with recording_server(_StoppedInFirstSend) as api:
        _authenticated_agent(api_base=api.base_url, token_url=api.base_url + _TOKEN_PATH)
        listener = QQChannelBackend()
        port = connect_on_ephemeral_port(_config, listener, "_webhook_server")
        try:
            for msg_id in ("C1", "C2"):
                assert _post_event(port, "C2C_MESSAGE_CREATE", _c2c(msg_id)).status_code == 200
        finally:
            listener.disconnect()
        with pytest.raises(KeyboardInterrupt):  # the backend is the one a gateway polls with
            ChannelRunner(_make_backend(), "U9", "QQ", state_path=state_path).run_once()
        stopped = json.loads(state_path.read_text())
        assert len(stopped["ledger"]) == 1
        assert [m["text"] for m in stopped["pending_envelopes"]] == ["C2"]
        assert ChannelRunner(_make_backend(), "U9", "QQ", state_path=state_path).run_once() == 1
        # The reply of C1 that was stopped, that reply again, and the reply of C2.
        assert [path for path, _, _ in _sent(api)] == ["/v2/users/U9/messages"] * 3
        settled = json.loads(state_path.read_text())
        assert settled["ledger"] == [] and settled["pending_envelopes"] == []


def test_inbox_is_left_to_the_bot_signed_in_and_never_emptied_unread() -> None:
    """A backend of a bot signed out of the account, or an inbox it cannot read, changes nothing."""
    _authenticated_agent(api_base="http://127.0.0.1:1/")
    with ExitStack() as cleanup:  # each listener is stopped, whichever step fails
        stale = QQChannelBackend()
        stale_port = connect_on_ephemeral_port(_config, stale, "_webhook_server")
        cleanup.callback(stale.disconnect)
        tools = tools_by_name(QQAgent())
        assert json.loads(tools["authenticate_qq"](appid="qq_app2", secret=_SECRET))["ok"] is True
        backend = QQChannelBackend()
        port = connect_on_ephemeral_port(_config, backend, "_webhook_server")
        cleanup.callback(backend.disconnect)
        inbox = _config.account_path("inbox.json")
        assert _post_event(port, "C2C_MESSAGE_CREATE", _c2c("B1")).status_code == 200
        accepted = inbox.read_bytes()
        # The account was signed in as another bot since ``stale`` connected.
        assert _post_event(stale_port, "C2C_MESSAGE_CREATE", _c2c("A1")).status_code == 503
        with pytest.raises(FileNotFoundError):
            stale.poll_messages("", "0")
        assert inbox.read_bytes() == accepted

        # An inbox that cannot be read may hold accepted events: it is not replaced.
        # Neither is one of another shape (no list, or not of events alone).
        damaged = (b"\xff", b"{not json", b"[" * 200_000)
        misshapen = (b"[1]", b'{"events": ' + accepted + b"}", accepted[:-1] + b", 1]")
        for unread in (*damaged, *misshapen):
            inbox.write_bytes(unread)
            assert _post_event(port, "C2C_MESSAGE_CREATE", _c2c("B2")).status_code == 503
            with pytest.raises((OSError, RecursionError)):
                backend.poll_messages("", "0")
            assert inbox.read_bytes() == unread
        # Nor one that is there and cannot be opened: a folder is that on any host, for any user.
        inbox.unlink()
        inbox.mkdir()
        assert _post_event(port, "C2C_MESSAGE_CREATE", _c2c("B2")).status_code == 503
        with pytest.raises(OSError):
            backend.poll_messages("", "0")
        inbox.rmdir()
        inbox.write_bytes(accepted)
        assert [m["msg_id"] for m in backend.poll_messages("", "0")[0]] == ["B1"]


def test_webhook_stalled_request_is_dropped() -> None:
    """A sender that stalls or trickles its headers or body is dropped at the request deadline."""
    _authenticated_agent(api_base="http://127.0.0.1:1/")
    backend = QQChannelBackend()
    port = connect_on_ephemeral_port(_config, backend, "_webhook_server")
    try:
        assert backend._webhook_server is not None
        handler: Any = backend._webhook_server.RequestHandlerClass  # typed as a factory
        assert handler.timeout is not None and handler.timeout <= 60
        handler.timeout = 0.3  # the deadline of this server only: the class is made per connect
        for stalled in (
            b"POST / HTTP/1.1\r\nContent-Le",
            b"POST / HTTP/1.1\r\nContent-Length: 9\r\n\r\nabc",
        ):
            with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
                sock.sendall(stalled)
                assert sock.recv(1024) == b""  # closed by the server, with no answer
        # No pause of this sender is as long as the deadline; its request takes 0.5 s.
        assert trickle(port, _raw_event("T1"), handler.timeout, gap=0.1) == b""
        assert backend.poll_messages("", "0") == ([], "0")
    finally:
        backend.disconnect()


def test_webhook_bad_content_length() -> None:
    """Missing/negative/non-decimal Content-Length gets 400; oversized gets 413."""
    _authenticated_agent(api_base="http://127.0.0.1:1/")
    backend = QQChannelBackend()
    port = connect_on_ephemeral_port(_config, backend, "_webhook_server")
    try:
        assert raw_post_status(port, "") == 400
        assert raw_post_status(port, "Content-Length: -5\r\n") == 400
        assert raw_post_status(port, "Content-Length: 12abc\r\n") == 400
        assert raw_post_status(port, f"Content-Length: {2 * 1024 * 1024}\r\n") == 413
        # A signed event that is not followed by all the bytes its length declares.
        assert send_pieces(port, _raw_event("S1", extra_length=7)).split()[1] == b"400"
        assert send_pieces(port, _raw_event("S2")).split()[1] == b"200"
        assert [m["msg_id"] for m in backend.poll_messages("", "0")[0]] == ["S2"]
        messages, _ = backend.poll_messages("", "0")
        assert messages == []
    finally:
        backend.disconnect()


def test_authenticate_rejects_invalid_port() -> None:
    """authenticate_qq rejects non-numeric and out-of-range ports."""
    agent = QQAgent()
    authenticate = tools_by_name(agent)["authenticate_qq"]
    for bad_port in ("abc", "0", "-1", "65536", "1.5", "1e3"):
        result = authenticate(appid="qq_app", secret=_SECRET, port=bad_port)
        assert "invalid port" in result.lower(), bad_port
        assert not _config.path.exists()
    assert json.loads(authenticate(appid="qq_app", secret=_SECRET, port="18086"))["ok"]


def test_send_message_routes_group_vs_c2c() -> None:
    """send_message uses the group endpoint for known group channel ids."""
    with recording_server(_QQApiHandler) as api:
        agent = _authenticated_agent(api_base=api.base_url, token_url=api.base_url + _TOKEN_PATH)
        backend = agent._backend
        backend._group_ids.add("G42")
        backend.send_message("G42", "to group")
        backend.send_message("U9", "to user")
        assert [path for path, _, _ in _sent(api)] == [
            "/v2/groups/G42/messages",
            "/v2/users/U9/messages",
        ]


def test_connect_unconfigured_fails() -> None:
    """connect() fails cleanly when no config is stored."""
    backend = QQChannelBackend()
    assert backend.connect() is False
    assert "no qq config" in backend.connection_info.lower()

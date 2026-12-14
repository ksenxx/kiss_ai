# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the DingTalk channel agent — no mocks or test doubles.

Runs a real local HTTP server as the DingTalk webhook receiver to
assert outbound payload shapes and HMAC query signatures, exercises
the embedded inbound callback server with real signed HTTP POSTs, and
verifies the auth-trio config persistence.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import select
import socket
import sys
import time
from collections.abc import Iterator
from typing import Any

import pytest
import requests

import kiss.agents.third_party_agents.dingtalk.dingtalk_sea as dingtalk_mod
from kiss.agents.third_party_agents._account_inbox import account_inbox
from kiss.agents.third_party_agents._channel_agent_utils import config_lock_path
from kiss.agents.third_party_agents.dingtalk.dingtalk_sea import (
    DingTalkAgent,
    DingTalkChannelBackend,
)
from kiss.tests.agents.third_party_agents.conftest import connect_on_ephemeral_port
from kiss.tests.agents.third_party_agents.muse_test_utils import (
    HoldAt,
    tools_by_name,
    traced_worker,
)
from kiss.tests.agents.third_party_agents.recording_http import (
    JsonWebhookServer,
    half_closed_post_status,
    raw_post_status,
    serve_json_webhook,
)

_AUTH_TRIO = {"check_dingtalk_auth", "authenticate_dingtalk", "clear_dingtalk_auth"}


@contextlib.contextmanager
def _connected_backend(config: dict[str, Any]) -> Iterator[tuple[DingTalkChannelBackend, int]]:
    """Persist *config*, connect via the public path on an ephemeral port, disconnect on exit."""
    dingtalk_mod._config.save(config)
    backend = DingTalkChannelBackend()
    port = connect_on_ephemeral_port(dingtalk_mod._config, backend, "_webhook_server")
    try:
        yield backend, port
    finally:
        backend.disconnect()


def _next_tick_backend() -> DingTalkChannelBackend:
    """The backend of another gateway tick: the stored sign-in loaded, its listener stopped."""
    backend = DingTalkChannelBackend()
    assert backend.connect()
    backend.disconnect()
    return backend


def _dingtalk_sign(key: str, timestamp_ms: str) -> str:
    """Independently recompute DingTalk's base64 HMAC-SHA256 signature."""
    digest = hmac.new(
        key.encode("utf-8"), f"{timestamp_ms}\n{key}".encode(), hashlib.sha256
    ).digest()
    return base64.b64encode(digest).decode("utf-8")


@pytest.fixture()
def receiver() -> Iterator[JsonWebhookServer]:
    """A running local webhook receiver, stopped after the test."""
    yield from serve_json_webhook()


def _webhook_url(receiver: JsonWebhookServer) -> str:
    return receiver.base_url + "/robot/send?access_token=testtoken"


pytestmark = pytest.mark.usefixtures("isolated_kiss_home")


def test_check_auth_unauthenticated_message() -> None:
    """check_dingtalk_auth names the authenticate tool when unauthenticated."""
    check = tools_by_name(DingTalkAgent())["check_dingtalk_auth"]
    assert "authenticate_dingtalk" in check()


def test_authenticate_persists_and_clear_removes() -> None:
    """authenticate_dingtalk persists 0600 config; clear removes it."""
    agent = DingTalkAgent()
    tools = tools_by_name(agent)
    result = tools["authenticate_dingtalk"](
        "https://oapi.dingtalk.com/robot/send?access_token=x",
        secret="SECabc",
        outgoing_token="OUTtok",
        port="18099",
    )
    assert json.loads(result)["ok"] is True

    path = dingtalk_mod._config.path
    assert path.exists()
    if sys.platform != "win32":
        assert (path.stat().st_mode & 0o777) == 0o600
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["webhook_url"] == "https://oapi.dingtalk.com/robot/send?access_token=x"
    assert saved["secret"] == "SECabc"
    assert saved["outgoing_token"] == "OUTtok"
    assert saved["port"] == "18099"

    assert agent._is_authenticated() is True
    tool_names = {t.__name__ for t in agent._get_tools()}
    assert {"post_message", "post_markdown"} <= tool_names
    assert json.loads(tools["check_dingtalk_auth"]())["ok"] is True

    assert "cleared" in tools["clear_dingtalk_auth"]().lower()
    assert not path.exists()
    assert agent._is_authenticated() is False
    assert {t.__name__ for t in agent._get_tools()} == _AUTH_TRIO | {"use_my_chrome"}


def test_authenticate_rejects_empty_url_and_bad_port() -> None:
    """Bad authenticate arguments are rejected without persisting config."""
    agent = DingTalkAgent()
    tools = tools_by_name(agent)
    assert "empty" in tools["authenticate_dingtalk"]("   ")
    assert "port" in tools["authenticate_dingtalk"]("https://x", port="not-a-number")
    assert not dingtalk_mod._config.path.exists()


def test_authenticate_rejects_out_of_range_port() -> None:
    """Out-of-range ports are rejected without mutating state or persisting."""
    agent = DingTalkAgent()
    tools = tools_by_name(agent)
    for bad_port in ("0", "-1", "65536", "999999"):
        result = tools["authenticate_dingtalk"]("https://x", port=bad_port)
        assert "1..65535" in result
    assert not dingtalk_mod._config.path.exists()
    assert agent._is_authenticated() is False


def test_fresh_agent_loads_persisted_config() -> None:
    """A new agent instance picks up the persisted config."""
    agent = DingTalkAgent()
    tools = tools_by_name(agent)
    tools["authenticate_dingtalk"]("https://x?access_token=1", secret="s")
    fresh = DingTalkAgent()
    assert fresh._is_authenticated() is True
    assert fresh._backend._secret == "s"


def test_post_message_shape_and_signed_query(receiver: JsonWebhookServer) -> None:
    """post_message sends the DingTalk text payload with a valid HMAC signature."""
    agent = DingTalkAgent()
    tools = tools_by_name(agent)
    tools["authenticate_dingtalk"](_webhook_url(receiver), secret="SECret123")

    before_ms = int(time.time() * 1000)
    raw = agent._backend.post_message("hello 团队", at_mobiles="123, 456", at_all=True)
    after_ms = int(time.time() * 1000)
    result = json.loads(raw)
    assert result["ok"] is True

    req = receiver.requests[-1]
    assert req["json"] == {
        "msgtype": "text",
        "text": {"content": "hello 团队"},
        "at": {"atMobiles": ["123", "456"], "isAtAll": True},
    }
    assert req["query"]["access_token"] == ["testtoken"]
    timestamp = req["query"]["timestamp"][0]
    assert before_ms <= int(timestamp) <= after_ms
    assert req["query"]["sign"][0] == _dingtalk_sign("SECret123", timestamp)


def test_post_markdown_shape(receiver: JsonWebhookServer) -> None:
    """post_markdown sends the DingTalk markdown payload."""
    agent = DingTalkAgent()
    tools = tools_by_name(agent)
    tools["authenticate_dingtalk"](_webhook_url(receiver), secret="s2")

    assert json.loads(agent._backend.post_markdown("Title", "# body"))["ok"] is True
    req = receiver.requests[-1]
    assert req["json"] == {"msgtype": "markdown", "markdown": {"title": "Title", "text": "# body"}}
    assert req["query"]["sign"][0] == _dingtalk_sign("s2", req["query"]["timestamp"][0])


def test_send_message_unsigned_without_secret(receiver: JsonWebhookServer) -> None:
    """Without a secret, send_message posts to the raw webhook URL."""
    agent = DingTalkAgent()
    tools = tools_by_name(agent)
    tools["authenticate_dingtalk"](_webhook_url(receiver))

    agent._backend.send_message("ignored-channel", "plain text")
    req = receiver.requests[-1]
    assert req["json"] == {"msgtype": "text", "text": {"content": "plain text"}}
    assert "timestamp" not in req["query"]
    assert "sign" not in req["query"]


def test_errcode_nonzero_raises_and_tools_report(receiver: JsonWebhookServer) -> None:
    """A non-zero errcode raises from send_message and yields ok:false tools."""
    agent = DingTalkAgent()
    tools = tools_by_name(agent)
    tools["authenticate_dingtalk"](_webhook_url(receiver))
    receiver.response_body = {"errcode": 310000, "errmsg": "sign not match"}

    with pytest.raises(RuntimeError, match="310000"):
        agent._backend.send_message("", "boom")
    assert json.loads(agent._backend.post_message("boom"))["ok"] is False
    assert json.loads(agent._backend.post_markdown("t", "boom"))["ok"] is False


def _post_callback(port: int, payload: dict[str, Any], headers: dict[str, str]) -> int:
    """POST a raw outgoing-robot callback to the embedded server."""
    resp = requests.post(f"http://127.0.0.1:{port}/", json=payload, headers=headers, timeout=10)
    return resp.status_code


def test_inbound_callback_signed_queue_and_poll() -> None:
    """A correctly signed callback is queued, normalized, and pollable."""
    with _connected_backend(
        {
            "webhook_url": "https://oapi.dingtalk.com/robot/send?access_token=x",
            "secret": "",
            "outgoing_token": "OUTtoken",
        }
    ) as (backend, port):
        ts = str(int(time.time() * 1000))
        payload = {
            "createAt": 1700000000000,
            "senderStaffId": "staff42",
            "senderId": "raw-id",
            "senderNick": "Alice",
            "conversationId": "cidABC",
            "text": {"content": "@bot do the thing"},
        }
        status = _post_callback(
            port, payload, {"timestamp": ts, "sign": _dingtalk_sign("OUTtoken", ts)}
        )
        assert status == 200

        messages, oldest = backend.poll_messages("cidABC", "0")
        assert oldest == "0"
        assert messages == [
            {
                "ts": "1700000000000",
                "user": "staff42",
                "username": "Alice",
                "text": "@bot do the thing",
                "channel_id": "cidABC",
            }
        ]


def test_inbound_callback_bad_sign_and_stale_timestamp_rejected() -> None:
    """Wrong signatures and >1h-old timestamps get 401 and are not queued."""
    with _connected_backend(
        {"webhook_url": "https://x?access_token=1", "secret": "", "outgoing_token": "OUTtoken"}
    ) as (backend, port):
        payload = {"conversationId": "c", "text": {"content": "hi"}}
        ts = str(int(time.time() * 1000))
        assert _post_callback(port, payload, {"timestamp": ts, "sign": "bogus"}) == 401
        assert _post_callback(port, payload, {"timestamp": "not-a-number", "sign": "x"}) == 401
        stale = str(int(time.time() * 1000) - 2 * 3600 * 1000)
        assert (
            _post_callback(
                port, payload, {"timestamp": stale, "sign": _dingtalk_sign("OUTtoken", stale)}
            )
            == 401
        )
        messages, _ = backend.poll_messages("", "0")
        assert messages == []


def test_inbound_callback_unverified_when_no_token_and_channel_filter() -> None:
    """Without outgoing_token callbacks are accepted; poll filters by channel."""
    with _connected_backend(
        {"webhook_url": "https://x?access_token=1", "secret": "", "outgoing_token": ""}
    ) as (backend, port):
        for cid, sender in (("c1", "u1"), ("c2", "u2")):
            payload = {
                "createAt": 1,
                "senderId": sender,
                "senderNick": sender,
                "conversationId": cid,
                "text": {"content": "hi"},
            }
            assert _post_callback(port, payload, {}) == 200
        messages, _ = backend.poll_messages("c2", "0")
        assert [m["channel_id"] for m in messages] == ["c2"]
        assert messages[0]["user"] == "u2"


def test_inbound_callback_bad_content_length_handled_and_server_stays_up() -> None:
    """Bad Content-Length values get 400/413 without an unbounded read.

    Negative, non-decimal, missing, and >1 MiB Content-Length headers are
    rejected before the body is read, and the server keeps serving valid
    signed callbacks afterwards.
    """
    with _connected_backend(
        {"webhook_url": "https://x?access_token=1", "secret": "", "outgoing_token": "OUTtoken"}
    ) as (backend, port):
        assert raw_post_status(port, "Content-Length: -1\r\n") == 400
        assert raw_post_status(port, "Content-Length: nope\r\n") == 400
        assert raw_post_status(port, "") == 400  # no Content-Length at all
        assert raw_post_status(port, f"Content-Length: {2 * 1024 * 1024}\r\n") == 413

        ts = str(int(time.time() * 1000))
        payload = {
            "createAt": 1,
            "senderId": "u1",
            "senderNick": "U1",
            "conversationId": "c1",
            "text": {"content": "still alive"},
        }
        status = _post_callback(
            port, payload, {"timestamp": ts, "sign": _dingtalk_sign("OUTtoken", ts)}
        )
        assert status == 200
        messages, _ = backend.poll_messages("c1", "0")
        assert [m["text"] for m in messages] == ["still alive"]


def test_callback_acknowledged_after_the_last_poll_reaches_the_next_backend() -> None:
    """A 200 means the message is in the account's inbox file: the next tick's poll finds it.

    A gateway tick polls once and then works for minutes with the
    listener still up; what the listener acknowledged meanwhile sat in a
    queue of the backend object and went with it.
    """
    with _connected_backend({"webhook_url": "https://x?access_token=1"}) as (backend, port):
        payload = {"senderId": "u1", "conversationId": "c1", "text": {"content": "run this"}}
        assert backend.poll_messages("c1", "0")[0] == []  # the tick's only poll
        assert [_post_callback(port, payload, {}) for _ in range(3)] == [200] * 3
        fresh = DingTalkChannelBackend()
        polled = fresh.poll_messages("c1", "0", limit=2)[0]
        polled += fresh.poll_messages("c1", "0", limit=2)[0]  # beyond the limit: the next poll
        assert [m["text"] for m in polled] == ["run this"] * 3
        inbox = dingtalk_mod._config.account_path("inbox.json")
        assert fresh.poll_messages("", "0")[0] == [] and not inbox.exists()
        # A full inbox keeps nothing more, so nothing more is acknowledged: DingTalk sends it again.
        with account_inbox(dingtalk_mod._config) as kept:
            kept.extend({"channel_id": "c1"} for _ in range(1000))
        assert _post_callback(port, payload, {}) == 503
        # Clearing the configuration drops what no poll took and keeps nothing after it.
        tools_by_name(DingTalkAgent())["clear_dingtalk_auth"]()
        assert not inbox.exists()
        assert _post_callback(port, payload, {}) == 503 and not inbox.exists()


def test_listener_keeps_nothing_for_a_configuration_that_replaced_its_own() -> None:
    """A callback is kept only for the sign-in its listener was started with.

    The check was that some configuration is stored: a listener that
    outlived a new sign-in put its message into the new one's inbox.  A
    sign-in over a stored configuration takes that one's kept messages too.
    """
    payload = {"senderId": "u1", "conversationId": "c1", "text": {"content": "old"}}
    tools = tools_by_name(DingTalkAgent())
    with _connected_backend({"webhook_url": "https://x?access_token=1"}) as (_, port):
        assert _post_callback(port, payload, {}) == 200
        tools["authenticate_dingtalk"]("https://y?access_token=2")  # replaces it, no clear
        assert _post_callback(port, payload, {}) == 503
        tools["clear_dingtalk_auth"]()
        tools["authenticate_dingtalk"]("https://y?access_token=2")
        assert _post_callback(port, payload, {}) == 503
        assert DingTalkChannelBackend().poll_messages("", "0")[0] == []
    current = DingTalkChannelBackend()  # a listener of the stored sign-in keeps its callbacks
    try:
        port = connect_on_ephemeral_port(dingtalk_mod._config, current, "_webhook_server")
        assert _post_callback(port, payload, {}) == 200
    finally:
        current.disconnect()
    assert len(_next_tick_backend().poll_messages("c1", "0")[0]) == 1


def test_callback_read_across_a_reconnect_is_kept_for_the_listener_that_accepted_it() -> None:
    """A request belongs to the sign-in its listener was started with.

    The handler read the sign-in of its backend once the body was whole.  A
    reconnect of that backend to a new sign-in changed it under a request the
    old listener was still reading, whose message went into the new inbox.
    """
    message = json.dumps(
        {"senderId": "u1", "conversationId": "c1", "text": {"content": "old"}}
    ).encode()
    head = b"POST / HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(message)
    with _connected_backend({"webhook_url": "https://x?access_token=1"}) as (backend, port):
        with socket.create_connection(("127.0.0.1", port), timeout=10) as peer:
            peer.sendall(head + message[:-1])
            # Connections are accepted in their order: the one above has its handler by now.
            assert raw_post_status(port, "") == 400
            tools_by_name(DingTalkAgent())["authenticate_dingtalk"]("https://y?access_token=2")
            connect_on_ephemeral_port(dingtalk_mod._config, backend, "_webhook_server")
            peer.sendall(message[-1:])
            assert peer.recv(1024).split()[1] == b"503"
        assert backend.poll_messages("", "0")[0] == []


def test_poll_of_a_replaced_sign_in_leaves_the_inbox_of_the_new_one() -> None:
    """A backend whose sign-in was replaced takes nothing and drops nothing.

    Only the keeping of a callback looked at the sign-in: the poll of a tick
    that had connected before the replacement discarded the new sign-in's
    messages as another conversation's, or returned them as its own.
    """
    payload = {"senderId": "u1", "conversationId": "cB", "text": {"content": "new"}}
    with _connected_backend({"webhook_url": "https://x?access_token=1"}) as (stale, _):
        tools_by_name(DingTalkAgent())["authenticate_dingtalk"]("https://y?access_token=2")
        current = DingTalkChannelBackend()
        try:
            port = connect_on_ephemeral_port(dingtalk_mod._config, current, "_webhook_server")
            assert [_post_callback(port, payload, {}) for _ in range(2)] == [200, 200]
        finally:
            current.disconnect()
        assert stale.poll_messages("cA", "0")[0] == []
        assert len(current.poll_messages("cB", "0", limit=1)[0]) == 1
        assert stale.poll_messages("", "0")[0] == []
        # Another tick of the same sign-in takes what the first one left.
        assert [m["text"] for m in _next_tick_backend().poll_messages("cB", "0")[0]] == ["new"]


def test_messages_left_by_a_stopped_sign_in_are_not_handed_to_the_next_one() -> None:
    """A kept message is taken only by the sign-in it was received for.

    A sign-in saves the configuration and then removes the inbox of the one
    it replaces.  Stopped in between, it left that inbox to the new sign-in,
    whose first poll returned the old messages.
    """
    payload = {"senderId": "u1", "conversationId": "c1", "text": {"content": "old"}}
    config = dingtalk_mod._config
    with _connected_backend({"webhook_url": "https://x?access_token=1"}) as (_, port):
        assert _post_callback(port, payload, {}) == 200
    # What the stopped sign-in leaves: its configuration saved, the old inbox still there.
    config.save({"webhook_url": "https://y?access_token=2", "port": "0", "sign_in": "next"})
    assert config.account_path("inbox.json").exists()
    assert _next_tick_backend().poll_messages("", "0")[0] == []
    assert not config.account_path("inbox.json").exists()


def test_clear_takes_a_configuration_and_its_inbox_together() -> None:
    """A clear leaves no configuration without the message that was kept for it.

    The clear is held where it asks for the lock of the inbox.  It had
    removed the configuration by then, so a sign-in and its callback
    that came meanwhile were stored, and the clear went on to delete the
    message kept for the new configuration.  It now takes that lock first.
    """
    payload = {"senderId": "u1", "conversationId": "c1", "text": {"content": "kept"}}
    config = dingtalk_mod._config
    config.save({"webhook_url": "https://x?access_token=1"})
    hold = HoldAt(config_lock_path.__code__, path=config.account_path("inbox.json"))
    with traced_worker(hold) as pool:
        clearing = pool.submit(tools_by_name(DingTalkAgent())["clear_dingtalk_auth"])
        assert hold.held.wait(10)
        with _connected_backend({"webhook_url": "https://y?access_token=2"}) as (_, port):
            assert _post_callback(port, payload, {}) == 200
        hold.release.set()
        clearing.result(timeout=10)
    kept = DingTalkChannelBackend().poll_messages("", "0")[0]
    assert bool(kept) == config.path.exists()


def _answer(peer: socket.socket) -> bytes:
    """What the server answered on *peer*: nothing when it closed or reset the connection."""
    try:
        return peer.recv(1024)
    except ConnectionError:
        return b""


def test_cut_short_or_malformed_callback_is_not_acknowledged() -> None:
    """Only a callback whose message was kept is answered 200."""
    message = json.dumps(
        {"senderId": "u1", "conversationId": "c1", "text": {"content": "whole"}}
    ).encode()
    head = b"POST / HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(message)
    with _connected_backend({"webhook_url": "https://x?access_token=1"}) as (backend, port):
        assert backend._webhook_server is not None
        backend._webhook_server.connection_timeout = 0.5
        with socket.create_connection(("127.0.0.1", port), timeout=10) as peer:
            peer.sendall(b"POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc")
            assert peer.recv(1024) == b""  # a sender that stalls is closed without a status
        with socket.create_connection(("127.0.0.1", port), timeout=10) as peer:
            # A sender that never stalls for the timeout but takes longer than it for the body:
            # a byte every 0.1 s, never the last one, until the server closes.  The handler
            # may start late; its deadline ends the read long before the bytes run out.
            peer.sendall(head)
            sent = 0
            with contextlib.suppress(ConnectionError):  # the server closes meanwhile
                while sent < len(message) - 1 and not select.select([peer], [], [], 0.1)[0]:
                    peer.sendall(message[sent : sent + 1])
                    sent += 1
            assert sent < len(message) - 1 and _answer(peer) == b""
        # The sender is gone one byte before the body is whole: what came is a whole message.
        assert half_closed_post_status(port, "", message) == 400
        for body in (b"not json", b"[1]", b'{"text": "no object"}'):
            url = f"http://127.0.0.1:{port}/"
            assert requests.post(url, data=body, timeout=10).status_code == 400
        assert backend.poll_messages("", "0")[0] == []


def test_connect_fails_without_config() -> None:
    """connect() fails cleanly when no config is persisted."""
    backend = DingTalkChannelBackend()
    assert backend.connect() is False
    assert "No DingTalk config" in backend.connection_info

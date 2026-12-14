# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the Weixin (WeChat Official Account) channel agent.

No mocks or test doubles: a real in-process HTTP server emulates the
WeChat API (token + custom-send + user-info endpoints), and the
backend's own callback server is exercised with real HTTP requests.
Config state is isolated per test by ``isolated_kiss_home``.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlparse

import pytest
import requests

from kiss.agents.third_party_agents._account_inbox import account_inbox
from kiss.agents.third_party_agents._channel_agent_utils import (
    ChannelRunner,
    config_file_lock,
    load_channel_state,
    write_private_file,
)
from kiss.agents.third_party_agents.weixin.weixin_sea import (
    WeixinAgent,
    WeixinChannelBackend,
    _config,
    _keep_xml_message,
    _make_backend,
)
from kiss.tests.agents.third_party_agents.conftest import connect_on_ephemeral_port
from kiss.tests.agents.third_party_agents.muse_test_utils import tools_by_name, wait_until
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    half_closed_post_status,
    raw_post_status,
    serve_recording,
)
from kiss.tests.server.pause import Pause, any_call

pytestmark = pytest.mark.usefixtures("isolated_kiss_home")


def _signed_params(ts: str = "1712345678", nonce: str = "n0nce") -> dict[str, str]:
    """Build valid signature query parameters for the 'cbtok' callback token."""
    sig = hashlib.sha1("".join(sorted(["cbtok", ts, nonce])).encode()).hexdigest()
    return {"signature": sig, "timestamp": ts, "nonce": nonce}


class _WeixinApi(RecordingServer):
    """Recording server with the emulated WeChat API's response knobs.

    ``sent_payloads`` holds the JSON bodies POSTed to the custom-send
    endpoint; ``queries`` the query parameters of every request.
    """

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        self.sent_payloads: list[dict[str, Any]] = []
        self.queries: list[dict[str, list[str]]] = []
        self.token_hits = 0
        self.token_gate: threading.Event | None = None  # a token request waits for it
        self.send_errcode = 0
        self.send_http_status = 200


class _WeixinApiHandler(RecordingHandler):
    """Emulates the WeChat Official Account HTTP API."""

    @property
    def api(self) -> _WeixinApi:
        """The owning emulator server."""
        return cast(_WeixinApi, self.server)

    def _token_ok(self, params: dict[str, list[str]]) -> bool:
        """Answer the real API's 40001 error unless the access token is ours."""
        if params.get("access_token") == ["WXTOKEN"]:
            return True
        self._json(200, {"errcode": 40001, "errmsg": f"invalid credential {params}"})
        return False

    def do_GET(self) -> None:  # noqa: N802
        """Serve the token and user-info endpoints."""
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        self.api.queries.append(params)
        if parsed.path == "/cgi-bin/token":
            self.api.token_hits += 1
            if self.api.token_gate is not None:
                self.api.token_gate.wait(10.0)
            self._json(200, {"access_token": "WXTOKEN", "expires_in": 7200})
        elif parsed.path == "/cgi-bin/user/info":
            if self._token_ok(params):
                self._json(200, {"openid": params.get("openid", [""])[0], "nickname": "Alice"})
        else:
            self._json(404, {"errcode": 404, "errmsg": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        """Serve the custom-send endpoint."""
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        self.api.queries.append(params)
        body = json.loads(self._read_raw().decode("utf-8"))
        if parsed.path == "/cgi-bin/message/custom/send":
            if not self._token_ok(params):
                return
            self.api.sent_payloads.append(body)
            if self.api.send_http_status != 200:
                self._json(self.api.send_http_status, {})
            elif self.api.send_errcode:
                self._json(200, {"errcode": self.api.send_errcode, "errmsg": "denied"})
            else:
                self._json(200, {"errcode": 0, "errmsg": "ok"})
        else:
            self._json(404, {"errcode": 404, "errmsg": "not found"})


@pytest.fixture()
def api() -> Iterator[_WeixinApi]:
    """Run the emulated WeChat API server for the duration of a test."""
    yield from serve_recording(_WeixinApiHandler, _WeixinApi)


def _authenticated_agent(
    api_base: str = "", port: str = "", callback_token: str = "cbtok"
) -> WeixinAgent:
    """Authenticate a fresh agent against the given API base."""
    agent = WeixinAgent()
    tools = tools_by_name(agent)
    result = tools["authenticate_weixin"](
        appid="wx_app",
        appsecret="wx_secret",
        callback_token=callback_token,
        port=port,
        api_base=api_base,
    )
    assert json.loads(result)["ok"] is True
    return agent


def _connected_backend(callback_token: str = "cbtok") -> tuple[WeixinChannelBackend, int]:
    """Authenticate and connect the callback backend on an ephemeral port.

    ``authenticate_weixin`` deliberately rejects port ``"0"``, so after
    authenticating, the persisted config's port is rewritten to ``"0"``
    directly; the public ``connect()`` then binds an OS-assigned port
    in the server that keeps it (no reserve-close-rebind race), and the
    really bound port is read back from the live server.
    """
    _authenticated_agent(api_base="http://127.0.0.1:1/", callback_token=callback_token)
    backend = WeixinChannelBackend()
    return backend, connect_on_ephemeral_port(_config, backend, "_callback_server")


def test_auth_trio_persistence() -> None:
    """authenticate persists 0600 config; check reports it; clear removes it.

    The fresh-agent auth-trio contract is pinned for every channel by
    test_base_channel_agent.py; only the name and the unconfigured check
    wording (checked after clear) are channel-specific.
    """
    agent = _authenticated_agent(api_base="http://127.0.0.1:1/")
    assert agent.name == "Weixin Agent"
    assert _config.path.exists()
    if sys.platform != "win32":
        assert _config.path.stat().st_mode & 0o777 == 0o600
    saved = json.loads(_config.path.read_text())
    assert saved["appid"] == "wx_app"
    assert saved["api_base"] == "http://127.0.0.1:1"

    tools = tools_by_name(agent)
    check = json.loads(tools["check_weixin_auth"]())
    assert check["ok"] is True and check["appid"] == "wx_app"
    assert {"send_text_message", "get_user_info"} <= set(tools)

    assert "cleared" in tools["clear_weixin_auth"]().lower()
    assert not _config.path.exists()
    assert agent._is_authenticated() is False
    assert "not configured" in tools["check_weixin_auth"]().lower()


def test_send_reuses_cached_token(api: _WeixinApi) -> None:
    """Two sends fetch the access token only once (in-memory cache)."""
    agent = _authenticated_agent(api_base=api.base_url)
    backend = agent._backend
    assert json.loads(backend.send_text_message("openid1", "hi"))["ok"] is True
    assert json.loads(backend.send_text_message("openid2", "there"))["ok"] is True
    assert api.token_hits == 1
    assert api.queries[0] == {
        "grant_type": ["client_credential"],
        "appid": ["wx_app"],
        "secret": ["wx_secret"],
    }
    assert api.queries[1:] == [{"access_token": ["WXTOKEN"]}] * 2
    assert len(api.sent_payloads) == 2
    assert api.sent_payloads[0] == {
        "touser": "openid1",
        "msgtype": "text",
        "text": {"content": "hi"},
    }


def test_token_cache_belongs_to_the_configured_account(api: _WeixinApi) -> None:
    """Another account fetches its own token; one fetched for a cleared account is not kept."""
    agent = _authenticated_agent(api_base=api.base_url)
    backend = agent._backend
    tools = tools_by_name(agent)
    assert json.loads(backend.send_text_message("openid1", "hi"))["ok"] is True
    other = tools["authenticate_weixin"](appid="wx_other", appsecret="s2", api_base=api.base_url)
    assert json.loads(other)["ok"] is True
    assert json.loads(backend.send_text_message("openid1", "hi"))["ok"] is True
    assert [q["appid"] for q in api.queries if "appid" in q] == [["wx_app"], ["wx_other"]]

    # The configuration is cleared while a refresh is under way: the clear does not
    # wait for it, and the token that then arrives is not the next account's.
    again = tools["authenticate_weixin"]("wx_app", "wx_secret", api_base=api.base_url)
    assert json.loads(again)["ok"] is True
    api.token_gate = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        sending = pool.submit(backend.send_text_message, "openid1", "hi")
        assert wait_until(lambda: api.token_hits == 3)
        assert "cleared" in tools["clear_weixin_auth"]().lower()
        api.token_gate.set()
        assert json.loads(sending.result())["ok"] is True  # the send that had begun completes
    assert json.loads(tools["authenticate_weixin"]("wx_new", "s3", api_base=api.base_url))["ok"]
    assert json.loads(backend.send_text_message("openid1", "hi"))["ok"] is True
    assert api.token_hits == 4


def test_send_message_raises_on_errcode(api: _WeixinApi) -> None:
    """send_message raises RuntimeError when the API reports an errcode."""
    agent = _authenticated_agent(api_base=api.base_url)
    api.send_errcode = 45015
    with pytest.raises(RuntimeError, match="45015"):
        agent._backend.send_message("openid1", "hi")
    err = json.loads(agent._backend.send_text_message("openid1", "hi"))
    assert err["ok"] is False and "45015" in err["error"]


def test_get_user_info(api: _WeixinApi) -> None:
    """get_user_info returns the profile from the user-info endpoint."""
    agent = _authenticated_agent(api_base=api.base_url)
    result = json.loads(agent._backend.get_user_info("openid9"))
    assert result["ok"] is True
    assert api.queries[-1] == {"access_token": ["WXTOKEN"], "openid": ["openid9"], "lang": ["en"]}
    assert result["user"]["openid"] == "openid9"
    assert result["user"]["nickname"] == "Alice"


def test_callback_verification_and_inbound_xml() -> None:
    """The callback server handles GET verification and normalizes POST XML."""
    backend, port = _connected_backend()
    try:
        url = f"http://127.0.0.1:{port}/"
        resp = requests.get(url, params={**_signed_params(), "echostr": "e-c-h-o"}, timeout=10)
        assert resp.status_code == 200 and resp.text == "e-c-h-o"

        bad = requests.get(
            url,
            params={**_signed_params(), "signature": "0" * 40, "echostr": "x"},
            timeout=10,
        )
        assert bad.status_code == 401

        xml = (
            "<xml><ToUserName><![CDATA[gh_acct]]></ToUserName>"
            "<FromUserName><![CDATA[openid42]]></FromUserName>"
            "<CreateTime>1712345678</CreateTime>"
            "<MsgType><![CDATA[text]]></MsgType>"
            "<Content><![CDATA[hello kiss]]></Content>"
            "<MsgId>9001</MsgId></xml>"
        )
        posted = requests.post(url, params=_signed_params(), data=xml.encode("utf-8"), timeout=10)
        assert posted.status_code == 200 and posted.text == "success"

        dtd = '<?xml version="1.0"?><!DOCTYPE xml [<!ENTITY x "y">]><xml></xml>'
        assert (
            requests.post(url, params=_signed_params(), data=dtd.encode(), timeout=10).status_code
            == 200
        )
        assert (
            requests.post(
                url, params=_signed_params(), data=b"not xml at all", timeout=10
            ).status_code
            == 200
        )

        messages, _ = backend.poll_messages("", "0")
        assert messages == [
            {
                "ts": "1712345678",
                "user": "openid42",
                "text": "hello kiss",
                "channel_id": "openid42",
                "msg_type": "text",
                "msg_id": "9001",
            }
        ]
    finally:
        backend.disconnect()


def test_callback_post_requires_signature_when_token_configured() -> None:
    """Unsigned or badly signed POSTs are rejected with 401 and never queued."""
    backend, port = _connected_backend()
    try:
        url = f"http://127.0.0.1:{port}/"
        xml = b"<xml><FromUserName>evil</FromUserName><Content>inject</Content></xml>"
        unsigned = requests.post(url, data=xml, timeout=10)
        assert unsigned.status_code == 401
        bad = requests.post(
            url,
            params={"signature": "0" * 40, "timestamp": "1712345678", "nonce": "n0nce"},
            data=xml,
            timeout=10,
        )
        assert bad.status_code == 401
        # An unsigned probe with a thousands-of-digits Content-Length
        # must still get the 401 (not a raw connection close from an
        # unguarded int() past the integer-string conversion limit).
        assert raw_post_status(port, f"Content-Length: {'9' * 5000}\r\n") == 401
        messages, _ = backend.poll_messages("", "0")
        assert messages == []
    finally:
        backend.disconnect()


def test_callback_post_without_token_allows_unsigned() -> None:
    """With no callback token configured, unsigned POSTs are still queued."""
    backend, port = _connected_backend(callback_token="")
    try:
        xml = (
            "<xml><FromUserName>openid7</FromUserName><CreateTime>1</CreateTime>"
            "<MsgType>text</MsgType><Content>hi</Content><MsgId>42</MsgId></xml>"
        )
        posted = requests.post(f"http://127.0.0.1:{port}/", data=xml.encode(), timeout=10)
        assert posted.status_code == 200
        messages, _ = backend.poll_messages("", "0")
        assert len(messages) == 1 and messages[0]["msg_id"] == "42"
    finally:
        backend.disconnect()


def _post_message(port: int, n: int) -> int:
    """POST message ``m<n>`` of openid7 to the callback listener; return the HTTP status."""
    xml = f"<xml><FromUserName>openid7</FromUserName><Content>m{n}</Content></xml>"
    return requests.post(f"http://127.0.0.1:{port}/", data=xml.encode(), timeout=10).status_code


def test_message_acknowledged_after_the_last_poll_reaches_the_next_backend() -> None:
    """A 200 means the message is in the account's inbox file: the next tick's backend polls it.

    A gateway tick polls once and then works for minutes with the
    listener still up; what the listener acknowledged meanwhile sat in a
    queue of the backend object and went with it.
    """
    backend, port = _connected_backend(callback_token="")
    inbox = _config.account_path("inbox.json")
    try:
        assert backend.poll_messages("", "0")[0] == []  # the tick's only poll
        assert [_post_message(port, n) for n in range(3)] == [200] * 3
        fresh = WeixinChannelBackend()
        polled = fresh.poll_messages("openid7", "0", limit=2)[0]
        polled += fresh.poll_messages("openid7", "0", limit=2)[0]  # beyond the limit: next poll
        assert [m["text"] for m in polled] == ["m0", "m1", "m2"]
        assert fresh.poll_messages("", "0")[0] == [] and not inbox.exists()

        # A full inbox keeps nothing more, so nothing more is acknowledged: WeChat sends it again.
        with account_inbox(_config) as kept:
            kept.extend({"channel_id": "openid7"} for _ in range(1000))
        assert _post_message(port, 3) == 503
        # Signing out drops what no poll took, and nothing is kept for a cleared configuration.
        tools_by_name(WeixinAgent())["clear_weixin_auth"]()
        assert not inbox.exists()
        assert _post_message(port, 4) == 503
        assert not inbox.exists()
    finally:
        backend.disconnect()


def test_callback_post_bad_content_length() -> None:
    """Missing/negative/non-decimal Content-Length gets 400; oversized gets 413."""
    backend, port = _connected_backend(callback_token="")
    try:
        assert raw_post_status(port, "") == 400
        assert raw_post_status(port, "Content-Length: -5\r\n") == 400
        assert raw_post_status(port, "Content-Length: 12abc\r\n") == 400
        # Thousands of digits: unguarded int() would raise past
        # Python's integer-string conversion limit (4300 digits) and
        # kill the handler with no response instead of a 400.
        assert raw_post_status(port, f"Content-Length: {'9' * 5000}\r\n") == 400
        assert raw_post_status(port, f"Content-Length: {2 * 1024 * 1024}\r\n") == 413
        messages, _ = backend.poll_messages("", "0")
        assert messages == []
    finally:
        backend.disconnect()


def test_send_fails_on_http_error_status(api: _WeixinApi) -> None:
    """A non-200 HTTP response is a failure even when the body has no errcode."""
    agent = _authenticated_agent(api_base=api.base_url)
    api.send_http_status = 500
    err = json.loads(agent._backend.send_text_message("openid1", "hi"))
    assert err["ok"] is False and "HTTP 500" in err["error"]
    with pytest.raises(RuntimeError, match="HTTP 500"):
        agent._backend.send_message("openid1", "hi")


def test_authenticate_rejects_invalid_port() -> None:
    """authenticate_weixin rejects non-numeric and out-of-range ports."""
    agent = WeixinAgent()
    authenticate = tools_by_name(agent)["authenticate_weixin"]
    for bad_port in ("abc", "0", "-1", "65536", "1.5", "1e3"):
        result = authenticate(appid="wx_app", appsecret="wx_secret", port=bad_port)
        assert "invalid port" in result.lower(), bad_port
        assert not _config.path.exists()
    assert json.loads(authenticate(appid="wx_app", appsecret="wx_secret", port="18085"))["ok"]


def test_poll_messages_filters_by_channel() -> None:
    """poll_messages keeps only messages for the requested channel_id."""
    backend = WeixinChannelBackend()
    with account_inbox(_config) as kept:
        kept.append({"ts": "1", "user": "a", "text": "t1", "channel_id": "a"})
        kept.append({"ts": "2", "user": "b", "text": "t2", "channel_id": "b"})
    messages, _ = backend.poll_messages("b", "0")
    assert [m["user"] for m in messages] == ["b"]


def test_connect_unconfigured_fails() -> None:
    """connect() fails cleanly when no config is stored."""
    backend = WeixinChannelBackend()
    assert backend.connect() is False
    assert "no weixin config" in backend.connection_info.lower()


def test_body_cut_short_by_the_sender_is_not_a_message() -> None:
    """A sender that ends its upload before the announced length gets 400; nothing is kept."""
    backend, port = _connected_backend(callback_token="")
    try:
        xml = b"<xml><FromUserName>openid7</FromUserName><Content>cut</Content></xml>"
        assert half_closed_post_status(port, "", xml) == 400
        assert backend.poll_messages("", "0")[0] == []
    finally:
        backend.disconnect()


class _StoppedAt(WeixinChannelBackend):
    """The production backend in a tick that is stopped (Ctrl-C) at one of its steps."""

    step = ""

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Stop the tick as its poll is over: the runner has saved nothing of the batch yet."""
        polled = super().poll_messages(channel_id, oldest, limit)
        if self.step == "polled":
            raise KeyboardInterrupt
        return polled

    def poll_saved(self) -> bool:
        """Stop the tick once the runner saved the batch: before or after it leaves the inbox."""
        if self.step == "saved":
            raise KeyboardInterrupt
        released = super().poll_saved()
        if self.step == "released":
            raise KeyboardInterrupt
        return released

    def send_typing(self, channel_id: str, thread_ts: str = "") -> None:
        """Stop the tick where the runner announces the task it is about to launch."""
        raise KeyboardInterrupt


@pytest.mark.parametrize("step", ["polled", "saved", "released", "first task"])
def test_batch_of_a_stopped_tick_is_returned_once_by_the_next_poll(
    tmp_path: Path, step: str
) -> None:
    """A polled batch is in the inbox or in the gateway's state wherever its tick ends.

    It leaves the inbox only once the runner has saved it in the state.
    A tick that ended between its poll and that save used to have it in
    neither: the poll had written the inbox without it, and messages a
    listener had answered 200 for were gone.  The next poll returns each
    message once: a batch that is still in the inbox of a tick that
    ended after the save is taken out there first.
    """
    backend, port = _connected_backend(callback_token="")
    state_path = tmp_path / "state.json"
    stopped = _StoppedAt()
    stopped.step = step
    runner = ChannelRunner(
        backend=stopped,
        channel_name="openid7",
        agent_name="Weixin Test",
        state_path=state_path,
    )
    try:
        assert [_post_message(port, n) for n in range(3)] == [200] * 3
        with pytest.raises(KeyboardInterrupt):
            runner.run_once()
        state = load_channel_state(state_path)
        parked = [] if step == "polled" else ["m0", "m1", "m2"]
        assert [m["text"] for m in state["pending_envelopes"]] == parked
        assert _post_message(port, 3) == 200  # received since
    finally:
        backend.disconnect()
    fresh = WeixinChannelBackend()
    fresh.bind_channel_state(state)
    polled = [fresh.poll_messages("openid7", "0", limit=2)[0] for _ in range(2)]
    assert [[m["text"] for m in batch] for batch in polled] == [["m0", "m1"], ["m2", "m3"]]
    assert fresh.poll_saved() and not fresh.poll_saved()  # the runner's step after its save
    assert state["pending_envelopes"] == [] and not _config.account_path("inbox.json").exists()


def test_clear_removes_config_and_inbox_as_one_step() -> None:
    """An older clear does not remove what was kept for a sign-in that came after it.

    The clear is held where it removes the inbox (the test has that
    file's lock, as a listener that keeps a message has): the sign-in
    of another agent is not saved meanwhile, so nothing is kept for it
    that the clear would then remove.
    """
    first, second = _authenticated_agent(), WeixinAgent()
    inbox = _config.account_path("inbox.json")
    kept_early = False
    with ThreadPoolExecutor(2) as pool:
        with config_file_lock(inbox):
            clear = pool.submit(tools_by_name(first)["clear_weixin_auth"])
            assert wait_until(lambda: not _config.path.exists())
            sign_in = pool.submit(
                tools_by_name(second)["authenticate_weixin"], appid="wx_b", appsecret="s"
            )
            wait([sign_in], timeout=1)
            if _config.path.exists():  # what the listener does with a message under this lock
                kept_early = True
                write_private_file(inbox, json.dumps([{"user": "openid7", "text": "early"}]))
        clear.result(10)
        assert json.loads(sign_in.result(10))["ok"] is True
    polled = WeixinChannelBackend().poll_messages("", "0")[0]
    assert [m["text"] for m in polled] == (["early"] if kept_early else [])


def test_what_was_received_for_a_cleared_sign_in_is_not_handed_on_as_the_next_ones(
    tmp_path: Path,
) -> None:
    """A callback, and a parked batch, belong to the sign-in they were received for.

    A request that was already checked when the account was cleared and
    another one configured was acknowledged and polled as the new
    account's; so was the batch a stopped tick had parked in its state.
    """
    backend, port = _connected_backend(callback_token="")
    state_path = tmp_path / "state.json"
    runner = ChannelRunner(
        backend=_StoppedAt(),  # at its first task
        channel_name="openid7",
        agent_name="Weixin Test",
        state_path=state_path,
    )
    tools = tools_by_name(WeixinAgent())
    try:
        assert _post_message(port, 0) == 200
        with pytest.raises(KeyboardInterrupt):
            runner.run_once()
        assert [m["text"] for m in load_channel_state(state_path)["pending_envelopes"]] == ["m0"]
        with ThreadPoolExecutor(1) as pool, Pause(_keep_xml_message.__code__, any_call) as pause:
            post = pool.submit(_post_message, port, 1)
            assert pause.paused.wait(10.0)  # checked against the first account, not kept yet
            tools["clear_weixin_auth"]()
            assert json.loads(tools["authenticate_weixin"](appid="wx_b", appsecret="s"))["ok"]
            pause.release()
            assert post.result(10) == 503
        fresh = _make_backend()
        fresh.bind_channel_state(load_channel_state(state_path))
        assert fresh.poll_messages("", "0")[0] == []
    finally:
        backend.disconnect()


def test_clear_waits_for_a_sign_in_that_is_being_published() -> None:
    """A sign-in is saved and published to its backend as one step for a clear of the agent.

    The sign-in is held where it publishes (the test has the backend's
    account lock): the clear starts only once it is published, so the
    backend does not keep a sign-in whose config the clear removed.
    """
    agent = WeixinAgent()
    tools = tools_by_name(agent)
    with ThreadPoolExecutor(2) as pool:
        with agent._backend._account_lock:
            sign_in = pool.submit(tools["authenticate_weixin"], appid="wx_c", appsecret="s")
            assert wait_until(_config.path.exists)
            clear = pool.submit(tools["clear_weixin_auth"])
            assert not wait_until(lambda: not _config.path.exists(), timeout=1)
        sign_in.result(10)
        clear.result(10)
    assert not _config.path.exists() and agent._is_authenticated() is False

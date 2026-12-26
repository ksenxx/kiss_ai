# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the WeCom channel agent — no mocks or test doubles.

Runs a real local HTTP server as the WeCom group-robot webhook
receiver to assert outbound payload shapes and error handling, and
verifies the auth-trio config persistence.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from functools import partial

import pytest

import kiss.agents.third_party_agents.wecom.wecom_sea as wecom_mod
from kiss.agents.third_party_agents.wecom.wecom_sea import (
    WeComAgent,
    WeComChannelBackend,
)
from kiss.tests.agents.third_party_agents.muse_test_utils import (
    held_at_config_lock,
    tools_by_name,
)
from kiss.tests.agents.third_party_agents.recording_http import (
    JsonWebhookServer,
    RecordingHandler,
    recording_server,
    serve_json_webhook,
)

_AUTH_TRIO = {"check_wecom_auth", "authenticate_wecom", "clear_wecom_auth"}


@pytest.fixture()
def receiver() -> Iterator[JsonWebhookServer]:
    """A running local webhook receiver, stopped after the test."""
    yield from serve_json_webhook()


def _webhook_url(receiver: JsonWebhookServer) -> str:
    return receiver.base_url + "/cgi-bin/webhook/send?key=testkey"


pytestmark = pytest.mark.usefixtures("isolated_kiss_home")


def test_authenticate_persists_and_clear_removes() -> None:
    """authenticate_wecom persists 0600 config; clear removes it.

    The fresh-agent auth-trio contract is pinned for every channel by
    test_base_channel_agent.py; only the name and the unconfigured check
    wording are channel-specific.
    """
    agent = WeComAgent()
    assert agent.name == "WeCom Agent"
    tools = tools_by_name(agent)
    assert "authenticate_wecom" in tools["check_wecom_auth"]()
    result = tools["authenticate_wecom"]("https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=k")
    assert json.loads(result)["ok"] is True

    path = wecom_mod._config.path
    assert path.exists()
    if sys.platform != "win32":
        assert (path.stat().st_mode & 0o777) == 0o600
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == {"webhook_url": "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=k"}

    assert agent._is_authenticated() is True
    tool_names = {t.__name__ for t in agent._get_tools()}
    assert {"post_message", "post_markdown"} <= tool_names
    assert json.loads(tools["check_wecom_auth"]())["ok"] is True

    assert "cleared" in tools["clear_wecom_auth"]().lower()
    assert not path.exists()
    assert agent._is_authenticated() is False
    assert {t.__name__ for t in agent._get_tools()} == _AUTH_TRIO | {"use_my_chrome"}


def test_sign_in_and_clear_wait_for_a_sign_in_change() -> None:
    """A sign-in or clear changes file and backend only together, under ``sign_in_change``.

    With the lock held by another step, neither tool touches the file or
    the live backend; once it is released each lands file and backend as
    one step, so a clear can never fall between a sign-in's publish and
    its save.
    """
    agent = WeComAgent()
    tools = tools_by_name(agent)
    path = wecom_mod._config.path
    lock = wecom_mod._config.account_path("sign_in")

    sign_in = partial(tools["authenticate_wecom"], "https://x?key=1")
    with held_at_config_lock(lock, sign_in) as signed_in:
        assert not path.exists() and agent._backend._webhook_url == ""
        assert not signed_in.done()
    assert json.loads(signed_in.result(timeout=10))["ok"] is True
    assert path.exists() and agent._backend._webhook_url == "https://x?key=1"

    with held_at_config_lock(lock, tools["clear_wecom_auth"]) as cleared:
        assert path.exists() and agent._backend._webhook_url == "https://x?key=1"
        assert not cleared.done()
    assert "cleared" in cleared.result(timeout=10).lower()
    assert not path.exists() and agent._backend._webhook_url == ""


def test_authenticate_rejects_empty_url() -> None:
    """An empty webhook URL is rejected without persisting config."""
    agent = WeComAgent()
    tools = tools_by_name(agent)
    assert "empty" in tools["authenticate_wecom"]("   ")
    assert not wecom_mod._config.path.exists()


def test_fresh_agent_loads_persisted_config() -> None:
    """A new agent instance picks up the persisted config."""
    agent = WeComAgent()
    tools = tools_by_name(agent)
    tools["authenticate_wecom"]("https://x?key=1")
    fresh = WeComAgent()
    assert fresh._is_authenticated() is True
    assert fresh._backend._webhook_url == "https://x?key=1"


def test_post_message_shape(receiver: JsonWebhookServer) -> None:
    """post_message sends the WeCom text payload with mentions."""
    agent = WeComAgent()
    tools = tools_by_name(agent)
    tools["authenticate_wecom"](_webhook_url(receiver))

    result = json.loads(agent._backend.post_message("hello 团队", mentioned_list="alice, @all"))
    assert result["ok"] is True
    assert receiver.requests[-1]["json"] == {
        "msgtype": "text",
        "text": {"content": "hello 团队", "mentioned_list": ["alice", "@all"]},
    }


def test_post_markdown_shape(receiver: JsonWebhookServer) -> None:
    """post_markdown sends the WeCom markdown payload."""
    agent = WeComAgent()
    tools = tools_by_name(agent)
    tools["authenticate_wecom"](_webhook_url(receiver))

    assert json.loads(agent._backend.post_markdown("# heading\n> quote"))["ok"] is True
    assert receiver.requests[-1]["json"] == {
        "msgtype": "markdown",
        "markdown": {"content": "# heading\n> quote"},
    }


def test_send_message_posts_text(receiver: JsonWebhookServer) -> None:
    """send_message posts a plain text payload, ignoring channel/thread."""
    agent = WeComAgent()
    tools = tools_by_name(agent)
    tools["authenticate_wecom"](_webhook_url(receiver))

    agent._backend.send_message("ignored-channel", "plain text", thread_ts="ignored")
    assert receiver.requests[-1]["json"] == {"msgtype": "text", "text": {"content": "plain text"}}


def test_errcode_nonzero_raises_and_tools_report(receiver: JsonWebhookServer) -> None:
    """A non-zero errcode raises from send_message and yields ok:false tools."""
    agent = WeComAgent()
    tools = tools_by_name(agent)
    tools["authenticate_wecom"](_webhook_url(receiver))
    receiver.response_body = {"errcode": 93000, "errmsg": "invalid webhook url"}

    with pytest.raises(RuntimeError, match="93000"):
        agent._backend.send_message("", "boom")
    assert json.loads(agent._backend.post_message("boom"))["ok"] is False
    assert json.loads(agent._backend.post_markdown("boom"))["ok"] is False


class _RawReplyHandler(RecordingHandler):
    """Answers every POST with 200 and the body the test put in ``reply``."""

    reply = ""

    def do_POST(self) -> None:  # noqa: N802
        self._read_raw()
        self._reply(200, self.reply)


def test_unreadable_acknowledgement_is_a_failed_send() -> None:
    """A 200 whose body is not WeCom's ``{"errcode": 0}`` acknowledgement is a failed send."""
    agent = WeComAgent()
    with recording_server(_RawReplyHandler) as server:
        tools_by_name(agent)["authenticate_wecom"](server.base_url + "/cgi-bin/webhook/send?key=k")
        for reply in ("<html>sign in</html>", "[]", '{"errmsg": "ok"}', '{"errcode": false}'):
            _RawReplyHandler.reply = reply
            with pytest.raises(RuntimeError, match="not a WeCom acknowledgement"):
                agent._backend.send_message("", "hello")
            assert json.loads(agent._backend.post_message("hello"))["ok"] is False
        _RawReplyHandler.reply = '{"errcode": 0, "errmsg": "ok"}'
        agent._backend.send_message("", "hello")
        assert json.loads(agent._backend.post_markdown("hello"))["ok"] is True


def test_poll_messages_returns_empty() -> None:
    """poll_messages always reports no messages (outbound-only adapter)."""
    backend = WeComChannelBackend()
    assert backend.poll_messages("any", "42") == ([], "42")


def test_connect_reflects_config_state() -> None:
    """connect() fails without config and succeeds after authenticate."""
    backend = WeComChannelBackend()
    assert backend.connect() is False
    assert "No WeCom config" in backend.connection_info

    agent = WeComAgent()
    tools = tools_by_name(agent)
    tools["authenticate_wecom"]("https://x?key=1")
    assert backend.connect() is True
    assert backend.connection_info == "WeCom configured"

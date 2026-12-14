# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for ChannelRunner.run_once() — no mocks or test doubles.

Tests the one-shot poll mode: run_once(), _has_bot_reply(), and the CLI
integration for ``--channel``.  Every Slack call goes through the real
``SlackChannelBackend`` to a local Web API emulator selected with the
supported ``KISS_SLACK_BASE_URL`` setting.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import pytest

from kiss.agents.third_party_agents import _kiss_web_launcher
from kiss.agents.third_party_agents._channel_agent_utils import (
    ChannelRunner,
    default_channel_state,
    save_channel_state,
)
from kiss.agents.third_party_agents.irc.irc_sea import IRCChannelBackend
from kiss.agents.third_party_agents.slack.slack_sea import (
    SlackChannelBackend,
    _save_token,
    main,
)
from kiss.tests.agents.third_party_agents.recording_daemon import serve_recording_daemon
from kiss.tests.agents.third_party_agents.recording_http import RecordingServer, recording_server
from kiss.tests.agents.third_party_agents.slack_invalid_auth import (
    InvalidAuthHandler,
    slack_method,
)

BOT_USER_ID = "U_BOT"
PARENT_TS = "1234.5678"
CHANNEL_ID = "C0AKYSNLB7W"


class _SlackThreadApiHandler(InvalidAuthHandler):
    """Local Slack Web API: ``auth.test`` succeeds, ``conversations.replies`` is scripted.

    ``replies`` is the JSON body returned for ``conversations.replies``;
    every other method answers ``invalid_auth`` like the parent.
    """

    replies: dict[str, Any] = {}

    def _respond(self) -> None:
        method = slack_method(self.path)
        if method not in ("auth.test", "conversations.replies"):
            super()._respond()
            return
        self.record_request(None)
        self._read_raw()
        if method == "auth.test":
            body: dict[str, Any] = {"ok": True, "user_id": BOT_USER_ID, "user": "bot", "team": "T1"}
        else:
            body = type(self).replies
        self._json(200, body)


@contextmanager
def _connected_slack_runner(
    monkeypatch: pytest.MonkeyPatch, replies: dict[str, Any]
) -> Iterator[tuple[ChannelRunner, RecordingServer]]:
    """Yield a ChannelRunner over a real, connected SlackChannelBackend.

    The backend talks to a loopback emulator whose
    ``conversations.replies`` answer is *replies*.
    """
    handler = type("_Handler", (_SlackThreadApiHandler,), {"replies": replies})
    with recording_server(handler) as server:
        monkeypatch.setenv("KISS_SLACK_BASE_URL", server.base_url)
        _save_token("xoxb-thread-test")
        backend = SlackChannelBackend()
        assert backend.connect() is True, backend.connection_info
        yield ChannelRunner(backend=backend, channel_name="test", agent_name="test"), server


def _replies_paths(server: RecordingServer) -> list[str]:
    """Return the recorded request paths other than the connect-time ``auth.test``."""
    return [r["path"] for r in server.requests if r["path"] != "/api/auth.test"]


class _ShortPageSlack(_SlackThreadApiHandler):
    """Slack for one channel whose thread pages are cut short of the limit asked for.

    ``conversations.history`` serves ``history``.  ``conversations.replies``
    serves the parent and, of its replies in ``threads`` (oldest first), at
    most ``page_cap`` from ``oldest`` on that come after ``cursor``; while more
    are left, ``next_cursor`` is the ``ts`` of the last one served, the way
    Slack documents a page it cut short.  Every other call but ``auth.test``
    is answered ``ok``, and the arguments of each (a form, or the JSON of
    ``chat.postMessage``) are recorded as its ``body``.
    """

    history: list[dict[str, Any]] = []
    threads: dict[str, list[dict[str, Any]]] = {}
    page_cap = 15

    def _respond(self) -> None:
        method = slack_method(self.path)
        if method == "auth.test":
            super()._respond()
            return
        raw = self._read_raw().decode()
        args = {key: values[0] for key, values in parse_qs(raw).items()}
        if raw.startswith("{"):
            args = json.loads(raw)
        self.record_request(args)
        body: dict[str, Any] = {"ok": True}
        if method == "conversations.history":
            body["messages"] = self.history
        elif method == "conversations.replies":
            oldest, after = float(args["oldest"]), float(args.get("cursor") or 0)
            unread = [
                reply
                for reply in self.threads[args["ts"]]
                if float(reply["ts"]) >= oldest and float(reply["ts"]) > after
            ]
            page = unread[: self.page_cap]
            more = len(unread) > len(page)
            body["messages"] = [{"user": "U_HUMAN", "ts": args["ts"], "text": "parent"}, *page]
            body["has_more"] = more
            body["response_metadata"] = {"next_cursor": page[-1]["ts"] if more else ""}
        self._json(200, body)


class TestRunOnceConnectFailure:
    """Tests for run_once() when backend connection fails."""

    def test_run_once_raises_on_connect_failure(self) -> None:
        """run_once() raises RuntimeError when backend.connect() returns False."""
        backend = SlackChannelBackend()
        poller = ChannelRunner(
            backend=backend,
            channel_name="test-channel",
            agent_name="test",
        )
        with pytest.raises(RuntimeError, match="Failed to connect"):
            poller.run_once()


class TestHasBotReply:
    """Tests for ChannelRunner._has_bot_reply() through the real Slack backend."""

    def test_backend_without_thread_polling_returns_false(self) -> None:
        """_has_bot_reply returns False when the backend has no poll_thread_messages.

        ``IRCChannelBackend`` is a real backend without thread support,
        so the runner's ``_poll_thread_fn`` is ``None``.
        """
        poller = ChannelRunner(backend=IRCChannelBackend(), channel_name="test", agent_name="test")
        assert poller._poll_thread_fn is None
        msg = {"ts": PARENT_TS, "reply_count": 5, "user": "U_HUMAN"}
        assert poller._has_bot_reply("C_TEST", msg) is False

    def test_zero_reply_count_does_not_poll(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """_has_bot_reply returns False without a Slack call when the message has no replies."""
        with _connected_slack_runner(monkeypatch, {"ok": True, "messages": []}) as (poller, server):
            msg = {"ts": PARENT_TS, "reply_count": 0, "user": "U_HUMAN"}
            assert poller._has_bot_reply("C_TEST", msg) is False
            assert _replies_paths(server) == []

    def test_no_ts_does_not_poll(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """_has_bot_reply returns False without a Slack call when the message has no ts."""
        with _connected_slack_runner(monkeypatch, {"ok": True, "messages": []}) as (poller, server):
            msg = {"reply_count": 3, "user": "U_HUMAN"}
            assert poller._has_bot_reply("C_TEST", msg) is False
            assert _replies_paths(server) == []

    def test_no_bot_reply_in_thread(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """_has_bot_reply returns False when the thread holds only human replies."""
        replies = {
            "ok": True,
            "messages": [
                {"user": "U_HUMAN", "ts": PARENT_TS, "text": "parent"},
                {"user": "U_OTHER_HUMAN", "ts": "1234.6000", "text": "ok"},
            ],
        }
        with _connected_slack_runner(monkeypatch, replies) as (poller, server):
            msg = {"ts": PARENT_TS, "reply_count": 1, "user": "U_HUMAN"}
            assert poller._has_bot_reply("C_TEST", msg) is False
            assert _replies_paths(server) == ["/api/conversations.replies"]

    def test_bot_reply_in_thread(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """_has_bot_reply returns True when the signed-in bot user posted in the thread."""
        replies = {
            "ok": True,
            "messages": [
                {"user": "U_HUMAN", "ts": PARENT_TS, "text": "parent"},
                {"user": BOT_USER_ID, "ts": "1234.7000", "text": "done"},
            ],
        }
        with _connected_slack_runner(monkeypatch, replies) as (poller, server):
            msg = {"ts": PARENT_TS, "reply_count": 1, "user": "U_HUMAN"}
            assert poller._has_bot_reply("C_TEST", msg) is True
            assert _replies_paths(server) == ["/api/conversations.replies"]

    def test_slack_error_returns_false(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """_has_bot_reply returns False when Slack answers conversations.replies with an error."""
        replies = {"ok": False, "error": "thread_not_found"}
        with _connected_slack_runner(monkeypatch, replies) as (poller, server):
            msg = {"ts": PARENT_TS, "reply_count": 1, "user": "U_HUMAN"}
            assert poller._has_bot_reply("C_TEST", msg) is False
            assert _replies_paths(server) == ["/api/conversations.replies"]


class TestThreadPagesCutShort:
    """A tick against a Slack that cuts its ``conversations.replies`` pages short."""

    def test_replies_past_a_short_page_are_read(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A page of fewer replies than asked for that names a next page is not the thread's end.

        One tick through the real Slack backend: a message whose thread has
        the bot's answer on its second page is not answered again, and a
        follow-up behind a first page of nothing but bot posts is answered.
        """
        progress = [
            {"user": BOT_USER_ID, "ts": f"{at}.000000", "text": "working"} for at in range(102, 117)
        ]
        chatter = [{"user": "U_ANN", "ts": f"{at}.000000", "text": "+1"} for at in range(201, 216)]
        question = {"user": "U_HUMAN", "ts": "200.000000", "text": "question", "reply_count": 16}
        served: dict[str, Any] = {
            "history": [question],
            "threads": {
                "100.000000": [*progress, {"user": "U_HUMAN", "ts": "150.000000", "text": "more"}],
                "200.000000": [*chatter, {"user": BOT_USER_ID, "ts": "216.000000", "text": "done"}],
            },
        }
        state_path = tmp_path / "state.json"
        state = default_channel_state()
        state["cursor"] = "151.000000"
        state["threads"]["100.000000"] = {
            "chat_id": "c1",
            "last_reply_ts": "101.000000",
            "updated_at": time.time(),
        }
        save_channel_state(state_path, state)
        with (
            recording_server(type("_Handler", (_ShortPageSlack,), served)) as server,
            serve_recording_daemon(
                _kiss_web_launcher, "_ENDPOINT_FILE_OVERRIDE", text="continued", chat_id="c1"
            ) as daemon,
        ):
            monkeypatch.setenv("KISS_SLACK_BASE_URL", server.base_url)
            _save_token("xoxb-thread-test")
            runner = ChannelRunner(
                backend=SlackChannelBackend(),
                channel_name=CHANNEL_ID,
                agent_name="test",
                state_path=state_path,
            )
            assert runner.run_once() == 1
            assert daemon.launched_prompts == ["more"]
        posted = [r["body"] for r in server.requests if r["path"] == "/api/chat.postMessage"]
        assert [(post["thread_ts"], post["text"]) for post in posted] == [
            ("100.000000", "continued")
        ]


class TestCLIOneShotMode:
    """Tests for CLI integration of one-shot poll mode."""

    def test_channel_without_token_exits(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--channel without token exits when no token stored.

        The _make_backend factory calls sys.exit(1) when no token
        is found, before run_once() is reached.
        """
        monkeypatch.setattr(
            sys, "argv", ["kiss-slack", "--channel", "test-channel", "-m", "test-model"]
        )
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 1
        out = capsys.readouterr().out
        assert "Not authenticated" in out

    def test_channel_with_invalid_token(
        self,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        invalid_auth_server: RecordingServer,
    ) -> None:
        """One-shot mode with invalid token prints checking message and raises.

        When a token exists but is invalid, _make_backend succeeds
        (it only loads the token), but run_once() fails at connect().
        The Web API is a local server answering ``invalid_auth`` exactly
        like slack.com does for a bad token, selected through the
        supported ``KISS_SLACK_BASE_URL`` setting, so the test is
        deterministic offline.
        """
        _save_token("xoxb-invalid-for-oneshot-test")
        invalid_auth_server.requests.clear()
        monkeypatch.setenv("KISS_SLACK_BASE_URL", invalid_auth_server.base_url)
        monkeypatch.setattr(
            sys, "argv", ["kiss-slack", "--channel", "some-channel", "-m", "test-model"]
        )
        with pytest.raises(RuntimeError, match="Failed to connect"):
            main()
        assert [r["path"] for r in invalid_auth_server.requests] == ["/api/auth.test"]
        out = capsys.readouterr().out
        assert "Checking Slack channel for pending messages..." in out

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the Google Chat gateway hooks and the tools that post and list.

The real ``ChannelRunner`` ticks the real backend, whose googleapiclient service talks to
the local Chat API of ``test_googlechat_recent_messages``, extended here with
``spaces.messages.create``; each task goes over the real wire to a recording daemon.
No mocks or patches.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from googleapiclient.errors import HttpError

from kiss.agents.sorcar.cron_agent import _deliver_to_channel
from kiss.agents.third_party_agents import _kiss_web_launcher
from kiss.agents.third_party_agents._channel_agent_utils import ChannelRunner
from kiss.agents.third_party_agents.googlechat.googlechat_sea import (
    _CHAT_APP_PAGE,
    GoogleChatAgent,
    _make_backend,
)
from kiss.core import browser_handoff as _browser_handoff
from kiss.core.browser_handoff import MY_CHROME, set_user_browser_opener
from kiss.tests.agents.third_party_agents.google_test_utils import GoogleServer, sign_in
from kiss.tests.agents.third_party_agents.recording_daemon import (
    RecordingDaemon,
    serve_recording_daemon,
)
from kiss.tests.agents.third_party_agents.recording_http import recording_server
from kiss.tests.agents.third_party_agents.test_googlechat_recent_messages import (
    _ChatHandler,
    _ChatServer,
    _message,
    _space,
)

_TEAM = "spaces/TEAM"
_NO_APP = "spaces/NOAPP"  # a project without a configured Chat app


class _GatewayServer(_ChatServer):
    """The local Chat API with ``spaces.messages.create``; ``broken`` fails listings it names."""

    broken = ""  # a path part ("/messages", "/spaces") whose listings Chat refuses


class _GatewayHandler(_ChatHandler):
    """Adds ``spaces.messages.create`` to the local Chat API."""

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        """Answer as the parent does, a broken listing with 503."""
        broken = cast(_GatewayServer, self.server).broken
        if broken and broken in self.path:
            self.record_request(None)
            self._json(503, {"error": {"code": 503, "message": "The service is unavailable."}})
        else:
            super().do_GET()

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        """Create a message as Chat does and answer with it.

        Without ``messageReplyOption`` Chat ignores the thread a message
        names and starts a new one; with it, a thread name Chat does
        not know is ``NOT_FOUND`` and a thread key makes its own thread.
        """
        entry = self.record_request(self._read_body())
        space = entry["path"].removeprefix("/v1/").removesuffix("/messages")
        if space == _NO_APP:
            message = "Google Chat app not found. To create a Chat app, turn on the Chat API."
            self._json(404, {"error": {"code": 404, "message": message}})
            return
        history = cast(_GatewayServer, self.server).messages[space]
        number = len(history) + 1
        named = entry["body"].get("thread", {})
        thread = f"{space}/threads/{number}"
        if "messageReplyOption" in entry["query"]:
            thread = named.get("name") or f"{space}/threads/{named['threadKey']}"
            if "name" in named and thread not in [m["thread"]["name"] for m in history]:
                self._json(404, {"error": {"code": 404, "message": "Thread not found."}})
                return
        created: dict[str, Any] = {
            "name": f"{space}/messages/{number}",
            "createTime": f"2026-12-07T{11 + number}:00:00Z",  # later than all before it
            "sender": {"name": "users/1", "type": "HUMAN"},
            "text": entry["body"]["text"],
            "thread": {"name": thread},
        }
        if "messageId" in entry["query"]:
            created["clientAssignedMessageId"] = entry["query"]["messageId"][0]
        history.append(created)
        self._json(200, created)


@pytest.fixture()
def chat(google: GoogleServer, monkeypatch: pytest.MonkeyPatch) -> Iterator[_GatewayServer]:
    """Run the local Chat API with the space "Launch team" and sign the user in to Google."""
    with recording_server(_GatewayHandler, _GatewayServer) as server:
        server.google = google
        monkeypatch.setenv("GOOGLE_API_BASE", server.base_url)
        sign_in(google, "googlechat")
        server.spaces = [_space(_TEAM, "SPACE", display="Launch team")]
        server.messages = {_TEAM: []}
        yield server


@pytest.fixture()
def daemon() -> Iterator[RecordingDaemon]:
    """A recording daemon that answers every task the gateway launches."""
    with serve_recording_daemon(
        _kiss_web_launcher, "_ENDPOINT_FILE_OVERRIDE", text="On it.", chat_id="chat-1"
    ) as stand_in:
        yield stand_in


def _said(created: str, text: str, thread: str = "A") -> dict[str, Any]:
    """Return a message a person wrote in the team space, as Chat lists it."""
    listed = _message(created, "users/2", "Bo", text=text)
    names = {"name": f"{_TEAM}/messages/{text}", "thread": {"name": f"{_TEAM}/threads/{thread}"}}
    return {**listed, **names}


def _tick(state: Path) -> int:
    """Run one tick as ``kiss-gchat --channel "Launch team"`` does: a new backend, one state."""
    runner = ChannelRunner(
        backend=_make_backend(),
        channel_name="Launch team",
        agent_name="Google Chat Agent",
        state_path=state,
    )
    return runner.run_once()


def test_the_gateway_does_not_answer_its_own_messages(
    chat: _GatewayServer, daemon: RecordingDaemon, tmp_path: Path
) -> None:
    """A reply of the gateway or a message its agent posted is not the prompt of a later tick.

    The reply stays in the thread of the message it answers, and a
    message a person writes afterwards is answered.
    """
    state = tmp_path / "state.json"
    team = chat.messages[_TEAM]
    team.append(_said("2026-12-07T10:00:00Z", "hello"))
    assert [_tick(state) for _ in range(3)] == [1, 0, 0]
    assert [m["thread"]["name"] for m in team[1:]] == [f"{_TEAM}/threads/A"]
    posted = GoogleChatAgent()._backend.post_message(_TEAM, "FYI", f"{_TEAM}/threads/A")
    assert json.loads(posted)["name"] == f"{_TEAM}/messages/3"
    team.append(_said("2026-12-07T15:00:00Z", "thanks", thread="B"))
    assert [_tick(state) for _ in range(2)] == [1, 0]
    assert [m["thread"]["name"] for m in team[4:]] == [f"{_TEAM}/threads/B"]
    assert [prompt.split("\n")[0] for prompt in daemon.launched_prompts] == ["hello", "thanks"]


def test_a_reply_goes_to_its_thread_or_fails(chat: _GatewayServer) -> None:
    """A message for a thread asks Chat to reply there; one for none starts a thread."""
    backend = GoogleChatAgent()._backend
    team = chat.messages[_TEAM]
    assert json.loads(backend.post_message(_TEAM, "Top level"))["ok"] is True
    assert "messageReplyOption" not in chat.requests[-1]["query"]
    thread = team[0]["thread"]["name"]
    assert json.loads(backend.post_message(_TEAM, "A reply", thread))["ok"] is True
    backend.send_message(_TEAM, "A reply of the gateway", thread)
    assert [m["thread"]["name"] for m in team] == [thread] * 3
    lost = json.loads(backend.post_message(_TEAM, "Lost", f"{_TEAM}/threads/NONE"))
    assert lost["ok"] is False and "Thread not found" in lost["error"]
    with pytest.raises(HttpError, match="Thread not found"):
        backend.send_message(_TEAM, "Lost", f"{_TEAM}/threads/NONE")
    assert "instructions" not in lost
    # What is not a resource name is a thread key of the app.
    assert json.loads(backend.post_message(_TEAM, "Keyed", "weekly"))["ok"] is True
    assert chat.requests[-1]["body"]["thread"] == {"threadKey": "weekly"}
    assert len(team) == 4


class _UsersChrome:
    """The user's Chrome of a test: records the pages it opens, each in tab 7."""

    def __init__(self) -> None:
        self.opened: list[str] = []

    def __call__(self, url: str) -> tuple[str, int]:
        self.opened.append(url)
        return MY_CHROME, 7


@pytest.fixture()
def users_chrome() -> Iterator[_UsersChrome]:
    """Open pages in a recording user's Chrome, the Chat app page counting as never opened.

    Only the opener and that page's entry of the process-wide reopen guard are swapped;
    both are restored afterwards, so other pages and the previous opener stay as they were.
    """
    chrome = _UsersChrome()
    previous_opener = _browser_handoff._user_browser_opener
    with _browser_handoff._lock:
        previous_opening = _browser_handoff._recent.pop(_CHAT_APP_PAGE, None)
    set_user_browser_opener(chrome)
    try:
        yield chrome
    finally:
        set_user_browser_opener(previous_opener)
        with _browser_handoff._lock:
            if previous_opening is None:
                _browser_handoff._recent.pop(_CHAT_APP_PAGE, None)
            else:
                _browser_handoff._recent[_CHAT_APP_PAGE] = previous_opening
            _browser_handoff._lock.notify_all()


def test_a_write_without_a_chat_app_opens_its_configuration_page(
    chat: _GatewayServer, users_chrome: _UsersChrome
) -> None:
    """Chat refuses a write for a missing Chat app: its console page opens for the user."""
    refused = json.loads(GoogleChatAgent()._backend.post_message(_NO_APP, "Hi"))
    assert refused["ok"] is False and "Chat app not found" in refused["error"]
    assert users_chrome.opened == [_CHAT_APP_PAGE]
    assert refused["instructions"].startswith("Configure the Chat app on its page")
    assert f"{_CHAT_APP_PAGE} is now open in the user's own Chrome (tab id 7)" in (
        refused["instructions"]
    )


def _polled(cursor: str, limit: int) -> tuple[list[str], str]:
    """Poll the team space as a tick does, with a new backend: the texts read and the cursor."""
    polled, cursor = GoogleChatAgent()._backend.poll_messages(_TEAM, cursor, limit=limit)
    return [m["text"] for m in polled], cursor


def test_a_poll_goes_on_at_the_next_page_of_its_listing(chat: _GatewayServer) -> None:
    """A poll returns a page and the next one reads on there, to the end of the listing.

    Chat's filter on the creation time is strict: a poll that started
    after the time of the last message of a page would never read
    "three", created at that time and listed on the next page.
    """
    chat.messages[_TEAM] = [
        _said("2026-12-07T10:00:00Z", "one"),
        _said("2026-12-07T10:00:01Z", "two"),
        _said("2026-12-07T10:00:01Z", "three"),
        _said("2026-12-07T10:00:02Z", "four"),
    ]
    texts, cursor = _polled("0", 2)
    assert texts == ["one", "two"] and len(chat.requests) == 1
    assert _polled(cursor, 2) == (["three", "four"], "2026-12-07T10:00:02Z")
    chat.messages[_TEAM].append(_said("2026-12-07T10:00:03Z", "five"))
    assert _polled("2026-12-07T10:00:02Z", 2) == (["five"], "2026-12-07T10:00:03Z")
    assert _polled("2026-12-07T10:00:03Z", 2) == ([], "2026-12-07T10:00:03Z")
    assert len(chat.requests) == 4


def test_a_poll_asks_chat_for_five_pages_at_most(chat: _GatewayServer) -> None:
    """Neither a message a page of one creation time nor pages of nothing prolong a poll."""
    same_time = [_said("2026-12-07T10:00:01Z", str(number)) for number in range(7)]
    chat.messages[_TEAM] = [*same_time, _said("2026-12-07T10:00:02Z", "later")]
    chat.page_cap = 1
    seen, cursor = [], "0"
    for asked in range(1, 9):
        texts, cursor = _polled(cursor, 50)
        seen += texts
        assert len(chat.requests) == asked
    assert seen == [*map(str, range(7)), "later"] and cursor == "2026-12-07T10:00:02Z"
    chat.messages[_TEAM].append(_said("2026-12-07T10:00:03Z", "last"))
    chat.page_cap = 0  # each answer is a page of nothing and the token of a next page
    texts, cursor = _polled(cursor, 50)
    assert texts == [] and len(chat.requests) == 8 + 5
    chat.page_cap = 1000
    assert _polled(cursor, 50) == (["last"], "2026-12-07T10:00:03Z")


def test_a_poll_starts_again_when_chat_no_longer_knows_its_page(chat: _GatewayServer) -> None:
    """A page token Chat refuses is dropped: the poll lists what came after the last message."""
    chat.messages[_TEAM] = [
        _said("2026-12-07T10:00:00Z", "one"),
        _said("2026-12-07T10:00:01Z", "two"),
        _said("2026-12-07T10:00:02Z", "three"),
    ]
    texts, cursor = _polled("0", 2)
    assert texts == ["one", "two"] and cursor.endswith(" 2")
    expired = cursor.removesuffix("2") + "expired"
    assert _polled(expired, 2) == (["three"], "2026-12-07T10:00:02Z")
    assert [r["query"].get("pageToken") for r in chat.requests[1:]] == [["expired"], None]
    # Any other refusal is the tick's failure, with or without a page token.
    chat.broken = "/messages"
    with pytest.raises(HttpError, match="503"):
        _polled(cursor, 2)


def test_a_failed_listing_is_a_failed_tick(
    chat: _GatewayServer, daemon: RecordingDaemon, tmp_path: Path
) -> None:
    """Chat refusing the message listing fails the tick, so that the breaker pauses the channel."""
    state = tmp_path / "state.json"
    chat.broken = "/messages"
    for _ in range(5):
        with pytest.raises(HttpError, match="503"):
            _tick(state)
    saved = json.loads(state.read_text())
    assert (saved["failures"], saved["cursor"]) == (5, "0")
    assert saved["paused_until"] > time.time()
    asked = len(chat.requests)
    assert _tick(state) == 0 and len(chat.requests) == asked  # paused: Chat is not asked
    chat.broken = ""
    state.write_text(json.dumps({**saved, "paused_until": 0.0}))
    assert _tick(state) == 0 and json.loads(state.read_text())["failures"] == 0


def test_find_channel_reads_past_the_first_page(chat: _GatewayServer) -> None:
    """A space listed on a later page is found; a match on the first page asks for no other."""
    backend = GoogleChatAgent()._backend
    chat.page_cap = 1
    chat.spaces.insert(0, _space("spaces/OLD", "SPACE", display="Archive"))
    assert backend.find_channel("Archive") == "spaces/OLD" and len(chat.requests) == 1
    assert backend.find_channel("Launch team") == _TEAM and len(chat.requests) == 3
    assert backend.find_channel("Nowhere") is None
    # A space past the five pages that are searched was not looked at: it is not "missing".
    chat.spaces += [_space(f"spaces/S{n}", "SPACE", display=f"Team {n}") for n in range(4)]
    assert backend.find_channel("Team 2") == "spaces/S2"  # on the fifth page
    for name in ("Team 3", "Nowhere"):
        with pytest.raises(RuntimeError, match="more spaces than the 5 pages searched"):
            backend.find_channel(name)
    chat.page_cap = 100
    assert backend.find_channel("Team 3") == "spaces/S3"
    # A refused listing is the tick's failure with Chat's error, not a space that is missing.
    chat.broken = "/spaces"
    with pytest.raises(HttpError, match="503"):
        backend.find_channel("Team 3")


def test_cron_delivers_to_a_space_named_by_its_resource_name(chat: _GatewayServer) -> None:
    """A space's resource name is the space: Chat's list of spaces is not searched for it."""
    chat.page_cap = 1
    chat.spaces += [_space(f"spaces/S{n}", "SPACE", display=f"Team {n}") for n in range(5)]
    assert _deliver_to_channel("googlechat", _TEAM, "from cron") == f"sent to googlechat:{_TEAM}"
    assert [(r["method"], r["path"]) for r in chat.requests] == [("POST", f"/v1/{_TEAM}/messages")]
    assert chat.messages[_TEAM][-1]["text"] == "from cron"


def test_a_result_over_the_size_limit_is_cut_inside_its_values(chat: _GatewayServer) -> None:
    """A listing of more than 8,000 characters loses entries, not its braces.

    It comes without the token of the page after it, which would skip the entries it lost.
    """
    backend = GoogleChatAgent()._backend
    chat.spaces = [_space(f"spaces/S{n}", "SPACE", display=f"Team {n}") for n in range(200)]
    chat.members = {_TEAM: [f"users/{n}" for n in range(300)]}
    chat.messages[_TEAM] = [
        _said(f"2026-12-07T10:00:{n:02d}Z", f"Status of the build of week {n}") for n in range(60)
    ]
    for text, key, count in (
        (backend.list_spaces(page_size=150), "spaces", 150),
        (backend.list_members(_TEAM, page_size=200), "members", 200),
        (backend.list_messages(_TEAM, page_size=50), "messages", 50),
    ):
        assert len(text) <= 8000
        result = json.loads(text)
        assert result["ok"] is True and result["truncated"] is True
        assert 0 < len(result[key]) < count and "next_page_token" not in result


def test_the_first_connect_keeps_the_service_the_factory_loaded(chat: _GatewayServer) -> None:
    """The factory's service is not built a second time by the connect that follows it."""
    backend = _make_backend()
    loaded = backend._service
    assert backend.connect() is True and backend._service is loaded
    assert backend.connect() is True and backend._service is not loaded  # a reconnect loads anew

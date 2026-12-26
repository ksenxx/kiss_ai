# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Failed Matrix requests are reported as failures, and a Stop never orphans one.

``_client_from_config`` turns nio's internal retry off, so a 429 comes back at
once as nio's error response.  Three paths of ``matrix_sea`` mishandled that:

* ``poll_messages`` read every failed sync as a rejected ``since`` token and
  re-synced with ``since=None``, adopting the fresh cursor: a rate limit (or a
  proxy's 5xx) skipped every message between the persisted cursor and now.
* the LLM-facing tools (``send_text_message``, ``join_room``, ...) never looked
  at nio's response, so a refused request was reported as ``"ok": true``.
* ``_run`` handed the coroutine to the loop before entering the ``try`` that
  cancels it, so a Stop landing right then left it running with no owner.

Every request goes through the real nio ``AsyncClient`` the backend builds,
against a local homeserver stand-in, on the backend's real background loop.  The
Stop is a real ``KeyboardInterrupt`` raised by a tracer, the delivery model of
``PyThreadState_SetAsyncExc``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import gc
import inspect
import json
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pytest

from kiss.agents.third_party_agents.matrix.matrix_sea import (
    _GAP_PAGES,
    MatrixAgent,
    MatrixChannelBackend,
    _close_and_stop,
    _make_backend,
    _run_loop,
    _start_on_loop,
)
from kiss.agents.third_party_agents.matrix.matrix_sea import _config as matrix_config
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.agents.third_party_agents.muse_test_utils import auth_tools
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    serve_recording,
)
from kiss.tests.agents.third_party_agents.test_matrix_send_retry_wave2 import (
    _backend_for,
    _Sleeper,
    _started_backend,
)
from kiss.tests.server.pause import Pause

_ROOM = "!room:example.org"
_ANN = "@ann:example.org"
_RATE_LIMITED = (
    429,
    "application/json",
    json.dumps({"errcode": "M_LIMIT_EXCEEDED", "error": "Too Many Requests", "retry_after_ms": 50}),
)


def _sync_body() -> dict[str, Any]:
    """Return a sync answer with one text message in :data:`_ROOM` and cursor ``cursor-full``."""
    message = {
        "type": "m.room.message",
        "event_id": "$newest",
        "sender": _ANN,
        "origin_server_ts": 1700000000000,
        "content": {"msgtype": "m.text", "body": "newest message"},
    }
    room = {
        "timeline": {"events": [message], "limited": False, "prev_batch": "p0"},
        "state": {"events": []},
        "ephemeral": {"events": []},
        "account_data": {"events": []},
        "summary": {},
        "unread_notifications": {},
    }
    return {
        "next_batch": "cursor-full",
        "rooms": {"join": {_ROOM: room}, "invite": {}, "leave": {}},
    }


def _success_body(path: str) -> dict[str, Any] | None:
    """Return the success answer of the client-server endpoint at *path* (``None``: unknown)."""
    if path.endswith("/sync"):
        return _sync_body()
    if path.endswith("/joined_rooms"):
        return {"joined_rooms": [_ROOM]}
    if "/join/" in path:
        return {"room_id": _ROOM}
    if path.endswith(("/leave", "/invite", "/kick")):
        return {}
    if "/send/m.room.message/" in path:
        return {"event_id": "$event1"}
    if path.endswith("/joined_members"):
        return {"joined": {_ANN: {"display_name": "Ann", "avatar_url": None}}}
    if path.endswith("/createRoom"):
        return {"room_id": "!new:example.org"}
    if "/profile/" in path:
        return {"displayname": "Ann", "avatar_url": "mxc://example.org/ann"}
    return None


class _Homeserver(RecordingServer):
    """Homeserver stand-in whose ``failure`` (status, content type, body) answers requests.

    ``failure`` answers every request, or only a sync carrying ``since`` when
    ``fail_since_only`` is set; ``None`` lets every endpoint succeed.
    """

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        self.failure: tuple[int, str, str] | None = None
        self.fail_since_only = False
        self.rooms = [_ROOM]  # the joined rooms
        self.sync: dict[str, Any] | None = None  # the sync answer (None: _sync_body())
        self.history: dict[str, dict[str, Any]] = {}  # /messages answers by ``from`` token


class _HomeserverHandler(RecordingHandler):
    """Records each request (JSON body included) and answers per :class:`_Homeserver`."""

    server: _Homeserver  # type: ignore[assignment]

    def _serve(self) -> None:
        """Record the request; answer the configured failure or the endpoint's success."""
        entry = self.record_request(self._read_body())
        failure = self.server.failure
        if failure is not None and (not self.server.fail_since_only or "since" in entry["query"]):
            status, content_type, body = failure
            self._reply(status, body, content_type)
            return
        answer = _success_body(unquote(entry["path"]))
        if entry["path"].endswith("/joined_rooms"):
            answer = {"joined_rooms": self.server.rooms}
        elif entry["path"].endswith("/sync") and self.server.sync is not None:
            answer = self.server.sync
        elif entry["path"].endswith("/messages"):
            answer = self.server.history.get(entry["query"]["from"][0])
        if answer is None:
            self._json(404, {"errcode": "M_UNRECOGNIZED", "error": "Unrecognized request"})
        else:
            self._json(200, answer)

    do_GET = do_POST = do_PUT = _serve  # noqa: N815


@pytest.fixture
def homeserver(isolated_kiss_home: Path) -> Iterator[_Homeserver]:
    """A local homeserver stand-in; ``KISS_HOME`` is isolated so no real config is read."""
    yield from serve_recording(_HomeserverHandler, _Homeserver)


@pytest.mark.parametrize(
    "failure",
    [
        _RATE_LIMITED,
        (400, "application/json", json.dumps({"errcode": "M_LIMIT_EXCEEDED", "error": "Slow"})),
        (502, "text/html", "<html>Bad Gateway</html>"),
        (408, "text/html", "<html><body><h1>408 Request Time-out</h1></body></html>"),
        (
            401,
            "application/json",
            json.dumps({"errcode": "M_UNKNOWN_TOKEN", "error": "Unrecognised access token"}),
        ),
        (403, "application/json", json.dumps({"errcode": "M_FORBIDDEN", "error": "Forbidden"})),
    ],
    ids=["429", "limit-errcode", "proxy-502", "proxy-408", "401", "403"],
)
def test_transient_sync_failure_keeps_the_cursor(
    homeserver: _Homeserver, failure: tuple[int, str, str]
) -> None:
    """A failure other than a refused token says nothing about the cursor: the tick is a no-op.

    Re-syncing with ``since=None`` instead adopted the fresh cursor and skipped
    every message between the persisted cursor and now.  A homeserver refuses
    a token with HTTP 400 only, so a 408, 401 or 403 is no verdict on it.
    """
    homeserver.failure = failure
    homeserver.fail_since_only = True
    backend = _backend_for(homeserver.base_url)
    try:
        assert backend.poll_messages(_ROOM, "cursor-1") == ([], "cursor-1")
        assert [r["query"].get("since") for r in homeserver.requests] == [["cursor-1"]]
        assert backend._next_batch == ""
        # Once the homeserver recovers, the kept cursor picks up the backlog.
        homeserver.failure = None
        messages, cursor = backend.poll_messages(_ROOM, "cursor-1")
    finally:
        backend.disconnect()
    assert [m["text"] for m in messages] == ["newest message"]
    assert cursor == "cursor-full"
    assert homeserver.requests[-1]["query"].get("since") == ["cursor-1"]


def test_failed_first_sync_is_a_no_op(homeserver: _Homeserver) -> None:
    """Without any cursor a failed sync is not retried and returns the cursor it got."""
    homeserver.failure = _RATE_LIMITED
    backend = _backend_for(homeserver.base_url)
    try:
        assert backend.poll_messages(_ROOM, "0") == ([], "0")
    finally:
        backend.disconnect()
    assert len(homeserver.requests) == 1


_TOOL_CALLS: list[tuple[str, tuple[Any, ...]]] = [
    ("list_rooms", ()),
    ("join_room", ("#room:example.org",)),
    ("leave_room", (_ROOM,)),
    ("send_text_message", (_ROOM, "hi")),
    ("send_notice", (_ROOM, "hi")),
    ("get_room_members", (_ROOM,)),
    ("invite_user", (_ROOM, _ANN)),
    ("kick_user", (_ROOM, _ANN, "spam")),
    ("create_room", ("Room", "Topic")),
    ("get_profile", (_ANN,)),
]


@pytest.mark.parametrize(("tool", "args"), _TOOL_CALLS, ids=[name for name, _ in _TOOL_CALLS])
def test_rate_limited_tool_reports_failure(
    homeserver: _Homeserver, tool: str, args: tuple[Any, ...]
) -> None:
    """A 429 nio returns as an error response makes the tool answer ``"ok": false``."""
    homeserver.failure = _RATE_LIMITED
    backend = _backend_for(homeserver.base_url)
    try:
        result = json.loads(getattr(backend, tool)(*args))
    finally:
        backend.disconnect()
    assert result["ok"] is False
    assert "M_LIMIT_EXCEEDED Too Many Requests" in result["error"]
    assert len(homeserver.requests) == 1


def test_forbidden_invite_reports_failure(homeserver: _Homeserver) -> None:
    """A refusal other than a rate limit is reported too, with nio's errcode and text."""
    homeserver.failure = (
        403,
        "application/json",
        json.dumps({"errcode": "M_FORBIDDEN", "error": "You are not in this room."}),
    )
    backend = _backend_for(homeserver.base_url)
    try:
        result = json.loads(backend.invite_user(_ROOM, _ANN))
    finally:
        backend.disconnect()
    assert result == {
        "ok": False,
        "error": f"Matrix invite of {_ANN} to {_ROOM} failed: "
        "M_FORBIDDEN You are not in this room.",
    }


def test_room_list_larger_than_a_tool_result_stays_valid(homeserver: _Homeserver) -> None:
    """A long room list is cut to whole rooms, and the sign-in check counts every room.

    The JSON text was cut at 8000 characters, in the middle of a room:
    it no longer parsed, and the check that parses it reported a healthy
    sign-in as failed.
    """
    homeserver.rooms = [f"!room{n}:example.org" for n in range(400)]
    agent = MatrixAgent()
    agent._backend = _backend_for(homeserver.base_url)
    try:
        text = agent._backend.list_rooms()
        listed = json.loads(text)
        assert len(text) <= 8000 and listed["ok"] is True and listed["truncated"] is True
        assert listed["rooms"][0] == {"id": "!room0:example.org"} and len(listed["rooms"]) < 400
        checked = json.loads(auth_tools(agent)["check_matrix_auth"]())
        assert checked == {"ok": True, "room_count": 400}
    finally:
        agent._backend.disconnect()


def test_tools_report_what_the_homeserver_answered(homeserver: _Homeserver) -> None:
    """Every tool answers the homeserver's success, with the request nio sent on the wire."""
    backend = _backend_for(homeserver.base_url)
    try:
        assert json.loads(backend.list_rooms()) == {"ok": True, "rooms": [{"id": _ROOM}]}
        assert json.loads(backend.join_room("#room:example.org")) == {
            "ok": True,
            "room_id": _ROOM,
        }
        assert json.loads(backend.leave_room(_ROOM)) == {"ok": True}
        sent = json.loads(backend.send_text_message(_ROOM, "hi"))
        assert sent == {"ok": True, "event_id": "$event1"}
        assert homeserver.requests[-1]["body"] == {"msgtype": "m.text", "body": "hi"}
        noticed = json.loads(backend.send_notice(_ROOM, "note"))
        assert noticed == {"ok": True, "event_id": "$event1"}
        assert homeserver.requests[-1]["body"] == {"msgtype": "m.notice", "body": "note"}
        assert json.loads(backend.get_room_members(_ROOM)) == {
            "ok": True,
            "members": [{"user_id": _ANN, "display_name": "Ann"}],
        }
        assert json.loads(backend.invite_user(_ROOM, _ANN)) == {"ok": True}
        assert homeserver.requests[-1]["body"] == {"user_id": _ANN}
        assert json.loads(backend.kick_user(_ROOM, _ANN, "spam")) == {"ok": True}
        assert homeserver.requests[-1]["body"] == {"user_id": _ANN, "reason": "spam"}
        created = json.loads(backend.create_room("Room", "Topic", is_public=True, alias="room"))
        assert created == {"ok": True, "room_id": "!new:example.org"}
        body = homeserver.requests[-1]["body"]
        assert [body[k] for k in ("name", "topic", "visibility", "room_alias_name")] == [
            "Room",
            "Topic",
            "public",
            "room",
        ]
        assert json.loads(backend.get_profile(_ANN)) == {
            "ok": True,
            "display_name": "Ann",
            "avatar_url": "mxc://example.org/ann",
        }
        backend.send_message(_ROOM, "reply")
        assert homeserver.requests[-1]["body"] == {"msgtype": "m.text", "body": "reply"}
    finally:
        backend.disconnect()


class _AfterScheduling:
    """Tracer acting as ``loop.call_soon_threadsafe`` returns.

    That is the instant ``_run`` has handed the coroutine to the loop, the Stop
    window the review found.  With *wait_for* set the tracer first waits for
    that event, so the coroutine already runs when ``_run`` goes on; with
    *stop* it then raises ``KeyboardInterrupt``, the injected Stop.
    """

    def __init__(
        self, loop: asyncio.AbstractEventLoop, wait_for: threading.Event | None, stop: bool
    ) -> None:
        self.code = type(loop).call_soon_threadsafe.__code__
        self.wait_for = wait_for
        self.stop = stop
        self.fired = False

    def __call__(self, frame: Any, event: str, arg: Any) -> Any:
        """Trace only ``call_soon_threadsafe`` frames; act once, on the first return."""
        if frame.f_code is not self.code:
            return None
        if event == "return" and not self.fired:
            self.fired = True
            if self.wait_for is not None:
                assert self.wait_for.wait(5)
            if self.stop:
                raise KeyboardInterrupt("injected stop")
        return self


def _hold_loop(busy: threading.Event, release: threading.Event) -> None:
    """Loop callback: report the loop busy, then hold it until *release* is set."""
    busy.set()
    release.wait(10)


def test_stop_while_scheduling_closes_the_coroutine_unstarted() -> None:
    """A Stop raised before the loop picked the coroutine up means it never starts."""
    backend = _started_backend()
    loop = backend._loop
    assert loop is not None
    sleeper = _Sleeper()
    busy, release = threading.Event(), threading.Event()
    loop.call_soon_threadsafe(_hold_loop, busy, release)
    assert busy.wait(5)
    coro = sleeper.sleep()
    try:
        previous_trace = sys.gettrace()
        sys.settrace(_AfterScheduling(loop, None, stop=True))
        try:
            with pytest.raises(KeyboardInterrupt, match="injected stop"):
                backend._run(coro, timeout=60)
        finally:
            sys.settrace(previous_trace)
            release.set()
        # The loop runs callbacks in order: this one runs after the stopped one.
        backend._run(asyncio.sleep(0))
        assert not sleeper.started.is_set()
        assert inspect.getcoroutinestate(coro) == inspect.CORO_CLOSED
    finally:
        backend.disconnect()


class _Stubborn:
    """A coroutine that swallows its cancellation and finishes normally anyway."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.cancelled = threading.Event()

    async def run(self) -> str:
        """Sleep for an hour; on cancellation set :attr:`cancelled` and return."""
        self.started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            self.cancelled.set()
        return "finished anyway"


def _record_loop_error(
    errors: list[dict[str, Any]], loop: asyncio.AbstractEventLoop, context: dict[str, Any]
) -> None:
    """Loop exception handler appending each error *context* to *errors*."""
    errors.append(context)


def test_coroutine_finishing_after_its_caller_gave_up_breaks_nothing() -> None:
    """A coroutine that outlives a timed-out ``_run`` and finishes anyway is dropped quietly.

    Its result has nowhere to go (the caller's future is cancelled); copying it
    there would raise inside the loop's callback.  The timeout only starts
    once the coroutine runs: a loop busy past 0.3 s would otherwise see the
    future cancelled first and close the coroutine unstarted.
    """
    backend = _started_backend()
    loop = backend._loop
    assert loop is not None
    errors: list[dict[str, Any]] = []
    loop.set_exception_handler(functools.partial(_record_loop_error, errors))
    stubborn = _Stubborn()
    try:
        previous_trace = sys.gettrace()
        sys.settrace(_AfterScheduling(loop, stubborn.started, stop=False))
        try:
            with pytest.raises(TimeoutError):
                backend._run(stubborn.run(), timeout=0.3)
        finally:
            sys.settrace(previous_trace)
        assert stubborn.cancelled.wait(5)
        assert backend._run(asyncio.sleep(0, result="still usable")) == "still usable"
        assert errors == []
    finally:
        backend.disconnect()


def test_stop_after_the_coroutine_started_cancels_it() -> None:
    """A Stop raised once the coroutine runs, before ``_run`` waits on it, cancels it."""
    backend = _started_backend()
    loop = backend._loop
    assert loop is not None
    sleeper = _Sleeper()
    try:
        previous_trace = sys.gettrace()
        sys.settrace(_AfterScheduling(loop, sleeper.started, stop=True))
        try:
            with pytest.raises(KeyboardInterrupt, match="injected stop"):
                backend._run(sleeper.sleep(), timeout=60)
        finally:
            sys.settrace(previous_trace)
        assert sleeper.cancelled.wait(5)
    finally:
        backend.disconnect()


def _text_event(number: int) -> dict[str, Any]:
    """Return text message *number* of :data:`_ROOM` as the homeserver sends it."""
    return {
        "type": "m.room.message",
        "event_id": f"${number}",
        "sender": _ANN,
        "origin_server_ts": 1700000000000 + number,
        "content": {"msgtype": "m.text", "body": f"message {number}"},
    }


def _history_requests(server: _Homeserver) -> int:
    """Return how many pages of room history *server* was asked for."""
    return sum(request["path"].endswith("/messages") for request in server.requests)


def test_limited_incremental_sync_reads_the_gap(homeserver: _Homeserver) -> None:
    """Messages a limited sync left out after the cursor are read from the room's history.

    A homeserver sends only the newest events of a busy room, marks the
    timeline ``limited`` and names where the rest ends (``prev_batch``).
    The poll adopted the new cursor all the same, so the messages between
    the old cursor and that point never reached the gateway.
    """
    body = _sync_body()
    body["rooms"]["join"][_ROOM]["timeline"] = {
        "events": [_text_event(4)],
        "limited": True,
        "prev_batch": "gap-end",
    }
    homeserver.sync = body
    # Newest first, in two pages; the second repeats the event at the page boundary.
    homeserver.history = {
        "gap-end": {"start": "gap-end", "end": "page-2", "chunk": [_text_event(3), _text_event(2)]},
        "page-2": {"start": "page-2", "chunk": [_text_event(2), _text_event(1)]},
    }
    backend = _backend_for(homeserver.base_url)
    first = _backend_for(homeserver.base_url)
    try:
        messages, cursor = backend.poll_messages(_ROOM, "cursor-1")
        assert [m["text"] for m in messages] == [f"message {n}" for n in (1, 2, 3, 4)]
        assert cursor == "cursor-full"
        pages = [r["query"] for r in homeserver.requests if r["path"].endswith("/messages")]
        assert [(q["from"], q["to"], q["dir"]) for q in pages] == [
            (["gap-end"], ["cursor-1"], ["b"]),
            (["page-2"], ["cursor-1"], ["b"]),
        ]
        # A first sync is limited on purpose (only recent messages are wanted): no history.
        assert [m["text"] for m in first.poll_messages(_ROOM, "0")[0]] == ["message 4"]
        assert _history_requests(homeserver) == 2
        # A history page that fails keeps the cursor, so the next tick reads the gap again.
        del homeserver.history["page-2"]
        assert backend.poll_messages(_ROOM, "cursor-1") == ([], "cursor-1")
        # A long gap is read to its last page, the one that names no further page: a
        # poll that stopped at ten pages, or at an empty one, lost the rest of the gap.
        homeserver.history = {
            f"p{n}": {"start": f"p{n}", "end": f"p{n + 1}", "chunk": [_text_event(100 - n)]}
            for n in range(12)
        }
        homeserver.history["p5"]["chunk"] = []
        del homeserver.history["p11"]["end"]
        body["rooms"]["join"][_ROOM]["timeline"]["prev_batch"] = "p0"
        gap = [f"message {n}" for n in (*range(89, 95), *range(96, 101), 4)]
        asked = _history_requests(homeserver)
        messages, cursor = backend.poll_messages(_ROOM, "cursor-1")
        assert _history_requests(homeserver) - asked == 12
        assert [m["text"] for m in messages] == gap and cursor == "cursor-full"
        # A page that names one served before is not the last: the history turned back
        # before its end.  The cursor stays, and the next poll reads the whole gap; an
        # older homeserver ends it with a page that names itself.
        homeserver.history["p11"]["end"] = "p3"
        assert backend.poll_messages(_ROOM, "cursor-1") == ([], "cursor-1")
        homeserver.history["p11"]["end"] = "p12"
        homeserver.history["p12"] = {"start": "p12", "end": "p12", "chunk": [_text_event(88)]}
        asked = _history_requests(homeserver)
        messages, cursor = backend.poll_messages(_ROOM, "cursor-1")
        assert _history_requests(homeserver) - asked == 13
        assert [m["text"] for m in messages] == ["message 88", *gap] and cursor == "cursor-full"
        # A history with more pages than a poll reads: the poll ends there, cursor kept.
        homeserver.history = {
            f"q{n}": {"start": f"q{n}", "end": f"q{n + 1}", "chunk": []}
            for n in range(_GAP_PAGES + 20)
        }
        del homeserver.history[f"q{_GAP_PAGES + 19}"]["end"]
        body["rooms"]["join"][_ROOM]["timeline"]["prev_batch"] = "q0"
        asked = _history_requests(homeserver)
        assert backend.poll_messages(_ROOM, "cursor-1") == ([], "cursor-1")
        assert _history_requests(homeserver) - asked == _GAP_PAGES
    finally:
        backend.disconnect()
        first.disconnect()


def test_poll_factory_leaves_the_client_to_connect(
    homeserver: _Homeserver, capsys: pytest.CaptureFixture[str]
) -> None:
    """The poll factory only checks that a sign-in is stored; ``connect()`` builds the client."""
    with pytest.raises(SystemExit):
        _make_backend()
    assert "Not authenticated" in capsys.readouterr().out
    matrix_config.save({"homeserver_url": homeserver.base_url, "access_token": "tok"})
    backend = _make_backend()
    assert backend._client is None
    # The stand-in does not know the account lookup, so the connect is refused.
    assert backend.connect() is False and backend._client is not None
    assert "Matrix auth failed" in backend._connection_info


def _loop_threads() -> int:
    """Return how many Matrix background loops run in this process."""
    return sum(thread.name == "matrix-loop" for thread in threading.enumerate())


def _loops_went_back_to(count: int) -> bool:
    """Wait up to 10 s until *count* Matrix background loops run."""
    deadline = time.monotonic() + 10
    while _loop_threads() != count and time.monotonic() < deadline:
        time.sleep(0.02)
    return _loop_threads() == count


def _sleep_on(backend: MatrixChannelBackend, sleeper: _Sleeper, errors: list[str]) -> None:
    """Run *sleeper* on *backend*'s loop; append the error the call ends with to *errors*."""
    try:
        backend._run(sleeper.sleep(), timeout=60)
    except RuntimeError as error:
        errors.append(str(error))


def test_background_loop_ends_with_its_client(homeserver: _Homeserver) -> None:
    """The loop thread and the HTTP session of a client end when the client goes.

    The tools of a ``/matrix`` run are dropped without ``disconnect()``, a
    refused connect returns without one, and a sign-out replaces the client:
    each left a ``matrix-loop`` thread running for the rest of the process and
    the client's session open.  ``disconnect()`` renewed the token before it
    closed the session, so a refused renewal left the session open as well.
    """
    running = _loop_threads()
    cfg = {"homeserver_url": homeserver.base_url, "access_token": "tok", "user_id": _ANN}
    matrix_config.save(cfg)
    # The tools of a run are dropped.
    agent = MatrixAgent()
    assert json.loads(agent._backend.list_rooms())["ok"] is True
    assert _loop_threads() == running + 1
    del agent
    gc.collect()
    assert _loops_went_back_to(running)
    # A sign-out retires the client.
    agent = MatrixAgent()
    client = agent._backend._client
    assert json.loads(agent._backend.list_rooms())["ok"] is True
    assert client.client_session is not None
    assert "cleared" in auth_tools(agent)["clear_matrix_auth"]()
    assert client.client_session is None and _loops_went_back_to(running)
    # The stand-in does not know the account lookup: the connect is refused.
    matrix_config.save(cfg)
    backend = MatrixChannelBackend()
    assert backend.connect() is False
    assert _loops_went_back_to(running)
    # A token renewal the authorization server refuses does not keep the session open.
    assert json.loads(backend.list_rooms())["ok"] is True
    client = backend._client
    renewal = {
        "refresh_token": "r",
        "expires_at": "0",
        "token_url": f"{homeserver.base_url}/token",
        "oauth_client_id": "c",
    }
    matrix_config.save({**cfg, **renewal})
    backend.disconnect()
    assert client.client_session is None and _loops_went_back_to(running)
    # A request another thread has in flight when the loop stops ends at once, with an error.
    matrix_config.save(cfg)
    sleeper = _Sleeper()
    errors: list[str] = []
    # Daemon threads: one a failed assertion leaves blocked cannot hold the session open.
    caller = threading.Thread(target=_sleep_on, args=(backend, sleeper, errors), daemon=True)
    caller.start()
    assert sleeper.started.wait(10)
    backend.disconnect()
    caller.join(10)
    assert errors == ["the Matrix client was closed during the request"]
    assert sleeper.cancelled.is_set() and _loops_went_back_to(running)


async def _answer_as_the_loop_stops() -> str:
    """End in the round of the loop in which the loop is told to stop."""
    await _close_and_stop(None)
    return "answered"


def _stop_then_start(sleeper: _Sleeper, future: concurrent.futures.Future[Any]) -> None:
    """Stop the loop this runs on and, in its last round, hand it the request of *future*."""
    loop = asyncio.get_running_loop()
    loop.stop()
    loop.call_soon(_start_on_loop, sleeper.sleep(), future)


def test_requests_of_the_last_round_of_a_loop_reach_their_callers() -> None:
    """A request that ends, or is handed over, as its loop stops is not left waiting.

    The outcome of a task goes to its caller in the round after the one
    the task ended in, and a request handed to the loop is started in the
    next round.  A loop told to stop in that round was closed with both
    still scheduled: each caller waited for its timeout (two minutes).
    """
    running = _loop_threads()
    answered: concurrent.futures.Future[Any] = concurrent.futures.Future()
    refused: concurrent.futures.Future[Any] = concurrent.futures.Future()
    for start in (
        functools.partial(_start_on_loop, _answer_as_the_loop_stops(), answered),
        functools.partial(_stop_then_start, _Sleeper(), refused),
    ):
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=_run_loop, args=(loop,), name="matrix-loop", daemon=True)
        thread.start()
        loop.call_soon_threadsafe(start)
        thread.join(10)
        assert loop.is_closed()
    assert answered.result(0) == "answered"
    assert refused.cancelled()  # its caller hears that the client was closed
    assert _loop_threads() == running


class _StuckCleanup:
    """A request that never ends, and whose cleanup after a cancel never ends either."""

    def __init__(self) -> None:
        self.started = threading.Event()

    async def sleep(self) -> None:
        """Wait for good; cancelled, wait for good again."""
        self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.Event().wait()


def test_request_stuck_in_its_cleanup_does_not_hold_the_shutdown() -> None:
    """A disconnect ends within its bound, and at once for the caller of a request.

    The stopped loop waited for every cancelled request to end.  One
    that did not end its cleanup kept the loop's thread for good, and its
    caller, whose answer came only with the end of the request, waited
    for its own timeout.
    """
    running = _loop_threads()
    backend = MatrixChannelBackend()
    stuck = _StuckCleanup()
    errors: list[str] = []
    caller = threading.Thread(  # daemon: a caller left blocked cannot hold the session open
        target=_sleep_on,
        args=(backend, stuck, errors),  # type: ignore[arg-type]
        daemon=True,
    )
    caller.start()
    assert stuck.started.wait(10.0)
    began = time.monotonic()
    backend.disconnect()
    assert time.monotonic() - began < 9.0  # less than the wait for the loop's thread
    caller.join(10.0)
    assert errors == ["the Matrix client was closed during the request"]
    assert _loop_threads() == running


def test_send_of_a_signed_out_client_is_not_sent(homeserver: _Homeserver) -> None:
    """A send that is under way when its client is signed out reaches no homeserver.

    The request was made from the client before the token renewal that
    every request starts with, and handed to the loop after it.  Signed
    out in between, the backend had no loop: the send got a new one, went
    out with the token of the client that was signed out, and left an
    HTTP session nobody closed.
    """
    running = _loop_threads()
    backend = _backend_for(homeserver.base_url)
    renewing = MatrixChannelBackend.refresh_if_needed.__code__
    with ThreadPoolExecutor(1) as pool, Pause(renewing, _first_call) as pause:
        sending = pool.submit(backend.send_message, _ROOM, "late")
        assert pause.paused.wait(10.0)
        backend._use_client(None)
        pause.release()
        with pytest.raises(RuntimeError, match="Matrix client not connected"):
            sending.result(10.0)
    assert not [r["path"] for r in homeserver.requests if "/send/" in r["path"]]
    assert _loop_threads() == running


def _first_call(_frame_locals: dict[str, Any]) -> bool:
    """Match the first call: a *matching* of :class:`Pause`."""
    return True


def test_first_requests_at_once_share_one_loop(homeserver: _Homeserver) -> None:
    """Two first requests of a backend make one loop, and a new client takes it away.

    Each found no loop and made its own: the client ran on two loops,
    and ``disconnect()`` stopped only the one published last.  A client
    replaced while the first request was making the loop found none to
    stop, and the loop made for the old client stayed with the new one.
    """
    running = _loop_threads()
    backend = _backend_for(homeserver.base_url)
    replacement = _backend_for(homeserver.base_url)._client
    making_the_loop = asyncio.new_event_loop.__code__
    with ThreadPoolExecutor(3) as pool, Pause(making_the_loop, _first_call) as pause:
        one = pool.submit(backend._run, asyncio.sleep(0, "one"))
        assert pause.paused.wait(10.0)
        two = pool.submit(backend._run, asyncio.sleep(0, "two"))
        replacing = pool.submit(backend._use_client, replacement)
        with pytest.raises(concurrent.futures.TimeoutError):
            two.result(0.5)  # it waits for the loop the first request is making
        assert not replacing.done()
        pause.release()
        assert one.result(10.0) == "one"
        replacing.result(10.0)
        # The second request ran on the first one's loop, or on the new client's.
        assert two.result(10.0) == "two"
    assert backend._client is replacement and _loop_threads() - running <= 1
    backend.disconnect()
    assert _loops_went_back_to(running)


def _is_a_loop_thread(frame_locals: dict[str, Any]) -> bool:
    """Match the bootstrap of a Matrix loop thread: a *matching* of :class:`Pause`."""
    thread: threading.Thread = frame_locals["self"]
    return thread.name == "matrix-loop"


def test_stop_while_the_loop_thread_starts_leaves_no_loop_running() -> None:
    """A Stop injected while the loop thread starts is raised once the loop is recorded.

    It was raised out of ``start`` before ``_ensure_loop`` recorded the
    loop, so ``disconnect()`` found none to stop and the thread ran for
    the life of the process.
    """
    running = _loop_threads()
    backend = MatrixChannelBackend()
    coro = asyncio.sleep(0)
    bootstrap = threading.Thread._bootstrap_inner.__code__  # type: ignore[attr-defined]
    with ThreadPoolExecutor(1) as pool, Pause(bootstrap, _is_a_loop_thread) as pause:
        caller = pool.submit(threading.get_ident).result()
        request = pool.submit(backend._run, coro)
        assert pause.paused.wait(10.0)
        assert inject_async_exception(caller, KeyboardInterrupt) == 1
        pause.release()
        with pytest.raises(KeyboardInterrupt):
            request.result(10.0)
    coro.close()
    assert backend._loop is not None
    backend.disconnect()
    assert _loops_went_back_to(running)

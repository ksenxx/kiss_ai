# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the SimpleX Chat channel agent.

Runs a real ``websockets.sync.server`` speaking the simplex-chat CLI
WebSocket protocol (corrId echo, canned command responses, one
unsolicited ``newChatItems`` push on connect) — no mocks or test
doubles anywhere.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import json
import os
import stat
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import Server, ServerConnection, serve

from kiss.agents.third_party_agents._account_inbox import INBOX_FILE, sign_in_id
from kiss.agents.third_party_agents._channel_agent_utils import (
    AccountDeletedError,
    load_channel_state,
    save_channel_state,
)
from kiss.agents.third_party_agents.simplex.simplex_sea import (
    SimpleXAgent,
    SimpleXChannelBackend,
    _config,
)
from kiss.tests.agents.third_party_agents.muse_test_utils import tools_by_name, wait_until
from kiss.tests.server.pause import Pause, on_thread

_NEW_CHAT_ITEMS_EVENT: dict[str, Any] = {
    "resp": {
        "type": "newChatItems",
        "chatItems": [
            {
                "chatInfo": {
                    "type": "direct",
                    "contact": {"localDisplayName": "alice"},
                },
                "chatItem": {
                    "chatDir": {"type": "directRcv"},
                    "meta": {"itemId": 42, "itemTs": "2026-01-02T03:04:05Z"},
                    "content": {
                        "type": "rcvMsgContent",
                        "msgContent": {"type": "text", "text": "hello bot"},
                    },
                },
            },
            {
                "chatInfo": {
                    "type": "group",
                    "groupInfo": {"localDisplayName": "team"},
                },
                "chatItem": {
                    "chatDir": {
                        "type": "groupRcv",
                        "groupMember": {"localDisplayName": "bob"},
                    },
                    "meta": {"itemId": 43, "itemTs": "2026-01-02T03:04:06Z"},
                    "content": {
                        "type": "rcvMsgContent",
                        "msgContent": {"type": "text", "text": "hi from group"},
                    },
                },
            },
            {
                "chatInfo": {
                    "type": "direct",
                    "contact": {"localDisplayName": "alice"},
                },
                "chatItem": {
                    "chatDir": {"type": "directSnd"},
                    "meta": {"itemId": 44, "itemTs": "2026-01-02T03:04:07Z"},
                    "content": {
                        "type": "sndMsgContent",
                        "msgContent": {"type": "text", "text": "own sent msg"},
                    },
                },
            },
        ],
    }
}

_CONTACTS_RESP: dict[str, Any] = {
    "type": "contactsList",
    "contacts": [
        {"localDisplayName": "alice"},
        {"localDisplayName": "bob"},
    ],
}

_SEND_OK_RESP: dict[str, Any] = {"type": "newChatItems", "chatItems": []}

_CMD_ERROR_RESP: dict[str, Any] = {
    "type": "chatCmdError",
    "chatError": {"type": "error", "errorType": {"type": "contactNotFound"}},
}

_SHOW_ADDRESS_RESP: dict[str, Any] = {
    "type": "userContactLink",
    "contactLink": {"connReqContact": "simplex:/contact#existing-address"},
}


def _handler(conn: ServerConnection) -> None:
    """Speak the simplex-chat CLI WS protocol for one client connection."""
    conn.send(json.dumps(_NEW_CHAT_ITEMS_EVENT))
    for raw in conn:
        frame = json.loads(raw)
        corr_id = frame["corrId"]
        cmd = frame["cmd"]
        if cmd == "/contacts":
            resp: dict[str, Any] = _CONTACTS_RESP
        elif cmd.startswith("@'alice'"):
            resp = _SEND_OK_RESP
        elif cmd == "/address":
            resp = _CMD_ERROR_RESP
        elif cmd == "/show_address":
            resp = _SHOW_ADDRESS_RESP
        else:
            resp = _CMD_ERROR_RESP
        conn.send(json.dumps({"corrId": corr_id, "resp": resp}))


pytestmark = pytest.mark.usefixtures("isolated_kiss_home")


@pytest.fixture
def simplex_server() -> Iterator[str]:
    """Start a real sync WebSocket server on a free port; yield its ws URL."""
    server: Server = serve(_handler, "127.0.0.1", 0)
    port = server.socket.getsockname()[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"ws://127.0.0.1:{port}"
    finally:
        server.shutdown()
        thread.join(timeout=5.0)
        assert not thread.is_alive(), "websocket server thread did not exit"
        if sys.platform != "win32":
            # websockets 15 ``Server.shutdown`` writes to its POSIX shutdown
            # pipe but never closes it: two fds leaked per fixture use.
            os.close(server.shutdown_watcher)
            os.close(server.shutdown_notifier)


def _authenticate(agent: SimpleXAgent, ws_url: str) -> dict[str, Callable[..., str]]:
    """Run the authenticate_simplex tool and return the tool map."""
    tools = tools_by_name(agent)
    result = json.loads(tools["authenticate_simplex"](ws_url=ws_url))
    assert result["ok"] is True
    return tools_by_name(agent)


def test_agent_unauthenticated_state() -> None:
    """Fresh agent: correct name and a check message pointing at the auth tool.

    The unauthenticated state and the auth-tool trio of a fresh agent are
    pinned for every channel by ``test_base_channel_agent.py``.
    """
    agent = SimpleXAgent()
    assert agent.name == "SimpleX Agent"
    tools = tools_by_name(agent)
    msg = tools["check_simplex_auth"]()
    assert "Not configured" in msg
    assert "authenticate_simplex" in msg


def test_auth_persistence_and_clear(isolated_kiss_home: Path) -> None:
    """authenticate_simplex persists config (0600); check reports it; clear removes it."""
    agent = SimpleXAgent()
    tools = _authenticate(agent, "ws://127.0.0.1:5225")

    config_path = _config.path
    assert config_path == (isolated_kiss_home / "third_party_agents" / "simplex" / "config.json")
    assert config_path.exists()
    if sys.platform != "win32":
        assert stat.S_IMODE(config_path.stat().st_mode) == 0o600
    assert json.loads(config_path.read_text())["ws_url"] == "ws://127.0.0.1:5225"

    assert agent._is_authenticated() is True
    check = json.loads(tools["check_simplex_auth"]())
    assert check == {"ok": True, "ws_url": "ws://127.0.0.1:5225"}

    # Backend tool methods appear after authentication, and nothing else of the
    # backend does: what points it at an endpoint is no tool of the model's.
    names = {t.__name__ for t in agent._get_tools()}
    assert names == {
        "check_simplex_auth",
        "authenticate_simplex",
        "clear_simplex_auth",
        "send_simplex_message",
        "list_simplex_contacts",
        "get_simplex_address",
    }

    # A fresh agent picks up the persisted config.
    assert SimpleXAgent()._is_authenticated() is True

    result = tools["clear_simplex_auth"]()
    assert "cleared" in result.lower()
    assert not config_path.exists()
    assert agent._is_authenticated() is False


def test_authenticate_rejects_empty_url() -> None:
    """authenticate_simplex('') returns an error and stores nothing."""
    agent = SimpleXAgent()
    tools = tools_by_name(agent)
    assert tools["authenticate_simplex"](ws_url="  ") == "ws_url cannot be empty."
    assert agent._is_authenticated() is False
    assert not _config.path.exists()


def test_end_to_end_over_real_websocket(simplex_server: str) -> None:
    """Connect, send, list contacts, poll, error handling, disconnect — for real."""
    agent = SimpleXAgent()
    tools = _authenticate(agent, simplex_server)
    backend = agent._backend

    assert backend.connect() is True
    try:
        assert simplex_server in backend.connection_info

        # Send via the LLM tool to a known contact.
        sent = json.loads(tools["send_simplex_message"](contact="alice", text="hi alice"))
        assert sent == {"ok": True}

        # List contacts through the real /contacts round-trip.
        contacts = json.loads(tools["list_simplex_contacts"]())
        assert contacts["ok"] is True
        assert contacts["contacts"] == ["alice", "bob"]

        # The unsolicited newChatItems event pushed on connect was queued while
        # waiting for command responses; poll drains the normalized messages.
        messages, cursor = backend.poll_messages("", "0", limit=10)
        assert cursor == "0"
        assert [m["text"] for m in messages] == ["hello bot", "hi from group"]

        direct = messages[0]
        assert direct["user"] == "alice"
        assert direct["username"] == "alice"
        assert direct["channel_id"] == "alice"
        assert direct["thread_ts"] == "42"
        assert direct["ts"] == "2026-01-02T03:04:05Z"
        assert backend.is_from_bot(direct) is False

        group = messages[1]
        assert group["user"] == "bob"
        assert group["channel_id"] == "team"
        assert group["thread_ts"] == "43"

        # Sent-direction items are never queued, and is_from_bot flags them.
        assert backend.is_from_bot({"direction": "directSnd"}) is True
        assert backend.is_from_bot({"direction": "groupSnd"}) is True

        # chatCmdError: send_message raises, the tool reports ok False.
        with pytest.raises(RuntimeError, match="chatCmdError"):
            backend.send_message("nosuch", "boo")
        failed = json.loads(tools["send_simplex_message"](contact="nosuch", text="boo"))
        assert failed["ok"] is False
        assert "chatCmdError" in failed["error"]

        # /address reports the address exists; falls back to /show_address.
        address = json.loads(tools["get_simplex_address"]())
        assert address == {"ok": True, "address": "simplex:/contact#existing-address"}
    finally:
        backend.disconnect()
    assert backend._ws is None


def test_poll_filters_by_channel(simplex_server: str) -> None:
    """poll_messages(channel_id=...) keeps only that chat's messages."""
    agent = SimpleXAgent()
    _authenticate(agent, simplex_server)
    backend = agent._backend
    assert backend.connect() is True
    try:
        # The server handler pushes newChatItems asynchronously after the WS
        # handshake, so retry the poll until the push has been queued.
        polled: list[dict[str, str]] = []

        def _polled_team_message() -> bool:
            messages, _ = backend.poll_messages("team", "0", limit=10)
            polled.extend(messages)
            return bool(polled)

        assert wait_until(_polled_team_message, timeout=10.0)
        assert [m["text"] for m in polled] == ["hi from group"]
        # The direct message waits for the poll of its own chat's gateway.
        again, _ = backend.poll_messages("", "0", limit=10)
        assert len(again) == 1 and again[0]["channel_id"] != "team"
    finally:
        backend.disconnect()


def test_tool_errors_when_unreachable(refusing_port: int) -> None:
    """Tools return ok:false JSON (never raise) when the CLI is unreachable."""
    backend = SimpleXChannelBackend()
    result = json.loads(backend.send_simplex_message("alice", "hi"))
    assert result["ok"] is False
    assert "not configured" in result["error"].lower()

    backend._ws_url = f"ws://127.0.0.1:{refusing_port}"
    for tool in (
        lambda: backend.send_simplex_message("alice", "hi"),
        backend.list_simplex_contacts,
        backend.get_simplex_address,
    ):
        result = json.loads(tool())
        assert result["ok"] is False
        assert result["error"]


def test_connect_without_config() -> None:
    """connect() fails cleanly when no config has been saved."""
    backend = SimpleXChannelBackend()
    assert backend.connect() is False
    assert "No SimpleX Chat config" in backend.connection_info


def _event(text: str) -> str:
    """Return the frame of one message received from alice."""
    item = {
        "chatInfo": {"contact": {"localDisplayName": "alice"}},
        "chatItem": {"chatDir": {"type": "directRcv"}, "content": {"msgContent": {"text": text}}},
    }
    return json.dumps({"resp": {"type": "newChatItems", "chatItems": [item]}})


class _Cli:
    """A stand-in simplex-chat CLI, the handler of a real WebSocket server.

    It pushes ``pushed`` numbered messages of alice to each new client,
    ``pause`` seconds apart (``pushed=None``: until the client goes away),
    and then answers every command with a contact list holding its ``name``.
    """

    def __init__(self, name: str = "cli", pushed: int | None = 0, pause: float = 0.0) -> None:
        self.name = name
        self.pushed = pushed
        self.pause = pause
        self.opened = 0
        self.closed = threading.Event()

    def __call__(self, conn: ServerConnection) -> None:
        self.opened += 1
        try:
            for n in itertools.count():
                if n == self.pushed:
                    break
                conn.send(_event(str(n)))
                time.sleep(self.pause)
            for raw in conn:
                resp = {"type": "contactsList", "contacts": [{"localDisplayName": self.name}]}
                conn.send(json.dumps({"corrId": json.loads(raw)["corrId"], "resp": resp}))
        except ConnectionClosed:
            pass
        self.closed.set()


@contextlib.contextmanager
def _serve(cli: _Cli, **options: Any) -> Iterator[str]:
    """Run *cli* on a free port and yield its ws URL (as ``simplex_server`` does)."""
    server: Server = serve(cli, "127.0.0.1", 0, **options)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
    finally:
        server.shutdown()
        thread.join(timeout=5.0)
        if sys.platform != "win32":
            os.close(server.shutdown_watcher)
            os.close(server.shutdown_notifier)


def _poll_one(backend: SimpleXChannelBackend, polled: list[dict[str, Any]]) -> None:
    """Add what one poll for a single message of alice returns to *polled*."""
    polled.extend(backend.poll_messages("alice", "0", limit=1)[0])


@pytest.mark.parametrize("pause", [0.0, 0.05])
def test_a_cli_that_keeps_sending_cannot_hold_a_poll(pause: float) -> None:
    """A poll ends although frames keep coming, and what it read waits for later polls.

    Without a pause between the frames the poll ends at its frame bound,
    with one at its time bound.  The messages it read beyond its limit
    are in the account's inbox, where the backend of the next gateway
    tick (a new process) finds them, in order and without a gap.
    """
    with _serve(_Cli(pushed=None, pause=pause)) as url:
        _authenticate(SimpleXAgent(), url)
        backend = SimpleXChannelBackend()
        assert backend.connect() is True
        polled: list[dict[str, Any]] = []
        poll = threading.Thread(target=_poll_one, args=(backend, polled), daemon=True)
        poll.start()
        try:
            poll.join(timeout=10.0)
            assert not poll.is_alive(), "the poll is still reading frames"
        finally:
            backend.disconnect()
    later, _ = SimpleXChannelBackend().poll_messages("alice", "0", limit=1000)
    texts = [m["text"] for m in polled + later]
    assert len(polled) == 1 and later and texts == [str(n) for n in range(len(texts))]


def _slow_handshake(conn: ServerConnection, request: Any) -> None:
    """Hold the opening handshake long enough for two first commands to overlap."""
    time.sleep(0.3)


def test_commands_share_one_socket_and_follow_the_endpoint() -> None:
    """Two first commands open one socket, and a new endpoint replaces it.

    The messages kept from the first endpoint do not outlive the switch,
    and a backend that was wired to it before (that of a tick still
    running) neither takes the messages of the second one nor adds its
    own to them.  Clearing the sign-in closes the socket and drops the
    kept messages, and nothing is kept for a backend that has no sign-in.
    """
    first, second = _Cli("first", pushed=1), _Cli("second", pushed=1)
    inbox = _config.account_path(INBOX_FILE)
    with _serve(first, process_request=_slow_handshake) as url_a, _serve(second) as url_b:
        agent = SimpleXAgent()
        tools = _authenticate(agent, url_a)
        with ThreadPoolExecutor(2) as pool:
            together = [pool.submit(tools["list_simplex_contacts"]) for _ in range(2)]
        assert [json.loads(f.result())["contacts"] for f in together] == [["first"], ["first"]]
        assert first.opened == 1
        assert inbox.exists()  # the message that ``first`` pushed
        old = SimpleXChannelBackend()
        old._use_endpoint(url_a, sign_in_id(_config))

        tools = _authenticate(agent, url_b)
        assert not inbox.exists()  # it is not handed on as one of ``second``
        assert json.loads(tools["list_simplex_contacts"]())["contacts"] == ["second"]
        assert first.closed.wait(5.0) and (first.opened, second.opened) == (1, 1)

        assert inbox.exists()  # the message that ``second`` pushed
        kept = inbox.read_text()
        assert json.loads(old.list_simplex_contacts())["contacts"] == ["first"]
        with pytest.raises(AccountDeletedError):
            old.poll_messages("", "0")
        old.disconnect()
        assert inbox.read_text() == kept
        tools["clear_simplex_auth"]()
        assert not inbox.exists()
        assert second.closed.wait(5.0)
        stray = SimpleXChannelBackend()
        stray._use_endpoint(url_a, "")
        assert json.loads(stray.list_simplex_contacts())["contacts"] == ["first"]
        stray.disconnect()
        assert SimpleXChannelBackend().poll_messages("", "0") == ([], "0")


def test_two_setups_leave_the_backend_on_the_stored_endpoint() -> None:
    """A setup that another one overtakes before it wires the backend does not win.

    The endpoint was saved under the sign-in's lock and published to
    the backend after it: held in between, the first setup left the
    backend on its endpoint with the second one's stored.
    """
    agent = SimpleXAgent()
    tool = tools_by_name(agent)["authenticate_simplex"]
    first, second = (
        threading.Thread(target=tool, args=(f"ws://127.0.0.1:{port}",), daemon=True)
        for port in (1, 2)
    )
    code = SimpleXChannelBackend._use_endpoint.__code__
    with Pause(code, functools.partial(on_thread, first)) as pause:
        first.start()
        assert pause.paused.wait(10.0)
        second.start()
        second.join(1.0)  # it ends here only where the first setup is not one step
        pause.release()
        first.join(10.0)
        second.join(10.0)
    assert not first.is_alive() and not second.is_alive()
    assert agent._backend._ws_url == (_config.load() or {})["ws_url"]


def _stopped_tick(state_path: Path) -> list[dict[str, Any]]:
    """Poll alice's messages as a gateway tick does, and stop before one is settled."""
    state = load_channel_state(state_path)
    backend = SimpleXChannelBackend()
    assert backend.connect() is True
    try:
        backend.bind_channel_state(state)
        messages, _ = backend.poll_messages("alice", "0")
    finally:
        backend.disconnect()
    state["pending_envelopes"] = [*messages, *state["pending_envelopes"]]  # the runner's parking
    save_channel_state(state_path, state)
    return messages


def test_a_stopped_tick_is_resumed_for_its_endpoint_alone(
    simplex_server: str, tmp_path: Path
) -> None:
    """What a stopped tick had polled comes back as polled, unless the endpoint was replaced.

    The stored message lost its ``thread_ts`` (the item id, under which
    the task's chat is saved), and it outlived a change of the endpoint:
    the message of one CLI was answered through the other.
    """
    state_path = tmp_path / "gateway.json"
    agent = SimpleXAgent()
    _authenticate(agent, simplex_server)
    polled = _stopped_tick(state_path)[0]
    assert (polled["text"], polled["thread_ts"]) == ("hello bot", "42")
    again = _stopped_tick(state_path)[0]
    assert (again["ts"], again["thread_ts"]) == (polled["ts"], "42")
    with _serve(_Cli()) as other:
        _authenticate(agent, other)
        assert _stopped_tick(state_path) == []

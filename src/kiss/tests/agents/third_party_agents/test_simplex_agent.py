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
import gc
import itertools
import json
import os
import re
import socket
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
from websockets.protocol import State
from websockets.sync.server import Server, ServerConnection, serve
from websockets.utils import accept_key

from kiss.agents.third_party_agents._account_inbox import INBOX_FILE, account_inbox, sign_in_id
from kiss.agents.third_party_agents._channel_agent_utils import (
    AccountDeletedError,
    ChannelConfig,
    ChannelRunner,
    config_file_lock,
    load_channel_state,
    save_channel_state,
)
from kiss.agents.third_party_agents.simplex.simplex_sea import (
    SimpleXAgent,
    SimpleXChannelBackend,
    _config,
    _make_backend,
)
from kiss.tests.agents.third_party_agents.muse_test_utils import tools_by_name, wait_until
from kiss.tests.server.pause import Pause, Pauses, logged, on_thread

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
        elif cmd.startswith(("@'alice' ", "#'team' ")):
            resp = _SEND_OK_RESP
        elif cmd == "/address":
            resp = _CMD_ERROR_RESP
        elif cmd == "/show_address":
            resp = _SHOW_ADDRESS_RESP
        else:
            resp = _CMD_ERROR_RESP
        conn.send(json.dumps({"corrId": corr_id, "resp": resp}))


pytestmark = pytest.mark.usefixtures("isolated_kiss_home")


@contextlib.contextmanager
def _serve(handler: Callable[[ServerConnection], None], **options: Any) -> Iterator[str]:
    """Run a real sync WebSocket server of *handler* on a free port; yield its ws URL."""
    server: Server = serve(handler, "127.0.0.1", 0, **options)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
    finally:
        server.shutdown()
        thread.join(timeout=5.0)
        assert not thread.is_alive(), "websocket server thread did not exit"
        if sys.platform != "win32":
            # websockets 15 ``Server.shutdown`` writes to its POSIX shutdown
            # pipe but never closes it: two fds leaked per server.
            os.close(server.shutdown_watcher)
            os.close(server.shutdown_notifier)


@pytest.fixture
def simplex_server() -> Iterator[str]:
    """Start the CLI of :func:`_handler` on a free port; yield its ws URL."""
    with _serve(_handler) as url:
        yield url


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
        # A group is named as in the CLI's commands, and so is the chat of its messages.
        sent = json.loads(tools["send_simplex_message"](contact="#team", text="hi team"))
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
        assert group["channel_id"] == "#team"
        backend.send_message(group["channel_id"], "the reply")  # reaches the group
        # Before group ids had the ``#``: a bare name that is no contact names a group.
        found = [backend.find_channel(name) for name in ("alice", "team", "#team")]
        assert found == ["alice", "#team", "#team"]
        backend.send_message("team", "a reply recorded then")  # @'team' fails, #'team' not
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
        with account_inbox(_config) as inbox:  # kept before group ids had the ``#``
            inbox.append({"channel_id": "team", "direction": "groupRcv", "text": "kept"})

        def _polled_team_messages() -> bool:
            messages, _ = backend.poll_messages("#team", "0", limit=10)
            polled.extend(messages)
            return len(polled) >= 2

        assert wait_until(_polled_team_messages, timeout=10.0)
        assert [(m["channel_id"], m["text"]) for m in polled] == [
            ("#team", "kept"),
            ("#team", "hi from group"),
        ]
        # The direct message waits for the poll of its own chat's gateway.
        again, _ = backend.poll_messages("", "0", limit=10)
        assert len(again) == 1 and again[0]["channel_id"] == "alice"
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

    It hangs up on its first ``hang_ups`` clients at once, pushes
    ``pushed`` numbered messages of alice to each other new client,
    ``pause`` seconds apart (``pushed=None``: until the client goes away
    or ``stop`` is set), and then answers every command (kept in
    ``commands``) with a contact list holding its ``name``.
    """

    def __init__(
        self, name: str = "cli", pushed: int | None = 0, pause: float = 0.0, hang_ups: int = 0
    ) -> None:
        self.name = name
        self.pushed = pushed
        self.pause = pause
        self.hang_ups = hang_ups
        self.opened = 0
        self._opening = threading.Lock()  # the server runs a thread per client
        self.commands: list[str] = []
        self.closed = threading.Event()
        self.stop = threading.Event()

    def __call__(self, conn: ServerConnection) -> None:
        with self._opening:
            self.opened += 1
            hang_up = self.opened <= self.hang_ups
        if hang_up:
            return
        try:
            for n in itertools.count():
                if n == self.pushed or self.stop.is_set():
                    break
                conn.send(_event(str(n)))
                time.sleep(self.pause)
            for raw in conn:
                frame = json.loads(raw)
                self.commands.append(frame["cmd"])
                resp = {"type": "contactsList", "contacts": [{"localDisplayName": self.name}]}
                conn.send(json.dumps({"corrId": frame["corrId"], "resp": resp}))
        except ConnectionClosed:
            pass
        self.closed.set()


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
    cli = _Cli(pushed=None, pause=pause)
    with _serve(cli) as url:
        _authenticate(SimpleXAgent(), url)
        backend = SimpleXChannelBackend()
        assert backend.connect() is True
        polled: list[dict[str, Any]] = []
        poll = threading.Thread(target=_poll_one, args=(backend, polled), daemon=True)
        poll.start()
        try:
            poll.join(timeout=10.0)
            ended = not poll.is_alive()
        finally:
            cli.stop.set()  # a poll still reading has its socket's lock: let it end first
            poll.join(timeout=10.0)
            if not poll.is_alive():  # a wedged poll keeps the lock disconnect waits for
                backend.disconnect()
    assert ended, "the poll is still reading frames"
    later, _ = SimpleXChannelBackend().poll_messages("alice", "0", limit=1000)
    texts = [m["text"] for m in polled + later]
    assert len(polled) == 1 and later and texts == [str(n) for n in range(len(texts))]


def _held_handshake(
    entered: threading.Event, go: threading.Event, conn: ServerConnection, request: Any
) -> None:
    """Set *entered* and hold the opening handshake until *go* (10 s at most)."""
    entered.set()
    go.wait(10.0)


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
    entered, go = threading.Event(), threading.Event()
    held = functools.partial(_held_handshake, entered, go)
    with (
        _serve(first, process_request=held) as url_a,
        _serve(second) as url_b,
        contextlib.ExitStack() as cleanup,  # closes the sockets before the servers stop
    ):
        agent = SimpleXAgent()
        cleanup.callback(agent._backend.disconnect)
        tools = _authenticate(agent, url_a)
        commands: list[dict[str, Any]] = []
        send_code = SimpleXChannelBackend._send_cmd.__code__
        with ThreadPoolExecutor(2) as pool, Pause(send_code, functools.partial(logged, commands)):
            together = [pool.submit(tools["list_simplex_contacts"]) for _ in range(2)]
            try:  # the first command opens the socket while the second one waits for it
                assert entered.wait(10.0), "no command opened a socket"
                assert wait_until(lambda: len(commands) == 2, timeout=10.0)
            finally:
                go.set()
        assert [json.loads(f.result())["contacts"] for f in together] == [["first"], ["first"]]
        assert first.opened == 1
        assert inbox.exists()  # the message that ``first`` pushed
        old = SimpleXChannelBackend()
        cleanup.callback(old.disconnect)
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
        cleanup.callback(stray.disconnect)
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
    urls = [f"ws://127.0.0.1:{port}" for port in (1, 2)]
    results: dict[str, Any] = {}
    first, second = (
        threading.Thread(target=_set_up, args=(tool, url, results), daemon=True) for url in urls
    )
    asked = threading.Event()
    held = Pause(SimpleXChannelBackend._use_endpoint.__code__, functools.partial(on_thread, first))
    with Pauses(held, _asking_for_sign_in_lock(second, asked)):
        first.start()
        assert held.paused.wait(10.0)
        second.start()
        assert asked.wait(10.0), "the second setup never asked for the sign-in lock"
        held.release()
        first.join(10.0)
        second.join(10.0)
    assert not first.is_alive() and not second.is_alive()
    assert results == {url: {"ok": True, "message": "SimpleX Chat configured."} for url in urls}
    assert agent._backend._ws_url == (_config.load() or {})["ws_url"] == urls[1]


def _set_up(tool: Callable[[str], str], ws_url: str, results: dict[str, Any]) -> None:
    """Run the setup *tool* for *ws_url* and keep what it returned under that URL."""
    results[ws_url] = json.loads(tool(ws_url))


def _asks_for_sign_in_lock(
    thread: threading.Thread, asked: threading.Event, frame_locals: dict[str, Any]
) -> bool:
    """Note *thread* asking for the sign-in lock: a *matching* of :class:`Pause`."""
    lock = _config.account_path("sign_in")
    if threading.current_thread() is thread and frame_locals.get("path") == lock:
        asked.set()
    return False


def _asking_for_sign_in_lock(thread: threading.Thread, asked: threading.Event) -> Pause:
    """Return the :class:`Pause` that sets *asked* once *thread* asks for the sign-in lock.

    The call is noted as it enters ``config_file_lock``, before it waits
    for the lock that the other operation holds.
    """
    lock_code = config_file_lock.__wrapped__.__code__  # type: ignore[attr-defined]
    return Pause(lock_code, functools.partial(_asks_for_sign_in_lock, thread, asked))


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


def _is_closed(ws: Any) -> bool:
    """Tell whether the WebSocket *ws* has seen its connection closed."""
    return ws.state is State.CLOSED


def test_a_connection_the_cli_closed_is_opened_again() -> None:
    """The command that finds the socket closed fails, and the next one reconnects.

    The closed socket was kept: every later command of the backend
    failed although the CLI was listening again.
    """
    cli = _Cli(hang_ups=1)
    with _serve(cli) as url:
        backend = SimpleXChannelBackend()
        backend._use_endpoint(url, "")
        with backend._io_lock:
            ws = backend._socket()
        assert wait_until(functools.partial(_is_closed, ws), timeout=10.0)
        failed = json.loads(backend.list_simplex_contacts())
        assert failed["ok"] is False and "connection closed" in failed["error"]
        assert json.loads(backend.list_simplex_contacts())["contacts"] == ["cli"]
        assert cli.opened == 2
        del backend, ws
        gc.collect()  # a toolset is dropped without a disconnect: its socket goes with it
        assert cli.closed.wait(5.0)


def _answer_and_read_slowly(listener: socket.socket, done: threading.Event) -> None:
    """Accept one client, complete its WebSocket handshake, then read 16 KiB at a time.

    A client that does not come or end its handshake in 10 s, or ends it
    early, or *done*, ends it.
    """
    deadline = time.monotonic() + 10.0
    listener.settimeout(10.0)
    conn, _ = listener.accept()
    with conn:
        request = b""
        while b"\r\n\r\n" not in request:
            left = deadline - time.monotonic()
            if done.is_set() or left <= 0:
                return
            conn.settimeout(min(left, 0.1))
            with contextlib.suppress(TimeoutError):
                chunk = conn.recv(4096)
                if not chunk:
                    return
                request += chunk
        found = re.search(rb"sec-websocket-key: *(\S+)", request, re.IGNORECASE)
        assert found is not None
        conn.sendall(
            b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
            b"Connection: Upgrade\r\nSec-WebSocket-Accept: "
            + accept_key(found.group(1).decode()).encode()
            + b"\r\n\r\n"
        )
        conn.settimeout(0.015)
        while not done.is_set():
            with contextlib.suppress(TimeoutError):
                if not conn.recv(16384):
                    break
            time.sleep(0.015)


def test_a_cli_that_reads_slowly_cannot_hold_a_command() -> None:
    """A write the CLI does not take in the command's timeout ends then and drops the socket.

    The write had no deadline: it held the socket's lock, and the tool
    call, as long as the CLI took a little now and then.
    """
    done = threading.Event()
    backend = SimpleXChannelBackend()
    errors: list[Exception] = []
    with socket.create_server(("127.0.0.1", 0)) as listener:
        cli = threading.Thread(target=_answer_and_read_slowly, args=(listener, done), daemon=True)
        backend._use_endpoint(f"ws://127.0.0.1:{listener.getsockname()[1]}", "")
        command = threading.Thread(
            target=_record_error, args=(backend, "x" * (16 << 20), errors), daemon=True
        )
        cli.start()
        if sys.platform == "win32":
            # Winsock takes a whole write at once, whatever its size: the write that
            # waits for the CLI is the next one, behind the bytes it has yet to read.
            with pytest.raises(RuntimeError, match="response timeout"):
                backend._send_cmd("x" * (16 << 20), timeout=0.5)
        command.start()
        try:
            command.join(5.0)
            # What the command did on its own: the CLI closing its end next ends it too.
            ended, failed, ws = not command.is_alive(), list(errors), backend._ws
        finally:
            done.set()
            cli.join(10.0)
            command.join(10.0)
    assert not cli.is_alive() and not command.is_alive()
    assert ended, "the write is still blocked"
    assert len(failed) == 1 and "connection closed" in str(failed[0])
    assert ws is None


def _record_error(backend: SimpleXChannelBackend, cmd: str, errors: list[Exception]) -> None:
    """Send *cmd* with a short timeout and add what it raised to *errors*."""
    try:
        backend._send_cmd(cmd, timeout=0.5)
    except RuntimeError as e:
        errors.append(e)


def test_an_inbox_that_cannot_keep_does_not_undo_a_command() -> None:
    """A damaged inbox loses the pushed message, not the answer of the command."""
    with _serve(_Cli(pushed=1)) as url:
        agent = SimpleXAgent()
        tools = _authenticate(agent, url)
        _config.account_path(INBOX_FILE).write_text("not json", encoding="utf-8")
        assert json.loads(tools["list_simplex_contacts"]()) == {"ok": True, "contacts": ["cli"]}
        agent._backend.disconnect()


def test_an_undelivered_reply_is_not_resent_through_another_cli(tmp_path: Path) -> None:
    """A gateway resends a reply it could not send through the same CLI only."""
    state_path = tmp_path / "gateway.json"
    first, second = _Cli("first"), _Cli("second")
    lost = {"channel_id": "alice", "thread_ts": "", "text": "lost", "created": time.time()}
    with _serve(first) as url_a, _serve(second) as url_b:
        agent = SimpleXAgent()
        for url in (url_a, url_b):
            _authenticate(agent, url)
            state = load_channel_state(state_path)
            state["ledger"] = [lost]
            save_channel_state(state_path, state)
            runner = ChannelRunner(_make_backend(), "", "SimpleX", state_path=state_path)
            assert runner.run_once() == 0
            assert load_channel_state(state_path)["ledger"] == []
    assert first.commands == ["@'alice' (recovered reply) lost"]
    assert second.commands == []


def _tick(runner: ChannelRunner, ended: threading.Event) -> None:
    """Run one gateway tick, which a sign-in replaced under it may end; then set *ended*."""
    with contextlib.suppress(AccountDeletedError):
        runner.run_once()
    ended.set()


def test_a_reply_is_not_resent_through_a_cli_set_up_while_a_tick_connects(
    tmp_path: Path,
) -> None:
    """The tick that a new setup overtakes as it loads the configuration resends to the old CLI.

    The tick read the old sign-in's id, then the new one's endpoint: the
    reply recorded for the old CLI went to the new one.
    """
    state_path = tmp_path / "gateway.json"
    first, second = _Cli("first"), _Cli("second")
    lost = {"channel_id": "alice", "thread_ts": "", "text": "lost", "created": time.time()}
    with _serve(first) as url_a, _serve(second) as url_b:
        agent = SimpleXAgent()
        _authenticate(agent, url_a)
        assert ChannelRunner(_make_backend(), "", "SimpleX", state_path=state_path).run_once() == 0
        state = load_channel_state(state_path)
        state["ledger"] = [lost]
        save_channel_state(state_path, state)
        runner = ChannelRunner(_make_backend(), "", "SimpleX", state_path=state_path)
        ended, asked = threading.Event(), threading.Event()
        results: dict[str, Any] = {}
        tick = threading.Thread(target=_tick, args=(runner, ended), daemon=True)
        tool = tools_by_name(agent)["authenticate_simplex"]
        setup = threading.Thread(target=_set_up, args=(tool, url_b, results), daemon=True)
        held = Pause(ChannelConfig.load.__code__, functools.partial(on_thread, tick))
        with Pauses(held, _asking_for_sign_in_lock(setup, asked)):
            tick.start()
            assert held.paused.wait(10.0)
            setup.start()
            assert asked.wait(10.0), "the setup never asked for the sign-in lock"
            held.release()
            tick.join(10.0)
            setup.join(10.0)
        assert not tick.is_alive() and not setup.is_alive()
    assert ended.is_set() and results[url_b]["ok"] is True
    assert agent._backend._ws_url == (_config.load() or {})["ws_url"] == url_b
    assert "@'alice' (recovered reply) lost" in first.commands
    assert second.commands == []

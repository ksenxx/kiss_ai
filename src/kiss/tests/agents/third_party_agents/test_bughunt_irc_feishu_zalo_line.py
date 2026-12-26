# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests reproducing bugs in irc/feishu/zalo/line agents — no mocks.

Bugs covered:
(A) IRC use_tls persisted as str(bool) so "False" is truthy -> TLS on plain sockets.
(B) IRC PRIVMSG text parsed with lstrip(":") corrupting text starting with ":".
(C) IRC substring check "PRIVMSG" in line misclassifies non-PRIVMSG lines.
(D) IRC send_message silently no-ops when not connected (breaks retry contract).
(E/F) Feishu send_message swallows failures / must raise when unconfigured.
(M) Feishu's poll read one page of the chat, without a cursor, and took the app's own
    replies for a user's; authenticate_feishu stored a secret Feishu refuses.
(G) Zalo send_message discards error JSON and never raises.
(H) LINE send_message silently returns when unconfigured / swallows errors.
(I) Zalo/LINE poll_messages ignore channel_id when draining the webhook queue.
(J) LINE webhook listener queued any POSTed event without checking X-Line-Signature.
(K) Zalo webhook listener queued any POSTed event without checking X-ZEvent-Signature.
(L) Moving a LINE/Zalo token to the Muse vault rewrote a non-string stored beside it as text,
    which then passed as the webhook verification key.
"""

from __future__ import annotations

import base64
import gc
import hashlib
import hmac
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Event
from typing import Any, cast

import pytest

from kiss.agents.third_party_agents import _kiss_web_launcher
from kiss.agents.third_party_agents._account_inbox import account_inbox, sign_in_id
from kiss.agents.third_party_agents._channel_agent_utils import (
    ChannelConfig,
    ChannelRunner,
    config_file_lock,
    load_channel_state,
)
from kiss.agents.third_party_agents.feishu.feishu_sea import (
    _POLL_PAGES,
    FeishuAgent,
    FeishuChannelBackend,
)
from kiss.agents.third_party_agents.feishu.feishu_sea import _config as _feishu_config
from kiss.agents.third_party_agents.feishu.feishu_sea import (
    _make_backend as _make_feishu_backend,
)
from kiss.agents.third_party_agents.irc import irc_sea
from kiss.agents.third_party_agents.irc.irc_sea import IRCChannelBackend
from kiss.agents.third_party_agents.irc.irc_sea import _config as _irc_config
from kiss.agents.third_party_agents.line import line_sea
from kiss.agents.third_party_agents.line.line_sea import LineAgent, LineChannelBackend
from kiss.agents.third_party_agents.line.line_sea import _config as _line_config
from kiss.agents.third_party_agents.muse_auth import __main__ as muse_cli
from kiss.agents.third_party_agents.zalo.zalo_sea import ZaloAgent, ZaloChannelBackend
from kiss.agents.third_party_agents.zalo.zalo_sea import _config as _zalo_config
from kiss.agents.third_party_agents.zalo.zalo_sea import _keep_text_message as _keep_zalo_message
from kiss.tests.agents.third_party_agents.irc_test_utils import IRCServer, read_lines
from kiss.tests.agents.third_party_agents.muse_test_utils import (
    asking_for_config_lock,
    auth_tools,
    loopback_policy,
    wait_until,
)
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    half_closed_post_status,
    raw_post_status,
    recording_server,
)
from kiss.tests.server.pause import Pause, Pauses, any_call


def _is_startup_wait(frame_locals: dict[str, Any]) -> bool:
    """Match the second ``connect`` waits for its reader: a *matching* of :class:`Pause`.

    Held at ``Thread.join``, a connect has published its connection and
    not looked yet whether the server kept it: what a test does
    meanwhile is done before that look, however slow the machine.
    """
    return frame_locals.get("timeout") == 1.0


class TestIRCBugs:
    """IRC bugs (A)-(D) against a real loopback TCP listener.

    Nothing answers a TLS ClientHello, so a regression of (A) fails
    ``connect`` only after the backend's 30 s handshake timeout.

    Not reachable from outside, so not tested: a ``disconnect`` between
    the publication of a reader and its start (the reader is started
    before it is published), and one between the registration and the
    publication (the dial takes no time on loopback; the test of a
    ``disconnect`` during a ``connect`` holds for it as well).
    """

    @pytest.fixture(autouse=True)
    def _isolated(self, isolated_kiss_home: Path):
        """Clean IRC config, a loopback IRC listener and a backend per test."""
        with closing(IRCServer()) as self.server:
            self.backend = IRCChannelBackend()
            try:
                yield
            finally:
                self.backend.disconnect()

    def test_use_tls_false_connects_plaintext(self) -> None:
        """(A) connect_irc(use_tls=False) must not attempt TLS."""
        result = json.loads(
            self.backend.connect_irc(
                server="127.0.0.1",
                port=self.server.port,
                nick="kissbot",
                realname="Build Bot",
                use_tls=False,
            )
        )
        assert result["ok"] is True, result
        with self.server.accept() as conn:
            lines = read_lines(conn, "USER")
        assert "NICK kissbot" in lines and "USER kissbot 0 * :Build Bot" in lines
        cfg = json.loads(_irc_config.path.read_text())
        assert cfg["use_tls"].lower() in ("", "false")

    def test_legacy_str_false_config_connects_plaintext(self) -> None:
        """(A) legacy configs storing use_tls="False" must connect plaintext."""
        _irc_config.save(
            {
                "server": "127.0.0.1",
                "nick": "kissbot",
                "port": str(self.server.port),
                "password": "",
                "use_tls": "False",
            }
        )
        assert self.backend.connect() is True, self.backend._connection_info
        with self.server.accept() as conn:
            lines = read_lines(conn, "USER")
        # A config from before the real name was stored registers the nick as one.
        assert "NICK kissbot" in lines and "USER kissbot 0 * :kissbot" in lines

    def _connect(self, port: int) -> bool:
        """Point the backend at the loopback *port*; return whether it connected."""
        return bool(json.loads(self.backend.connect_irc("127.0.0.1", port, "kissbot"))["ok"])

    def test_a_failed_or_dropped_connection_is_not_kept(self, refusing_port: int) -> None:
        """A reconnect that fails, or a server that hangs up, leaves no socket to send on.

        A registration line that fails to send takes the same path as
        the failed dial; a socket cannot be made to refuse it here
        without a test double.
        """
        assert self._connect(self.server.port) is True
        with self.server.accept() as first:
            read_lines(first, "USER")
            assert self._connect(refusing_port) is False
            assert self.backend._sock is None
            assert first.recv(64) == b""  # not kept for the traffic meant for the new server
            with pytest.raises(RuntimeError, match="Not connected to IRC"):
                self.backend.send_message("#chan", "for the new server")
        assert self._connect(self.server.port) is True
        self.server.accept().close()  # the server hangs up
        deadline = time.monotonic() + 5
        while self.backend._sock is not None and time.monotonic() < deadline:
            time.sleep(0.05)
        self.backend.send_message("#chan", "after the hang-up")  # connects again
        with self.server.accept() as again:
            assert "PRIVMSG #chan :after the hang-up" in read_lines(again, "PRIVMSG")

    def test_a_new_connection_starts_without_the_messages_of_the_last(self) -> None:
        """What one server sent is not polled as a message of the next server's channel."""
        assert self._connect(self.server.port) is True
        with self.server.accept() as first, closing(IRCServer()) as other:
            read_lines(first, "USER")
            first.sendall(b":alice!u@h PRIVMSG #room :read from the first server\r\n")
            deadline = time.monotonic() + 5
            while self.backend._message_queue.empty() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not self.backend._message_queue.empty()
            first.sendall(b":alice!u@h PRIVMSG #room :on its way from the first server\r\n")
            assert self._connect(other.port) is True
            with other.accept() as second:
                read_lines(second, "USER")
                second.sendall(b":bob!u@h PRIVMSG #room :from the second server\r\n")
                messages: list = []
                deadline = time.monotonic() + 5
                while not messages and time.monotonic() < deadline:
                    messages, _ = self.backend.poll_messages("#room", "")
                    time.sleep(0.05)
        assert [m["text"] for m in messages] == ["from the second server"]

    def test_a_server_that_hangs_up_at_once_is_not_connected(self) -> None:
        """A connection the server closes once it is registered is reported as failed."""
        join = threading.Thread.join.__code__
        with ThreadPoolExecutor(max_workers=1) as pool, Pause(join, _is_startup_wait) as startup:
            connecting = pool.submit(self.backend.connect_irc, "127.0.0.1", self.server.port, "bot")
            with self.server.accept() as conn:
                read_lines(conn, "USER")
            assert startup.paused.wait(10)
            reader = self.backend._reader_thread
            assert reader is not None and wait_until(lambda: not reader.is_alive())
            startup.release()
            result = json.loads(connecting.result(timeout=10))
        assert result["ok"] is False and "was closed" in result["error"], result
        assert self.backend._sock is None

    @pytest.mark.parametrize(
        "refusal",
        [
            b":srv 433 * bot :Nickname is already in use",
            b":srv 437 * bot :Nick temporarily unavailable",
            b":srv  437 * bot :Nick temporarily unavailable",
            b"ERROR :Closing link",
            b":srv ERROR :Closing link",
            b":srv  ERROR :Closing link",
        ],
    )
    def test_a_refused_registration_is_not_connected(self, refusal: bytes) -> None:
        """A server that refuses the registration and keeps the line open is no connection.

        The session cannot be used (a PRIVMSG on it is never delivered),
        so the backend hangs up instead of reporting it connected.
        """
        join = threading.Thread.join.__code__
        with ThreadPoolExecutor(max_workers=1) as pool, Pause(join, _is_startup_wait) as startup:
            connecting = pool.submit(self.backend.connect_irc, "127.0.0.1", self.server.port, "bot")
            with self.server.accept() as conn:
                read_lines(conn, "USER")
                assert startup.paused.wait(10)
                conn.sendall(refusal + b"\r\n")
                reader = self.backend._reader_thread
                assert reader is not None and wait_until(lambda: not reader.is_alive())
                startup.release()
                result = json.loads(connecting.result(timeout=10))
                conn.settimeout(5)
                assert conn.recv(64) == b""
        assert result["ok"] is False and "was closed" in result["error"], result
        assert self.backend._sock is None

    def test_a_disconnect_during_a_connect_wins(self) -> None:
        """A connection that is being made when ``disconnect`` runs is closed, not kept.

        Nor is it reported as made when its reader, held here inside a
        line of the server, has not ended by the time the connect looks.
        """
        busy = Pause(IRCChannelBackend._handle_line.__code__, lambda _locals: True)
        startup = Pause(threading.Thread.join.__code__, _is_startup_wait)
        with ThreadPoolExecutor(max_workers=2) as pool, Pauses(busy, startup):
            connecting = pool.submit(self._connect, self.server.port)
            with self.server.accept() as conn:
                read_lines(conn, "USER")
                assert startup.paused.wait(10)
                conn.sendall(b":srv NOTICE kissbot :welcome\r\n")
                assert busy.paused.wait(10)
                disconnecting = pool.submit(self.backend.disconnect)  # waits for the reader
                assert wait_until(lambda: self.backend._sock is None)
                startup.release()
                assert connecting.result(timeout=10) is False
                assert self.backend._sock is None and self.backend._connection_info == ""
                busy.release()
                disconnecting.result(timeout=10)
                conn.settimeout(5)
                assert conn.recv(64) == b""

    def test_of_two_sign_ins_that_overlap_the_later_one_is_kept(self) -> None:
        """A sign-in overtaken once it stored its configuration fails; the later one stays whole."""
        retire = IRCChannelBackend._retire.__code__  # entered between the storing and the dial
        with closing(IRCServer()) as other, ThreadPoolExecutor(max_workers=1) as pool:
            with Pause(retire, lambda _locals: True) as stored:
                first = pool.submit(
                    self.backend.connect_irc, "127.0.0.1", self.server.port, "first"
                )
                assert stored.paused.wait(10)
                second = json.loads(self.backend.connect_irc("127.0.0.1", other.port, "second"))
                stored.release()
                overtaken = json.loads(first.result(timeout=20))
            assert second["ok"] is True and overtaken["ok"] is False, (second, overtaken)
            sock = self.backend._sock
            assert sock is not None and sock.getpeername()[1] == other.port
            assert self.backend._nick == "second"
            assert self.backend._connection_info == "Connected to 127.0.0.1 as second"
            assert json.loads(_irc_config.path.read_text())["nick"] == "second"
            with other.accept() as kept:
                assert "NICK second" in read_lines(kept, "USER")

    def test_a_sign_in_without_a_server_is_no_configuration(self) -> None:
        """What is stored without a server loads as no configuration, and connects as none."""
        result = json.loads(self.backend.connect_irc(" ", self.server.port, "kissbot"))
        assert result == {"ok": False, "error": "No IRC config found."}
        assert self.backend._nick == "" and _irc_config.load() is None

    def test_privmsg_text_and_command_parsing(self) -> None:
        """(B)+(C) text keeps a single leading ':'; non-PRIVMSG lines ignored.

        The first line ends in a euro sign whose three bytes the reader's
        4096-byte reads cut in two: it arrives whole, not as U+FFFD.
        """
        result = json.loads(
            self.backend.connect_irc(
                server="127.0.0.1", port=self.server.port, nick="kissbot", use_tls=False
            )
        )
        assert result["ok"] is True, result
        long_line = ":u!u@h PRIVMSG #ch :" + "a" * 4075 + "\u20ac"
        assert len(long_line.encode()) == 4098  # the sign's first byte is the 4096th
        with self.server.accept() as conn:
            conn.sendall(long_line.encode() + b"\r\n")
            conn.sendall(b":alice!u@h PRIVMSG #ch ::) hello\r\n")
            conn.sendall(b":srv NOTICE kissbot :please use PRIVMSG to chat\r\n")
            # A channel's refusal is not the session's: the line stays up.
            conn.sendall(b":srv 437 kissbot  #busy :Channel temporarily unavailable\r\n")
            conn.sendall(b"PING :tick\r\n")
            pong = read_lines(conn, "PONG")[-1]
            # Sentinel PRIVMSG on the same TCP connection: FIFO ordering guarantees
            # the NOTICE and the 437 were processed before the sentinel is queued, so
            # once it arrives we know they were (correctly) not enqueued.
            conn.sendall(b":bob!u@h PRIVMSG #ch :sentinel\r\n")
            messages: list = []
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and len(messages) < 3:
                more, _ = self.backend.poll_messages("", "")
                messages.extend(more)
                time.sleep(0.1)
        assert [m["text"] for m in messages] == [
            "a" * 4075 + "\u20ac",
            ":) hello",
            "sentinel",
        ], messages
        assert messages[1]["user"] == "alice"
        assert messages[1]["target"] == "#ch"
        assert pong == "PONG :tick"
        assert messages[2]["user"] == "bob"


def test_irc_send_message_unconnected_raises() -> None:
    """(D) send_message must raise when not connected so retries work."""
    backend = IRCChannelBackend()
    with pytest.raises(RuntimeError):
        backend.send_message("#ch", "hi")


class TestIRCFreshDaemonTools:
    """A fresh daemon-side agent's IRC tools must really reach the server.

    The ``kiss.server.sorcar.run`` SEA contract builds a FRESH
    ``IRCAgent`` inside the daemon via this module's ``IrcSea().tools([])``.
    That backend starts disconnected, so its messaging tools must
    connect on demand from the persisted config instead of silently
    reporting success while sending nothing.
    """

    @pytest.fixture(autouse=True)
    def _isolated(self, isolated_kiss_home: Path):
        """Clean IRC config and a loopback IRC listener per test."""
        with closing(IRCServer()) as self.server:
            yield

    def _daemon_tools(self) -> dict[str, Any]:
        """The tools a daemon task gets, for a config that names the loopback listener."""
        _irc_config.save(
            {
                "server": "127.0.0.1",
                "nick": "kissbot",
                "port": str(self.server.port),
                "password": "",
                "use_tls": "false",
            }
        )
        return {t.__name__: t for t in irc_sea.IrcSea().tools([])}

    def test_the_connection_ends_with_the_tools_of_its_task(self) -> None:
        """Dropping a task's tools hangs up: no reader or socket stays behind in the daemon."""
        tools = self._daemon_tools()
        for text in ("one", "two"):  # both on the task's one connection
            assert json.loads(tools["post_message"]("#chan", text))["ok"] is True
        with self.server.accept() as conn:
            assert "PRIVMSG #chan :two" in read_lines(conn, "PRIVMSG #chan :two")
            del tools
            gc.collect()
            conn.settimeout(10)
            assert conn.recv(64) == b""

    def test_tools_post_message_connects_on_demand(self) -> None:
        """``IrcSea().tools([])``' fresh backend lazily connects and really sends."""
        tools = self._daemon_tools()
        assert "post_message" in tools, "authenticated backend tools expected"
        backend: IRCChannelBackend = tools["post_message"].__self__
        try:
            result = json.loads(tools["post_message"]("#chan", "from daemon"))
            assert result["ok"] is True, result
            with self.server.accept() as conn:
                assert "PRIVMSG #chan :from daemon" in read_lines(conn, "PRIVMSG"), (
                    "the lazily-connected backend must really send the line"
                )
        finally:
            tools["clear_irc_auth"]()
        assert backend._sock is None and backend._reader_thread is None
        assert "Not configured for IRC" in tools["check_irc_auth"]()

    def test_fresh_backend_post_message_fails_loudly_without_config(self) -> None:
        """No config: the tool must report an error, never a false ok."""
        backend = IRCChannelBackend()
        backend._nick = "kissbot"
        result = json.loads(backend.post_message("#chan", "hi"))
        assert result["ok"] is False
        assert "Not connected to IRC" in result["error"]


class _JSONResponder(RecordingHandler):
    body: bytes = b"{}"

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        self.record_request(self._read_body(), headers=dict(self.headers))
        self._reply(200, type(self).body.decode())


def _zalo_backend(server: RecordingServer | None = None) -> ZaloChannelBackend:
    """Return an authenticated Zalo backend, pointed at *server* when given."""
    backend = ZaloChannelBackend(api_base=f"{server.base_url}/v2.0/oa" if server else "")
    backend._access_token = "tok"
    return backend


@contextmanager
def _zalo_api(body: bytes) -> Iterator[tuple[ZaloChannelBackend, RecordingServer]]:
    """Serve *body* to every POST; yield a backend whose API base is that server, and the server."""
    handler = type("Handler", (_JSONResponder,), {"body": body})
    with recording_server(handler) as server:
        yield _zalo_backend(server), server


def _keep_zalo_messages(*users: str) -> None:
    """Keep one message of each of *users* in the Zalo account's inbox, as the listener does."""
    with account_inbox(_zalo_config) as inbox:
        inbox.extend({"ts": "1", "user": user, "text": f"from {user}"} for user in users)


def _append_upload(backend: ZaloChannelBackend, path: str, answers: list[str]) -> None:
    """Append what ``upload_image(path)`` answers to *answers*."""
    answers.append(backend.upload_image(path))


class TestZaloBugs:
    """Zalo bugs (G) send errors swallowed and (I) poll ignores channel_id."""

    def test_send_message_raises_on_api_error(self) -> None:
        """(G) send_message must raise when the Zalo API reports an error."""
        with _zalo_api(b'{"error": 1, "message": "token expired"}') as (backend, _):
            with pytest.raises(RuntimeError, match="token expired"):
                backend.send_message("U1", "hello")

    def test_send_message_success_does_not_raise(self) -> None:
        """(G) send_message succeeds silently when the API accepts the message it was sent."""
        with _zalo_api(b'{"error": 0, "data": {"message_id": "m1"}}') as (backend, server):
            backend.send_message("U1", "hello")
        assert [(r["method"], r["path"], r["body"]) for r in server.requests] == [
            (
                "POST",
                "/v2.0/oa/message/text",
                {"recipient": {"user_id": "U1"}, "message": {"text": "hello"}},
            )
        ]
        assert server.header("access_token") == "tok"

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a named pipe")
    def test_upload_of_a_pipe_is_refused_without_waiting(self, tmp_path: Path) -> None:
        """A named pipe nobody writes to is refused at once, not waited on, and nothing is sent."""
        pipe = tmp_path / "image.png"
        os.mkfifo(pipe)
        answers: list[str] = []
        with _zalo_api(b'{"error": 0, "data": {"attachment_id": "a1"}}') as (backend, server):
            upload = threading.Thread(
                target=_append_upload, args=(backend, str(pipe), answers), daemon=True
            )
            upload.start()
            upload.join(10)
            image = tmp_path / "real.png"
            image.write_bytes(b"png")
            assert json.loads(backend.upload_image(str(image)))["attachment_id"] == "a1"
        assert not upload.is_alive()
        assert json.loads(answers[0]) == {"ok": False, "error": f"not a regular file: {pipe}"}
        assert [r["path"] for r in server.requests] == ["/v2.0/oa/upload/image"]

    def test_poll_messages_filters_by_channel_id(self, isolated_kiss_home: Path) -> None:
        """(I) poll_messages must only return messages from the given user."""
        backend = _zalo_backend()
        _keep_zalo_messages("A", "B")
        messages, _ = backend.poll_messages("B", "")
        assert [m["user"] for m in messages] == ["B"]

    def test_poll_messages_empty_channel_returns_all(self, isolated_kiss_home: Path) -> None:
        """(I) poll_messages with empty channel_id returns everything."""
        backend = _zalo_backend()
        _keep_zalo_messages("A", "B")
        messages, _ = backend.poll_messages("", "")
        assert [m["user"] for m in messages] == ["A", "B"]

    def test_large_page_is_cut_to_valid_json(self) -> None:
        """A page over the 8000-character cap loses items, not the end of its JSON text."""
        page = {"error": 0, "data": {"followers": [{"user_id": "u" * 300}] * 100}}
        handler = type("Handler", (_ZaloOA,), {"body": json.dumps(page).encode()})
        with recording_server(handler) as server:
            backend = _zalo_backend(server)
            for answer in (
                backend.get_followers(),
                backend.get_follower_profile("U1"),
                backend.get_oa_info(),
                backend.get_recent_messages(),
                backend.get_conversation("U1"),
            ):
                result = json.loads(answer)
                assert len(answer) <= 8000 and result["ok"] and result["truncated"], answer

    def test_rejected_token_leaves_the_working_sign_in_in_use(
        self, isolated_kiss_home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """authenticate_zalo checks a new token before the agent's backend uses it."""
        refusal = b'{"error": 1, "message": "bad token"}'
        refusing_handler = type("Handler", (_ZaloOA,), {"body": refusal})
        with recording_server(_ZaloOA) as accepting, recording_server(refusing_handler) as refusing:
            tools = auth_tools(ZaloAgent())
            monkeypatch.setenv("ZALO_API_BASE", f"{accepting.base_url}/v2.0/oa")
            assert json.loads(tools["authenticate_zalo"]("tok"))["ok"] is True
            monkeypatch.setenv("ZALO_API_BASE", f"{refusing.base_url}/v2.0/oa")
            assert json.loads(tools["authenticate_zalo"]("bad"))["ok"] is False
            monkeypatch.setenv("ZALO_API_BASE", f"{accepting.base_url}/v2.0/oa")
            assert json.loads(tools["check_zalo_auth"]())["ok"] is True
            assert accepting.header("access_token") == "tok"
        assert _zalo_config.load() == {"access_token": "tok", "oa_id": ""}


class TestLineBugs:
    """LINE bugs (H) silent send failures and (I) poll ignores channel_id."""

    @pytest.fixture(autouse=True)
    def _isolated(self, isolated_kiss_home: Path) -> None:
        """A backend per test, under a clean home."""
        self.backend = LineChannelBackend()

    def _put(self, user: str, group_id: str, room_id: str, text: str, event_id: str = "") -> None:
        with account_inbox(_line_config) as inbox:
            inbox.append(
                {
                    "ts": "1",
                    "user": user,
                    "text": text,
                    "reply_token": "",
                    "group_id": group_id,
                    "room_id": room_id,
                    "event_id": event_id,
                }
            )

    def test_send_message_unconfigured_raises(self) -> None:
        """(H) send_message must raise when the LINE API is not configured; the tools say so."""
        with pytest.raises(RuntimeError, match="Not connected to LINE"):
            self.backend.send_message("U1", "hello")
        backend = self.backend
        answers = [
            backend.push_text_message("U1", "hi"),
            backend.reply_message("token", '[{"type": "text", "text": "hi"}]'),
            backend.get_profile("U1"),
            backend.get_quota(),
            backend.leave_group("G1"),
            backend.push_image_message("U1", "https://x/i.png", "https://x/p.png"),
        ]
        not_connected = {"ok": False, "error": "Not connected to LINE"}
        assert [json.loads(answer) for answer in answers] == [not_connected] * 6

    def test_poll_messages_filters_by_group(self) -> None:
        """(I) poll_messages("G1") returns only messages from group G1."""
        self._put("U1", "", "", "dm")
        self._put("U2", "G1", "", "group msg")
        self._put("U3", "", "R1", "room msg")
        messages, _ = self.backend.poll_messages("G1", "")
        assert [m["text"] for m in messages] == ["group msg"]

    def test_poll_messages_filters_by_user(self) -> None:
        """(I) poll_messages("U1") returns only the DM from user U1, not what U1 said in G1."""
        self._put("U1", "", "", "dm")
        self._put("U2", "G1", "", "group msg")
        self._put("U1", "G1", "", "U1 in the group")
        messages, _ = self.backend.poll_messages("U1", "")
        assert [m["text"] for m in messages] == ["dm"]
        messages, _ = self.backend.poll_messages("G1", "")
        assert [m["text"] for m in messages] == ["group msg", "U1 in the group"]

    @pytest.mark.parametrize("step", ["polled", "saved", "released", "first task"])
    def test_batch_of_a_stopped_tick_is_returned_once_by_the_next_poll(
        self, tmp_path: Path, step: str
    ) -> None:
        """A polled batch is in the inbox or in the gateway's state wherever its tick ends.

        It used to leave the inbox with the poll, before the runner had
        parked it: a tick stopped while its tasks ran lost what it had
        not settled, and LINE's redelivery was then dropped as known.
        Each message leaves its event ID in the inbox once it leaves.
        """
        for n in range(3):
            self._put("U1", "", "", f"m{n}", f"e{n}")
        self._put("U2", "G1", "", "another chat's", "g")
        stopped = _LineStoppedAt()
        stopped.step = step
        state_path = tmp_path / "state.json"
        runner = ChannelRunner(
            backend=stopped, channel_name="U1", agent_name="LINE Test", state_path=state_path
        )
        with pytest.raises(KeyboardInterrupt):
            runner.run_once()
        state = load_channel_state(state_path)
        parked = [] if step == "polled" else ["m0", "m1", "m2"]
        assert [m["text"] for m in state["pending_envelopes"]] == parked
        self._put("U1", "", "", "m3", "e3")  # received since
        fresh = LineChannelBackend()
        fresh.bind_channel_state(state)
        polled = [fresh.poll_messages("U1", "", limit=2)[0] for _ in range(2)]
        assert [[m["text"] for m in batch] for batch in polled] == [["m0", "m1"], ["m2", "m3"]]
        assert fresh.poll_saved() and not fresh.poll_saved()  # the runner's step after its save
        assert state["pending_envelopes"] == []
        with account_inbox(_line_config) as inbox:
            assert [entry.get("text", entry["event_id"]) for entry in inbox] == [
                *(f"e{n}" for n in range(4)),
                "another chat's",
            ]

    def test_a_claim_released_again_takes_no_identical_twin(self, tmp_path: Path) -> None:
        """A tick stopped once its batch left the inbox: the next poll's replay takes nothing more.

        Events without an event ID are told apart by the receipt a poll
        gives them, so the 51st of 51 identical ones is not taken for one
        of the 50 claimed.
        """
        for _ in range(51):
            self._put("U1", "", "", "same")
        stopped = _LineStoppedAt()
        stopped.step = "released"
        state_path = tmp_path / "state.json"
        runner = ChannelRunner(
            backend=stopped, channel_name="U1", agent_name="LINE Test", state_path=state_path
        )
        with pytest.raises(KeyboardInterrupt):
            runner.run_once()
        state = load_channel_state(state_path)
        fresh = LineChannelBackend()
        fresh.bind_channel_state(state)
        assert len(fresh.poll_messages("U1", "", limit=60)[0]) == 51
        assert fresh.poll_saved()
        with account_inbox(_line_config) as inbox:
            assert inbox == []

    def test_poll_messages_empty_channel_returns_all(self) -> None:
        """(I) poll_messages("") returns all queued messages."""
        self._put("U1", "", "", "dm")
        self._put("U2", "G1", "", "group msg")
        self._put("U3", "", "R1", "room msg")
        messages, _ = self.backend.poll_messages("", "")
        assert [m["text"] for m in messages] == ["dm", "group msg", "room msg"]


class _LineStoppedAt(LineChannelBackend):
    """The production backend in a tick that is stopped (Ctrl-C) at one of its steps.

    Its connect only reads the sign-in: the production one needs the
    ``linebot`` SDK, which the tests do not install, and listens on the
    fixed port 18081.  The tests put the messages in the inbox as the
    listener keeps them.
    """

    step = ""

    def connect(self) -> bool:
        """Bind the backend to the stored sign-in, as the production connect does first."""
        self._sign_in = sign_in_id(_line_config)
        return True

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


_LINE_EVENT = (
    b'{"events":[{"type":"message","timestamp":1,"replyToken":"rt",'
    b'"source":{"userId":"U-allowed"},"message":{"type":"text","text":"run this"}}]}'
)


# The worked example of LINE's "Verify webhook signature" page (developers.line.biz):
# its channel secret, the webhook body the console's Verify button sends, its signature.
_LINE_DOC_SECRET = "8c570fa6dd201bb328f1c1eac23a96d8"
_LINE_DOC_BODY = b'{"destination":"U8e742f61d673b39c7fff3cecb7536ef0","events":[]}'
_LINE_DOC_SIGNATURE = "GhRKmvmHys4Pi8DxkF4+EayaH0OqtJtaZxgTD9fMDLs="


def _line_event(event_id: str) -> bytes:
    """Return :data:`_LINE_EVENT` with the ID that LINE repeats when it sends an event again."""
    return _LINE_EVENT.replace(
        b'"timestamp"', b'"webhookEventId":"%b","timestamp"' % event_id.encode()
    )


def _line_signature(secret: str, body: bytes) -> str:
    """Return LINE's ``X-Line-Signature`` of *body*: Base64(HMAC-SHA256(channel secret, body))."""
    return base64.b64encode(hmac.new(secret.encode(), body, hashlib.sha256).digest()).decode()


def _post_event(port: int, header: str, body: bytes, signature: str | None) -> int:
    """POST *body* to the listener on *port*, *signature* in *header*; return the HTTP status."""
    request = urllib.request.Request(f"http://127.0.0.1:{port}/", data=body, method="POST")
    if signature is not None:
        request.add_header(header, signature)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return int(response.status)
    except urllib.error.HTTPError as error:
        return error.code


# What config.json may hold where a secret belongs without being one: nothing, a value that is
# not a JSON string (read or rewritten as text, null, false, true and 7 would be the keys "None",
# "False", "True" and "7"), or a string no key can be made of.
_NO_SECRET = ["absent", "null", "false", "true", "number", "lone surrogate"]
_GUESSED_KEYS = ["", "None", "False", "True", "7"]

# The policy of the Muse daemon the migration tests start (the muse_env fixture reads it); they
# send nothing through the daemon, so no service needs a loopback host.
MUSE_POLICY = loopback_policy()


def _without_secret(token_key: str, secret_key: str) -> list[str]:
    """Return the config.json texts of :data:`_NO_SECRET`: a token, and no usable secret."""
    values = ["", "null", "false", "true", "7", '"\\ud800"']
    secrets = [f', "{secret_key}": {value}' if value else "" for value in values]
    return [f'{{"{token_key}": "tok"{secret}}}' for secret in secrets]


def _hand_edit(config: ChannelConfig, text: str) -> None:
    """Write *text* as the channel's ``config.json``, as an edit by hand would leave it."""
    config.path.parent.mkdir(parents=True, exist_ok=True)
    config.path.write_text(text)


class TestLineWebhookSignature:
    """(J) Only events signed with the stored channel secret reach the message queue.

    A real listener on an ephemeral port takes real HTTP requests.  The
    sender id the gateway's allow-list trusts comes from the event body,
    so an event nobody signed must never be queued.  ``connect()`` itself
    is not called with a secret here: it binds the fixed port 18081.
    """

    @pytest.fixture(autouse=True)
    def _isolated(self, isolated_kiss_home: Path):
        """A backend per test, under a clean home, whose listener is stopped afterwards."""
        self.backend = LineChannelBackend()
        try:
            yield
        finally:
            self.backend.disconnect()

    def _post(self, body: bytes, signature: str | None) -> int:
        """POST *body* to the started listener; return the HTTP status it answers."""
        server = self.backend._webhook_server
        assert server is not None
        return _post_event(server.server_address[1], "X-Line-Signature", body, signature)

    def _post_signed(self, body: bytes) -> int:
        """POST *body* signed with the channel secret of the tests; return the HTTP status."""
        return self._post(body, _line_signature(_LINE_DOC_SECRET, body))

    def test_only_events_signed_with_the_channel_secret_are_queued(self) -> None:
        """Unsigned and wrongly signed events get 401; the signed one is delivered."""
        _line_config.save({"channel_access_token": "tok", "channel_secret": _LINE_DOC_SECRET})
        assert self.backend._start_webhook_server(0) is True
        forged = [
            None,
            "",
            _line_signature("guess", _LINE_EVENT),
            _line_signature(_LINE_DOC_SECRET, _LINE_EVENT + b" "),
            "sign\u00e9",
        ]
        assert [self._post(_LINE_EVENT, signature) for signature in forged] == [401] * 5
        assert self.backend.poll_messages("", "")[0] == []
        assert self._post(_LINE_DOC_BODY, _LINE_DOC_SIGNATURE) == 200
        signature = _line_signature(_LINE_DOC_SECRET, _LINE_EVENT)
        assert self._post(_LINE_EVENT, signature) == 200
        # The secret is read per event: replacing or removing it holds for the running listener.
        _line_config.save({"channel_access_token": "tok", "channel_secret": "rotated"})
        assert self._post(_LINE_EVENT, signature) == 401
        assert self._post(_LINE_EVENT, _line_signature("rotated", _LINE_EVENT)) == 200
        _line_config.clear()
        assert self._post(_LINE_EVENT, _line_signature("rotated", _LINE_EVENT)) == 401
        messages, _ = self.backend.poll_messages("", "")
        assert [(m["user"], m["text"]) for m in messages] == [("U-allowed", "run this")] * 2

    def test_a_request_that_lies_about_its_length_or_trickles_is_dropped(self) -> None:
        """A bad length is refused unread, a cut-off body unhandled; a slow sender is hung up on.

        The last sender sends a byte a second, each well within the time
        one read may take: what ends it is the time the listener gives a
        whole request (its real ten seconds; the sender would go on for thirty).
        """
        _line_config.save({"channel_access_token": "tok", "channel_secret": _LINE_DOC_SECRET})
        assert self.backend._start_webhook_server(0) is True
        server = self.backend._webhook_server
        assert server is not None
        address = ("127.0.0.1", server.server_address[1])
        for length in ("-1", "many", str(10**9)):
            with closing(socket.create_connection(address, timeout=10)) as sender:
                sender.sendall(f"POST / HTTP/1.1\r\nContent-Length: {length}\r\n\r\n".encode())
                assert b" 400 " in sender.recv(64)
        signed = f"X-Line-Signature: {_line_signature(_LINE_DOC_SECRET, _LINE_EVENT)}\r\n"
        assert half_closed_post_status(address[1], signed, _LINE_EVENT) == 400
        answer = None
        started = time.monotonic()
        with closing(socket.create_connection(address, timeout=1)) as sender:
            sender.sendall(b"POST / HTTP/1.1\r\nContent-Length: 100\r\n\r\n")
            for _ in range(30):
                try:
                    sender.sendall(b" ")
                    answer = sender.recv(64)
                    break
                except TimeoutError:
                    continue
                except OSError:  # hung up on while a byte sent was still unread
                    answer = b""
                    break
        assert answer == b""  # nothing was answered
        assert time.monotonic() - started < 2 * line_sea._WEBHOOK_READ_TIMEOUT_S
        assert self.backend.poll_messages("", "")[0] == []

    def test_an_event_answered_after_the_poll_is_the_next_ticks(self) -> None:
        """What a tick's one poll did not take is kept for the next backend, each chat's own.

        An event that cannot be kept is answered 503 (LINE delivers it
        again); so is one whose inbox file cannot be written, which the
        test's own user cannot arrange portably.
        """
        _line_config.save({"channel_access_token": "tok", "channel_secret": _LINE_DOC_SECRET})
        assert self.backend._start_webhook_server(0) is True
        assert self.backend.poll_messages("U-allowed", "", limit=50)[0] == []  # the tick's poll
        assert [self._post_signed(_line_event(f"event-{n}")) for n in range(3)] == [200] * 3
        next_tick = LineChannelBackend()
        assert next_tick.poll_messages("another chat", "")[0] == []
        assert len(next_tick.poll_messages("U-allowed", "", limit=2)[0]) == 2
        assert len(LineChannelBackend().poll_messages("U-allowed", "")[0]) == 1
        with account_inbox(_line_config) as inbox:
            inbox.extend([{"user": "U-other"}] * line_sea._MAX_INBOX_MESSAGES)
        assert self._post_signed(_LINE_EVENT) == 503

    def test_an_event_delivered_again_is_kept_once(self) -> None:
        """LINE sends an event again when its answer was lost: one message, polled yet or not.

        Events are told apart by their ID, not their text.  The IDs a
        poll took are remembered in the inbox file, so by every backend
        of the account, the newest ``_MAX_TAKEN_EVENTS`` of them.
        """
        _line_config.save({"channel_access_token": "tok", "channel_secret": _LINE_DOC_SECRET})
        assert self.backend._start_webhook_server(0) is True
        # One call may hold an event twice too; events without an ID are each their own.
        events = json.loads(_line_event("a"))["events"] * 2 + json.loads(_LINE_EVENT)["events"] * 2
        assert self._post_signed(json.dumps({"events": events}).encode()) == 200
        assert [self._post_signed(_line_event(i)) for i in ("a", "b")] == [200] * 2
        polled = LineChannelBackend().poll_messages("U-allowed", "", limit=3)[0]
        assert [m["event_id"] for m in polled] == ["a", "", ""]
        assert [self._post_signed(_line_event(i)) for i in ("a", "b")] == [200] * 2
        polled = LineChannelBackend().poll_messages("", "")[0]
        assert [(m["event_id"], m["text"]) for m in polled] == [("b", "run this")]
        many = line_sea._MAX_TAKEN_EVENTS
        with account_inbox(_line_config) as inbox:
            inbox.extend({"user": "U", "event_id": str(n)} for n in range(many))
        assert len(self.backend.poll_messages("U", "", limit=many)[0]) == many
        # "a" and "b" are the two oldest of many + 2 taken: forgotten, so kept anew.
        assert [self._post_signed(_line_event(i)) for i in ("a", "0", "999")] == [200] * 3
        assert [m["event_id"] for m in self.backend.poll_messages("", "")[0]] == ["a"]

    def test_an_event_verified_before_a_clear_is_not_kept_after_it(self) -> None:
        """An event is kept for the sign-in it was verified with: once that is cleared, refused.

        The listener is held between verifying the event and keeping it
        while the sign-in is cleared.  Kept then, the event would make
        the inbox anew, as the first message of whoever signs in next.
        """
        _line_config.save({"channel_access_token": "tok", "channel_secret": _LINE_DOC_SECRET})
        assert self.backend._start_webhook_server(0) is True
        with ThreadPoolExecutor(1) as pool:
            with Pause(line_sea._keep_received.__code__, lambda _locals: True) as verified:
                answer = pool.submit(self._post_signed, _LINE_EVENT)
                assert verified.paused.wait(10)
                assert "cleared" in auth_tools(LineAgent())["clear_line_auth"]()
            assert answer.result(10) == 503
        assert not _line_config.account_path("inbox.json").exists()

    @pytest.mark.parametrize(
        "config", _without_secret("channel_access_token", "channel_secret"), ids=_NO_SECRET
    )
    def test_without_a_stored_secret_every_event_is_refused(self, config: str) -> None:
        """No secret, or a stored value that is no string: nothing to verify with, all refused."""
        _hand_edit(_line_config, config)
        assert self.backend._start_webhook_server(0) is True
        assert self._post(_LINE_EVENT, None) == 401
        for guess in _GUESSED_KEYS:
            assert self._post(_LINE_EVENT, _line_signature(guess, _LINE_EVENT)) == 401
        assert self.backend.poll_messages("", "")[0] == []

    def test_moving_the_token_to_the_muse_vault_makes_no_secret(self, muse_env: Path) -> None:
        """Muse-auth rewrites config.json without the token: what was no secret is none after."""
        for by_import in (False, True):  # connect() moves the token, or the import command does
            for config in _without_secret("channel_access_token", "channel_secret"):
                _hand_edit(_line_config, config)
                if by_import:
                    assert muse_cli.main(["import", "line"]) == 0
                assert self.backend.connect() is False
                assert "No LINE channel secret stored" in self.backend.connection_info
                assert "channel_access_token" not in (_line_config.load_metadata() or {})
                assert self.backend._start_webhook_server(0) is True
                for guess in _GUESSED_KEYS:
                    assert self._post(_LINE_EVENT, _line_signature(guess, _LINE_EVENT)) == 401
        assert self.backend.poll_messages("", "")[0] == []


# Zalo publishes the rule, mac = sha256(appId + data + timeStamp + OAsecretKey), but no worked
# example.  The event below has the app id and timestamp of the example in Zalo's documentation,
# the key is made up, and the digest was computed outside Python (sha256sum and openssl agree).
_ZALO_SECRET = "oa-secret-key"
_ZALO_EVENT = (
    b'{"app_id":"360846524940903967","sender":{"id":"U-allowed"},"event_name":"user_send_text",'
    b'"message":{"text":"run this"},"timestamp":"154390853474"}'
)
_ZALO_EVENT_DIGEST = "1042b95513c06d601bb49233bf167657aa0ded157e9d9b193008af84a7443d40"


def _zalo_signature(secret: str, body: bytes) -> str:
    """Return Zalo's ``X-ZEvent-Signature`` of the event *body* under the OA secret key *secret*."""
    event = json.loads(body)
    signed = event["app_id"].encode() + body + event["timestamp"].encode() + secret.encode()
    return "mac=" + hashlib.sha256(signed).hexdigest()


class _ZaloOA(_JSONResponder):
    """Zalo's ``GET /getoa`` for an access token it accepts."""

    body = b'{"error": 0, "data": {"name": "OA"}}'

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        self.do_POST()


class _HeldZaloOA(_ZaloOA):
    """``GET /getoa`` that answers the token ``held`` only once the test releases it.

    Not released within 10 s, it answers 504: the renewal fails rather
    than succeed without the overlap the test meant to schedule.
    """

    arrived: Event
    release: Event

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        if self.headers.get("access_token") == "held":
            self.arrived.set()
            if not self.release.wait(10):
                self.send_error(504)
                return
        self.do_POST()


class _EphemeralZaloBackend(ZaloChannelBackend):
    """The real backend whose ``connect()`` binds an ephemeral port, not the shared 18082."""

    def _start_webhook_server(self, port: int = 0) -> bool:
        return super()._start_webhook_server(port)


class TestZaloWebhookSignature:
    """(K) Only events signed with the stored OA secret key reach the message queue.

    As for LINE: a real listener on an ephemeral port takes real HTTP
    requests, and the sender id the gateway's allow-list trusts comes
    from the event body.
    """

    @pytest.fixture(autouse=True)
    def _isolated(self, isolated_kiss_home: Path):
        """A backend per test, under a clean home, whose listener is stopped afterwards."""
        self.backend = ZaloChannelBackend()
        try:
            yield
        finally:
            self.backend.disconnect()

    def _post(self, body: bytes, signature: str | None) -> int:
        """POST *body* to the started listener; return the HTTP status it answers."""
        server = self.backend._webhook_server
        assert server is not None
        return _post_event(server.server_address[1], "X-ZEvent-Signature", body, signature)

    @pytest.mark.parametrize("cleared", [True, False])
    def test_event_checked_for_a_replaced_sign_in_is_not_kept_for_the_next(
        self, monkeypatch: pytest.MonkeyPatch, cleared: bool
    ) -> None:
        """An event is kept for the sign-in whose key it was checked with.

        The event is held once it is checked while the OA is cleared, or
        not, and another OA signs in: it was acknowledged, and polled as
        the new OA's.
        """
        with recording_server(_ZaloOA) as zalo:
            monkeypatch.setenv("ZALO_API_BASE", f"{zalo.base_url}/v2.0/oa")
            tools = auth_tools(ZaloAgent())
            authenticate = tools["authenticate_zalo"]
            assert json.loads(authenticate("tok-A", oa_id="OA-A", oa_secret_key=_ZALO_SECRET))["ok"]
            assert self.backend._start_webhook_server(0) is True
            signature = _zalo_signature(_ZALO_SECRET, _ZALO_EVENT)
            held = Pause(_keep_zalo_message.__code__, any_call)
            with ThreadPoolExecutor(1) as pool, held:
                post = pool.submit(self._post, _ZALO_EVENT, signature)
                assert held.paused.wait(10.0)  # checked with the key of OA-A, not kept yet
                if cleared:
                    tools["clear_zalo_auth"]()
                assert json.loads(authenticate("tok-B", oa_id="OA-B", oa_secret_key="key-B"))["ok"]
                held.release()
                assert post.result(10) == 503
        assert self.backend.poll_messages("", "")[0] == []

    def test_only_events_signed_with_the_oa_secret_key_are_queued(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The key comes in through authenticate_zalo; only an event signed with it is delivered."""
        with recording_server(_ZaloOA) as zalo:
            monkeypatch.setenv("ZALO_API_BASE", f"{zalo.base_url}/v2.0/oa")
            authenticate = auth_tools(ZaloAgent())["authenticate_zalo"]
            # Without a key the config is what it was before keys existed.
            assert json.loads(authenticate("tok-0"))["ok"] is True
            assert _zalo_config.load() == {"access_token": "tok-0", "oa_id": ""}
            assert json.loads(authenticate("tok", oa_secret_key=_ZALO_SECRET))["ok"] is True
            # A Zalo access token lasts a day: renewing it without the key keeps the key.
            assert json.loads(authenticate("tok-2"))["ok"] is True
        assert _zalo_config.load() == {
            "access_token": "tok-2",
            "oa_id": "",
            "oa_secret_key": _ZALO_SECRET,
        }
        assert self.backend._start_webhook_server(0) is True
        signature = _zalo_signature(_ZALO_SECRET, _ZALO_EVENT)
        assert signature == "mac=" + _ZALO_EVENT_DIGEST
        key = _ZALO_SECRET.encode()
        forged = [
            None,
            "",
            _zalo_signature("guess", _ZALO_EVENT),
            "mac=" + hashlib.sha256(_ZALO_EVENT + key).hexdigest(),
            "mac=" + hmac.new(key, _ZALO_EVENT, hashlib.sha256).hexdigest(),
            "sign\u00e9",
        ]
        assert [self._post(_ZALO_EVENT, mac) for mac in forged] == [401] * 6
        assert self._post(_ZALO_EVENT + b" ", signature) == 401
        # Bodies the check cannot judge: no JSON, no object, an app_id that cannot be encoded.
        for body in (b"not json", b"[]", _ZALO_EVENT.replace(b"360846524940903967", b"\\ud800")):
            assert self._post(body, "mac=" + hashlib.sha256(body + key).hexdigest()) == 401
        assert self.backend.poll_messages("", "")[0] == []
        assert self._post(_ZALO_EVENT, signature) == 200
        assert self._post(_ZALO_EVENT, _ZALO_EVENT_DIGEST) == 200  # the digest without "mac="
        # The key is read per event: replacing or removing it holds for the running listener.
        _zalo_config.save({"access_token": "tok-2", "oa_secret_key": "rotated"})
        assert self._post(_ZALO_EVENT, signature) == 401
        assert self._post(_ZALO_EVENT, _zalo_signature("rotated", _ZALO_EVENT)) == 200
        _zalo_config.clear()
        assert self._post(_ZALO_EVENT, _zalo_signature("rotated", _ZALO_EVENT)) == 401
        messages, _ = self.backend.poll_messages("", "")
        assert [(m["user"], m["text"]) for m in messages] == [("U-allowed", "run this")] * 3

    @pytest.mark.parametrize("muse", [False, True], ids=["legacy", "muse"])
    @pytest.mark.parametrize("changed_id", ["oa_id", "app_id"])
    def test_changing_identity_does_not_reuse_the_signing_key(
        self,
        changed_id: str,
        muse: bool,
        request: pytest.FixtureRequest,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Enroll A, renew A, then enroll B: A's key must not verify B's webhooks."""
        if muse:
            request.getfixturevalue("muse_env")
        identity = {"oa_id": "OA-A"}
        if changed_id == "app_id":
            identity["app_id"] = "360846524940903967"
        with recording_server(_ZaloOA) as zalo:
            monkeypatch.setenv("ZALO_API_BASE", f"{zalo.base_url}/v2.0/oa")
            authenticate = auth_tools(ZaloAgent())["authenticate_zalo"]
            assert json.loads(authenticate("tok-A", oa_secret_key=_ZALO_SECRET, **identity))["ok"]
            assert json.loads(authenticate("tok-A-renewed", **identity))["ok"]
            assert json.loads(authenticate("tok-A-renewed"))["ok"]
            assert _zalo_config.load_secret("oa_secret_key") == _ZALO_SECRET
            assert self.backend._start_webhook_server(0) is True
            assert self._post(_ZALO_EVENT, _zalo_signature(_ZALO_SECRET, _ZALO_EVENT)) == 200
            assert len(self.backend.poll_messages("", "")[0]) == 1
            identity[changed_id] = "B"
            assert json.loads(authenticate("tok-B", **identity))["ok"]
            event_b = _ZALO_EVENT.replace(b"360846524940903967", b"B")
            assert self._post(event_b, _zalo_signature(_ZALO_SECRET, event_b)) == 401
            assert not _zalo_config.load_secret("oa_secret_key")
            stored = _zalo_config.load_metadata()
            assert stored is not None and stored[changed_id] == "B"
            assert "oa_secret_key" not in stored
            assert self.backend.poll_messages("", "")[0] == []
            self.backend.disconnect()
            assert self.backend.connect() is False
            assert "webhook events cannot be verified" in self.backend.connection_info
            assert self.backend._webhook_server is None
            assert json.loads(authenticate("tok-B", oa_secret_key="key-B", **identity))["ok"]
            assert self.backend._start_webhook_server(0) is True
            assert self._post(event_b, _zalo_signature("key-B", event_b)) == 200

    @pytest.mark.parametrize(
        "config", _without_secret("access_token", "oa_secret_key"), ids=_NO_SECRET
    )
    def test_without_a_stored_key_every_event_is_refused(self, config: str) -> None:
        """No key, or a stored value that is no string: all refused, connect() starts nothing."""
        _hand_edit(_zalo_config, config)
        assert self.backend._start_webhook_server(0) is True
        assert self._post(_ZALO_EVENT, None) == 401
        for guess in _GUESSED_KEYS:
            assert self._post(_ZALO_EVENT, _zalo_signature(guess, _ZALO_EVENT)) == 401
        assert self.backend.poll_messages("", "")[0] == []
        gateway = ZaloChannelBackend()
        assert gateway.connect() is False
        assert "No Zalo OA secret key stored" in gateway.connection_info
        assert gateway._webhook_server is None

    def test_moving_the_token_to_the_muse_vault_makes_no_key(self, muse_env: Path) -> None:
        """Muse-auth rewrites config.json without the token: what was no key is none after."""
        for by_import in (False, True):  # connect() moves the token, or the import command does
            for config in _without_secret("access_token", "oa_secret_key"):
                _hand_edit(_zalo_config, config)
                if by_import:
                    assert muse_cli.main(["import", "zalo"]) == 0
                assert self.backend.connect() is False
                assert "No Zalo OA secret key stored" in self.backend.connection_info
                assert "access_token" not in (_zalo_config.load_metadata() or {})
                assert self.backend._start_webhook_server(0) is True
                for guess in _GUESSED_KEYS:
                    assert self._post(_ZALO_EVENT, _zalo_signature(guess, _ZALO_EVENT)) == 401
        assert self.backend.poll_messages("", "")[0] == []

    def test_event_acknowledged_after_the_last_poll_reaches_the_next_backend(self) -> None:
        """A 200 means the message is in the account's inbox file: the next tick's poll finds it.

        A gateway tick polls once and then works for minutes with the
        listener still up; what the listener acknowledged meanwhile sat
        in a queue of the backend object and went with it.
        """
        _zalo_config.save({"access_token": "tok", "oa_secret_key": _ZALO_SECRET})
        assert self.backend._start_webhook_server(0) is True
        signature = _zalo_signature(_ZALO_SECRET, _ZALO_EVENT)
        assert self.backend.poll_messages("", "")[0] == []  # the tick's only poll
        assert [self._post(_ZALO_EVENT, signature) for _ in range(3)] == [200] * 3
        fresh = ZaloChannelBackend()
        polled = fresh.poll_messages("U-allowed", "", limit=2)[0]
        polled += fresh.poll_messages("U-allowed", "", limit=2)[0]  # beyond the limit: next poll
        assert [m["text"] for m in polled] == ["run this"] * 3
        inbox = _zalo_config.account_path("inbox.json")
        assert fresh.poll_messages("", "")[0] == [] and not inbox.exists()

        # An upload the sender ended early is no event, though what arrived of it is signed.
        server = self.backend._webhook_server
        assert server is not None
        cut = half_closed_post_status(
            server.server_address[1], f"X-ZEvent-Signature: {signature}\r\n", _ZALO_EVENT
        )
        assert cut == 400 and not inbox.exists()
        # A full inbox keeps nothing more, so nothing more is acknowledged: Zalo sends it again.
        _keep_zalo_messages(*["U"] * 1000)
        assert self._post(_ZALO_EVENT, signature) == 503
        # Signing out drops what no poll took.
        auth_tools(ZaloAgent())["clear_zalo_auth"]()
        assert not inbox.exists()

    @pytest.mark.parametrize("muse", [False, True], ids=["legacy", "muse"])
    def test_renewal_keeps_the_key_that_is_stored_as_it_is_saved(
        self, muse: bool, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A renewal without a key keeps the key a sign-in stored while its token was checked."""
        if muse:
            request.getfixturevalue("muse_env")

        class Held(_HeldZaloOA):
            arrived, release = Event(), Event()

        with recording_server(Held) as zalo, ThreadPoolExecutor(1) as pool:
            monkeypatch.setenv("ZALO_API_BASE", f"{zalo.base_url}/v2.0/oa")
            authenticate = auth_tools(ZaloAgent())["authenticate_zalo"]
            assert json.loads(authenticate("tok", oa_secret_key="key-1"))["ok"]
            renewal = pool.submit(auth_tools(ZaloAgent())["authenticate_zalo"], "held")
            try:
                assert Held.arrived.wait(10)
                assert json.loads(authenticate("tok-2", oa_secret_key="key-2"))["ok"]
                assert not renewal.done(), "the renewal did not overlap the sign-in"
            finally:
                Held.release.set()
            assert json.loads(renewal.result(10))["ok"]
        assert _zalo_config.load_secret("oa_secret_key") == "key-2"

    def test_older_clear_keeps_what_a_newer_sign_in_received(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A clear removes config and inbox as one step: no sign-in is saved in between.

        The clear is held where it removes the inbox (the test has that
        file's lock, as the listener has while it keeps a message); a
        sign-in made then is seen asking for the sign-in lock the clear
        holds, so it is saved only after the inbox is gone.  No test
        stops a sign-in between its save and its take-over by the
        agent's backend: nothing real (a request, a file lock) lies
        between the two to hold it at.
        """
        inbox = _zalo_config.account_path("inbox.json")
        _zalo_config.save({"access_token": "tok", "oa_secret_key": _ZALO_SECRET})
        tools = auth_tools(ZaloAgent())
        with recording_server(_ZaloOA) as zalo, ThreadPoolExecutor(2) as pool:
            monkeypatch.setenv("ZALO_API_BASE", f"{zalo.base_url}/v2.0/oa")
            with config_file_lock(inbox):
                clear = pool.submit(tools["clear_zalo_auth"])
                assert wait_until(lambda: not _zalo_config.path.exists())
                with asking_for_config_lock(_zalo_config.account_path("sign_in")) as asked:
                    sign_in = pool.submit(auth_tools(ZaloAgent())["authenticate_zalo"], "tok-2")
                    assert asked.wait(10), "the sign-in never asked for the sign-in lock"
                assert not _zalo_config.path.exists()
            clear.result(10)
            assert json.loads(sign_in.result(10))["ok"]
        assert self.backend.poll_messages("", "")[0] == []

    def test_announced_body_length_is_checked_before_a_body_is_read(self) -> None:
        """A malformed or absurd Content-Length is refused; no body of that length is read."""
        _zalo_config.save({"access_token": "tok", "oa_secret_key": _ZALO_SECRET})
        assert self.backend._start_webhook_server(0) is True
        server = self.backend._webhook_server
        assert server is not None
        port = server.server_address[1]
        for announced, status in (("nope", 400), ("-1", 400), ("9" * 5000, 400), ("2000000", 413)):
            assert raw_post_status(port, f"Content-Length: {announced}\r\n") == status
        assert self.backend.poll_messages("", "")[0] == []

    def test_connect_with_a_stored_key_starts_the_listener(self) -> None:
        """connect() itself starts a live listener and delivers a correctly signed event."""
        _zalo_config.save({"access_token": "tok", "oa_secret_key": _ZALO_SECRET})
        self.backend = _EphemeralZaloBackend()
        assert self.backend._webhook_server is None
        assert self.backend.connect() is True, self.backend.connection_info
        assert self.backend.connection_info == "Zalo OA configured"
        assert self.backend._webhook_thread is not None and self.backend._webhook_thread.is_alive()
        assert self._post(_ZALO_EVENT, _zalo_signature(_ZALO_SECRET, _ZALO_EVENT)) == 200
        assert self.backend.poll_messages("", "")[0][0]["text"] == "run this"


_FEISHU_APP = {"app_id": "cli_kiss", "app_secret": "s3cret"}
_FEISHU_T0 = 1_718_287_200_000  # a whole second, in milliseconds: the fixture's clock starts here


class _FeishuServer(RecordingServer):
    """Feishu Open Platform stand-in: the app ``_FEISHU_APP`` and the messages of its chat ``oc_1``.

    ``page_limit`` is the most messages it lists per page (Feishu's own is 50).
    """

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        self.messages: list[dict[str, Any]] = []
        self.page_limit = 50

    def post(self, offset_ms: int, text: str, sender_type: str = "user", **fields: Any) -> None:
        """Add a message created *offset_ms* after ``_FEISHU_T0``, as a list request returns it."""
        self.messages.append(
            {
                "message_id": f"om_{len(self.messages) + 1}",
                "create_time": str(_FEISHU_T0 + offset_ms),
                "sender": {"id": f"{sender_type}_1", "sender_type": sender_type},
                "body": {"content": json.dumps({"text": text})},
                **fields,
            }
        )


class _FeishuHandler(RecordingHandler):
    """Answers the token, send-message and list-messages requests as Feishu documents them."""

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        server = cast(_FeishuServer, self.server)
        body = self._read_body()
        path = self.record_request(body)["path"]
        if path == "/open-apis/auth/v3/tenant_access_token/internal":
            token = {"code": 0, "msg": "ok", "tenant_access_token": "t-kiss", "expire": 7200}
            self._json(200, token if body == _FEISHU_APP else {"code": 10014, "msg": "bad secret"})
        elif path == "/open-apis/im/v1/messages" and self.bearer_ok("t-kiss"):
            newest = int(server.messages[-1]["create_time"]) - _FEISHU_T0
            server.post(newest + 1, json.loads(body["content"])["text"], "app")
            self._json(200, {"code": 0, "msg": "success", "data": {"message_id": "om_sent"}})
        else:
            self._json(400, {"code": 99991663, "msg": "refused"})

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        server = cast(_FeishuServer, self.server)
        entry = self.record_request(None)
        query = {name: values[0] for name, values in entry["query"].items()}
        listing = entry["path"] == "/open-apis/im/v1/messages" and self.bearer_ok("t-kiss")
        if not listing or query.get("container_id_type") != "chat":
            self._json(400, {"code": 230001, "msg": "invalid request parameter"})
            return
        if query.get("container_id") != "oc_1":
            self._json(400, {"code": 230002, "msg": "the bot is not in the chat"})
            return
        start = int(query.get("start_time", 0)) * 1000  # seconds, as documented
        listed = [m for m in server.messages if int(m["create_time"]) >= start]
        if query.get("sort_type") == "ByCreateTimeDesc":
            listed.reverse()
        token = query.get("page_token") or "0"
        if not token.isdigit():
            self._json(400, {"code": 230001, "msg": "invalid page_token"})
            return
        first = int(token)
        last = first + min(int(query["page_size"]), server.page_limit)
        data: dict[str, Any] = {"has_more": last < len(listed), "items": listed[first:last]}
        if data["has_more"]:
            data["page_token"] = str(last)
        self._json(200, {"code": 0, "msg": "success", "data": data})


@pytest.fixture
def feishu(monkeypatch: pytest.MonkeyPatch) -> Iterator[_FeishuServer]:
    """The stored sign-in of ``_FEISHU_APP`` and the local stand-in its SDK client talks to.

    The SDK (``lark_oapi``) is not a dependency of the project: a user of
    the Feishu channel installs it.  Without it these tests are skipped.
    """
    pytest.importorskip("lark_oapi")
    with recording_server(_FeishuHandler, _FeishuServer) as server:
        monkeypatch.setenv("FEISHU_API_BASE", server.base_url)
        _feishu_config.save(_FEISHU_APP)
        yield server


def _feishu_backend() -> FeishuChannelBackend:
    """Return a backend connected with the stored sign-in."""
    backend = FeishuChannelBackend()
    assert backend.connect(), backend.connection_info
    return backend


def _feishu_tick(state_path: Path) -> int:
    """Run one tick of a gateway of the chat ``oc_1``; return the number of tasks it ran."""
    return ChannelRunner(_make_feishu_backend(), "oc_1", "Feishu", state_path=state_path).run_once()


class TestFeishuBugs:
    """Feishu bugs (E) send failures swallowed and (M) the poll and the sign-in."""

    def test_poll_starts_at_the_newest_message_and_reads_every_page(
        self, feishu: _FeishuServer
    ) -> None:
        """(M) Each message that follows the first poll is returned once, oldest first."""
        feishu.page_limit = 2
        for offset in range(3):  # the chat's history: not replayed by a gateway that starts
            feishu.post(offset, f"old {offset}")
        backend = _feishu_backend()
        polled = backend.poll_messages("oc_1", "0")
        assert polled == ([], str(_FEISHU_T0 + 2))
        feishu.post(10, "new 10")
        feishu.post(20, "new 20")
        feishu.post(20, "same millisecond")
        feishu.post(30, "recalled", deleted=True)
        feishu.post(40, "new 40")
        feishu.post(1500, "next second")
        batches = []
        for _ in range(4):
            polled = backend.poll_messages("oc_1", polled[1], limit=2)
            batches.append([message["text"] for message in polled[0]])
        # A batch ends at ``limit`` messages, not inside those of one millisecond.
        first_batch = ["new 10", "new 20", "same millisecond"]
        assert batches == [first_batch, ["new 40", "next second"], [], []]
        assert polled[1] == str(_FEISHU_T0 + 1500)
        assert feishu.requests[-1]["query"]["start_time"] == [str(_FEISHU_T0 // 1000 + 1)]
        # A run of recalled messages longer than one poll's pages, in one second, is crossed.
        for offset in range(2000, 2000 + 2 * _POLL_PAGES + 5):
            feishu.post(offset, "recalled", deleted=True)
        feishu.post(3000, "after the recalled ones")
        first = backend.poll_messages("oc_1", polled[1], limit=2)
        assert first == ([], f"{_FEISHU_T0 + 1500}/{2 * _POLL_PAGES}")
        assert [m["text"] for m in backend.poll_messages("oc_1", first[1])[0]] == [
            "after the recalled ones"
        ]
        # A page token Feishu refuses is dropped: the next poll starts at the cursor again.
        cursor = str(_FEISHU_T0 + 1500)
        assert backend.poll_messages("oc_1", f"{cursor}/bad") == ([], cursor)

    def test_poll_reads_a_bounded_number_of_pages(self, feishu: _FeishuServer) -> None:
        """(M) A server that keeps listing what the cursor is past ends a poll; the next goes on."""
        feishu.page_limit = 1
        for offset in range(_POLL_PAGES + 1):
            feishu.post(offset, "read before")
        cursor = str(_FEISHU_T0 + _POLL_PAGES)
        backend = _feishu_backend()
        assert backend.poll_messages("oc_1", cursor) == ([], f"{cursor}/{_POLL_PAGES}")
        assert len(feishu.paths("GET")) == _POLL_PAGES
        assert backend.poll_messages("oc_1", f"{cursor}/{_POLL_PAGES}") == ([], cursor)
        assert len(feishu.paths("GET")) == _POLL_PAGES + 1

    def test_poll_of_an_empty_chat_and_a_refused_poll(self, feishu: _FeishuServer) -> None:
        """(M) An empty chat starts the cursor before its first message; a refusal keeps it."""
        backend = _feishu_backend()
        polled = backend.poll_messages("oc_1", "0")
        assert polled == ([], "1000")
        feishu.post(0, "", body={"content": "not JSON"})
        assert [m["text"] for m in backend.poll_messages("oc_1", polled[1])[0]] == ["not JSON"]
        assert backend.poll_messages("oc_other", "1000") == ([], "1000")

    def test_gateway_answers_a_message_once_and_not_its_own_reply(
        self, feishu: _FeishuServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """(M) The ticks of a gateway answer a new message once: the reply is no message to answer.

        No daemon runs, so the task ends with the product's own connection
        error, which is the reply.
        """
        monkeypatch.setattr(_kiss_web_launcher, "_ENDPOINT_FILE_OVERRIDE", str(tmp_path / "none"))
        state_path = tmp_path / "state.json"
        feishu.post(0, "written before the gateway started")
        assert _feishu_tick(state_path) == 0
        feishu.post(10, "question")
        assert _feishu_tick(state_path) == 1
        assert _feishu_tick(state_path) == 0
        assert [m["sender"]["sender_type"] for m in feishu.messages] == ["user", "user", "app"]
        _feishu_config.clear()
        with pytest.raises(SystemExit):  # a gateway of an app that is signed out
            _make_feishu_backend()

    def test_authenticate_keeps_the_sign_in_feishu_does_not_confirm(
        self, feishu: _FeishuServer, refusing_port: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """(M) A secret Feishu refuses, or is not reached for, replaces no config or client."""
        agent = FeishuAgent()
        tools = auth_tools(agent)
        client = agent._backend._client
        refused = tools["authenticate_feishu"](app_id="cli_kiss", app_secret="mistyped")
        assert json.loads(refused) == {"ok": False, "error": "bad secret"}
        assert _feishu_config.load() == _FEISHU_APP and agent._backend._client is client
        tools["clear_feishu_auth"]()
        assert json.loads(tools["authenticate_feishu"](**_FEISHU_APP))["ok"] is True
        assert _feishu_config.load() == _FEISHU_APP and agent._backend._client is not None
        monkeypatch.setenv("FEISHU_API_BASE", f"http://127.0.0.1:{refusing_port}/")
        assert json.loads(tools["authenticate_feishu"]("cli_other", "s3cret"))["ok"] is False
        assert _feishu_config.load() == _FEISHU_APP
        monkeypatch.delenv("FEISHU_API_BASE")  # the client is then one of Feishu's own host
        assert _feishu_backend()._client.config.domain == "https://open.feishu.cn"

    def test_send_message_unconfigured_raises(self) -> None:
        """(E) send_message must raise when no client is configured."""
        backend = FeishuChannelBackend()
        with pytest.raises(RuntimeError):
            backend.send_message("chat1", "hello")

    def test_tools_without_a_sign_in_answer_instead_of_raising(self) -> None:
        """A tool kept from before the sign-in was cleared returns the error as JSON."""
        backend = FeishuChannelBackend()  # no client, as after clear_feishu_auth
        answers = [
            backend.send_text_message("oc_1", "hi"),
            backend.reply_message("om_1", "hi"),
            backend.delete_message("om_1"),
            backend.list_messages("oc_1"),
            backend.list_chats(),
            backend.get_chat("oc_1"),
            backend.get_user_info("ou_1"),
        ]
        not_connected = {"ok": False, "error": "Not connected to Feishu"}
        assert [json.loads(answer) for answer in answers] == [not_connected] * 7

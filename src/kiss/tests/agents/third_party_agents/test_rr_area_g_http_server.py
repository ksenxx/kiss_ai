# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the shared HTTP-server START helper (G-R1).

Ten channel modules used to carry a verbatim copy of the embedded
HTTP-server start block (construct ThreadedHTTPServer, start a daemon
``serve_forever`` thread, reset both attributes and log on failure).
The block now lives in ``_backend_utils.start_http_server`` — the START
half matching the existing ``stop_http_server``.  The module's other
shared helpers are covered here too: the per-connection socket timeout
of ``ThreadedHTTPServer`` and ``drain_queue_messages``.

Every test runs real servers on real sockets — no mocks or doubles.
"""

from __future__ import annotations

import importlib
import logging
import queue
import socket
import time
import urllib.request
from typing import Any

import pytest

from kiss.agents.third_party_agents._backend_utils import (
    drain_queue_messages,
    start_http_server,
    stop_http_server,
)
from kiss.tests.agents.third_party_agents.recording_http import RecordingHandler

logger = logging.getLogger(__name__)


class _PingHandler(RecordingHandler):
    """Minimal handler answering every GET with 200 'pong'."""

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        """Answer 200 with a fixed body."""
        self._reply(200, "pong", "text/plain")


def _blocked_port() -> tuple[socket.socket, int]:
    """Bind and listen on an ephemeral wildcard port, returning (socket, port)."""
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.bind(("", 0))
    blocker.listen(1)
    return blocker, blocker.getsockname()[1]


class TestStartHttpServerHelper:
    """Direct tests of the shared helper."""

    def test_success_serves_requests_and_logs(self, caplog: pytest.LogCaptureFixture) -> None:
        """The started server answers a real HTTP request; port is logged."""
        with caplog.at_level(logging.INFO, logger=__name__):
            server, thread, error = start_http_server(
                ("127.0.0.1", 0),
                _PingHandler,
                log=logger,
                started_log="test server started on port %d",
                error_prefix="test bind failed",
                error_log="could not start test server: %s",
            )
        try:
            assert error is None
            assert server is not None and thread is not None
            assert thread.daemon and thread.is_alive()
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10) as resp:
                assert resp.read() == b"pong"
            assert f"test server started on port {port}" in caplog.text
        finally:
            stop_http_server(server, thread)

    def test_started_log_none_logs_nothing(self, caplog: pytest.LogCaptureFixture) -> None:
        """``started_log=None`` leaves success logging to the caller."""
        with caplog.at_level(logging.INFO, logger=__name__):
            server, thread, error = start_http_server(
                ("127.0.0.1", 0),
                _PingHandler,
                log=logger,
                started_log=None,
                error_prefix="test bind failed",
                error_log="could not start test server: %s",
            )
        try:
            assert error is None
            assert caplog.text == ""
        finally:
            stop_http_server(server, thread)

    def test_bind_conflict_returns_error(self, caplog: pytest.LogCaptureFixture) -> None:
        """An occupied port yields (None, None, error) and a warning log."""
        blocker, port = _blocked_port()
        try:
            with caplog.at_level(logging.WARNING, logger=__name__):
                server, thread, error = start_http_server(
                    ("", port),
                    _PingHandler,
                    log=logger,
                    started_log="never logged %d",
                    error_prefix="test bind failed",
                    error_log="could not start test server: %s",
                )
            assert (server, thread) == (None, None)
            assert error is not None and error.startswith("test bind failed: ")
            assert "could not start test server" in caplog.text
            assert "never logged" not in caplog.text
        finally:
            blocker.close()

    def test_string_port_coerced_and_valueerror_caught_when_listed(self) -> None:
        """A garbage string port fails as a caught ValueError when listed."""
        server, thread, error = start_http_server(
            ("127.0.0.1", "not-a-port"),
            _PingHandler,
            log=logger,
            started_log=None,
            error_prefix="test bind failed",
            error_log="could not start test server: %s",
            catch=(OSError, ValueError),
        )
        assert (server, thread) == (None, None)
        assert error is not None and "not-a-port" in error

    def test_uncaught_exception_type_propagates(self) -> None:
        """Exception types outside *catch* are not swallowed."""
        with pytest.raises(ValueError):
            start_http_server(
                ("127.0.0.1", "not-a-port"),
                _PingHandler,
                log=logger,
                started_log=None,
                error_prefix="test bind failed",
                error_log="could not start test server: %s",
            )

    def test_peer_that_never_finishes_its_request_is_dropped(self) -> None:
        """A connection gone silent mid-request is closed by the server, not kept for good."""
        server, thread, error = start_http_server(
            ("127.0.0.1", 0),
            _PingHandler,
            log=logger,
            started_log=None,
            error_prefix="test bind failed",
            error_log="could not start test server: %s",
        )
        assert server is not None and error is None
        server.connection_timeout = 0.3
        try:
            port = server.server_address[1]
            with socket.create_connection(("127.0.0.1", port), timeout=5) as stalled:
                stalled.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n")  # headers never end
                assert stalled.recv(1) == b""  # the handler gave up and closed its side
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10) as resp:
                assert resp.read() == b"pong"
        finally:
            stop_http_server(server, thread)


def test_drain_queue_reads_only_the_rows_queued_when_the_poll_began() -> None:
    """Rows a producer adds while the poll filters wait for the next poll."""
    rows: queue.Queue[dict[str, Any]] = queue.Queue()
    rows.put({"channel_id": "other", "n": 0})
    read: list[int] = []

    def refill_and_reject(message: dict[str, Any]) -> bool:
        # A producer as fast as the poll: one more foreign row per rejected row.
        read.append(message["n"])
        if len(read) < 50:
            rows.put({"channel_id": "other", "n": len(read)})
        return False

    assert drain_queue_messages(rows, limit=1, keep=refill_and_reject) == []
    assert read == [0]
    assert rows.get_nowait()["n"] == 1  # the new row is the next poll's

    # Rows another consumer takes meanwhile end the poll early instead of raising.
    for n in range(3):
        rows.put({"n": n})

    def steal_the_rest(message: dict[str, Any]) -> bool:
        while not rows.empty():
            rows.get_nowait()
        return True

    assert drain_queue_messages(rows, limit=3, keep=steal_the_rest) == [{"n": 0}]
    # The kept-row limit still ends the poll first, and no filter keeps every row.
    for n in range(3):
        rows.put({"n": n})
    assert drain_queue_messages(rows, limit=2) == [{"n": 0}, {"n": 1}]
    assert rows.qsize() == 1


def _port_arg_backends() -> list[tuple[Any, str]]:
    """Backends whose start method takes the port as an argument."""
    from kiss.agents.third_party_agents.dingtalk.dingtalk_sea import DingTalkChannelBackend
    from kiss.agents.third_party_agents.line.line_sea import LineChannelBackend
    from kiss.agents.third_party_agents.synology.synology_sea import (
        SynologyChatChannelBackend,
    )
    from kiss.agents.third_party_agents.zalo.zalo_sea import ZaloChannelBackend

    return [
        (ZaloChannelBackend, "Zalo webhook bind failed: "),
        (LineChannelBackend, "LINE webhook bind failed: "),
        (DingTalkChannelBackend, "DingTalk callback bind failed: "),
        (SynologyChatChannelBackend, "Synology webhook bind failed: "),
    ]


class TestPortArgumentBackends:
    """The four backends passing an explicit port to their start method."""

    @pytest.mark.parametrize("backend_cls", [cls for cls, _ in _port_arg_backends()])
    def test_start_and_stop(self, backend_cls: Any) -> None:
        """Starting on an ephemeral port succeeds and serves a thread."""
        backend = backend_cls()
        try:
            assert backend._start_webhook_server(0) is True
            assert backend._webhook_server is not None
            assert backend._webhook_server.server_address[1] > 0
            assert backend._webhook_thread is not None
            assert backend._webhook_thread.is_alive()
        finally:
            backend.disconnect()
        assert backend._webhook_server is None
        assert backend._webhook_thread is None

    @pytest.mark.parametrize("backend_cls,prefix", _port_arg_backends())
    def test_bind_conflict(self, backend_cls: Any, prefix: str) -> None:
        """An occupied port fails with the module's exact error prefix."""
        blocker, port = _blocked_port()
        backend = backend_cls()
        try:
            assert backend._start_webhook_server(port) is False
            assert backend._webhook_server is None
            assert backend._webhook_thread is None
            assert backend.connection_info.startswith(prefix)
        finally:
            blocker.close()


class TestAttributePortBackends:
    """The five backends reading the port from configured attributes."""

    def test_weixin_start_and_bad_port(self) -> None:
        """Weixin starts on an ephemeral port; a garbage port is caught."""
        from kiss.agents.third_party_agents.weixin.weixin_sea import WeixinChannelBackend

        backend = WeixinChannelBackend()
        backend._port = "0"
        try:
            assert backend._start_callback_server() is True
            assert backend._callback_server is not None
        finally:
            backend.disconnect()
        backend._port = "not-a-port"
        assert backend._start_callback_server() is False
        assert backend._callback_server is None
        assert backend.connection_info.startswith("Weixin callback bind failed: ")

    def test_qq_start_and_bad_port(self) -> None:
        """QQ starts on an ephemeral port; a garbage port is caught."""
        from kiss.agents.third_party_agents.qq.qq_sea import QQChannelBackend

        backend = QQChannelBackend()
        backend._port = "0"
        try:
            assert backend._start_webhook_server() is True
            assert backend._webhook_server is not None
        finally:
            backend.disconnect()
        backend._port = "not-a-port"
        assert backend._start_webhook_server() is False
        assert backend._webhook_server is None
        assert backend.connection_info.startswith("QQ webhook bind failed: ")

    def test_openai_compat_start_and_bind_conflict(self) -> None:
        """The API server reports its bound port in connection_info."""
        from kiss.agents.third_party_agents.oai.oai_sea import (
            OpenAICompatChannelBackend,
        )

        backend = OpenAICompatChannelBackend()
        backend._api_key = "test-key"
        backend._bind_host = "127.0.0.1"
        backend._port = 0
        try:
            assert backend._start_server() is True
            assert backend._server is not None
            bound = backend._server.server_address[1]
            assert backend.connection_info == (
                f"OpenAI-compatible API serving on 127.0.0.1:{bound}"
            )
        finally:
            backend.disconnect()
        blocker, port = _blocked_port()
        try:
            backend._port = port
            backend._bind_host = ""
            assert backend._start_server() is False
            assert backend._server is None
            assert backend.connection_info.startswith("OpenAI-compatible API bind failed: ")
        finally:
            blocker.close()

    def test_a2a_start_and_bad_port(self) -> None:
        """The A2A server starts from string config and catches bad ports."""
        from kiss.agents.third_party_agents.a2a.a2a_sea import A2AChannelBackend

        backend = A2AChannelBackend()
        backend._bind_host = "127.0.0.1"
        backend._port = "0"
        try:
            assert backend._start_server() is True
            assert backend._server is not None
        finally:
            backend.disconnect()
        backend._port = "not-a-port"
        assert backend._start_server() is False
        assert backend._server is None
        assert backend.connection_info.startswith("A2A server bind failed: ")

    def test_webhook_start_and_bad_port(self) -> None:
        """The webhook server records its bound port and route count."""
        from kiss.agents.third_party_agents.webhook.webhook_sea import WebhookChannelBackend

        backend = WebhookChannelBackend()
        backend._port = "0"
        try:
            assert backend._start_server() is True
            assert backend._bound_port > 0
            assert backend.connection_info == (
                f"Webhook server listening on port {backend._bound_port} (0 route(s))"
            )
        finally:
            backend.disconnect()
        backend._port = "not-a-port"
        assert backend._start_server() is False
        assert backend._server is None
        assert backend.connection_info.startswith("Webhook server bind failed: ")


# name -> (module, class, attributes to set, start method, its arguments, server attribute)
_LISTENERS: dict[str, tuple[str, str, dict[str, Any], str, tuple[Any, ...], str]] = {
    "synology": (
        "synology.synology_sea", "SynologyChatChannelBackend", {},
        "_start_webhook_server", (0,), "_webhook_server",
    ),
    "dingtalk": (
        "dingtalk.dingtalk_sea", "DingTalkChannelBackend", {},
        "_start_webhook_server", (0,), "_webhook_server",
    ),
    "qq": (
        "qq.qq_sea", "QQChannelBackend", {"_port": "0"},
        "_start_webhook_server", (), "_webhook_server",
    ),
    "a2a": (
        "a2a.a2a_sea", "A2AChannelBackend", {"_bind_host": "127.0.0.1", "_port": "0"},
        "_start_server", (), "_server",
    ),
    "oai": (
        "oai.oai_sea", "OpenAICompatChannelBackend",
        {"_api_key": "test-key", "_bind_host": "127.0.0.1", "_port": 0},
        "_start_server", (), "_server",
    ),
    "zalo": (
        "zalo.zalo_sea", "ZaloChannelBackend", {},
        "_start_webhook_server", (0,), "_webhook_server",
    ),
    "weixin": (
        "weixin.weixin_sea", "WeixinChannelBackend", {"_port": "0"},
        "_start_callback_server", (), "_callback_server",
    ),
}


def _started(name: str) -> tuple[Any, Any]:
    """Return the backend of ``_LISTENERS[name]`` with its listener started, and the listener."""
    module, cls, attributes, start, arguments, server = _LISTENERS[name]
    backend = getattr(importlib.import_module(f"kiss.agents.third_party_agents.{module}"), cls)()
    for attribute, value in attributes.items():
        setattr(backend, attribute, value)
    assert getattr(backend, start)(*arguments) is True
    return backend, getattr(backend, server)


def _status(sender: socket.socket) -> int | None:
    """Return the status of the answer *sender* receives; ``None`` when it is closed unanswered.

    The status line is read whole, however TCP cuts it.  A timeout
    propagates: a peer that answers nothing has not closed.
    """
    with sender.makefile("rb") as reader:
        line = reader.readline(256)
    if not line:
        return None
    assert line.startswith(b"HTTP/") and line.endswith(b"\n"), line
    return int(line.split()[1])


def _answer(port: int, head: str, body: bytes, sender_done: bool) -> int | None:
    """POST to the listener on *port* and return its status (see :func:`_status`).

    Args:
        port: The listener's port.
        head: The header lines after ``Host``, each ended by CRLF.
        body: What is sent of the body.
        sender_done: Close the sending side behind the body.
    """
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sender:
        request = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n" + head + "\r\n"
        sender.sendall(request.encode() + body)
        if sender_done:
            sender.shutdown(socket.SHUT_WR)
        return _status(sender)


@pytest.mark.parametrize(
    ("name", "head", "body", "sender_done", "status"),
    [
        ("synology", "Content-Length: -1\r\n", b"token=x", False, 400),
        ("synology", "Content-Length: 50\r\n", b"text=cut", True, 400),
        ("synology", f"Content-Length: {2 * 1024 * 1024}\r\n", b"", True, 413),
        ("qq", f"Content-Length: {'9' * 5000}\r\n", b"", False, 400),
        ("dingtalk", f"Content-Length: {'9' * 5000}\r\n", b"", False, 400),
        ("oai", "Authorization: Bearer test-key\r\nContent-Length: 1_0\r\n", b"{}", False, 400),
        ("a2a", "Content-Length: 50\r\n", b'{"jsonrpc"', True, 400),
    ],
    ids=[
        "synology-negative", "synology-cut", "synology-huge", "qq-digits", "dingtalk-digits",
        "oai-underscore", "a2a-cut",
    ],
)
def test_a_body_of_no_plain_or_kept_length_is_refused_by_every_listener(
    name: str, head: str, body: bytes, sender_done: bool, status: int,
) -> None:
    """A request whose body length cannot be trusted is answered, and not as a message.

    Five listeners read ``Content-Length`` each in its own way.
    Synology read a negative length until the sender closed, kept a
    body cut short as a message and read a body of any size; QQ and
    DingTalk raised in the handler on a length of thousands of digits,
    which closed the connection without a status; the OpenAI-compatible
    API took ``1_0`` for ten bytes and waited for them; A2A handled a
    body cut short as a whole one.  They share one reading of the
    header and of the body now (``announced_length``, ``read_body``).
    """
    backend, server = _started(name)
    try:
        assert _answer(server.server_address[1], head, body, sender_done) == status
    finally:
        backend.disconnect()


@pytest.mark.parametrize("name", ["zalo", "weixin"])
def test_a_sender_that_trickles_its_request_is_hung_up_on(name: str) -> None:
    """A request has one deadline in all, however often its sender sends a byte.

    The deadline is cut to a second; each byte comes well within the
    time one read may take, which alone held the handler for as long
    as the sender went on.
    """
    backend, server = _started(name)
    server.RequestHandlerClass.timeout = 1.0
    answer = None
    started = time.monotonic()
    try:
        with socket.create_connection(("127.0.0.1", server.server_address[1]), 0.2) as sender:
            sender.sendall(b"POST / HTTP/1.1\r\nX-Slow: ")  # the header never ends
            for _ in range(40):
                try:
                    sender.sendall(b"x")
                    answer = sender.recv(64)
                    break
                except TimeoutError:
                    continue
                except OSError:  # hung up on while a byte sent was still unread
                    answer = b""
                    break
    finally:
        backend.disconnect()
    assert answer == b""  # nothing was answered
    assert time.monotonic() - started < 5


def test_a_request_still_arriving_as_its_listener_stops_is_not_handled() -> None:
    """A body that is whole only after ``disconnect`` returned is not kept as a message.

    Stopping a listener used to end its accept loop alone: a handler
    that was waiting for the rest of a body went on waiting, and kept
    the message (or began the task) when the rest came, after the
    listener was stopped.  The second request is answered only once
    the listener has accepted the first, so the first has its handler
    by the time of the stop.
    """
    from kiss.agents.third_party_agents import _account_inbox
    from kiss.agents.third_party_agents.synology import synology_sea

    synology_sea._config.save({"webhook_url": "http://127.0.0.1:9/hook"})
    backend = synology_sea.SynologyChatChannelBackend()
    assert backend._start_webhook_server(0) is True
    assert backend._webhook_server is not None
    try:
        port = backend._webhook_server.server_address[1]
        body = b"text=late&user_id=7"
        head = f"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {len(body)}\r\n\r\n"
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sender:
            sender.sendall(head.encode() + body[:4])
            assert _answer(port, f"Content-Length: {2 * 1024 * 1024}\r\n", b"", True) == 413
            backend.disconnect()
            try:
                sender.sendall(body[4:])
                status = _status(sender)
            except ConnectionError:  # the handler had closed the connection
                status = None
        assert status != 200
    finally:
        backend.disconnect()
    with _account_inbox.account_inbox(synology_sea._config) as inbox:
        assert inbox == []

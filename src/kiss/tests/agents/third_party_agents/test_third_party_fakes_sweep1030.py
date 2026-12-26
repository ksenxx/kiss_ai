# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The loopback service emulators the channel-agent tests share.

Each HTTP emulator answers requests on one handler thread per connection,
so two requests that touch the same state must not see each other
half-way.  ``Pause`` (a ``sys.monitoring`` hook, nothing replaced) puts the
second request inside the first one's window for sure.

The IRC listener helper is served by the test thread itself; its
failure report for a client that hangs up early is pinned last.
"""

from __future__ import annotations

import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest
import requests

from kiss.tests.agents.third_party_agents.irc_test_utils import IRCServer, read_lines
from kiss.tests.agents.third_party_agents.recording_http import recording_server
from kiss.tests.agents.third_party_agents.test_muse_connect_flows import (
    _AuthHandler,
    _AuthServer,
)
from kiss.tests.server.pause import Pause, any_call


def test_matrix_registration_reads_its_own_request_body() -> None:
    """A request recorded while a registration is in flight does not replace its body.

    The registration handler used to parse ``server.requests[-1]``, the
    most recently recorded request of ANY handler thread, so a revoke
    landing in between turned a valid registration into a 400.
    """
    metadata = {"client_name": "KISS", "client_uri": "https://kiss.example"}
    with (
        recording_server(_AuthHandler, _AuthServer) as server,
        ThreadPoolExecutor(max_workers=1) as pool,
        Pause(_AuthHandler._register_matrix_client.__code__, any_call) as pause,
    ):
        registration = pool.submit(
            requests.post, f"{server.base_url}/mas/oauth2/registration", json=metadata, timeout=30
        )
        assert pause.paused.wait(10), "the registration never reached its handler"
        revoked = requests.post(
            f"{server.base_url}/mas/oauth2/revoke", data={"token": "t"}, timeout=10
        )
        assert revoked.status_code == 200
        pause.release()
        answer = registration.result(timeout=30)
    assert answer.status_code == 201, answer.text
    assert answer.json()["client_id"] == "mas-client-1"
    assert server.matrix_registrations == [metadata]


def test_irc_read_lines_names_a_client_that_hung_up() -> None:
    """``read_lines`` fails with the lines read so far when the client closes first."""
    with closing(IRCServer()) as server:
        with socket.create_connection(("127.0.0.1", server.port), timeout=5) as client:
            client.sendall(b"NICK bot\r\n")
        with (
            server.accept() as conn,
            pytest.raises(AssertionError, match=r"closed before 'USER '; got \['NICK bot'\]"),
        ):
            read_lines(conn, "USER ")


def test_irc_read_lines_keeps_the_next_line_and_a_split_character() -> None:
    """Lines one segment carries are read one call each; a split UTF-8 character is whole.

    The helper used to read 4 KB at a time and drop what followed the
    matching line, and to decode each segment on its own.
    """
    with closing(IRCServer()) as server:
        with (
            socket.create_connection(("127.0.0.1", server.port), timeout=5) as client,
            server.accept() as conn,
        ):
            client.sendall(b"NICK bot\r\nUSER bot 0 * :Bot\r\nPRIVMSG #c :caf\xc3")
            assert read_lines(conn, "NICK ") == ["NICK bot"]
            assert read_lines(conn, "USER ") == ["USER bot 0 * :Bot"]
            client.sendall(b"\xa9\r\n")
            assert read_lines(conn, "PRIVMSG ") == ["PRIVMSG #c :café"]


def _chatter(client: socket.socket, stop: threading.Event, give_up_at: float) -> None:
    """Send unrelated IRC lines every 10 ms until *stop* or *give_up_at*, then hang up."""
    while not stop.is_set() and time.monotonic() < give_up_at:
        client.sendall(b"PING :keepalive\r\n")
        time.sleep(0.01)
    client.close()


def test_irc_read_lines_gives_up_at_its_deadline_while_the_client_keeps_talking() -> None:
    """``read_lines`` fails at *timeout* when the client sends only other lines.

    The bound used to apply to each ``recv``: a live client that sent
    unrelated lines more often than that kept the helper reading until
    the client hung up (here after 3 s; a chatty peer never does).
    """
    stop = threading.Event()
    with closing(IRCServer()) as server:
        client = socket.create_connection(("127.0.0.1", server.port), timeout=5)
        thread = threading.Thread(
            target=_chatter, args=(client, stop, time.monotonic() + 3), daemon=True
        )
        thread.start()
        with server.accept() as conn:
            try:
                started = time.monotonic()
                with pytest.raises(
                    AssertionError, match=r"no line starting with 'USER ' within 0.3 s"
                ):
                    read_lines(conn, "USER ", timeout=0.3)
                assert time.monotonic() - started < 2
            finally:
                # Stopped while *conn* is open: a send never meets a closed peer.
                stop.set()
                thread.join(timeout=5)
        assert not thread.is_alive()

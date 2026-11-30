# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end checks of the shared test helpers fixed in the 2026-10-13 audit.

* ``recording_http.serving`` / ``start_serving`` poll the shutdown flag
  every 50 ms, so a fixture teardown no longer waits a whole 0.5 s
  stdlib poll.
* ``recording_http.raw_post_status`` sends header lines as latin-1, the
  encoding ``http.server`` decodes them with.
* ``RecordingDaemon.close`` is idempotent.
* ``EyreHandler`` and ``PhoneApiHandler`` answer their service's
  endpoints, 404 anything else, and record every request.
"""

from __future__ import annotations

import requests

from kiss.agents.third_party_agents._backend_utils import ThreadedHTTPServer, stop_http_server
from kiss.tests.agents.third_party_agents.recording_daemon import RecordingDaemon
from kiss.tests.agents.third_party_agents.recording_http import (
    EyreHandler,
    PhoneApiHandler,
    RecordingHandler,
    RecordingServer,
    raw_post_status,
    recording_server,
    start_serving,
)


class _HeaderRecorder(RecordingHandler):
    """Records the ``X-Probe`` header of every POST and answers 204."""

    server: RecordingServer  # type: ignore[assignment]

    def do_POST(self) -> None:  # noqa: N802
        self.record_request(None, probe=self.headers.get("X-Probe", ""))
        self.send_response(204)
        self.end_headers()


class _PollRecorder(ThreadedHTTPServer):
    """Records the ``poll_interval`` its ``serve_forever`` is started with."""

    poll_interval: float | None = None

    def serve_forever(self, poll_interval: float = 0.5) -> None:
        self.poll_interval = poll_interval
        super().serve_forever(poll_interval)


def test_serving_teardown_does_not_wait_for_the_default_poll() -> None:
    """The serving thread polls its shutdown flag every 50 ms, not the stdlib's 0.5 s.

    A teardown right after the start waits one whole poll: the serving
    thread is already blocked in ``select(poll_interval)`` when
    ``shutdown()`` raises its flag, and sees the flag only once that
    select times out.  The interval ``serve_forever`` is given is the
    contract (a wall-clock bound on the teardown would also fail on a
    loaded machine with the helper intact), so a server records it.
    """
    server = _PollRecorder(("127.0.0.1", 0), _HeaderRecorder)
    thread = start_serving(server)
    stop_http_server(server, thread)
    assert not thread.is_alive()
    assert server.poll_interval == 0.05


def test_raw_post_status_sends_header_values_as_latin1() -> None:
    """A non-ASCII header value arrives as the one character written."""
    with recording_server(_HeaderRecorder) as server:
        assert raw_post_status(server.server_address[1], "X-Probe: \u00b2\r\n") == 204
    assert [r["probe"] for r in server.requests] == ["\u00b2"]


def test_recording_daemon_close_is_idempotent() -> None:
    daemon = RecordingDaemon()
    daemon.close()
    daemon.close()
    assert not daemon.tmp.exists()


def test_eyre_handler_routes_and_records() -> None:
    with recording_server(EyreHandler) as server:
        base = server.base_url
        assert requests.post(f"{base}/~/login", data="password=x", timeout=10).status_code == 204
        assert (
            requests.put(f"{base}/~/channel/uid1", json=[{"id": 1}], timeout=10).status_code == 204
        )
        assert (
            requests.post(f"{base}/~/channel/uid1", json=[{"id": 2}], timeout=10).status_code == 204
        )
        scry = requests.get(f"{base}/~/scry/channels/channels/~zod/g/light.json", timeout=10)
        assert scry.status_code == 200 and scry.json() == {"channels": {}}
        for method in (requests.get, requests.put, requests.post):
            assert method(f"{base}/elsewhere", timeout=10).status_code == 404
    assert [(r["method"], r["path"], r["body"]) for r in server.requests[:3]] == [
        ("POST", "/~/login", "password=x"),
        ("PUT", "/~/channel/uid1", '[{"id": 1}]'),
        ("POST", "/~/channel/uid1", '[{"id": 2}]'),
    ]
    assert [r["method"] for r in server.requests[4:]] == ["GET", "PUT", "POST"]


class _OneMessagePhone(PhoneApiHandler):
    messages = [{"timestamp": 1, "from": "+1", "body": "hi", "id": "1"}]


def test_phone_api_handler_routes_and_records() -> None:
    with recording_server(_OneMessagePhone) as server:
        base = server.base_url
        assert requests.get(f"{base}/api/device/info", timeout=10).json() == {
            "device_name": "testphone"
        }
        polled = requests.get(f"{base}/api/sms/messages?since=7&q=", timeout=10).json()
        assert polled == {"messages": _OneMessagePhone.messages}
        assert requests.get(f"{base}/api/nope", timeout=10).status_code == 404
    assert server.requests == [
        {"method": "GET", "path": path, "query": query, "authorization": "", "body": None}
        for path, query in [
            ("/api/device/info", {}),
            ("/api/sms/messages", {"since": ["7"], "q": [""]}),
            ("/api/nope", {}),
        ]
    ]

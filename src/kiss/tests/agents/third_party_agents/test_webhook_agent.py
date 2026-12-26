# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the webhook channel agent — no mocks or test doubles.

Starts the real embedded HTTP server on an ephemeral port and exercises
signature verification, body caps, idempotency, rate limiting, payload
filters, template rendering, and config/route persistence with real
HTTP POSTs via ``requests``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import shutil
import socket
import stat
import sys
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import requests

from kiss.agents.sorcar.channel_workspace import use_workspace
from kiss.agents.third_party_agents.webhook import webhook_sea
from kiss.agents.third_party_agents.webhook.webhook_sea import (
    _RATE_LIMIT_WINDOW_SECONDS,
    WebhookAgent,
    WebhookChannelBackend,
    _config,
    _make_backend,
)
from kiss.tests.agents.third_party_agents.muse_test_utils import (
    sign_in_waits_for_a_clear_at_its_inbox,
    tools_by_name,
    wait_until,
)
from kiss.tests.agents.third_party_agents.recording_http import (
    half_closed_post_status,
    raw_post_status,
    send_pieces,
)
from kiss.tests.server.pause import Pause, any_call

_SECRET = "test-secret-123"


pytestmark = pytest.mark.usefixtures("isolated_kiss_home")


def _github_headers(body: bytes, delivery: str = "", secret: str = _SECRET) -> dict[str, str]:
    """Build valid GitHub-scheme signature headers for *body*."""
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    headers = {"X-Hub-Signature-256": f"sha256={digest}", "Content-Type": "application/json"}
    if delivery:
        headers["X-GitHub-Delivery"] = delivery
    return headers


def _generic_headers(
    body: bytes, ts: float | None = None, delivery: str = "", secret: str = _SECRET
) -> dict[str, str]:
    """Build valid generic-scheme signature headers for *body*."""
    ts_str = str(int(time.time() if ts is None else ts))
    digest = hmac.new(secret.encode(), f"{ts_str}.".encode() + body, hashlib.sha256).hexdigest()
    headers = {
        "X-Kiss-Timestamp": ts_str,
        "X-Kiss-Signature": digest,
        "Content-Type": "application/json",
    }
    if delivery:
        headers["X-Kiss-Delivery"] = delivery
    return headers


def _start_backend(**route_kwargs) -> tuple[WebhookChannelBackend, str]:
    """Authenticate on an ephemeral port, add one route, and start the server."""
    agent = WebhookAgent()
    tools = tools_by_name(agent)
    result = json.loads(tools["authenticate_webhook"](port="0"))
    assert result["ok"]
    backend = agent._backend
    added = json.loads(backend.add_webhook_route(**route_kwargs))
    assert added["ok"], added
    assert backend.connect(), backend.connection_info
    return backend, f"http://127.0.0.1:{backend._bound_port}"


def _post_github(base: str, route: str, body: bytes, delivery: str = "") -> int:
    """POST a GitHub-signed *body* to *route* and return the HTTP status."""
    headers = _github_headers(body, delivery=delivery)
    return requests.post(f"{base}/hook/{route}", data=body, headers=headers, timeout=60).status_code


def test_auth_trio_roundtrip_and_persistence() -> None:
    """authenticate persists 0600 config, check reports it, clear removes it.

    The fresh-agent auth-trio contract is pinned for every channel by
    test_base_channel_agent.py; only the name and the unconfigured check
    wording are channel-specific.
    """
    agent = WebhookAgent()
    assert agent.name == "Webhook Agent"
    tools = tools_by_name(agent)

    unauth = tools["check_webhook_auth"]()
    assert "not configured" in unauth.lower()
    assert "port must be" in tools["authenticate_webhook"](port="abc")
    assert "port must be" in tools["authenticate_webhook"](port="70000")

    result = json.loads(tools["authenticate_webhook"]())
    assert result["ok"]
    path = _config.path
    assert path.exists()
    assert path.parent.parts[-2:] == ("third_party_agents", "webhook")
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    saved = json.loads(path.read_text())
    assert saved["port"] == "18090"
    assert json.loads(saved["routes"]) == {}

    checked = json.loads(tools["check_webhook_auth"]())
    assert checked["ok"] and checked["port"] == "18090"
    assert agent._is_authenticated()
    tool_names = {t.__name__ for t in agent._get_tools()}
    assert {"add_webhook_route", "remove_webhook_route", "list_webhook_routes"} <= tool_names

    assert "cleared" in tools["clear_webhook_auth"]().lower()
    assert not path.exists()
    assert agent._is_authenticated() is False


def test_route_add_list_remove_persistence() -> None:
    """Routes persist in config and are visible to freshly built agents."""
    agent = WebhookAgent()
    tools = tools_by_name(agent)
    assert json.loads(tools["authenticate_webhook"](port="0"))["ok"]
    backend = agent._backend

    bad = json.loads(backend.add_webhook_route("bad name!", _SECRET))
    assert not bad["ok"]
    assert not json.loads(backend.add_webhook_route("r1", ""))["ok"]
    assert not json.loads(backend.add_webhook_route("r1", _SECRET, kind="weird"))["ok"]
    assert not json.loads(backend.add_webhook_route("r1", _SECRET, filters_json="[1]"))["ok"]

    added = json.loads(
        backend.add_webhook_route(
            "ci",
            _SECRET,
            kind="github",
            prompt_template="build {status}",
            filters_json='{"branch": "main"}',
        )
    )
    assert added["ok"] and added["path"] == "/hook/ci"

    listed = json.loads(backend.list_webhook_routes())
    assert listed["ok"]
    assert [r["name"] for r in listed["routes"]] == ["ci"]
    route = listed["routes"][0]
    assert route["kind"] == "github"
    assert route["filters"] == {"branch": "main"}
    assert "secret" not in route

    fresh = WebhookAgent()
    assert "ci" in fresh._backend._routes
    fresh_listed = json.loads(fresh._backend.list_webhook_routes())
    assert [r["name"] for r in fresh_listed["routes"]] == ["ci"]

    assert json.loads(backend.remove_webhook_route("ci"))["ok"]
    assert json.loads(backend.list_webhook_routes())["routes"] == []
    assert not json.loads(backend.remove_webhook_route("ci"))["ok"]
    persisted = _config.load()
    assert persisted is not None
    assert json.loads(persisted["routes"]) == {}


def test_connect_unconfigured_returns_false() -> None:
    """connect() fails cleanly when no config exists."""
    backend = WebhookChannelBackend()
    assert backend.connect() is False
    assert "no webhook config" in backend.connection_info.lower()


def test_github_valid_signature_accepted_and_rendered() -> None:
    """A correctly signed GitHub event is queued with the rendered template."""
    backend, base = _start_backend(
        name="gh",
        secret=_SECRET,
        kind="github",
        prompt_template="PR {action} by {sender.login} {unknown.thing} :: {payload}",
    )
    try:
        payload = {"action": "opened", "sender": {"login": "alice"}}
        body = json.dumps(payload).encode()
        resp = requests.post(
            f"{base}/hook/gh", data=body, headers=_github_headers(body), timeout=10
        )
        assert resp.status_code == 200
        messages, _ = backend.poll_messages("gh", "0")
        assert len(messages) == 1
        msg = messages[0]
        compact = json.dumps(payload, separators=(",", ":"))
        assert msg["text"] == f"PR opened by alice {{unknown.thing}} :: {compact}"
        assert msg["user"] == "gh" and msg["channel_id"] == "gh" and msg["ts"]
        assert backend.is_from_bot(msg) is False
    finally:
        backend.disconnect()


def test_github_wrong_signature_rejected_401() -> None:
    """Bad or missing GitHub signatures get 401 and nothing is queued."""
    backend, base = _start_backend(name="gh", secret=_SECRET, kind="github")
    try:
        body = b'{"x": 1}'
        bad = _github_headers(body, secret="wrong-secret")
        assert (
            requests.post(f"{base}/hook/gh", data=body, headers=bad, timeout=10).status_code == 401
        )
        assert requests.post(f"{base}/hook/gh", data=body, timeout=10).status_code == 401
        assert backend.poll_messages("gh", "0")[0] == []
    finally:
        backend.disconnect()


def test_generic_valid_and_stale_timestamp() -> None:
    """Generic scheme accepts fresh signed events and rejects stale timestamps."""
    backend, base = _start_backend(name="gen", secret=_SECRET, kind="generic")
    try:
        body = b'{"event": "ping"}'
        ok = requests.post(
            f"{base}/hook/gen", data=body, headers=_generic_headers(body), timeout=10
        )
        assert ok.status_code == 200
        assert len(backend.poll_messages("gen", "0")[0]) == 1

        stale = _generic_headers(body, ts=time.time() - 400)
        assert (
            requests.post(f"{base}/hook/gen", data=body, headers=stale, timeout=10).status_code
            == 401
        )
        no_ts = {"X-Kiss-Signature": "deadbeef"}
        assert (
            requests.post(f"{base}/hook/gen", data=body, headers=no_ts, timeout=10).status_code
            == 401
        )
        assert backend.poll_messages("gen", "0")[0] == []
    finally:
        backend.disconnect()


def test_oversized_body_rejected_413() -> None:
    """Bodies over 1 MB are rejected with 413 before any processing."""
    backend, base = _start_backend(name="big", secret=_SECRET, kind="github")
    try:
        body = b'{"pad": "' + b"a" * (1024 * 1024) + b'"}'
        resp = requests.post(
            f"{base}/hook/big", data=body, headers=_github_headers(body), timeout=30
        )
        assert resp.status_code == 413
        assert backend.poll_messages("big", "0")[0] == []
    finally:
        backend.disconnect()


def test_duplicate_delivery_id_dropped() -> None:
    """A replayed delivery id gets 200 but is queued only once."""
    backend, base = _start_backend(name="dup", secret=_SECRET, kind="github")
    try:
        body = b'{"n": 1}'
        headers = _github_headers(body, delivery="delivery-42")
        for _ in range(2):
            assert (
                requests.post(
                    f"{base}/hook/dup", data=body, headers=headers, timeout=10
                ).status_code
                == 200
            )
        assert len(backend.poll_messages("dup", "0")[0]) == 1
    finally:
        backend.disconnect()


def test_filter_mismatch_dropped() -> None:
    """Events failing a dot-path filter are dropped with 200; matches pass."""
    backend, base = _start_backend(
        name="flt",
        secret=_SECRET,
        kind="github",
        prompt_template="{action}",
        filters_json='{"action": "opened"}',
    )
    try:
        closed = json.dumps({"action": "closed"}).encode()
        resp = requests.post(
            f"{base}/hook/flt", data=closed, headers=_github_headers(closed), timeout=10
        )
        assert resp.status_code == 200
        assert backend.poll_messages("flt", "0")[0] == []

        opened = json.dumps({"action": "opened"}).encode()
        assert (
            requests.post(
                f"{base}/hook/flt", data=opened, headers=_github_headers(opened), timeout=10
            ).status_code
            == 200
        )
        messages, _ = backend.poll_messages("flt", "0")
        assert [m["text"] for m in messages] == ["opened"]
    finally:
        backend.disconnect()


def test_unknown_route_and_path_404() -> None:
    """Unknown route names and non-/hook/ paths return 404."""
    backend, base = _start_backend(name="known", secret=_SECRET, kind="github")
    try:
        body = b"{}"
        headers = _github_headers(body)
        assert (
            requests.post(f"{base}/hook/nope", data=body, headers=headers, timeout=10).status_code
            == 404
        )
        assert (
            requests.post(f"{base}/other", data=body, headers=headers, timeout=10).status_code
            == 404
        )
    finally:
        backend.disconnect()


def test_invalid_json_payload_400() -> None:
    """A correctly signed but non-JSON body is rejected with 400."""
    backend, base = _start_backend(name="jsn", secret=_SECRET, kind="github")
    try:
        body = b"not json"
        resp = requests.post(
            f"{base}/hook/jsn", data=body, headers=_github_headers(body), timeout=10
        )
        assert resp.status_code == 400
        assert backend.poll_messages("jsn", "0")[0] == []
    finally:
        backend.disconnect()


def test_poll_messages_filters_other_routes() -> None:
    """poll_messages(channel_id) discards messages from other routes."""
    backend, base = _start_backend(name="a", secret=_SECRET, kind="github")
    try:
        assert json.loads(backend.add_webhook_route("b", _SECRET, kind="github"))["ok"]
        for route in ("a", "b"):
            body = json.dumps({"route": route}).encode()
            assert (
                requests.post(
                    f"{base}/hook/{route}", data=body, headers=_github_headers(body), timeout=10
                ).status_code
                == 200
            )
        messages, _ = backend.poll_messages("b", "0")
        assert [m["channel_id"] for m in messages] == ["b"]
        assert backend.poll_messages("b", "0")[0] == []
    finally:
        backend.disconnect()


def _write_delivery_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str) -> str:
    """Create a real importable delivery module on sys.path; return its name."""
    name = f"webhook_delivery_target_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    return name


_CONTROLLABLE_DELIVERY_MODULE = """\
import time
from pathlib import Path

_HERE = Path(__file__)
OUT = _HERE.with_suffix(".out")
FAIL_FLAG = _HERE.with_suffix(".fail")
HOLD = _HERE.with_suffix(".hold")
LOG = _HERE.with_suffix(".log")


class _Backend:
    def connect(self):
        with LOG.open("a") as f:
            f.write("connect\\n")
        return True

    def send_message(self, channel_id, text, thread_ts=""):
        deadline = time.monotonic() + 20
        while HOLD.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        if FAIL_FLAG.exists():
            raise RuntimeError("delivery target down")
        with OUT.open("a") as f:
            f.write(f"{channel_id}|{text}\\n")

    def disconnect(self):
        with LOG.open("a") as f:
            f.write("disconnect\\n")


def _make_backend():
    return _Backend()
"""

_CONNECT_FALSE_DELIVERY_MODULE = """\
from pathlib import Path

LOG = Path(__file__).with_suffix(".log")


class _Backend:
    def connect(self):
        return False

    def send_message(self, channel_id, text, thread_ts=""):
        # The dispatcher swallows exceptions raised here, so the forbidden
        # send is recorded where the test can see it.
        with LOG.open("a") as f:
            f.write("send\\n")
        raise AssertionError("send_message must not run when connect() fails")

    def disconnect(self):
        with LOG.open("a") as f:
            f.write("disconnect\\n")


def _make_backend():
    return _Backend()
"""


def test_malformed_content_length_rejected_without_read() -> None:
    """Negative/non-decimal/latin-1/overlong Content-Length -> 400, missing -> 411; stays up."""
    backend, base = _start_backend(name="cl", secret=_SECRET, kind="github")
    try:
        port = backend._bound_port
        assert raw_post_status(port, "Content-Length: -1\r\n", "/hook/cl") == 400
        assert raw_post_status(port, "Content-Length: nope\r\n", "/hook/cl") == 400
        assert raw_post_status(port, "Content-Length: +1\r\n", "/hook/cl", b"x") == 400
        assert raw_post_status(port, "Content-Length: \u00b2\r\n", "/hook/cl") == 400
        assert raw_post_status(port, "Content-Length: " + "9" * 5000 + "\r\n", "/hook/cl") == 400
        assert raw_post_status(port, "", "/hook/cl") == 411
        assert backend.poll_messages("cl", "0")[0] == []

        body = b'{"after": "malformed"}'
        resp = requests.post(
            f"{base}/hook/cl", data=body, headers=_github_headers(body), timeout=10
        )
        assert resp.status_code == 200
        assert len(backend.poll_messages("cl", "0")[0]) == 1
    finally:
        backend.disconnect()


def test_same_delivery_id_on_two_routes_both_processed() -> None:
    """Idempotency is scoped per route: one delivery id may hit each route once."""
    backend, base = _start_backend(name="ra", secret=_SECRET, kind="github")
    try:
        assert json.loads(backend.add_webhook_route("rb", _SECRET, kind="github"))["ok"]
        body = b'{"n": 1}'
        headers = _github_headers(body, delivery="shared-id-1")
        for route in ("ra", "rb"):
            resp = requests.post(f"{base}/hook/{route}", data=body, headers=headers, timeout=10)
            assert resp.status_code == 200
        messages, _ = backend.poll_messages("", "0")
        assert sorted(m["channel_id"] for m in messages) == ["ra", "rb"]

        for route in ("ra", "rb"):
            resp = requests.post(f"{base}/hook/{route}", data=body, headers=headers, timeout=10)
            assert resp.status_code == 200
        assert backend.poll_messages("", "0")[0] == []
    finally:
        backend.disconnect()


def test_rate_limited_event_retry_is_not_dropped_as_duplicate() -> None:
    """60 events per minute succeed, the 61st gets 429 and is not recorded as seen.

    The limit is the documented contract (60 per source per minute), so it
    is spelled out here rather than read from the production constant.
    The rate-limited delivery id's later retry is processed once the
    window has passed, and is then deduplicated like any other event.
    """
    backend, base = _start_backend(name="rl2", secret=_SECRET, kind="github")
    try:
        filler = b'{"kind": "filler"}'
        filler_headers = _github_headers(filler)
        with requests.Session() as session:
            for i in range(60):
                resp = session.post(
                    f"{base}/hook/rl2", data=filler, headers=filler_headers, timeout=10
                )
                assert resp.status_code == 200, f"event {i} -> {resp.status_code}"
            body = b'{"kind": "important"}'
            headers = _github_headers(body, delivery="retry-me-1")
            resp = session.post(f"{base}/hook/rl2", data=body, headers=headers, timeout=10)
            assert resp.status_code == 429
            assert len(backend.poll_messages("rl2", "0", limit=100)[0]) == 60

            with backend._state_lock:
                window = backend._accept_times["rl2"]
                backend._accept_times["rl2"] = deque(
                    t - _RATE_LIMIT_WINDOW_SECONDS - 1.0 for t in window
                )

            resp = session.post(f"{base}/hook/rl2", data=body, headers=headers, timeout=10)
            assert resp.status_code == 200
            resp = session.post(f"{base}/hook/rl2", data=body, headers=headers, timeout=10)
            assert resp.status_code == 200
        messages, _ = backend.poll_messages("rl2", "0", limit=100)
        assert sum(1 for m in messages if "important" in m["text"]) == 1
    finally:
        backend.disconnect()


def test_generic_nonfinite_timestamp_rejected_401() -> None:
    """'nan'/'inf' timestamps are rejected even with a matching signature."""
    backend, base = _start_backend(name="nan", secret=_SECRET, kind="generic")
    try:
        body = b'{"event": "ping"}'
        for ts_str in ("nan", "inf", "-inf", "infinity"):
            digest = hmac.new(
                _SECRET.encode(), f"{ts_str}.".encode() + body, hashlib.sha256
            ).hexdigest()
            headers = {"X-Kiss-Timestamp": ts_str, "X-Kiss-Signature": digest}
            resp = requests.post(f"{base}/hook/nan", data=body, headers=headers, timeout=10)
            assert resp.status_code == 401, ts_str
        assert backend.poll_messages("nan", "0")[0] == []
    finally:
        backend.disconnect()


def test_deliver_only_failure_returns_502_and_can_be_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failed delivery -> 502 without idempotency; the retry succeeds -> 202."""
    module_name = _write_delivery_module(tmp_path, monkeypatch, _CONTROLLABLE_DELIVERY_MODULE)
    backend, base = _start_backend(
        name="dl",
        secret=_SECRET,
        kind="github",
        prompt_template="deploy {version}",
        deliver_module=module_name,
        deliver_channel="ops",
    )
    try:
        fail_flag = tmp_path / f"{module_name}.fail"
        out_file = tmp_path / f"{module_name}.out"
        log_file = tmp_path / f"{module_name}.log"
        body = b'{"version": "1.2.3"}'
        headers = _github_headers(body, delivery="deploy-1")

        fail_flag.touch()
        for _ in range(2):
            resp = requests.post(f"{base}/hook/dl", data=body, headers=headers, timeout=10)
            assert resp.status_code == 502
        assert not out_file.exists()

        fail_flag.unlink()
        resp = requests.post(f"{base}/hook/dl", data=body, headers=headers, timeout=10)
        assert resp.status_code == 202
        assert out_file.read_text() == "ops|deploy 1.2.3\n"

        resp = requests.post(f"{base}/hook/dl", data=body, headers=headers, timeout=10)
        assert resp.status_code == 200
        assert out_file.read_text() == "ops|deploy 1.2.3\n"

        log_lines = log_file.read_text().splitlines()
        assert log_lines.count("connect") == 3
        assert log_lines.count("disconnect") == 3
        assert backend.poll_messages("dl", "0")[0] == []
    finally:
        backend.disconnect()


def test_deliver_only_sys_exit_factory_returns_502() -> None:
    """A factory that sys.exit()s (unconfigured module) yields 502, not a hang.

    The real Slack module's ``_make_backend()`` exits with status 1 when
    no token is stored, which is the case in the isolated KISS home.
    """
    backend, base = _start_backend(
        name="dx",
        secret=_SECRET,
        kind="github",
        deliver_module="kiss.agents.third_party_agents.slack.slack_sea",
    )
    try:
        body = b'{"n": 1}'
        resp = requests.post(
            f"{base}/hook/dx", data=body, headers=_github_headers(body), timeout=10
        )
        assert resp.status_code == 502
        body2 = b'{"n": 2}'
        resp = requests.post(
            f"{base}/hook/dx", data=body2, headers=_github_headers(body2), timeout=10
        )
        assert resp.status_code == 502
    finally:
        backend.disconnect()


def test_deliver_only_connect_failure_returns_502_and_disconnects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """connect() returning False fails the delivery; disconnect() still runs, send never."""
    module_name = _write_delivery_module(tmp_path, monkeypatch, _CONNECT_FALSE_DELIVERY_MODULE)
    backend, base = _start_backend(
        name="dc", secret=_SECRET, kind="github", deliver_module=module_name
    )
    try:
        body = b'{"n": 1}'
        resp = requests.post(
            f"{base}/hook/dc", data=body, headers=_github_headers(body), timeout=10
        )
        assert resp.status_code == 502
        assert (tmp_path / f"{module_name}.log").read_text() == "disconnect\n"
    finally:
        backend.disconnect()


def test_concurrent_same_delivery_id_delivers_exactly_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent retries with one delivery id trigger exactly one delivery."""
    module_name = _write_delivery_module(tmp_path, monkeypatch, _CONTROLLABLE_DELIVERY_MODULE)
    backend, base = _start_backend(
        name="conc",
        secret=_SECRET,
        kind="github",
        deliver_module=module_name,
        deliver_channel="chan",
    )
    try:
        body = json.dumps({"event": "x"}).encode()
        headers = _github_headers(body, delivery="dup-conc-1")
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(
                    requests.post, f"{base}/hook/conc", data=body, headers=headers, timeout=10
                )
                for _ in range(8)
            ]
            statuses = sorted(f.result().status_code for f in futures)
        out_file = tmp_path / f"{module_name}.out"
        deliveries = out_file.read_text().splitlines() if out_file.exists() else []
        assert len(deliveries) == 1, deliveries
        assert statuses.count(202) == 1
        assert statuses.count(200) == 7
    finally:
        backend.disconnect()


def test_event_acknowledged_after_the_last_poll_reaches_the_next_backend() -> None:
    """A 200 means the event is in the account's inbox file: the next tick's backend polls it.

    A gateway tick polls once and then works for minutes with the
    listener still up; what the listener accepted meanwhile used to sit
    in a queue of the backend object and went with it.
    """
    backend, base = _start_backend(name="late", secret=_SECRET, kind="github")
    inbox = _config.account_path("inbox.json")
    try:
        assert backend.poll_messages("late", "0", limit=50)[0] == []  # the tick's only poll
        for n in range(3):
            assert _post_github(base, "late", json.dumps({"n": n}).encode()) == 200
        backend.disconnect()

        fresh = _make_backend()
        polled = fresh.poll_messages("late", "0", limit=2)[0]
        polled += fresh.poll_messages("late", "0", limit=2)[0]  # beyond the limit: the next poll
        assert [json.loads(m["text"])["n"] for m in polled] == [0, 1, 2]
        assert fresh.poll_messages("late", "0")[0] == [] and not inbox.exists()

        # Another agent clears the configuration while the listener runs: the
        # inbox goes with it, and nothing more is acknowledged into it.
        assert backend.connect()
        base = f"http://127.0.0.1:{backend._bound_port}"
        assert _post_github(base, "late", b'{"n": 3}') == 200
        assert inbox.exists()
        tools_by_name(WebhookAgent())["clear_webhook_auth"]()
        assert not inbox.exists()
        assert _post_github(base, "late", b'{"n": 4}', delivery="again") == 503
        assert not inbox.exists()
    finally:
        backend.disconnect()


def test_event_accepted_for_a_cleared_configuration_is_not_kept_for_the_next() -> None:
    """An event is kept for the configuration whose route accepted it.

    The event is held once its signature is checked, while the
    configuration is cleared and made anew with a route of the same
    name: it was acknowledged, and polled as the new configuration's.
    The listener of the cleared configuration keeps nothing more either.
    """
    backend, base = _start_backend(name="late", secret=_SECRET, kind="github")
    tools = tools_by_name(WebhookAgent())
    held = Pause(webhook_sea._keep_event.__code__, any_call)
    try:
        with ThreadPoolExecutor(1) as pool, held:
            post = pool.submit(_post_github, base, "late", b'{"n": 0}')
            assert held.paused.wait(10.0)  # accepted by the first configuration, not kept yet
            tools["clear_webhook_auth"]()
            assert json.loads(tools["authenticate_webhook"](port="0"))["ok"]
            other = WebhookAgent()._backend.add_webhook_route(
                name="late", secret=_SECRET, kind="github"
            )
            assert json.loads(other)["ok"]
            held.release()
            assert post.result(10) == 503
        assert _post_github(base, "late", b'{"n": 1}', delivery="next") == 503
        assert _make_backend().poll_messages("", "0")[0] == []
    finally:
        backend.disconnect()


def test_event_for_a_deleted_account_is_not_acknowledged() -> None:
    """A listener whose named account was deleted answers 503 and does not remake its folder."""
    with use_workspace("gone"):
        backend, base = _start_backend(name="late", secret=_SECRET, kind="github")
        folder = _config.path.parent
    try:
        shutil.rmtree(folder)
        assert _post_github(base, "late", b"{}") == 503
        assert not folder.exists()
    finally:
        backend.disconnect()


def test_agents_editing_one_config_keep_each_others_changes() -> None:
    """Each edit changes one route (or the port) of the stored config, not a private copy of it."""
    assert json.loads(tools_by_name(WebhookAgent())["authenticate_webhook"](port="0"))["ok"]
    _config.save({**(_config.load() or {}), "channel_model_name": "some-model"})
    first, second = WebhookAgent()._backend, WebhookAgent()
    assert json.loads(first.add_webhook_route("one", _SECRET))["ok"]
    assert json.loads(second._backend.add_webhook_route("two", _SECRET))["ok"]
    assert sorted(WebhookAgent()._backend._routes) == ["one", "two"]

    # ``first`` never saw "two": its listing, a check and the removal look at the stored routes.
    assert [r["name"] for r in json.loads(first.list_webhook_routes())["routes"]] == ["one", "two"]
    assert json.loads(tools_by_name(second)["check_webhook_auth"]())["routes"] == ["one", "two"]
    assert json.loads(first.remove_webhook_route("two"))["ok"]
    assert [r["name"] for r in json.loads(second._backend.list_webhook_routes())["routes"]] == [
        "one"
    ]
    assert json.loads(first.remove_webhook_route("two")) == {
        "ok": False,
        "error": "No route named 'two'.",
    }
    # ``second`` still remembers "two": its next edits do not bring it back.
    assert json.loads(second._backend.add_webhook_route("three", _SECRET))["ok"]
    assert json.loads(tools_by_name(second)["authenticate_webhook"](port="1234"))["ok"]
    assert sorted(second._backend._routes) == ["one", "three"]
    stored = _config.load()
    assert stored is not None
    assert stored["port"] == "1234" and stored["channel_model_name"] == "some-model"
    assert sorted(json.loads(stored["routes"])) == ["one", "three"]


def test_retry_of_a_failing_in_flight_delivery_is_not_acknowledged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A retry that arrives while the first attempt still delivers gets that attempt's outcome.

    The listener logs a retry it has taken for a duplicate of the
    attempt in flight before it waits for that attempt: the test holds
    the attempt until that line is there, so the retry is one.
    """
    caplog.set_level(logging.INFO, logger=webhook_sea.__name__)
    module_name = _write_delivery_module(tmp_path, monkeypatch, _CONTROLLABLE_DELIVERY_MODULE)
    backend, base = _start_backend(
        name="dup", secret=_SECRET, kind="github", deliver_module=module_name, deliver_channel="ops"
    )
    hold, fail_flag, log_file, out_file = (
        tmp_path / f"{module_name}{suffix}" for suffix in (".hold", ".fail", ".log", ".out")
    )
    body = b'{"v": 1}'
    try:
        hold.touch()
        fail_flag.touch()
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                original = pool.submit(_post_github, base, "dup", body, "retry-1")
                assert wait_until(log_file.exists)  # the original attempt is delivering
                retry = pool.submit(_post_github, base, "dup", body, "retry-1")
                assert wait_until(lambda: "duplicate of in-flight delivery retry-1" in caplog.text)
                assert not retry.done()  # it waits for the original's outcome
            finally:
                hold.unlink()  # the original attempt goes on, whatever failed above
            assert (original.result(), retry.result()) == (502, 503)
        assert not out_file.exists()

        fail_flag.unlink()
        assert _post_github(base, "dup", body, "retry-1") == 202
        assert _post_github(base, "dup", body, "retry-1") == 200
        assert out_file.read_text() == 'ops|{"v":1}\n'
    finally:
        backend.disconnect()


def test_reply_a_delivery_target_did_not_take_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """send_message fails when the route's delivery target fails, so the reply stays pending."""
    module_name = _write_delivery_module(tmp_path, monkeypatch, _CONTROLLABLE_DELIVERY_MODULE)
    backend, _ = _start_backend(
        name="dl", secret=_SECRET, kind="github", deliver_module=module_name, deliver_channel="ops"
    )
    try:
        fail_flag = tmp_path / f"{module_name}.fail"
        fail_flag.touch()
        with pytest.raises(RuntimeError, match="was not delivered"):
            backend.send_message("dl", "reply")
        fail_flag.unlink()
        backend.send_message("dl", "reply")
        assert (tmp_path / f"{module_name}.out").read_text() == "ops|reply\n"
        backend.send_message("no-such-route", "dropped")  # no delivery target: logged, dropped
    finally:
        backend.disconnect()


def test_stalled_upload_gives_its_handler_thread_back() -> None:
    """A sender that stops or trickles mid-body is disconnected at the listener's deadline.

    A trickling sender pauses less than the per-read timeout each time
    and used to hold its handler thread for as long as it kept sending.
    """
    backend, _ = _start_backend(name="slow", secret=_SECRET, kind="github")
    try:
        assert backend._server is not None
        handler: Any = backend._server.RequestHandlerClass
        handler.timeout = 0.2  # this server's own class: it is made per start
        with socket.create_connection(("127.0.0.1", backend._bound_port), timeout=10) as peer:
            peer.sendall(b"POST /hook/slow HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc")
            assert peer.recv(1024) == b""  # closed without a status: nothing was accepted
        body = b'{"trickled": true}'
        headers = {**_github_headers(body), "Content-Length": str(len(body))}
        head = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
        pieces = [f"POST /hook/slow HTTP/1.1\r\n{head}\r\n".encode()]
        pieces += [body[i : i + 3] for i in range(0, len(body), 3)]
        assert send_pieces(backend._bound_port, pieces, gap=0.1) == b""
        assert backend.poll_messages("slow", "0")[0] == []
    finally:
        backend.disconnect()


def test_upload_the_sender_ended_early_is_not_an_event() -> None:
    """A signed body whose upload ended before the announced length gets 400; nothing is kept."""
    backend, _ = _start_backend(name="cut", secret=_SECRET, kind="github")
    try:
        body = b'{"v": 1}'
        headers = "".join(f"{k}: {v}\r\n" for k, v in _github_headers(body).items())
        assert half_closed_post_status(backend._bound_port, headers, body, "/hook/cut") == 400
        assert backend.poll_messages("cut", "0")[0] == []
    finally:
        backend.disconnect()


def test_clear_is_one_step_for_this_agents_edits_and_for_a_new_sign_in() -> None:
    """A clear waits for an edit of its agent, and removes config and inbox as one step.

    First the test has the backend's lock, as an edit of a route or
    the port has: the clear removes nothing meanwhile.  Then the clear
    is held where it removes the inbox (the test has that file's lock,
    as a listener that keeps an event has): the sign-in of another
    agent is not saved meanwhile, so nothing is kept for it that the
    clear would then remove.
    """
    agent = WebhookAgent()
    tools = tools_by_name(agent)
    assert json.loads(tools["authenticate_webhook"](port="0"))["ok"]
    with ThreadPoolExecutor(1) as pool:
        with agent._backend._state_lock:
            clear = pool.submit(tools["clear_webhook_auth"])
            assert not wait_until(lambda: not _config.path.exists(), timeout=1)
        clear.result(10)
        assert not _config.path.exists()

    assert json.loads(tools["authenticate_webhook"](port="0"))["ok"]
    sign_in = partial(tools_by_name(WebhookAgent())["authenticate_webhook"], port="0")
    sign_in_waits_for_a_clear_at_its_inbox(_config, tools["clear_webhook_auth"], sign_in)
    assert WebhookChannelBackend().poll_messages("", "0")[0] == []

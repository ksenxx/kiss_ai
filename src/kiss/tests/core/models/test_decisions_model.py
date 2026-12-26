# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the OpenRouter decisions backend.

A local HTTP server plays the ``/alpha/decisions`` endpoint with the exact
request/response shapes recorded from the live service on 2026-09-17, so
every branch of :mod:`kiss.core.models.decisions_model` is exercised over
a real socket.  One live test (skipped without ``OPENROUTER_API_KEY``)
confirms the wire format against OpenRouter itself.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import socket
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast

import pytest

from kiss.core import stop_signal
from kiss.core.kiss_error import KISSError
from kiss.core.models.decisions_model import (
    OPENROUTER_DECISIONS_BASE_URL,
    DecisionsModel,
    api_model_id,
    choice,
    noul,
    score,
)
from kiss.core.models.model import Attachment
from kiss.core.models.model_info import MODEL_INFO, model
from kiss.core.models.openai_compatible_model import OpenAICompatibleModel
from kiss.tests.server.pause import Pause

JEV = "openrouter/~typesafe/jev-latest"

LIVE_ANSWERS: dict[str, Any] = {
    "damaged": {"type": "noul", "noul": 0.98},
    "issue": {
        "type": "choice",
        "choice": "damage",
        "probabilities": {"damage": 1, "other": 0, "delay": 0},
        "confidence": 1,
    },
    "severity": {
        "type": "score",
        "score": 1.88,
        "legend": {"0": "minor", "1": "moderate", "2": "severe"},
        "probabilities": {"0": 0, "1": 0.12, "2": 0.88},
        "confidence": 0.82,
    },
}

QUESTIONS = {
    "damaged": noul("Was the delivered item damaged?"),
    "issue": choice("What kind of issue is this?", ["damage", "delay", "other"]),
    "severity": score("How severe is the problem?", ["minor", "moderate", "severe"]),
}

_ERROR_PAGE = "<html>" + "<p>cloud edge error</p>" * 3000  # a gateway's 69 KB error page


class _DecisionsHandler(BaseHTTPRequestHandler):
    """A ``/alpha/decisions`` endpoint whose behaviour is chosen per request.

    The ``state`` string selects the scenario so one server covers every
    response branch: ``"bad-request"`` → 400 with OpenRouter's error
    envelope, ``"unauthorized"`` → 401, ``"html-error"`` → 502 with a
    non-JSON body, ``"huge-error"`` → 502 with :data:`_ERROR_PAGE`,
    ``"weird-status"`` → 599 (no HTTP reason phrase),
    ``"redirect"`` → 307 with a ``Location`` and an answer-shaped, charged
    body, ``"empty-redirect"`` → 307 with a ``Location`` and no body,
    ``"not-json"`` → 200 with a non-JSON body, ``"no-answers"`` → 200
    without an ``answers`` object, ``"trickle"`` → 200 whose body is a
    space every 15 ms (legal JSON whitespace, each one resetting a read
    timeout) until ``trickle_release`` is set or the client hangs up
    (``trickle_ended`` is set either way), then the live answers,
    ``"usage:<json>"`` → the live answers with that JSON as ``usage``,
    anything else → the recorded live answers.  Every request body is
    appended to its server's ``requests`` for assertions, and the events
    named above are its server's too.  A connection that sends nothing
    is closed after ``timeout`` seconds.
    """

    timeout = 10

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, D102
        return

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        server = cast("_DecisionsServer", self.server)
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = json.loads(self.rfile.read(length))
        server.requests.append({"path": self.path, "body": body})
        server.auth_headers.append(self.headers.get("Authorization", ""))
        server.headers_seen.append(dict(self.headers))
        state = body.get("state")
        if state == "bad-request":
            self._send(400, {"error": {"message": "Model x does not exist", "code": 400}})
        elif state == "unauthorized":
            self._send(401, {"error": {"message": "Missing Authentication header", "code": 401}})
        elif state == "html-error":
            self._send_raw(502, b"<html>bad gateway</html>")
        elif state == "huge-error":
            self._send_raw(502, _ERROR_PAGE.encode())
        elif state == "weird-status":
            self._send_raw(599, b"upstream exploded")
        elif state == "redirect":
            charged = {"answers": LIVE_ANSWERS, "usage": {"input_tokens": 9, "cost": 1}}
            self._send_raw(307, json.dumps(charged).encode(), location="/elsewhere")
        elif state == "empty-redirect":
            self._send_raw(307, b"", location="/elsewhere")
        elif state == "not-json":
            self._send_raw(200, b"this is not json")
        elif state == "no-answers":
            self._send(200, {"model": "typesafe/jev-1.13-20260917", "usage": {}})
        elif state == "no-answers-charged":
            self._send(
                200,
                {
                    "model": "typesafe/jev-1.13-20260917",
                    "usage": {"input_tokens": 123, "output_tokens": 0, "cost": 0.0123},
                },
            )
        elif state == "trickle":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()  # no Content-Length: the body ends with the connection
            server.trickle_started.set()
            try:
                while not server.trickle_release.wait(0.015):
                    self.wfile.write(b" ")
                    self.wfile.flush()
                self.wfile.write(json.dumps({"model": "t", "answers": LIVE_ANSWERS}).encode())
            except OSError:  # the client hung up: its request was aborted
                return
            finally:
                server.trickle_ended.set()
        elif isinstance(state, str) and state.startswith("usage:"):
            usage = json.loads(state.removeprefix("usage:"))
            self._send(200, {"model": "t", "answers": LIVE_ANSWERS, "usage": usage})
        else:
            self._send(
                200,
                {
                    "model": "typesafe/jev-1.13-20260917",
                    "answers": LIVE_ANSWERS,
                    "usage": {"input_tokens": 382, "output_tokens": 69, "cost": 1.6044e-05},
                    "id": "gen-dec-test",
                    "provider": "TypeSafe",
                },
            )

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        self._send_raw(status, json.dumps(payload).encode())

    def _send_raw(self, status: int, payload: bytes, location: str = "") -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        if location:
            self.send_header("Location", location)
        self.end_headers()
        self.wfile.write(payload)


class _DecisionsServer(ThreadingHTTPServer):
    """Serves :class:`_DecisionsHandler` on a free port, with the logs and events of its own.

    ``root`` is the API root to point a model at.  Each connection runs
    on a thread of its own, tracked with its socket until the request
    is shut down, so :meth:`close` can end them all.
    """

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _DecisionsHandler)
        self.root = f"http://127.0.0.1:{self.server_port}/api"
        self.requests: list[dict[str, Any]] = []
        self.auth_headers: list[str] = []
        self.headers_seen: list[dict[str, str]] = []
        self.trickle_started = threading.Event()
        self.trickle_release = threading.Event()
        self.trickle_ended = threading.Event()
        self._open: dict[Any, threading.Thread] = {}
        self._open_lock = threading.Lock()

    def process_request(self, request: Any, client_address: Any) -> None:
        """Handle *request* on a new thread, tracked with its socket."""
        thread = threading.Thread(
            target=self.process_request_thread, args=(request, client_address), daemon=True
        )
        with self._open_lock:
            self._open[request] = thread
        thread.start()

    def shutdown_request(self, request: Any) -> None:
        """Untrack *request*, then close it (under the lock :meth:`close` holds)."""
        with self._open_lock:
            del self._open[request]
        super().shutdown_request(request)

    def close(self) -> None:
        """Stop serving, wake every handler still on a socket and check each one ended.

        Shutting the sockets down ends a handler blocked reading a
        half-sent request or writing a trickle, so none outlives the
        server, and the join is bounded.  On Windows the sockets are
        closed as well: Winsock's ``shutdown`` ends no read or write
        that is under way, closing the handle does.
        """
        self.trickle_release.set()
        self.shutdown()
        with self._open_lock:
            for sock in self._open:
                with suppress(OSError):  # the peer may have reset the connection
                    sock.shutdown(socket.SHUT_RDWR)
                    if sys.platform == "win32":
                        socket.close(sock.detach())
            handlers = list(self._open.values())
        self.server_close()
        for handler in handlers:
            handler.join(5)
        assert not any(h.is_alive() for h in handlers), "a handler outlived its server"


@contextmanager
def _decisions_server() -> Iterator[_DecisionsServer]:
    """Run a :class:`_DecisionsServer` for the block; close it at the end."""
    server = _DecisionsServer()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.close()
        thread.join(5)


def test_question_builders_produce_wire_shapes() -> None:
    """The three builders emit exactly what the endpoint accepts."""
    assert noul("Is it raining?") == {"type": "noul", "instructions": "Is it raining?"}
    assert choice("Pick", {"a": "first", "b": "second"}) == {
        "type": "choice",
        "instructions": "Pick",
        "criteria": {"a": "first", "b": "second"},
    }
    assert choice("Pick", ["a", "b"])["criteria"] == {"a": "a", "b": "b"}
    assert score("Rate", ["low", "high"]) == {
        "type": "score",
        "instructions": "Rate",
        "criteria": ["low", "high"],
    }


def test_api_model_id_strips_routing_prefix() -> None:
    """Only KISS's ``openrouter/`` prefix is removed; the ``~`` alias marker stays."""
    assert api_model_id(JEV) == "~typesafe/jev-latest"
    assert api_model_id("typesafe/jev-1.13") == "typesafe/jev-1.13"


def test_decide_round_trip_sends_documented_request() -> None:
    """decide() posts ``{model, state, questions}`` with the Bearer key and returns the body."""
    with _decisions_server() as server:
        m = DecisionsModel(
            JEV, base_url=server.root + "/", api_key="sk-test", model_config={"timeout": 5}
        )
        assert m.endpoint_url == server.root + "/alpha/decisions"
        assert m.timeout == 5.0
        response = m.decide("The package arrived crushed.", QUESTIONS)
    assert response["answers"] == LIVE_ANSWERS
    assert response["model"] == "typesafe/jev-1.13-20260917"
    [request] = server.requests
    assert request["path"] == "/api/alpha/decisions"
    assert request["body"] == {
        "model": "~typesafe/jev-latest",
        "state": "The package arrived crushed.",
        "questions": QUESTIONS,
    }
    assert server.auth_headers == ["Bearer sk-test"]
    assert m.extract_input_output_token_counts_from_response(response) == (382, 69, 0, 0)


def test_decide_sends_extra_headers_but_keeps_auth_authoritative() -> None:
    """``model_config["extra_headers"]`` (as ``custom_model_config`` builds it) rides along.

    A custom ``MY_MODELS.json`` endpoint can add headers such as
    ``X-Title``; the adapter forwards them, while its own Bearer token
    still wins over a conflicting ``Authorization`` entry.
    """
    with _decisions_server() as server:
        m = DecisionsModel(
            JEV,
            base_url=server.root,
            api_key="sk-real",
            model_config={"extra_headers": {"X-Title": "kiss-test", "Authorization": "Bearer x"}},
        )
        m.decide("x", QUESTIONS)
    [headers] = server.headers_seen
    assert headers["X-Title"] == "kiss-test"
    assert headers["Authorization"] == "Bearer sk-real"


def test_decide_accepts_structured_state() -> None:
    """``state`` may be a JSON object or array, forwarded verbatim."""
    with _decisions_server() as server:
        m = DecisionsModel(JEV, base_url=server.root, api_key="k")
        m.decide({"page": {"url": "https://x", "text": "hi"}, "elements": [1, 2]}, QUESTIONS)
    assert server.requests[0]["body"]["state"] == {
        "page": {"url": "https://x", "text": "hi"},
        "elements": [1, 2],
    }


def test_decide_rejects_bad_questions_before_any_request(refusing_port: int) -> None:
    """Empty or mistyped question sets fail locally, without touching the network."""
    m = DecisionsModel(JEV, base_url=f"http://127.0.0.1:{refusing_port}", api_key="k")
    with pytest.raises(KISSError, match="at least one question"):
        m.decide("x", {})
    with pytest.raises(KISSError, match="'q' has type 'yesno'; expected one of noul, choice"):
        m.decide("x", {"q": {"type": "yesno", "instructions": "?"}})
    with pytest.raises(KISSError, match="has type None"):
        m.decide("x", {"q": {"instructions": "?"}})


def test_decide_reports_http_errors_with_reason_phrase() -> None:
    """Non-2xx responses become KISSErrors carrying status, reason and the server message."""
    with _decisions_server() as server:
        m = DecisionsModel(JEV, base_url=server.root, api_key="k")
        with pytest.raises(KISSError) as bad:
            m.decide("bad-request", QUESTIONS)
        with pytest.raises(KISSError) as unauthorized:
            m.decide("unauthorized", QUESTIONS)
        with pytest.raises(KISSError) as html:
            m.decide("html-error", QUESTIONS)
        with pytest.raises(KISSError) as huge:
            m.decide("huge-error", QUESTIONS)
        with pytest.raises(KISSError) as weird:
            m.decide("weird-status", QUESTIONS)
    assert str(bad.value).endswith(
        "Decisions request failed (HTTP 400 Bad Request): Model x does not exist"
    )
    # "Unauthorized" is what kiss_agent._is_retryable_error keys on.
    assert "HTTP 401 Unauthorized" in str(unauthorized.value)
    assert "Missing Authentication header" in str(unauthorized.value)
    assert str(html.value).endswith(
        "Decisions request failed (HTTP 502 Bad Gateway): <html>bad gateway</html>"
    )
    # The message is the decide tool's result, so the model's context: a page is cut short.
    assert str(huge.value).endswith("(HTTP 502 Bad Gateway): " + _ERROR_PAGE[:500])
    assert str(weird.value).endswith("Decisions request failed (HTTP 599 ): upstream exploded")


def test_decide_reports_a_redirect_as_an_http_error() -> None:
    """A 3xx reply is no answer: the client follows no redirect, so nothing was decided.

    December 2026 audit: only a status of 400 and above was refused, so a
    redirect with an answer-shaped body was returned as a paid answer and
    an empty one was reported as a malformed success, its status lost.
    """
    with _decisions_server() as server:
        m = DecisionsModel(JEV, base_url=server.root, api_key="k")
        for state in ("redirect", "empty-redirect"):
            with pytest.raises(KISSError, match=r"\(HTTP 307 Temporary Redirect\)"):
                m.decide(state, QUESTIONS)
            assert m.take_partial_usage_response() is None
    assert len(server.requests) == 2, "a Location was followed"


def test_decide_rejects_malformed_success_bodies() -> None:
    """A 200 without parseable JSON or without ``answers`` is an error, not an empty result."""
    with _decisions_server() as server:
        m = DecisionsModel(JEV, base_url=server.root, api_key="k")
        with pytest.raises(KISSError, match="non-JSON body: 'this is not json'"):
            m.decide("not-json", QUESTIONS)
        with pytest.raises(KISSError, match="no 'answers' object"):
            m.decide("no-answers", QUESTIONS)


def test_decide_wraps_connection_failures(refusing_port: int) -> None:
    """An unreachable endpoint surfaces as a KISSError naming the URL.

    The timeout outlasts the refusal: Windows retries a loopback connect
    to a closed port for about 2 s before it fails, and a refusal landing
    at the deadline would read as the request exceeding its timeout.
    """
    root = f"http://127.0.0.1:{refusing_port}"
    m = DecisionsModel(JEV, base_url=root, api_key="k", model_config={"timeout": 8})
    with pytest.raises(KISSError, match=f"Decisions request to {root}/alpha/decisions failed"):
        m.decide("x", QUESTIONS)
    # So does a URL httpx cannot parse (its InvalidURL is no HTTPError).
    m = DecisionsModel(JEV, base_url="http://[::1", api_key="k")
    with pytest.raises(KISSError, match=r"to http://\[::1/alpha/decisions failed: Invalid port"):
        m.decide("x", QUESTIONS)


def _decide_on_a_thread(
    server: _DecisionsServer, model: DecisionsModel, stop: threading.Event | None
) -> tuple[threading.Thread, dict[str, Any]]:
    """Run ``model.decide("trickle", QUESTIONS)`` against *server* on a thread bound to *stop*."""
    outcome: dict[str, Any] = {}

    def call() -> None:
        stop_signal.set_thread_stop_event(stop)
        try:
            outcome["answer"] = model.decide("trickle", QUESTIONS)
        except BaseException as exc:  # noqa: BLE001 - the test asserts on it
            outcome["error"] = exc

    worker = threading.Thread(target=call, daemon=True)
    worker.start()
    assert server.trickle_started.wait(5), "the request never reached the server"
    return worker, outcome


def test_decide_honours_a_stop_while_the_endpoint_trickles_the_body() -> None:
    """A Stop pressed during the POST is honoured even though the peer never finishes.

    The read timeout bounds inactivity only: a peer that keeps sending
    legal JSON whitespace resets it for ever, so the request has to be
    watched from outside the blocking call.  The stopped request is cut,
    not abandoned: the peer sees the connection end while it is still
    trickling, so no reader, socket or buffer outlives the call.
    """
    stop = threading.Event()
    with _decisions_server() as server:
        # The deadline is far off, so only the Stop can end the request.
        m = DecisionsModel(JEV, base_url=server.root, api_key="k", model_config={"timeout": 60})
        worker, outcome = _decide_on_a_thread(server, m, stop)
        stop.set()
        worker.join(3)
        assert not worker.is_alive(), "decide() sat in the POST past the Stop"
        assert isinstance(outcome["error"], KeyboardInterrupt)
        assert server.trickle_ended.wait(2), "the stopped request kept reading"
        assert not server.trickle_release.is_set()


def test_decide_raises_a_request_building_error_as_is() -> None:
    """An error raised before any transport work (unserialisable state) is no transport failure."""
    with _decisions_server() as server:
        m = DecisionsModel(JEV, base_url=server.root, api_key="k")
        with pytest.raises(TypeError, match="not JSON serializable"):
            m.decide({"state": object()}, QUESTIONS)


def test_the_test_server_closes_promptly_on_a_half_sent_request() -> None:
    """Closing :class:`_DecisionsServer` wakes a handler still reading a request body.

    Its teardown used to join that handler without a bound, for as long
    as the peer kept the body coming; a server opened meanwhile logs only
    its own requests.
    """
    started = time.monotonic()
    with socket.socket() as half:  # the peer outlives the server, its body still unsent
        with _decisions_server() as first:
            half.connect(("127.0.0.1", first.server_port))
            half.sendall(b"POST /old HTTP/1.1\r\nContent-Length: 100\r\n\r\n{")
            with _decisions_server() as second:
                DecisionsModel(JEV, base_url=second.root, api_key="k").decide("x", QUESTIONS)
        assert time.monotonic() - started < 5, "the half-sent request held the teardown"
    assert [r["body"]["state"] for r in second.requests] == ["x"]
    assert first.requests == []


def test_decide_gives_up_on_a_trickling_endpoint_at_its_timeout() -> None:
    """``timeout`` is a whole-request deadline, not only a read-inactivity bound."""
    with _decisions_server() as server:
        root = server.root
        m = DecisionsModel(JEV, base_url=root, api_key="k", model_config={"timeout": 0.3})
        started = time.monotonic()
        worker, outcome = _decide_on_a_thread(server, m, None)
        worker.join(3)
        assert not worker.is_alive(), "decide() outlived its timeout on a trickling body"
        assert time.monotonic() - started < 3
        error = outcome["error"]
        assert isinstance(error, KISSError)
        assert f"Decisions request to {root}/alpha/decisions exceeded 0.3s" in str(error)
        assert server.trickle_ended.wait(2), "the timed-out request kept reading"
        assert not server.trickle_release.is_set()
        # The same adapter serves the next request once the endpoint answers
        # (audit C5/F1: the deadline's abort used to leave its pooled client
        # refusing every later connection; only a fresh adapter got through).
        server.trickle_release.set()
        assert m.decide("The package arrived crushed.", QUESTIONS)["answers"] == LIVE_ANSWERS
        fresh = DecisionsModel(JEV, base_url=root, api_key="k")
        assert fresh.decide("The package arrived crushed.", QUESTIONS)["answers"] == LIVE_ANSWERS
        assert [r["body"]["state"] for r in server.requests] == [
            "trickle",
            "The package arrived crushed.",
            "The package arrived crushed.",
        ]


def _looking_up(
    port: int | None, held: list[threading.Thread], frame_locals: dict[str, Any]
) -> bool:
    """A :class:`Pause` matcher for ``socket.getaddrinfo``: the lookup of a connect to *port*.

    The matching thread (the one the Pause holds) is appended to *held*.
    """
    if frame_locals.get("port") != port:
        return False
    held.append(threading.current_thread())
    return True


@pytest.mark.parametrize("stopped", [False, True], ids=["deadline", "stop"])
def test_decide_ends_while_its_endpoint_is_still_being_looked_up(stopped: bool) -> None:
    """The deadline and a Stop end a request whose endpoint's address is not known yet.

    Until the lookup returns the request has no socket for the watchdog
    to shut down: ``decide`` waited for as long as the resolver did.  The
    lookup is held at its entry, as a resolver that does not answer holds it.
    The endpoint is a bare listener, so the test reads what arrives on the
    late connection itself.
    """
    stop = threading.Event()
    with (
        socket.create_server(("127.0.0.1", 0)) as endpoint,
        ThreadPoolExecutor(
            1, initializer=stop_signal.set_thread_stop_event, initargs=(stop,)
        ) as task,  # bound to the Stop the way the runner binds a task thread
    ):
        endpoint.settimeout(5)
        port = endpoint.getsockname()[1]
        timeout = 60 if stopped else 0.3
        m = DecisionsModel(
            JEV,
            base_url=f"http://127.0.0.1:{port}/api",
            api_key="k",
            model_config={"timeout": timeout},
        )
        connector: list[threading.Thread] = []
        looking_up = functools.partial(_looking_up, port, connector)
        with Pause(socket.getaddrinfo.__code__, looking_up) as held:
            call = task.submit(m.decide, "x", QUESTIONS)
            assert held.paused.wait(10), "the request never reached its address lookup"
            if stopped:
                stop.set()
            error = call.exception(5)
        assert isinstance(error, KeyboardInterrupt if stopped else KISSError), error
        assert stopped or "exceeded 0.3s" in str(error)
        # The released lookup goes on to connect, then closes that late
        # connection with nothing written on it.
        connector[0].join(5)
        assert not connector[0].is_alive(), "the abandoned connect never ended"
        late, _address = endpoint.accept()
        with late:
            late.settimeout(5)
            assert late.recv(1) == b"", "the request was sent after it was cut"


def test_generate_answers_configured_questions(caplog: pytest.LogCaptureFixture) -> None:
    """generate() judges the conversation text with the configured questions, streaming once."""
    tokens: list[str] = []
    with _decisions_server() as server:
        m = DecisionsModel(
            JEV,
            base_url=server.root,
            api_key="k",
            model_config={"questions": QUESTIONS},
            token_callback=tokens.append,
        )
        with caplog.at_level(logging.WARNING):
            m.initialize(
                "The package arrived crushed.",
                attachments=[Attachment(data=b"\x89PNG", mime_type="image/png")],
            )
        m.add_message_to_conversation("user", "and the item inside is broken.")
        text, raw = m.generate()
    assert "dropping 1 attachment(s)" in caplog.text
    assert json.loads(text) == LIVE_ANSWERS
    assert tokens == [text]
    assert raw["usage"]["input_tokens"] == 382
    assert m.conversation[-1] == {"role": "assistant", "content": text}
    assert server.requests[0]["body"]["state"] == (
        "The package arrived crushed.\n\nand the item inside is broken."
    )


def test_generate_without_questions_explains_how_to_use_the_model(refusing_port: int) -> None:
    """A text-style generate() on a decisions model fails with guidance, not a server 400."""
    m = DecisionsModel(JEV, base_url=f"http://127.0.0.1:{refusing_port}", api_key="k")
    m.initialize("hello")
    with pytest.raises(KISSError, match=r'model_config=\{"questions": \{\.\.\.\}\}'):
        m.generate()


def test_unsupported_model_operations_raise() -> None:
    """Tool calling and embeddings are not part of the decisions protocol."""
    m = DecisionsModel(JEV, api_key="k")
    assert m.endpoint_url == OPENROUTER_DECISIONS_BASE_URL + "/alpha/decisions"
    m.initialize("x")
    with pytest.raises(KISSError, match="cannot call tools"):
        m.generate_and_process_with_tools({"f": len})
    with pytest.raises(KISSError, match="cannot embed"):
        m.get_embedding("x")


def test_token_counts_default_to_zero_for_odd_responses() -> None:
    """Missing or malformed usage yields zeros rather than an exception."""
    m = DecisionsModel(JEV, api_key="k")
    assert m.extract_input_output_token_counts_from_response(None) == (0, 0, 0, 0)
    assert m.extract_input_output_token_counts_from_response({"usage": "n/a"}) == (0, 0, 0, 0)
    assert m.extract_input_output_token_counts_from_response({"usage": {"input_tokens": 7}}) == (
        7,
        0,
        0,
        0,
    )
    assert m.extract_cost_from_response(None) is None


_FEE = 2e-06  # what OpenRouter charges for a BYOK request: its own fee
_UPSTREAM = 4e-05  # what the provider bills the user's own key for that request
_NO_AMOUNTS = (-1, float("nan"), float("inf"), True, "4e-05", None, 10**400)


def _byok(upstream: Any, cost: Any = _FEE) -> dict[str, Any]:
    """The ``usage`` of a BYOK reply: OpenRouter's fee *cost*, the provider's bill *upstream*."""
    return {"cost": cost, "is_byok": True, "cost_details": {"upstream_inference_cost": upstream}}


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        # BYOK: ``cost`` is OpenRouter's fee only; the provider's bill comes on top of it.
        (_byok(_UPSTREAM), _FEE + _UPSTREAM),
        (_byok(_UPSTREAM, cost=0), _UPSTREAM),
        ({"cost": _FEE, "is_byok": True}, _FEE),
        ({"cost": _FEE, "is_byok": True, "cost_details": None}, _FEE),
        *((_byok(no_amount), _FEE) for no_amount in _NO_AMOUNTS),
        (_byok(1e308, cost=1e308), None),  # two amounts whose sum is none
        # Not BYOK: the provider's bill is inside ``cost``; the live replies of 2026-12-02
        # repeat it as ``upstream_inference_cost``, so adding it would bill the call twice.
        ({**_byok(1.1634e-05, cost=1.1634e-05), "is_byok": False}, 1.1634e-05),
        ({"cost": _FEE, "cost_details": {"upstream_inference_cost": _UPSTREAM}}, _FEE),
        ({**_byok(_UPSTREAM), "is_byok": 1}, _FEE),
        ({"cost": 0}, 0.0),  # a reported zero is a report
        # A cost that is no amount is no report: the caller prices the tokens from the catalog.
        *(({"cost": no_amount}, None) for no_amount in _NO_AMOUNTS),
        (_byok(_UPSTREAM, cost=-1), None),
        ({"is_byok": True, "cost_details": {"upstream_inference_cost": _UPSTREAM}}, None),
        ({"input_tokens": 7}, None),
        ("n/a", None),
    ],
)
def test_reported_cost_is_the_whole_charge_as_the_chat_adapter_reads_it(
    usage: Any, expected: float | None
) -> None:
    """``usage.cost``, plus the provider's own bill on a BYOK request; ``None`` when no amount.

    December 2026 audit: the reader returned ``usage.cost`` as it came, so a
    call on the user's own provider key was recorded at OpenRouter's fee alone,
    a negative cost refunded the run and ``NaN`` switched its budget cap off.
    Each usage crosses a real socket, and the chat adapter reads it the same.
    """
    with _decisions_server() as server:
        m = DecisionsModel(JEV, base_url=server.root, api_key="k")
        response = m.decide("usage:" + json.dumps(usage), QUESTIONS)
    cost = m.extract_cost_from_response(response)
    if expected is None:
        assert cost is None
    else:
        assert isinstance(cost, float) and cost == pytest.approx(expected, rel=1e-12)
    chat = OpenAICompatibleModel(
        "openrouter/openai/gpt-4o", base_url="http://127.0.0.1:9", api_key="k"
    )
    assert cost == chat.extract_cost_from_response(response)


def test_catalog_flags_jev_as_decisions_only() -> None:
    """All Jev catalog entries are decisions models and nothing else."""
    # openrouter.ai/api/v1/models?output_modalities=decisions, 2026-12-18:
    # ``~typesafe/jev-latest`` points at jev-1.16, listed at half the price
    # of jev-1.13 and jev-1.14.
    prices = {
        JEV: 0.021,
        "openrouter/typesafe/jev-1.16": 0.021,
        "openrouter/typesafe/jev-1.13": 0.042,
        "openrouter/typesafe/jev-1.14": 0.042,
    }
    for name, price in prices.items():
        info = MODEL_INFO[name]
        assert info.is_decisions_supported is True
        assert (info.is_generation_supported, info.is_function_calling_supported) == (False, False)
        assert info.is_embedding_supported is False
        assert (info.context_length, info.input_price_per_1M, info.output_price_per_1M) == (
            262144,
            price,
            0.0,
        )
    assert MODEL_INFO["openrouter/openai/gpt-4o"].is_decisions_supported is False


def test_factory_routes_dec_models_and_honours_overrides() -> None:
    """model() builds a DecisionsModel for a ``dec`` entry; base_url/api_key are consumed."""
    with _decisions_server() as server:
        m = model(
            JEV,
            model_config={
                "base_url": server.root,
                "api_key": "sk-override",
                "questions": QUESTIONS,
                "timeout": 7,
            },
        )
        assert isinstance(m, DecisionsModel)
        assert m.endpoint_url == server.root + "/alpha/decisions"
        assert m.model_config == {"questions": QUESTIONS, "timeout": 7}
        assert m.timeout == 7.0
        m.initialize("The package arrived crushed.")
        text, _raw = m.generate()
    assert json.loads(text) == LIVE_ANSWERS
    assert server.auth_headers == ["Bearer sk-override"]


def test_factory_defaults_to_openrouter_endpoint_and_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without overrides the factory targets OpenRouter with the configured OPENROUTER_API_KEY."""
    from kiss.core import config as config_module

    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "OPENROUTER_API_KEY", "sk-from-config")
    m = model(JEV)
    assert isinstance(m, DecisionsModel)
    assert m.endpoint_url == "https://openrouter.ai/api/alpha/decisions"
    assert m.api_key == "sk-from-config"
    assert m.model_config == {}
    text_model = model("openrouter/openai/gpt-4o")
    assert not isinstance(text_model, DecisionsModel)


@pytest.mark.live_api
@pytest.mark.skipif(not os.environ.get("OPENROUTER_API_KEY"), reason="OPENROUTER_API_KEY not set")
def test_live_jev_answers_all_three_question_types() -> None:
    """Round-trip against OpenRouter: live answer shapes match what the local server replays."""
    m = model(JEV)
    assert isinstance(m, DecisionsModel)
    response = m.decide("The package arrived crushed and the item inside is broken.", QUESTIONS)
    answers = response["answers"]
    assert answers["damaged"]["type"] == "noul"
    assert 0.5 <= answers["damaged"]["noul"] <= 1.0
    assert answers["issue"]["choice"] == "damage"
    assert set(answers["issue"]["probabilities"]) == {"damage", "delay", "other"}
    assert answers["severity"]["legend"] == {"0": "minor", "1": "moderate", "2": "severe"}
    assert 0.0 <= answers["severity"]["score"] <= 2.0
    in_tokens, out_tokens, _cr, _cw = m.extract_input_output_token_counts_from_response(response)
    assert in_tokens > 0 and out_tokens >= 0


def test_charged_response_without_answers_is_still_billable() -> None:
    """A 2xx body the provider charged for but that lacks ``answers`` keeps its usage.

    October 2026 audit: ``decide`` raised and dropped the dict, so a retry
    paid for the first call twice without ever accounting for it.
    """
    with _decisions_server() as server:
        m = DecisionsModel(JEV, base_url=server.root, api_key="k")
        with pytest.raises(KISSError, match="no 'answers' object"):
            m.decide("no-answers-charged", QUESTIONS)
        partial = m.take_partial_usage_response()
        assert m.extract_cost_from_response(partial) == pytest.approx(0.0123)
        assert m.extract_input_output_token_counts_from_response(partial) == (123, 0, 0, 0)
        assert m.take_partial_usage_response() is None
        # An uncharged malformed body leaves nothing to bill.
        with pytest.raises(KISSError, match="no 'answers' object"):
            m.decide("no-answers", QUESTIONS)
        assert m.take_partial_usage_response() is None


def test_generate_keeps_usage_when_the_token_callback_stops_the_run() -> None:
    """A Stop raised by the token callback after the answer arrived keeps the spend."""

    def _stop(_token: str) -> None:
        raise KeyboardInterrupt

    with _decisions_server() as server:
        m = DecisionsModel(
            JEV,
            base_url=server.root,
            api_key="k",
            model_config={"questions": QUESTIONS},
            token_callback=_stop,
        )
        m.initialize("The package arrived crushed.")
        with pytest.raises(KeyboardInterrupt):
            m.generate()
        partial = m.take_partial_usage_response()
        assert m.extract_cost_from_response(partial) == pytest.approx(1.6044e-05)
        # A completed generation leaves nothing behind to double count.
        m.token_callback = None
        m.generate()
        assert m.take_partial_usage_response() is None


def test_kiss_agent_bills_a_charged_decisions_failure() -> None:
    """End to end: the agent's budget includes the charged call that raised."""
    from kiss.core.kiss_agent import KISSAgent

    with _decisions_server() as server:
        agent = KISSAgent("decisions-charged-failure")
        with pytest.raises(KISSError, match="no 'answers' object"):
            agent.run(
                model_name=JEV,
                prompt_template="no-answers-charged",
                is_agentic=False,
                model_config={"base_url": server.root, "api_key": "k", "questions": QUESTIONS},
                print_prompts=False,
                verbose=False,
            )
    assert agent.budget_used == pytest.approx(0.0123)
    assert agent.total_tokens_used == 123

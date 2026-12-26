# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: first-step model errors must produce a visible result event.

Root cause: when a model fails on the very first call (e.g. codex CLI error,
auth failure), ``RelentlessAgent.perform_task`` returned an error YAML string
without ever calling ``printer.print(type="result")``.  In the daemon's task
runner, this meant no result event was broadcast, so the user saw nothing in
the chat page.

Fix: ``RelentlessAgent.perform_task`` now calls ``printer.print(error_result,
type="result", ...)`` before returning early on first-step errors.

The run is held offline (:class:`OfflineFastModel`): with provider
credentials present, the non-retryable 401 switches the agent to the
model's OpenRouter twin, which answers for real and the run succeeds.
"""

from __future__ import annotations

import contextlib
import json
import re
import socket
import threading
import time
from functools import partial
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

import pytest
import yaml

from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.tests.agents.sorcar.test_finish_summary_html_e2e import (
    DrainedHandler,
    DrainedStandInHandler,
    DrainedStandInServer,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    CapturePrinter,
    OfflineFastModel,
)

# A marker of the server's error message, so the test can tell that the
# summary reports this endpoint's 401 and not some other failure.
_MARKER = "kiss-first-step-401-marker"


def _auth_error_response() -> dict[str, Any]:
    """OpenAI-compatible 401 error response."""
    return {
        "error": {
            "message": f"Incorrect API key provided: sk-test ({_MARKER}).",
            "type": "invalid_request_error",
            "param": None,
            "code": "invalid_api_key",
        }
    }


def _record(served: list[dict[str, Any]], request: dict[str, Any]) -> dict[str, Any]:
    """Responder of :class:`_AuthErrorServer`: note *request* in *served*."""
    served.append(request)
    return _auth_error_response()


class _AuthErrorHandler(DrainedHandler):
    """Returns 401 for all requests to trigger a non-retryable error."""

    def do_POST(self) -> None:  # noqa: N802
        """Answer every chat-completions request with a 401."""
        content_length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(content_length) if content_length else b"{}"
        body = json.dumps(self.server.responder(json.loads(raw))).encode()  # type: ignore[attr-defined]
        self.send_response(401)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Silence the default stderr access log."""


class _AuthErrorServer(DrainedStandInServer):
    """The stand-in model server, answering 401 to every request."""

    handler_class = _AuthErrorHandler


class _NotesBodyRead(BaseHTTPRequestHandler):
    """Sets its server's ``reading`` event once the request line and headers are in."""

    def parse_request(self) -> bool:
        """Parse the request head; the body is read next."""
        parsed = super().parse_request()
        self.server.reading.set()  # type: ignore[attr-defined]
        return parsed


class _SlowAuthErrorHandler(_NotesBodyRead, _AuthErrorHandler):
    """The 401 handler, noting when it starts reading a body."""


class _SlowStandInHandler(_NotesBodyRead, DrainedStandInHandler):
    """The stand-in's handler, noting when it starts reading a body."""


class _SlowAuthErrorServer(_AuthErrorServer):
    """The 401 server, with a ``reading`` event its test sets up."""

    handler_class = _SlowAuthErrorHandler


class _SlowStandInServer(DrainedStandInServer):
    """The stand-in model server, with a ``reading`` event its test sets up."""

    handler_class = _SlowStandInHandler


def _noop() -> str:
    """A no-op tool."""
    return "ok"


class TestFirstStepErrorResult:
    """First-step model errors must print a result event via the printer."""

    def test_perform_task_prints_result_on_first_step_error(self, tmp_path: Path) -> None:
        """When a model fails on step 1, the printer must receive a result event
        so that the chat page (or any UI) can display the error."""
        served: list[dict[str, Any]] = []
        server = _AuthErrorServer(partial(_record, served))
        printer = CapturePrinter()
        try:
            agent = RelentlessAgent("auth-error-test")
            agent._reset(
                model_name=STANDIN_MODEL,
                max_sub_sessions=5,
                max_steps=5,
                max_budget=10.0,
                work_dir=str(tmp_path),
                docker_image=None,
                printer=printer,
                model_config=server.model_config,
            )
            agent.system_prompt = "You are a helpful assistant."
            agent.task_description = "Say hello"
            with OfflineFastModel():
                result = agent.perform_task([_noop])
        finally:
            server.stop()
        assert not server._thread.is_alive()

        assert served, "the 401 endpoint was never called"
        parsed = yaml.safe_load(result)
        assert isinstance(parsed, dict)
        assert parsed["success"] is False
        assert parsed.get("is_continue", False) is False

        result_events = printer.events_of_type("result")
        assert result_events, (
            "Expected at least one result event from the printer, "
            "but none were printed. This means the chat page would show nothing."
        )
        event = result_events[0]
        assert event["success"] is False
        summary = str(event.get("summary") or "")
        assert summary, "Result event must contain a non-empty summary/error message"
        assert re.match(r"^(<p>)?\w+(Error|Exception|Warning)?: ", summary), (
            "First-step error summary must be prefixed with the exception "
            f"type name (e.g. 'KISSError: ...'), got: {summary!r}"
        )
        assert "Error code: 401" in summary and _MARKER in summary, summary
        assert len(served) == 1  # non-retryable: no second request

    @pytest.mark.parametrize("server_class", [_SlowAuthErrorServer, _SlowStandInServer])
    def test_a_request_cut_short_ends_with_the_server(
        self, server_class: type[DrainedStandInServer],
    ) -> None:
        """A handler reading the rest of a request body ends before ``stop`` returns.

        Its socket deadline bounded only each wait for a byte, so a client
        that trickled the body held ``stop`` for as long as it liked, and the
        body completed after ``stop`` still reached the responder.
        """
        served: list[dict[str, Any]] = []
        server = server_class(partial(_record, served))
        reading = threading.Event()
        server._server.reading = reading  # type: ignore[attr-defined]
        try:
            address = ("127.0.0.1", server._server.server_port)
            with socket.create_connection(address, timeout=30) as client:
                client.sendall(b"POST /v1/chat/completions HTTP/1.0\r\nContent-Length: 2\r\n\r\n{")
                assert reading.wait(30), "no handler took the request"
                started = time.monotonic()
                server.stop()
                assert time.monotonic() - started < 10
                try:
                    tail = client.recv(1024)
                except ConnectionResetError:
                    tail = b""
                assert tail == b"", "the cut request was answered"
                with contextlib.suppress(OSError):
                    client.sendall(b"}")
        finally:
            server.stop()
        assert not server._thread.is_alive()
        assert served == []

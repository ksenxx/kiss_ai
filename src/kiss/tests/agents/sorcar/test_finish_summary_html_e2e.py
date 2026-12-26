# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: RelentlessAgent emits HTML summaries over the wire.

The pure conversion contract (``finish``/``ensure_html``, escaped-HTML
unescaping, CLI Result panel rendering) is covered by
``kiss.tests.core.test_finish_summary_html_e2e``; this file drives a real
:class:`RelentlessAgent` against the local OpenAI-compatible stand-in
server and checks the summary contract end to end:

* the tool schema advertised to the LLM names ``summary_in_html``;
* an entity-escaped summary from the LLM reaches the result as real HTML;
* multi-session merges use HTML ``<h3>`` session markers instead of
  Markdown ``###`` headings;
* the system prompt instructs ``summary_in_html=``.
"""

from __future__ import annotations

import contextlib
import socket
import sys
import threading
from collections.abc import Callable
from functools import partial
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

import yaml

from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.core.printer import Printer
from kiss.tests.core.test_finish_summary_html_e2e import (
    ESCAPED_SUMMARY,
    UNESCAPED_SUMMARY,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    CapturePrinter,
    StandInModelServer,
    _StandInHandler,
    tool_call_response,
)


class DrainedHandler(BaseHTTPRequestHandler):
    """A request handler whose connection :class:`DrainedStandInServer` can cut off."""

    def setup(self) -> None:
        """Hand the connection to the server's drain, then set up the streams."""
        self.server.drain.track(self.request)  # type: ignore[attr-defined]
        super().setup()

    def finish(self) -> None:
        """Flush the streams and take the connection off the server's drain."""
        try:
            super().finish()
        finally:
            self.server.drain.untrack(self.request)  # type: ignore[attr-defined]


class DrainedStandInHandler(DrainedHandler, _StandInHandler):
    """The stand-in's request handler, cut off by ``stop``."""


class DrainedStandInServer(StandInModelServer):
    """The stand-in model server whose ``stop`` returns only once every request handler has.

    ``stop`` shuts down the connection of every handler (``handler_class`` must derive
    from :class:`DrainedHandler`), so a handler blocked reading the rest of a request or
    writing to a client that does not read returns at once, and a connection accepted
    later is shut down as its handler starts.  No responder call starts after ``stop``
    began: a request cut short is dropped, never answered.
    """

    handler_class: type[BaseHTTPRequestHandler] = DrainedStandInHandler

    def __init__(self, responder: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        """Start the server on a free loopback port (see :class:`StandInModelServer`)."""
        self._lock = threading.Lock()
        self._stopping = False
        self._connections: set[socket.socket] = set()
        super().__init__(responder)
        # Set before any client knows the port: ``server_close`` (in ``stop``) joins the
        # handler threads that are not daemons.
        self._server.daemon_threads = False
        self._server.drain = self  # type: ignore[attr-defined]
        self._server.responder = partial(self._dispatch, responder)  # type: ignore[attr-defined]

    def track(self, connection: socket.socket) -> None:
        """Note a handler's *connection*; shut it down at once when ``stop`` has begun."""
        with self._lock:
            if not self._stopping:
                self._connections.add(connection)
                return
        with contextlib.suppress(OSError):  # the client may be gone already
            connection.shutdown(socket.SHUT_RDWR)

    def untrack(self, connection: socket.socket) -> None:
        """Forget the *connection* of a handler that has finished."""
        with self._lock:
            self._connections.discard(connection)

    def _dispatch(
        self, responder: Callable[[dict[str, Any]], dict[str, Any]], request: dict[str, Any],
    ) -> dict[str, Any]:
        """Answer *request* with *responder*, unless ``stop`` cut its connection short."""
        with self._lock:
            if self._stopping:
                raise ConnectionAbortedError("the stand-in server is stopping")
        return responder(request)

    def stop(self) -> None:
        """Cut off every handler's connection, then shut the server down and join it."""
        with self._lock:
            self._stopping = True
            connections = list(self._connections)
        for connection in connections:
            # Wakes the handler's blocked read or write; the handler closes the socket.
            # Windows closes it here as well: Winsock's ``shutdown`` ends no read or
            # write that is under way, closing the handle does.
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
                if sys.platform == "win32":
                    socket.close(connection.detach())
        super().stop()


def _finish(success: bool, summary: str, is_continue: bool = False) -> dict[str, Any]:
    """A completion whose one tool call is ``finish`` with these arguments."""
    return tool_call_response(
        "finish",
        {"success": success, "is_continue": is_continue, "summary_in_html": summary},
    )


class _Script:
    """Answer the stand-in server's requests with *responses* in order.

    The last response repeats once the list is used up; every decoded
    request body is kept in ``requests``.
    """

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = responses
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        """Record *request* and return the next scripted completion."""
        with self._lock:
            self.requests.append(request)
            return self._responses[min(len(self.requests), len(self._responses)) - 1]


def _run_agent(
    responses: list[dict[str, Any]], work_dir: Path, printer: Printer | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Run a RelentlessAgent against *responses*; return its result and the requests."""
    script = _Script(responses)
    server = DrainedStandInServer(script)
    try:
        result = RelentlessAgent("HtmlSummaryTest").run(
            model_name=STANDIN_MODEL,
            prompt_template="Do the work.",
            max_steps=5,
            max_budget=1.0,
            max_sub_sessions=5,
            work_dir=str(work_dir),
            verbose=False,
            printer=printer,
            model_config=server.model_config,
        )
    finally:
        server.stop()
    return result, script.requests


def _last_result_summary(printer: CapturePrinter) -> str:
    """The ``summary`` of the last ``result`` event *printer* broadcast."""
    return str(printer.events_of_type("result")[-1]["summary"])


class TestEndToEndAgentSummaryIsHtml:
    """A real agent run over the wire must produce an HTML summary."""

    def test_markdown_summary_from_llm_is_html_in_result(self, tmp_path: Path) -> None:
        printer = CapturePrinter()
        result, _ = _run_agent(
            [_finish(True, "# Fixed\n\n- changed `a.py`")], tmp_path, printer,
        )
        parsed = yaml.safe_load(result)
        assert parsed["success"] is True
        assert "<h1>" in parsed["summary"]
        assert "<li>" in parsed["summary"]
        assert "<h1>" in _last_result_summary(printer)

    def test_multi_session_merge_uses_html_h3_markers(self, tmp_path: Path) -> None:
        responses = [
            _finish(False, "<p>did A</p>", is_continue=True),
            _finish(True, "<p>finished B</p>"),
        ]
        result, _ = _run_agent(responses, tmp_path, CapturePrinter())
        summary = yaml.safe_load(result)["summary"]
        assert "<h3>Previous Session 1</h3>" in summary
        assert "<h3>Final Session</h3>" in summary
        assert "### Previous Session" not in summary
        assert "### Final Session" not in summary
        assert "\n\n---\n\n" in summary

    def test_system_prompt_instructs_summary_in_html(self, tmp_path: Path) -> None:
        _, requests = _run_agent([_finish(True, "<p>ok</p>")], tmp_path)
        messages = requests[0].get("messages", [])
        system_texts = [
            str(m.get("content", "")) for m in messages if m.get("role") == "system"
        ]
        joined = "\n".join(system_texts)
        assert "summary_in_html=" in joined
        assert 'summary="' not in joined


class TestFinishToolSchemaOverTheWire:
    """The finish tool schema advertised to the LLM uses the new name."""

    def test_tool_schema_advertises_summary_in_html(self, tmp_path: Path) -> None:
        """The stand-in server's request body must show the renamed parameter."""
        _, requests = _run_agent([_finish(True, "<p>ok</p>")], tmp_path)
        assert requests, "no LLM request captured"
        tools = requests[0].get("tools", [])
        finish_tools = [
            t
            for t in tools
            if t.get("function", {}).get("name") == "finish"
        ]
        assert finish_tools, "finish tool not advertised"
        props = finish_tools[0]["function"]["parameters"]["properties"]
        assert "summary_in_html" in props
        assert "summary" not in props


class TestEscapedHtmlSummaryEndToEnd:
    """An escaped summary from the LLM must reach the result as real HTML."""

    def test_end_to_end_agent_escaped_summary_is_html_in_result(self, tmp_path: Path) -> None:
        """A real agent run over the wire: the LLM calls finish with an
        entity-escaped summary; the emitted result must hold real HTML."""
        printer = CapturePrinter()
        result, _ = _run_agent([_finish(True, ESCAPED_SUMMARY)], tmp_path, printer)
        parsed = yaml.safe_load(result)
        assert parsed["success"] is True
        assert parsed["summary"] == UNESCAPED_SUMMARY
        event_summary = _last_result_summary(printer)
        assert event_summary == UNESCAPED_SUMMARY
        assert "&lt;h3&gt;" not in event_summary

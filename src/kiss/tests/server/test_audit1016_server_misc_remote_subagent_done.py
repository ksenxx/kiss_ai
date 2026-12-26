# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A remote sub-agent's own fan-out is announced before any surface resumed its tab.

Every chat page answers a relayed ``new_tab`` by opening the sub-agent
tab ``{parent}__sub_{task_id}`` and sending ``resumeSession`` for it,
which is what used to join that tab id to the remote stream.  A
sub-agent that fanned out at once (a reviewer, a nested
``run_parallel``) names that derived id as the ``parent_tab_id`` of
its children's ``new_tab`` (``subagent_parent_tab_id_of``), and
:meth:`RemoteTab._relay_frame` dropped those frames while the id was
not joined yet, so no surface opened the nested tabs (a local run
broadcasts every ``new_tab`` to every client).  The same held for a
``subagentDone`` addressed to a derived id.

The reproduction is a surface that gets the ``new_tab`` of the first
sub-agent and never resumes it (the slowest possible client): the
nested sub-agent's ``new_tab`` must still arrive, under that derived
parent id, and so must each sub-agent's ``subagentDone`` for the
derived tab the surface opened.  ``_notify_subagent_done`` used to
address only the registered viewers plus the synthetic ``api-…`` tab,
so such a surface was never told that the sub-agent was over: the tab
stayed open there and closed everywhere else.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import socket
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from kiss.agents.sorcar import machines as mach
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import find_free_port
from kiss.tests.local_ws import _generate_self_signed_cert, open_local_connection
from kiss.tests.remote_daemon import start_remote_daemon


class _NestedFanOutModel(BaseHTTPRequestHandler):
    """An OpenAI-compatible endpoint: the first two calls fan out, the rest finish.

    Call 1 (the task) and call 2 (its sub-agent) each answer with a
    ``run_parallel`` of one sub-task; every later call is a ``finish``.
    """

    calls = 0
    timeout = 10  # a client stalled mid-request cannot hold the one serving thread

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
        _NestedFanOutModel.calls += 1
        if _NestedFanOutModel.calls <= 2:
            # The child's task asks for a sub-agent too, so its own
            # same-family fan-out (the grandchild) is allowed.
            function = {
                "name": "run_parallel",
                "arguments": json.dumps(
                    {"tasks": json.dumps(["Say hi from below via a sub-agent"])}),
            }
        else:
            function = {
                "name": "finish",
                "arguments": json.dumps({"success": True, "summary_in_html": "<p>hi</p>"}),
            }
        call = {"index": 0, "id": f"call-{_NestedFanOutModel.calls}", "type": "function",
                "function": function}
        base = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": "gpt-4o-mini"}
        chunks = [
            {**base, "choices": [{
                "index": 0, "delta": {"role": "assistant", "tool_calls": [call]},
                "finish_reason": None,
            }]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            {**base, "choices": [], "usage": {
                "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
            }},
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class _ModelServer(HTTPServer):
    """The fake model's server, whose :meth:`stop` ends a request in flight instead of waiting.

    ``shutdown`` alone waits for the request being served, and a client
    that trickles its request in keeps it for as long as it likes.
    """

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _NestedFanOutModel)
        # A connection ``select`` announced and gone by the accept cannot
        # block the serving loop, and ``shutdown``, which waits for it.
        self.socket.settimeout(0.5)
        self._lock = threading.Lock()
        self._request: socket.socket | None = None
        self._stopping = False

    def process_request(self, request: Any, client_address: Any) -> None:
        """Serve *request*, shut down at once when :meth:`stop` came first."""
        with self._lock:
            self._request = request
            if self._stopping:
                with contextlib.suppress(OSError):
                    request.shutdown(socket.SHUT_RDWR)
        super().process_request(request, client_address)

    def shutdown_request(self, request: Any) -> None:
        """Close *request*, never while :meth:`stop` shuts it down (its descriptor is reused)."""
        with self._lock:
            self._request = None
        super().shutdown_request(request)

    def stop(self) -> None:
        """End the request being served, if any, and stop serving."""
        with self._lock:
            self._stopping = True
            if self._request is not None:
                with contextlib.suppress(OSError):
                    self._request.shutdown(socket.SHUT_RDWR)
                if os.name == "nt":
                    # Windows wakes a blocked read only when the socket is
                    # closed, and ``close()`` waits for the handler's ``rfile``.
                    with contextlib.suppress(OSError):  # detached by an earlier stop
                        socket.close(self._request.detach())
        self.shutdown()


def test_model_server_stop_does_not_wait_for_a_stalled_request() -> None:
    server = _ModelServer()
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    try:
        with socket.create_connection(("127.0.0.1", server.server_port), timeout=10) as client:
            client.sendall(b"POST /v1/chat HTTP/1.1\r\nHost: x")  # and nothing more
            deadline = time.monotonic() + 10
            while server._request is None and time.monotonic() < deadline:
                time.sleep(0.02)
            assert server._request is not None, "the request was never accepted"
            started = time.monotonic()
            server.stop()
            assert time.monotonic() - started < 5.0
    finally:
        server.stop()
        server.server_close()
        serving.join(10)
    assert not serving.is_alive()


class TestRemoteNestedSubagentRelay(IsolatedAsyncioTestCase):
    """One local daemon, one remote daemon whose fake model fans out twice."""

    async def asyncSetUp(self) -> None:
        # Cleanups, each registered as its resource starts, not asyncTearDown:
        # unittest skips the tear-down when the set-up fails, and the model
        # server such a set-up left serving kept pytest from exiting.
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        mach.save_machines([])
        self.addCleanup(mach.save_machines, [])
        _NestedFanOutModel.calls = 0
        self.model_server = _ModelServer()
        self.addCleanup(self.model_server.server_close)
        threading.Thread(target=self.model_server.serve_forever, daemon=True).start()
        self.addCleanup(self.model_server.stop)
        endpoint = f"http://127.0.0.1:{self.model_server.server_port}/v1"
        self.remote = await asyncio.to_thread(
            start_remote_daemon, Path(self.tmpdir) / "remote-home", password="pw-remote",
            config={"custom_endpoint": endpoint, "custom_api_key": "k", "max_budget": 100},
        )
        self.addCleanup(self.remote.stop)
        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=find_free_port(), certfile=str(certfile),
            keyfile=str(keyfile), url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        # Registered before the start: one that fails part-way is stopped too.
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self.reader, self.writer = await open_local_connection(self.server)
        self.addCleanup(self.writer.close)
        await self._send({
            "type": "machineAction", "action": "add", "name": "box",
            "address": self.remote.url, "machinePassword": "pw-remote",
        })
        # Registry pushes are ``machines`` frames too: the answer names the action.
        added = await self._until("machines", action="add")
        self.assertEqual(added["error"], "")
        self.assertIn("box", [m["name"] for m in added["machines"]])

    async def _send(self, cmd: dict[str, Any]) -> None:
        self.writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await self.writer.drain()

    async def _next(self) -> dict[str, Any]:
        line = await self.reader.readline()
        assert line, "local connection closed"
        msg: dict[str, Any] = json.loads(line.decode("utf-8"))
        return msg

    async def _until(self, reply_type: str, **fields: Any) -> dict[str, Any]:
        """The first *reply_type* message carrying *fields*, within 90 s in all."""
        try:
            async with asyncio.timeout(90.0):
                while True:
                    msg = await self._next()
                    if msg.get("type") == reply_type and fields.items() <= msg.items():
                        return msg
        except TimeoutError:
            raise AssertionError(f"no {reply_type} reply with {fields}") from None

    async def test_nested_new_tab_is_relayed_before_any_resume(self) -> None:
        tab = "tab-parent"
        await self._send({
            "type": "submit", "prompt": "Fan out to a sub-agent", "tabId": tab,
            "machine": "box", "model": "gpt-4o-mini", "workDir": self.tmpdir,
        })
        announced: list[tuple[str, str]] = []  # (parent_tab_id, task_id)
        done: list[str] = []  # tab ids named by relayed ``subagentDone`` frames
        try:
            async with asyncio.timeout(240.0):
                while True:
                    msg = await self._next()
                    if msg.get("type") == "new_tab":
                        announced.append((str(msg["parent_tab_id"]), str(msg["task_id"])))
                    elif msg.get("type") == "subagentDone":
                        done.append(str(msg["tab_id"]))
                    elif (msg.get("type") == "status" and msg.get("tabId") == tab
                          and not msg["running"]):
                        break
        except TimeoutError:
            raise AssertionError(f"the parent never went idle; announced {announced}") from None
        self.assertEqual(len(announced), 2, f"both sub-agents announced: {announced}")
        (first_parent, first_task), (nested_parent, nested_task) = announced
        self.assertEqual(first_parent, tab)
        self.assertEqual(
            nested_parent, f"{tab}__sub_{first_task}",
            "the nested sub-agent is announced under the tab every surface opens",
        )
        # This surface never resumed either sub-agent, so it is not a
        # registered viewer of their streams; the completion must still
        # name the derived tab it opened on each ``new_tab``, or the
        # finished tabs would stay open here while a surface that did
        # resume closed them on its ``subagentDone``.
        for parent, task_id in ((first_parent, first_task), (nested_parent, nested_task)):
            self.assertIn(
                f"{parent}__sub_{task_id}", done,
                f"no subagentDone for the tab opened on new_tab; got {done}",
            )

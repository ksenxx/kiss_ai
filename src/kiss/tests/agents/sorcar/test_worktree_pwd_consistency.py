# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: PWD reported by the agent must be the real working dir.

In worktree mode the agent's real ``cwd`` is
``<repo>/.kiss-worktrees/<slug>/...``.  The system prompt must report
that exact path so that asking ``what is your PWD?`` gives the truthful
answer, matching what ``pwd`` / ``os.getcwd()`` actually return.
"""

from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import unittest
from functools import partial
from pathlib import Path

from kiss.agents.sorcar.relentless_agent import (
    IMPORTANT_INSTRUCTIONS,
    WORK_DIR_LINE,
    RelentlessAgent,
)
from kiss.agents.third_party_agents._backend_utils import announced_length, read_body
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    recording_server,
)
from kiss.tests.conftest import wait_for


def _make_finish_response() -> dict:
    """Build a fake OpenAI tool-call response invoking ``finish``."""
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "finish",
                                "arguments": json.dumps(
                                    {
                                        "success": True,
                                        "is_continue": False,
                                        "summary_in_html": "done",
                                    }
                                ),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 10,
            "total_tokens": 20,
        },
    }


class _FinishHandler(RecordingHandler):
    """Fake OpenAI-compatible endpoint: records each request's JSON and answers ``finish``.

    Served by the suite's ``recording_server``, whose shutdown ends what an
    open connection still reads: a request whose body was still arriving is
    answered 503 (``read_body``) instead of holding its handler thread.
    """

    def do_POST(self) -> None:  # noqa: N802
        """Record the request body and answer with the ``finish`` tool call."""
        body = read_body(self, announced_length(self) or 0)
        if body is None:  # the sender closed before the body was whole
            return
        self.record_request(json.loads(body))
        self._json(200, _make_finish_response())


def _system_prompt(server: RecordingServer) -> str:
    """Return the system prompt of the last request *server* recorded with one."""
    for request in reversed(server.requests):
        for message in request["body"].get("messages", []):
            if message.get("role") == "system":
                return str(message.get("content", ""))
    return ""


def _serves_one_connection(server: RecordingServer) -> bool:
    """Return whether a handler thread of *server* holds exactly one connection."""
    return len(server._connections) == 1


class TestCaptureServerShutdown(unittest.TestCase):
    """The capture server leaves no handler behind when it stops."""

    def test_handler_waiting_for_the_rest_of_a_post_ends_with_the_server(self) -> None:
        """A POST one byte into its ten-byte body is refused (503) when the server stops.

        On Windows it is refused once its sender has sent the rest: Winsock
        ends no read at a shutdown, so the stop leaves the handler reading
        there (``ThreadedHTTPServer.stop_receiving``) and the handler finds
        the stop when the body is in.
        """
        before = set(threading.enumerate())
        with socket.socket() as client:
            client.settimeout(10)
            with recording_server(_FinishHandler) as server:
                client.connect(server.server_address)
                client.sendall(
                    b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 10\r\n\r\n{"
                )
                # The handler's thread holds the connection: the stop will reach it.
                self.assertTrue(wait_for(partial(_serves_one_connection, server), 10))
                handlers = [
                    thread
                    for thread in set(threading.enumerate()) - before
                    if "process_request_thread" in thread.name
                ]
                self.assertEqual(len(handlers), 1, handlers)
            # The server has stopped with the request still half sent.
            if sys.platform == "win32":
                client.sendall(b'"a":true}')
            answer = b""
            while chunk := client.recv(4096):  # to the handler's close of the connection
                answer += chunk
            handlers[0].join(10)
        self.assertEqual(answer.split(b"\r\n")[0].split()[1], b"503", answer)
        self.assertFalse(handlers[0].is_alive(), "the handler outlived the server")
        self.assertEqual(server.requests, [])


class TestImportantInstructionsRendering(unittest.TestCase):
    """Direct rendering of IMPORTANT_INSTRUCTIONS with the verbatim work_dir."""

    def test_worktree_dir_is_exposed(self) -> None:
        """The real worktree path must appear in IMPORTANT_INSTRUCTIONS."""
        wt = "/Users/x/repo/.kiss-worktrees/kiss_wt-abc-123"
        rendered = IMPORTANT_INSTRUCTIONS.format(
            work_dir_line=WORK_DIR_LINE.format(work_dir=wt),
            current_pid="1",
        )
        self.assertIn(wt, rendered)
        self.assertIn(".kiss-worktrees", rendered)
        self.assertIn("kiss_wt-abc-123", rendered)


class TestPwdConsistencyEndToEnd(unittest.TestCase):
    """End-to-end: drive ``RelentlessAgent.run()`` and inspect the system prompt."""

    def _run_with_work_dir(self, work_dir: str) -> str:
        with recording_server(_FinishHandler) as server:
            agent = RelentlessAgent("PwdConsistency")
            agent.run(
                model_name="test-model",
                prompt_template="What is PWD?",
                max_steps=5,
                max_budget=1.0,
                max_sub_sessions=2,
                work_dir=work_dir,
                verbose=False,
                model_config={"base_url": f"{server.base_url}/v1", "api_key": "sk-test"},
            )
        return _system_prompt(server)

    def test_pwd_without_worktree_mode_reports_repo_root(self) -> None:
        """Baseline: non-worktree run reports the repo root as Work dir."""
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "myrepo"
            repo.mkdir()
            sp = self._run_with_work_dir(str(repo))
        self.assertIn(str(repo.resolve()), sp)
        self.assertNotIn(".kiss-worktrees", sp)

    def test_pwd_with_worktree_mode_reports_worktree_dir(self) -> None:
        """Worktree-mode run MUST report the actual worktree path.

        When the work_dir is inside ``<repo>/.kiss-worktrees/<slug>/``, the
        agent's system prompt must report that exact directory as the
        Work dir, because that is where the agent's ``cwd`` and ``Bash``
        tool actually operate.  Reporting anything else would mislead the
        agent about its real location on disk.
        """
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "myrepo"
            wt_dir = repo / ".kiss-worktrees" / "kiss_wt-abc123-1234567890"
            wt_dir.mkdir(parents=True)
            sp = self._run_with_work_dir(str(wt_dir))
        self.assertIn(str(wt_dir.resolve()), sp)
        self.assertIn(".kiss-worktrees", sp)
        self.assertIn("kiss_wt-abc123-1234567890", sp)


if __name__ == "__main__":
    unittest.main()

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The remote webapp's whole wire surface is served by the server API.

The remote webapp (the browser page ``kiss-web`` serves) has exactly
three kinds of daemon interactions, and every one of them must be a
call into the code API in :mod:`kiss.server.sorcar`:

1. the WSS password handshake — serviced by
   :meth:`kiss.server.sorcar.ServerApi.authenticate`;
2. catalog commands over the authenticated WebSocket — routed by
   :meth:`kiss.server.sorcar.ServerApi.dispatch`;
3. the trajectory-viewer HTTP data endpoints — serviced by
   :meth:`kiss.server.sorcar.ServerApi.trajectory_jobs` /
   :meth:`kiss.server.sorcar.ServerApi.job_trajectories`.

These tests drive the three surfaces end-to-end against a live
``RemoteAccessServer`` over real WSS / HTTPS connections (no mocks),
plus direct calls of the API's pure payload methods.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from websockets.asyncio.client import connect

from kiss.core.user_config import CONFIG_PATH, save_config
from kiss.server import web_server
from kiss.server.sorcar import ServerApi, passwords_equal
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server.conftest import (
    FORWARDED_VISITOR,
    no_verify_ssl,
    write_trajectory,
)

_PASSWORD = "webapp-api-test-password"


def _restore_config(text: str | None) -> None:
    """Put back the saved config *text*; None removes the file the test wrote."""
    if text is not None:
        CONFIG_PATH.write_text(text)
    elif CONFIG_PATH.exists():
        CONFIG_PATH.unlink()


class TestPasswordsEqual(unittest.TestCase):
    """`passwords_equal` — the API's constant-time password compare."""

    def test_equal_strings(self) -> None:
        """Identical strings compare equal."""
        self.assertTrue(passwords_equal("hunter2", "hunter2"))

    def test_different_strings(self) -> None:
        """Different strings of the same length compare unequal."""
        self.assertFalse(passwords_equal("hunter2", "hunter3"))

    def test_different_lengths(self) -> None:
        """Strings of different lengths compare unequal."""
        self.assertFalse(passwords_equal("a", "abcdef"))

    def test_unicode(self) -> None:
        """Non-ASCII strings are compared by UTF-8 bytes."""
        self.assertTrue(passwords_equal("café", "café"))
        self.assertFalse(passwords_equal("café", "cafe"))


class TestTrajectoryApiMethods(unittest.TestCase):
    """The trajectory HTTP data endpoints' payloads come from the API."""

    def setUp(self) -> None:
        """Seed a private jobs root and point the resolver at it."""
        tmp = Path(tempfile.mkdtemp(prefix="kiss_api_traj_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        self._jobs_root = tmp / "jobs"
        self._jobs_root.mkdir(parents=True)
        write_trajectory(
            self._jobs_root, "job_2024_01_01_00_00_00_1", "Agent A",
        )
        self._orig_get_jobs_root = web_server.get_jobs_root
        web_server.get_jobs_root = lambda *a, **k: self._jobs_root

    def tearDown(self) -> None:
        """Restore the real jobs-root resolver."""
        web_server.get_jobs_root = self._orig_get_jobs_root

    def test_trajectory_jobs_lists_job(self) -> None:
        """``trajectory_jobs`` returns a 200 JSON job list."""
        status, ctype, body = ServerApi.trajectory_jobs()
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "application/json")
        jobs = json.loads(body)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["name"], "job_2024_01_01_00_00_00_1")

    def test_job_trajectories_ok(self) -> None:
        """``job_trajectories`` returns the parsed trajectory list."""
        status, ctype, body = ServerApi.job_trajectories(
            "/api/jobs/job_2024_01_01_00_00_00_1/trajectories"
        )
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "application/json")
        trajectories = json.loads(body)
        self.assertEqual(len(trajectories), 1)
        self.assertEqual(trajectories[0]["name"], "Agent A")

    def test_job_trajectories_rejects_traversal(self) -> None:
        """A job name containing a path separator or ``..`` is a 400."""
        for bad in ("..", "a/b", "a\\b"):
            status, _ctype, body = ServerApi.job_trajectories(
                f"/api/jobs/{bad}/trajectories"
            )
            self.assertEqual(status, 400, bad)
            self.assertIn(b"Invalid job name", body)

    def test_job_trajectories_unknown_job_is_404(self) -> None:
        """An unknown job name is answered with a 404 JSON error."""
        status, _ctype, body = ServerApi.job_trajectories(
            "/api/jobs/no_such_job/trajectories"
        )
        self.assertEqual(status, 404)
        self.assertIn(b"not found", body)


class TestRemoteWebappThroughApi(IsolatedAsyncioTestCase):
    """A remote browser's full session runs on the server's code API.

    Drives the exact frame sequence ``media/transport.js`` produces — the
    ``auth`` handshake (:meth:`ServerApi.authenticate`), then catalog
    commands on the authenticated socket (:meth:`ServerApi.dispatch`)
    — against a live ``RemoteAccessServer`` over real WSS.
    """

    async def asyncSetUp(self) -> None:
        """Start a real ``RemoteAccessServer`` with a known password.

        It binds an ephemeral port itself (no port is probed and freed
        before the start, for another binder to take).  Each stage's
        undo is registered before the stage, so a failed start still
        stops the server and restores the config.
        """
        orig_config = CONFIG_PATH.read_text() if CONFIG_PATH.exists() else None
        self.addCleanup(_restore_config, orig_config)
        save_config({"remote_password": _PASSWORD})
        work_dir = tempfile.mkdtemp(prefix="kiss_api_wd_")
        self.addCleanup(shutil.rmtree, work_dir, True)
        self._server = RemoteAccessServer(
            host="127.0.0.1", port=0, work_dir=work_dir, use_tunnel=False,
        )
        self.addAsyncCleanup(self._server.stop_async)
        await self._server.start_async()

    async def _ws_connect(self) -> Any:
        """Open a fresh WSS connection to /ws on the test server."""
        return await connect(
            f"wss://127.0.0.1:{self._server.port}/ws", ssl=no_verify_ssl(),
            additional_headers=FORWARDED_VISITOR,
        )

    async def _recv_type(self, ws: Any, expected: str) -> dict[str, Any]:
        """Read frames until one of type *expected* arrives."""
        while True:
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
            if isinstance(msg, dict) and msg.get("type") == expected:
                return msg

    @staticmethod
    async def _send(ws: Any, cmd: dict[str, Any]) -> None:
        """Send *cmd* with the password every frame of a password client carries."""
        await ws.send(json.dumps({**cmd, "password": _PASSWORD}))

    async def test_handshake_then_commands_run_on_the_api(self) -> None:
        """Wrong→right password, then commands, exactly like the shim."""
        async with await self._ws_connect() as ws:
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            await self._recv_type(ws, "auth_required")
            await ws.send(
                json.dumps({"type": "auth", "password": _PASSWORD})
            )
            await self._recv_type(ws, "auth_ok")
            await self._send(ws, {"type": "activeTasksQuery"})
            reply = await self._recv_type(ws, "activeTasksResponse")
            self.assertIn("count", reply)
            self.assertIn("tabs", reply)
            await self._send(ws, {"type": "definitelyNotACommand"})
            err = await self._recv_type(ws, "error")
            self.assertIn("Unknown command", err.get("text", ""))
            # A repeated ``auth`` frame (the shim re-sending its queued
            # batch after a reconnect) is discarded; the session goes on.
            await self._send(ws, {"type": "auth"})
            await self._send(ws, {"type": "activeTasksQuery"})
            await self._recv_type(ws, "activeTasksResponse")

    async def test_wrong_second_attempt_closes_with_error(self) -> None:
        """Two wrong passwords end the handshake with ``error``."""
        async with await self._ws_connect() as ws:
            await ws.send(json.dumps({"type": "auth", "password": "nope"}))
            await self._recv_type(ws, "auth_required")
            await ws.send(json.dumps({"type": "auth", "password": "nope2"}))
            err = await self._recv_type(ws, "error")
            self.assertEqual(err.get("code"), "auth_failed")
            self.assertEqual(err.get("text"), "That password is not correct. Try again.")


if __name__ == "__main__":
    unittest.main()

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a malformed ``workDir`` resolves to the global working directory.

The working directory is one daemon-wide value (the last ``setWorkDir``
from any connection).  A command whose ``workDir`` is missing, empty or
a non-string (``123``, ``["x"]``, ``{"x": 1}``, ``True``) must resolve
against that global directory — never crash, never leak the raw value —
while an explicit string ``workDir`` still wins, and a malformed
``setWorkDir`` must not move the global directory.

Each test opens two real ``wss://`` connections: window A picks
directory A with ``setWorkDir``; window B then picks directory B, which
makes B the global directory for everyone.  Window A's ``openFile`` /
``checkPaths`` / ``ready`` with a malformed ``workDir`` therefore
operate in B.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from websockets.asyncio.client import connect

from kiss.server.web_server import _MAX_LINE_BYTES
from kiss.tests.server.conftest import no_verify_ssl, recv_until, start_tls_daemon

MALFORMED_WORK_DIRS: tuple[Any, ...] = (123, ["x"], {"x": 1}, True)


class TestMalformedWorkDirUsesGlobal(IsolatedAsyncioTestCase):
    """Non-string ``workDir`` resolves to the global dir, never leaks."""

    async def asyncSetUp(self) -> None:
        # The daemon's work dir ``repo`` is directory B, the global one.
        self.server, root = await start_tls_daemon(self, "kiss-pinned-wd-")
        self.dir_a = root / "window-a"
        self.dir_b = root / "repo"
        self.dir_a.mkdir()
        # newline="\n": the reply must echo the bytes on disk, so the
        # fixture must not let Windows text mode turn "\n" into "\r\n".
        (self.dir_a / "only-in-a.txt").write_text("A\n", encoding="utf-8", newline="\n")
        (self.dir_b / "only-in-b.txt").write_text("B\n", encoding="utf-8", newline="\n")

    async def _auth(self, ws: Any) -> None:
        """Authenticate *ws* with the local token; first reply must be ``auth_ok``.

        Moving the daemon-wide ``work_dir`` to arbitrary folders is a local-owner
        capability (a token-less loopback session is confined to its admitted
        workspace), so these windows authenticate as local clients.
        """
        token = json.loads(Path(self.server._local_endpoint_file).read_text())["token"]
        await ws.send(json.dumps({"type": "auth", "token": token}))
        reply = json.loads(await asyncio.wait_for(ws.recv(), 30))
        self.assertEqual(reply.get("type"), "auth_ok", reply)

    async def _global_roundtrip(
        self, payloads: list[dict[str, Any]], reply_type: str,
    ) -> dict[str, Any]:
        """Window A picks A, then window B picks B (the global directory
        is now B for both), then send *payloads* from A and return A's
        first reply of *reply_type*."""
        url = f"wss://127.0.0.1:{self.server.port}/ws"
        # The daemon's frame limit, not the library's 1 MiB default: the
        # ``ready`` fan-out replays the whole composer history, which
        # holds every prompt the process's earlier tests submitted.
        async with (
            connect(url, ssl=no_verify_ssl(), max_size=_MAX_LINE_BYTES) as ws_a,
            connect(url, ssl=no_verify_ssl(), max_size=_MAX_LINE_BYTES) as ws_b,
        ):
            await self._auth(ws_a)
            await self._auth(ws_b)
            await ws_a.send(json.dumps(
                {"type": "setWorkDir", "workDir": str(self.dir_a)},
            ))
            # Commands are sequential PER CONNECTION only: A's pick must
            # be known complete (an A-side probe resolves against A)
            # before B's pick, or A could move the global back afterwards.
            await ws_a.send(json.dumps(
                {"type": "checkPaths", "paths": ["only-in-a.txt"], "tabId": "a"},
            ))
            probe_a = await recv_until(ws_a.recv, "pathsExist")
            self.assertEqual(probe_a["results"], {"only-in-a.txt": True})
            await ws_b.send(json.dumps(
                {"type": "setWorkDir", "workDir": str(self.dir_b)},
            ))
            await ws_b.send(json.dumps(
                {"type": "checkPaths", "paths": ["only-in-b.txt"], "tabId": "b"},
            ))
            probe_b = await recv_until(ws_b.recv, "pathsExist")
            self.assertEqual(probe_b["results"], {"only-in-b.txt": True})
            self.assertEqual(
                self.server._agent_server.work_dir, str(self.dir_b),
            )
            for payload in payloads:
                await ws_a.send(json.dumps(payload))
            return await recv_until(ws_a.recv, reply_type)

    async def test_open_file_uses_global_for_every_malformed_work_dir(
        self,
    ) -> None:
        for bad in MALFORMED_WORK_DIRS:
            with self.subTest(work_dir=bad):
                reply = await self._global_roundtrip(
                    [{"type": "openFile", "path": "only-in-b.txt",
                      "workDir": bad, "tabId": "t"}],
                    "fileContent",
                )
                self.assertEqual(reply["content"], "B\n")
                self.assertEqual(
                    reply["path"], str(self.dir_b / "only-in-b.txt"),
                )

    async def test_check_paths_uses_global_for_malformed_work_dir(self) -> None:
        reply = await self._global_roundtrip(
            [{"type": "checkPaths", "paths": ["only-in-a.txt", "only-in-b.txt"],
              "workDir": 123, "tabId": "t"}],
            "pathsExist",
        )
        self.assertEqual(
            reply["results"], {"only-in-a.txt": False, "only-in-b.txt": True},
        )
        # The echo is the client's key (a non-string counts as none), not
        # the directory the paths were resolved against.
        self.assertEqual(reply["workDir"], "")

    async def test_ready_reports_global_for_malformed_work_dir(self) -> None:
        # ``ready`` fans out into ``getConfig`` whose reply names the
        # work dir every window runs tasks in.
        reply = await self._global_roundtrip(
            [{"type": "ready", "workDir": ["x"], "tabId": "t"}],
            "configData",
        )
        self.assertEqual(reply["config"]["work_dir"], str(self.dir_b))

    async def test_missing_and_empty_work_dir_use_global(self) -> None:
        for payload in (
            {"type": "checkPaths", "paths": ["only-in-b.txt"], "tabId": "t"},
            {"type": "checkPaths", "paths": ["only-in-b.txt"], "workDir": "",
             "tabId": "t"},
        ):
            with self.subTest(payload=payload):
                reply = await self._global_roundtrip([payload], "pathsExist")
                self.assertEqual(reply["results"], {"only-in-b.txt": True})
                self.assertEqual(reply["workDir"], "")

    async def test_malformed_set_work_dir_does_not_move_the_global(
        self,
    ) -> None:
        reply = await self._global_roundtrip(
            [
                {"type": "setWorkDir", "workDir": 5},
                {"type": "checkPaths", "paths": ["only-in-b.txt"], "tabId": "t"},
            ],
            "pathsExist",
        )
        self.assertEqual(reply["results"], {"only-in-b.txt": True})
        self.assertEqual(self.server._agent_server.work_dir, str(self.dir_b))

    async def test_explicit_string_work_dir_wins_over_global(self) -> None:
        reply = await self._global_roundtrip(
            [{"type": "checkPaths", "paths": ["only-in-a.txt"],
              "workDir": str(self.dir_a), "tabId": "t"}],
            "pathsExist",
        )
        self.assertEqual(reply["results"], {"only-in-a.txt": True})
        self.assertEqual(reply["workDir"], str(self.dir_a))

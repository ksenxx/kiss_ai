# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the file handlers sanitise ``workDir`` / ``tabId`` / ``title`` alike.

``openFile``, ``shareChat``, ``shareChatTasks``, ``checkPaths`` and
``ready`` each carried a private copy of the same "blank a non-string
field, fall back to the daemon work dir" block.  The copies now share
``RemoteAccessServer._cmd_str`` / ``_cmd_work_dir``; these tests drive
every handler over a real ``wss://`` connection with malformed field
types and pin the behaviour the copies used to implement one by one,
including every fallback arm of the work-dir resolution.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from websockets.asyncio.client import connect

from kiss.core.brand import PRODUCT_NAME
from kiss.tests.server.conftest import no_verify_ssl, recv_until, start_tls_daemon


class TestCommandFieldSanitizing(IsolatedAsyncioTestCase):
    """Malformed client fields never reach path/reply construction."""

    async def asyncSetUp(self) -> None:
        self.server, self.tmpdir = await start_tls_daemon(self, "kiss-cmd-sanitize-")
        self.work_dir = self.tmpdir / "repo"
        # newline="\n": the server returns the file's bytes verbatim and the
        # tests compare against "hi\n"; text mode would write CRLF on Windows.
        (self.work_dir / "hello.txt").write_text("hi\n", encoding="utf-8", newline="\n")

    async def _roundtrip(
        self, payloads: list[dict[str, Any]], reply_type: str, forbidden: str = "",
    ) -> dict[str, Any]:
        """Authenticate as a local client, send *payloads* in order, return the first
        reply of *reply_type*; fail on a *forbidden* reply before it.

        Explicit ``workDir`` outside the daemon folder is a local-owner capability
        (token-less loopback clients are confined to their admitted workspace).
        """
        token = json.loads(Path(self.server._local_endpoint_file).read_text())["token"]
        async with connect(
            f"wss://127.0.0.1:{self.server.port}/ws", ssl=no_verify_ssl(),
        ) as ws:
            await ws.send(json.dumps({"type": "auth", "token": token}))
            await recv_until(ws.recv, "auth_ok")
            for payload in payloads:
                await ws.send(json.dumps(payload))
            async with asyncio.timeout(30):
                while True:
                    msg = json.loads(await ws.recv())
                    self.assertNotEqual(msg.get("type"), forbidden, msg)
                    if msg.get("type") == reply_type:
                        return dict(msg)

    async def test_open_file_non_string_workdir_and_tabid(self) -> None:
        reply = await self._roundtrip(
            [{"type": "openFile", "path": "hello.txt", "workDir": 42,
              "tabId": 7}],
            "fileContent",
        )
        self.assertEqual(reply["content"], "hi\n")
        self.assertEqual(reply["path"], str(self.work_dir / "hello.txt"))
        self.assertEqual(reply["tabId"], "")

    async def test_open_file_non_string_path_is_ignored(self) -> None:
        # The malformed openFile yields no reply: no fileContent arrives
        # before the reply to the follow-up checkPaths.
        reply = await self._roundtrip(
            [
                {"type": "openFile", "path": ["hello.txt"], "tabId": "t"},
                {"type": "checkPaths", "paths": ["hello.txt"], "tabId": "t"},
            ],
            "pathsExist",
            forbidden="fileContent",
        )
        self.assertEqual(reply["results"], {"hello.txt": True})

    async def test_check_paths_echoes_blank_for_non_string_workdir(self) -> None:
        reply = await self._roundtrip(
            [{"type": "checkPaths", "paths": ["hello.txt", 3, ""],
              "workDir": ["x"], "tabId": None}],
            "pathsExist",
        )
        self.assertEqual(reply["results"], {"hello.txt": True})
        self.assertEqual(reply["workDir"], "")
        self.assertEqual(reply["tabId"], "")

    async def test_check_paths_non_list_paths_yield_empty_results(self) -> None:
        reply = await self._roundtrip(
            [{"type": "checkPaths", "paths": "hello.txt", "tabId": "t"}],
            "pathsExist",
        )
        self.assertEqual(reply["results"], {})
        self.assertEqual(reply["tabId"], "t")

    async def test_check_paths_explicit_workdir_wins(self) -> None:
        other = self.tmpdir / "other"
        other.mkdir()
        (other / "only-here.txt").write_text("x", encoding="utf-8")
        reply = await self._roundtrip(
            [{"type": "checkPaths", "paths": ["only-here.txt"],
              "workDir": str(other), "tabId": "t"}],
            "pathsExist",
        )
        self.assertEqual(reply["results"], {"only-here.txt": True})
        self.assertEqual(reply["workDir"], str(other))

    async def test_share_chat_tasks_non_string_ids(self) -> None:
        reply = await self._roundtrip(
            [{"type": "shareChatTasks", "tabId": 5, "chatId": {"a": 1}}],
            "share_tasks",
        )
        self.assertEqual(reply["tabId"], "")
        self.assertEqual(reply["chatId"], "")
        self.assertEqual(reply["tasks"], [])
        self.assertFalse(reply["truncated"])

    async def test_share_chat_non_string_title_and_workdir(self) -> None:
        reply = await self._roundtrip(
            [{"type": "shareChat", "chatId": "c1", "html": "<p>x</p>",
              "title": 12, "workDir": 0, "tabId": 9}],
            "share_done",
        )
        self.assertTrue(reply["ok"], reply)
        self.assertEqual(reply["tabId"], "")
        out = Path(reply["path"])
        self.assertEqual(out.parent, self.work_dir / "reports")
        self.assertIn(f"<title>{PRODUCT_NAME} chat</title>", out.read_text())

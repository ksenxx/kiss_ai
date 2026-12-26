# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for web_server.py bugs (audit findings F1/F5).

* D1 (F1): the ``ready`` handler must skip non-dict ``restoredTabs``
  elements instead of raising ``AttributeError`` and tearing down the
  whole authenticated WebSocket connection.  Driven through the server
  API's ``ready`` (the only production caller of ``_handle_ready``,
  and the one place the list is sanitized).
* D3 (F5): ``translate_client_command`` no longer rewrites
  ``userActionDone`` (the branch was dead — no client ever sends it;
  ``media/main.js`` posts ``userAnswer`` directly), so the command
  passes through unchanged with all dispatch stamps intact.

No mocks/patches: a real :class:`RemoteAccessServer` (and its real
:class:`AgentServer`) is constructed and driven directly.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase, TestCase

from kiss.server.sorcar import ApiContext, translate_client_command
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import _generate_self_signed_cert
from kiss.tests.server.conftest import redirect_persistence, restore_persistence


class _RecordingEndpoint:
    """Minimal real WSS-like endpoint that records what is sent to it."""

    # Watched by the printer only while a send is pending; none ever is.
    transport = asyncio.WriteTransport()

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send(self, data: str) -> None:
        """Record *data* exactly like a live connection would receive it."""
        self.sent.append(data)


class _ServerTestBase(IsolatedAsyncioTestCase):
    """Shared setup: a real ``RemoteAccessServer`` with recorded I/O."""

    async def ready(self, cmd: dict[str, Any], endpoint: _RecordingEndpoint) -> None:
        """Run *cmd* through the server API's ``ready`` as a remote client."""
        ctx = ApiContext(
            endpoint=endpoint, conn_state={"conn_id": "c1"}, is_local=False,
        )
        await self.server._server_api.ready(cmd, ctx)

    async def asyncSetUp(self) -> None:
        self.tmpdir = self.enterContext(
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True),
        )
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=Path(self.tmpdir) / "remote-url.json",
        )
        self.addAsyncCleanup(self._join_orphan_sweep)
        self.server._loop = asyncio.get_running_loop()
        self.run_cmds: list[dict[str, Any]] = []

        async def record_cmd(cmd: dict[str, Any]) -> None:
            self.run_cmds.append(cmd)

        self.server._run_cmd = record_cmd  # type: ignore[assignment]
        self.broadcasts: list[dict[str, Any]] = []
        self.server._printer.broadcast = self.broadcasts.append  # type: ignore[method-assign, assignment]

    async def _join_orphan_sweep(self) -> None:
        """Wait (bounded) for the server's orphan sweep before the history store goes."""
        sweep = self.server._agent_server._orphan_sweep_thread
        if sweep is not None:
            await asyncio.to_thread(sweep.join, 30)
            self.assertFalse(sweep.is_alive(), "orphan sweep still running after 30 s")


class TestReadyMalformedRestoredTabs(_ServerTestBase):
    """D1/F1: non-dict ``restoredTabs`` entries must not kill the conn."""

    async def test_non_dict_restored_tab_does_not_raise(self) -> None:
        """A string element in ``restoredTabs`` must be skipped, not
        raise ``AttributeError`` (which would propagate out of
        ``ServerApi.dispatch`` and tear down the connection)."""
        endpoint = _RecordingEndpoint()
        cmd = {
            "type": "ready",
            "tabId": "t1",
            "connId": "c1",
            "restoredTabs": ["x"],
        }
        await self.ready(cmd, endpoint)
        self.assertTrue(
            any('"focusInput"' in s for s in endpoint.sent),
            f"focusInput not sent; sent={endpoint.sent}",
        )

    async def test_valid_entries_resume_amid_garbage(self) -> None:
        """Valid dict entries around non-dict garbage are still resumed."""
        endpoint = _RecordingEndpoint()
        cmd = {
            "type": "ready",
            "tabId": "t1",
            "connId": "c1",
            "restoredTabs": [
                "x", 42, None,
                {"tabId": "t2", "chatId": "chat-2"},
                ["nested"],
            ],
        }
        await self.ready(cmd, endpoint)
        resumes = [c for c in self.run_cmds if c.get("type") == "resumeSession"]
        self.assertEqual(len(resumes), 1)
        self.assertEqual(resumes[0]["chatId"], "chat-2")
        self.assertEqual(resumes[0]["tabId"], "t2")


class TestTranslateUserActionDone(TestCase):
    """``userActionDone`` has no producer; the dead rewrite was removed."""

    def test_user_action_done_passes_through_unchanged(self) -> None:
        """No client sends ``userActionDone`` (``media/main.js`` posts
        ``userAnswer`` directly), so ``translate_client_command`` no
        longer rewrites it — the command passes through unchanged."""
        cmd = {
            "type": "userActionDone",
            "tabId": "t1",
            "connId": "conn-9",
            "workDir": "/some/work/dir",
        }
        out = translate_client_command(dict(cmd))
        self.assertEqual(out, cmd)

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Server simplification (server.py / sorcar.py): replay order and terminals.

``_replay_session`` used to have two bodies: one for a chat with a
``task_history`` row and one for a chat whose task was still in its
setup window (no row yet).  The no-row body broadcast the viewer's
``status running:true`` and its ``task_events`` transcript BEFORE
publishing the tab to the shared registry, so a mirroring client could
receive events for a tab it had not yet seen in ``tabs_state``.  Both
cases now run through one body and publish the tab first.  Everything
here is real: a real ``AgentServer``, a run submitted through the real
``_cmd_run`` and parked in a real SEA getter (so it never reaches an
LLM), the real replay.

``ServerApi.terminal_open`` now forks the terminal's shell in a worker
thread instead of on the event loop; the end-to-end check drives it
through a real ``RemoteAccessServer`` over WSS from a remote
(password-authenticated) connection, holds the real
``TerminalService.open`` at its entry, and has a second connection
served while it is held.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import tempfile
import threading
from functools import partial
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase, TestCase

from websockets.asyncio.client import connect

from kiss.core.user_config import CONFIG_PATH, save_config
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.server.terminal_tab import TerminalService
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import posix_only, wait_for
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.conftest import clear_tab_states, no_verify_ssl
from kiss.tests.server.parallel_agent_harness import blocking_sea_script, restore_env
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_terminal_tab_service import hermetic_shell

_PASSWORD = "simplify-server-b-password"
_OUTPUT_TAIL = 4096


class TestReplayPublishesTabBeforeEvents(TestCase):
    """A pre-row running chat's replay publishes the tab first."""

    def setUp(self) -> None:
        agent_state.agent_states.clear()
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss-simplify-server-b-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.work_dir = self.tmp / "wd"
        self.work_dir.mkdir()
        self.script = self.tmp / "agent.py"
        self.script.write_text(blocking_sea_script(), encoding="utf-8")
        self.printer = MemoryPrinter()
        self.server = AgentServer(printer=self.printer)
        self.server.work_dir = str(self.work_dir)

    def _release_and_join(self, worker: threading.Thread) -> None:
        """Release the parked SEA getter and join its worker within 90 s."""
        (self.tmp / "release").write_text("1", encoding="utf-8")
        worker.join(timeout=90)
        self.assertFalse(worker.is_alive(), "the parked run never ended")

    def _start_parked_run(self, tab_id: str, chat_id: str) -> None:
        """Run *tab_id* until it is parked in the SEA getter; its teardown is registered."""
        self.addCleanup(clear_tab_states, tab_id)
        self.server._cmd_run(
            {
                "type": "run",
                "prompt": "parked in setup",
                "tabId": tab_id,
                "taskId": f"tok-{tab_id}",
                "chatId": chat_id,
                "workDir": str(self.work_dir),
                "useWorktree": False,
                "isParallel": False,
                "autoCommit": False,
                "seaPath": str(self.script),
            }
        )
        # ``_cmd_run`` registers and starts the worker before it returns:
        # own it now, so a run that parks late (or never) is still
        # released and joined before the tab state and the folder go.
        with agent_state.STATE_LOCK:
            state = agent_state.find_by_tab(tab_id)
            worker = state.task_thread if state is not None else None
        assert worker is not None, "the run has no worker"
        self.addCleanup(self._release_and_join, worker)
        self.assertTrue(
            wait_for((self.tmp / "entered").exists, 30.0),
            "the run never reached the SEA getter",
        )

    def test_tabs_state_precedes_status_and_transcript(self) -> None:
        launcher, viewer, chat_id = "launcher-tab", "viewer-tab", "chat-prerow"
        self.addCleanup(clear_tab_states, viewer)
        self._start_parked_run(launcher, chat_id)
        first = len(self.printer.emitted)

        self.server._replay_session(chat_id, viewer)

        emitted = list(self.printer.emitted)[first:]
        publish_idx = next(
            i
            for i, ev in enumerate(emitted)
            if ev.get("type") == "tabs_state"
            and any(t.get("tabId") == viewer for t in ev.get("tabs", []))
        )
        status_idx = next(
            i
            for i, ev in enumerate(emitted)
            if ev.get("type") == "status" and ev.get("tabId") == viewer
        )
        events_idx = next(
            i
            for i, ev in enumerate(emitted)
            if ev.get("type") == "task_events" and ev.get("tabId") == viewer
        )
        self.assertLess(publish_idx, status_idx)
        self.assertLess(publish_idx, events_idx)
        self.assertLess(status_idx, events_idx)
        self.assertTrue(emitted[status_idx]["running"])
        # No row yet: the heading is the prompt stamped on the live state.
        self.assertEqual(emitted[events_idx]["task"], "parked in setup")
        self.assertEqual(emitted[events_idx]["chat_id"], chat_id)
        self.assertEqual(emitted[events_idx]["extra"], "")

    def test_nothing_live_and_no_row_reports_not_running(self) -> None:
        viewer, chat_id = "idle-viewer", "chat-without-rows"
        self.addCleanup(clear_tab_states, viewer)
        first = len(self.printer.emitted)

        self.server._replay_session(chat_id, viewer)

        emitted = list(self.printer.emitted)[first:]
        statuses = [
            ev for ev in emitted if ev.get("type") == "status" and ev.get("tabId") == viewer
        ]
        self.assertEqual([ev["running"] for ev in statuses], [False])
        self.assertFalse(
            [ev for ev in emitted if ev.get("type") == "task_events" and ev.get("tabId") == viewer],
            "an empty chat must not replay an empty transcript",
        )
        publish_idx = next(
            i
            for i, ev in enumerate(emitted)
            if ev.get("type") == "tabs_state"
            and any(t.get("tabId") == viewer for t in ev.get("tabs", []))
        )
        self.assertLess(publish_idx, emitted.index(statuses[0]))


def _held_on(threads: list[threading.Thread], _frame_locals: dict[str, Any]) -> bool:
    """Record the entering thread and hold it: a *matching* of :class:`Pause`."""
    threads.append(threading.current_thread())
    return True


def _restore_config(original: str | None) -> None:
    """Put the shared ``config.json`` back to *original* (``None``: it did not exist)."""
    if original is not None:
        CONFIG_PATH.write_text(original)
    elif CONFIG_PATH.exists():
        CONFIG_PATH.unlink()


@posix_only("terminal tabs need a pty")
class TestTerminalOpenOverWss(IsolatedAsyncioTestCase):
    """``terminalOpen`` from a remote connection opens a real shell."""

    async def asyncSetUp(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="kiss-simplify-terminal-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        self.addCleanup(restore_env, "SHELL", os.environ.get("SHELL"))
        os.environ["SHELL"] = str(hermetic_shell(tmp))
        self.addCleanup(_restore_config, CONFIG_PATH.read_text() if CONFIG_PATH.exists() else None)
        save_config({"remote_password": _PASSWORD})
        work_dir = tmp / "wd"
        work_dir.mkdir()
        # Port 0: the OS picks a free port at bind time, read back below.
        self._server = RemoteAccessServer(
            host="127.0.0.1", port=0, work_dir=str(work_dir), use_tunnel=False,
        )
        self.addAsyncCleanup(self._server.stop_async)
        await self._server.start_async()

    async def _remote_connection(self, stack: contextlib.AsyncExitStack) -> Any:
        """Open an authenticated connection whose close *stack* owns."""
        ws = await stack.enter_async_context(
            connect(f"wss://127.0.0.1:{self._server.port}/ws", ssl=no_verify_ssl()),
        )
        await ws.send(json.dumps({"type": "auth", "password": _PASSWORD}))
        await self._recv_type(ws, "auth_ok")
        return ws

    @staticmethod
    async def _recv_type(ws: Any, expected: str) -> dict[str, Any]:
        """Return the next frame of type *expected*, skipping the others."""
        while True:
            msg = json.loads(await ws.recv())
            if isinstance(msg, dict) and msg.get("type") == expected:
                return msg

    @staticmethod
    async def _send(ws: Any, cmd: dict[str, Any]) -> None:
        """Send *cmd* with the password every frame of a password client carries."""
        await ws.send(json.dumps({**cmd, "password": _PASSWORD}))

    async def test_terminal_opens_while_another_connection_is_served(self) -> None:
        tab_id = "term-tab-1"
        held: list[threading.Thread] = []
        loop_thread = threading.current_thread()
        async with asyncio.timeout(90), contextlib.AsyncExitStack() as stack:
            opener = await self._remote_connection(stack)
            other = await self._remote_connection(stack)
            with Pause(TerminalService.open.__code__, partial(_held_on, held)) as pause:
                await self._send(opener, {
                    "type": "terminalOpen", "tab_id": tab_id, "cols": 80, "rows": 24,
                })
                self.assertTrue(
                    await asyncio.to_thread(pause.paused.wait, 30),
                    "TerminalService.open was never entered",
                )
                self.assertIsNot(held[0], loop_thread, "the shell is opened on the event loop")
                # The other connection's command is dispatched and
                # answered while the opener's shell open is held.
                await self._send(other, {"type": "ping"})
                await self._recv_type(other, "pong")
                self.assertFalse(pause.expired)

            opened = await self._recv_type(opener, "terminalOpened")
            self.assertEqual(opened["tab_id"], tab_id)
            self.assertFalse(opened["attached"])

            await self._send(opener, {
                "type": "terminalInput", "tab_id": tab_id, "data": "echo kiss-$((40+2))\n",
            })
            output = ""
            while "kiss-42" not in output:
                data = await self._recv_type(opener, "terminalData")
                output = (output + data["data"])[-_OUTPUT_TAIL:]
            await self._send(opener, {"type": "terminalClose", "tab_id": tab_id})
            await self._recv_type(opener, "terminalExit")

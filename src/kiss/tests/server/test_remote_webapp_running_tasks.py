# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: a webapp page load reconstructs all shared tabs.

Every running (or finished-but-open) task lives in a tab of the
daemon's shared tab registry — ``_cmd_run`` registers the tab
synchronously before its worker starts.  When a remote (WSS) client
connects and sends ``ready``, the server broadcasts the canonical
``tabs_state`` snapshot and replays every chat-bound registry tab, so
the page reconstructs the same tabs and transcripts every other
client shows.  Sub-agent tabs are derived state and are never listed
in the registry snapshot.

These tests drive the real ``RemoteAccessServer`` over a real WebSocket
connection, with real ``kiss.server.agent_state`` registry entries and
real ``task_history`` rows in a test-owned sqlite database — no mocks.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from websockets.asyncio.client import connect

from kiss.core.user_config import save_config
from kiss.server import agent_state
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server.conftest import (
    clear_agent_states,
    no_verify_ssl,
    redirect_persistence,
    restore_persistence,
    scope_config_to,
)


def _restore_registry(saved: list[agent_state.AgentState]) -> None:
    """Leave the agent-state registry holding the *saved* states alone."""
    clear_agent_states()
    for state in saved:
        agent_state.register(state)


class TestReadyOpensRunningTasks(IsolatedAsyncioTestCase):
    """``ready`` from a WSS client reconstructs the shared tab set."""

    async def asyncSetUp(self) -> None:
        # Every undo is registered as soon as its change is made, so a
        # setup that fails half-way still restores what it changed.
        self._persistence_dir = Path(
            tempfile.mkdtemp(prefix="kiss_running_tasks_test_"),
        )
        self.addCleanup(shutil.rmtree, self._persistence_dir, True)
        self.addCleanup(restore_persistence, redirect_persistence(self._persistence_dir))

        # A private config.json: the invoking user's is never read or written.
        scope_config_to(self, self._persistence_dir / "config")
        save_config({"remote_password": ""})

        self.addCleanup(_restore_registry, agent_state.snapshot())
        clear_agent_states()

        work_dir = self._persistence_dir / "work"
        work_dir.mkdir()
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            work_dir=str(work_dir),
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self.port = self.server.port  # the port the OS picked

    def _register_running_task(
        self,
        tab_id: str,
        prompt: str,
        start_ts: int,
        *,
        is_subagent: bool = False,
        chat_id: str = "",
    ) -> tuple[str, str]:
        """Persist a task row and register a matching live state.

        Returns:
            ``(task_id, chat_id)`` of the persisted task_history row.
        """
        import kiss.agents.sorcar.persistence as _persistence

        extra: dict[str, object] = {"startTs": start_ts}
        if is_subagent:
            # A real sub-agent row carries its parent's task id (a
            # 32-hex task_history id — anything else is coerced away),
            # which is what the chat-id-only replay lookup filters on.
            extra["parent_task_id"] = "a" * 32
        task_id, chat_id = _persistence._add_task(
            prompt, chat_id=chat_id, extra=extra,
        )
        state = agent_state.AgentState(
            str(task_id),
            chat_id=chat_id,
            tab_id=tab_id,
            parent_task_id="parent-task" if is_subagent else None,
            server_owned=True,
            is_task_active=True,
        )
        state.last_user_prompt = prompt
        agent_state.register(state)
        return task_id, chat_id

    async def _ready_replies(
        self, ready_cmd: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Auth, send *ready_cmd*, and return the server's replies up to its whole answer.

        A connection's commands are handled one after another, so the
        ``pong`` of a ``ping`` sent after the ``ready`` follows the
        ready's whole answer; the ``models`` reply and the ``tabs_state``
        snapshot (shipped by the registry's single sender thread) can come
        later and are waited for too.  One 30 s deadline covers it all.
        """
        async with connect(
            f"wss://127.0.0.1:{self.port}/ws", ssl=no_verify_ssl(),
        ) as ws:
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            resp = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
            self.assertEqual(resp["type"], "auth_ok")
            await ws.send(json.dumps(ready_cmd))
            await ws.send(json.dumps({"type": "ping"}))
            events: list[dict[str, Any]] = []
            pending = {"pong", "models", "tabs_state"}
            async with asyncio.timeout(30):
                while pending:
                    events.append(json.loads(await ws.recv()))
                    pending.discard(str(events[-1].get("type")))
            return events

    def _register_tab(self, tab_id: str, chat_id: str, title: str) -> None:
        """Register a tab exactly like ``_cmd_run`` does."""
        self.server._agent_server._registry_update_tab(
            tab_id, chat_id=chat_id, title=title, create=True,
        )

    async def test_ready_reports_running_tasks_latest_last(self) -> None:
        """The snapshot lists every registered tab, in registry order."""
        newest_task, newest_chat = self._register_running_task(
            "tab-new", "newest running task", 2_000,
        )
        oldest_task, oldest_chat = self._register_running_task(
            "tab-old", "oldest running task", 1_000,
        )
        self._register_tab("tab-new", newest_chat, "newest running task")
        self._register_tab("tab-old", oldest_chat, "oldest running task")

        events = await self._ready_replies({"type": "ready", "tabId": "t1"})
        snaps = [e for e in events if e.get("type") == "tabs_state"]
        self.assertTrue(snaps, "ready must deliver a tabs_state snapshot")
        tabs = snaps[-1]["tabs"]
        self.assertEqual(
            [t["tabId"] for t in tabs], ["tab-new", "tab-old"],
        )
        self.assertEqual(
            [t["chatId"] for t in tabs], [newest_chat, oldest_chat],
        )
        self.assertEqual(
            [t["title"] for t in tabs],
            ["newest running task", "oldest running task"],
        )
        # The ready names a tab that is not one of these, so neither
        # transcript is sent: each tab is offered (replay_deferred) and
        # reported running, so the client shows its spinner and fetches
        # the transcript when the user opens it.
        self.assertEqual(
            [e.get("tabId") for e in events if e.get("type") == "task_events"],
            [],
            "a tab the client is not looking at must not be replayed",
        )
        self.assertEqual(
            sorted(
                str(e.get("tabId")) for e in events
                if e.get("type") == "replay_deferred"
            ),
            ["tab-new", "tab-old"],
            "every other chat-bound registry tab must be offered",
        )
        running_tabs = {
            e.get("tabId") for e in events
            if e.get("type") == "status" and e.get("running")
        }
        self.assertLessEqual({"tab-new", "tab-old"}, running_tabs)

    async def test_ready_without_running_tasks_sends_nothing(self) -> None:
        """No registered tabs -> an empty snapshot, no replays."""
        events = await self._ready_replies({"type": "ready", "tabId": "t1"})
        types = [e.get("type") for e in events]
        snaps = [e for e in events if e.get("type") == "tabs_state"]
        self.assertTrue(snaps)
        self.assertEqual(snaps[-1]["tabs"], [])
        self.assertNotIn("task_events", types)
        self.assertIn("models", types)
        self.assertIn("focusInput", types)

    async def test_ready_filters_subagents_inactive_and_dupes(self) -> None:
        """Sub-agent states never appear in the registry snapshot."""
        task_id, chat_id = self._register_running_task(
            "tab-main", "parent task", 1_500,
        )
        self._register_running_task(
            "tab-sub", "sub-agent task", 1_600,
            is_subagent=True, chat_id=chat_id,
        )
        self._register_tab("tab-main", chat_id, "parent task")

        events = await self._ready_replies({"type": "ready", "tabId": "t1"})
        snaps = [e for e in events if e.get("type") == "tabs_state"]
        self.assertTrue(snaps)
        tabs = snaps[-1]["tabs"]
        self.assertEqual([t["tabId"] for t in tabs], ["tab-main"])
        self.assertEqual(tabs[0]["chatId"], chat_id)
        self.assertEqual(tabs[0]["title"], "parent task")

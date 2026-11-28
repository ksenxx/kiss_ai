# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The tasks spoken after the voice wake word all run in one chat: the voice chat.

Driven over a real :class:`RemoteAccessServer` (the harness of
``test_server_liveness_and_run_refusals``).  The page learns the voice
chat from ``configData`` and stamps what it sends from that chat's tab
``voiceChat`` (``media/main.js``); the daemon runs each stamped task in
the voice chat, also from a tab the page opened for it a moment ago,
which nothing has bound to a chat yet.  While a task of the voice chat
runs, a stamped task is a message to it, whichever tab sends it.

No test makes a paid LLM call: the runs name a model that does not
exist, so each ends at the task runner's "No model available" guard,
after the ``clear`` that names the run's chat, and the running task is
a state held in its startup window (``_register_starting_task``).
"""

from __future__ import annotations

from typing import Any

import kiss.core.user_config as user_config
from kiss.server import agent_state
from kiss.tests.local_ws import LocalReader, LocalWriter
from kiss.tests.server.test_server_liveness_and_run_refusals import (
    _UNAVAILABLE_MODEL,
    _ServerHarness,
)


class TestVoiceChat(_ServerHarness):
    """``submit`` stamped ``voiceChat`` against the daemon's voice chat."""

    async def _chat_of_run(
        self, reader: LocalReader, writer: LocalWriter, tab_id: str, **stamp: Any,
    ) -> str:
        """Submit a task from *tab_id* and return the chat its run starts in."""
        await self._send(writer, {
            "type": "submit",
            "prompt": f"task of {tab_id}",
            "tabId": tab_id,
            "model": _UNAVAILABLE_MODEL,
            **stamp,
        })
        frames = await self._collect_frames(
            reader,
            lambda m: m.get("type") == "status"
            and m.get("running") is False
            and m.get("tabId") == tab_id,
        )
        chats = [
            f["chat_id"] for f in frames
            if f.get("type") == "clear" and f.get("tabId") == tab_id
        ]
        self.assertEqual(len(chats), 1, frames)
        return str(chats[0])

    async def _spoken_frames(
        self, reader: LocalReader, writer: LocalWriter, tab_id: str, prompt: str,
    ) -> list[dict[str, Any]]:
        """Speak *prompt* from *tab_id*; return the frames up to its echo or its run's start."""
        await self._send(writer, {
            "type": "submit",
            "prompt": prompt,
            "tabId": tab_id,
            "model": _UNAVAILABLE_MODEL,
            "voiceChat": True,
        })
        return await self._collect_frames(
            reader,
            lambda m: m.get("type") in ("prompt", "clear") and m.get("tabId") == tab_id,
        )

    async def test_spoken_tasks_share_the_chat_the_config_names(self) -> None:
        """``configData`` names the voice chat, and the tab the page asks it
        into (a ``resumeSession``) is bound to it before the chat has a
        task.  Every stamped task runs in it: two from its tab, one from a
        tab opened for it since.  A task with no stamp starts a chat of its
        own, and so does one stamped with anything but ``true``."""
        reader, writer = await self._connect()
        await self._send(writer, {"type": "getConfig"})
        reply = await self._drain_until(reader, lambda m: m.get("type") == "configData")
        voice_chat = reply["config"]["voice_chat_id"]
        self.assertTrue(voice_chat)
        self.assertEqual(voice_chat, user_config.load_config()["voice_chat_id"])

        await self._send(
            writer, {"type": "resumeSession", "chatId": voice_chat, "tabId": "tab-voice"},
        )
        await self._drain_until(
            reader, lambda m: m.get("type") == "status" and m.get("tabId") == "tab-voice",
        )
        registry = self.server._agent_server.tab_registry
        self.assertEqual(registry.bindings(), {"tab-voice": voice_chat})

        spoken = [
            await self._chat_of_run(reader, writer, tab_id, voiceChat=True)
            for tab_id in ("tab-voice", "tab-voice", "tab-voice-reopened")
        ]
        self.assertEqual(spoken, [voice_chat] * 3)

        typed = await self._chat_of_run(reader, writer, "tab-typed")
        loose = await self._chat_of_run(reader, writer, "tab-loose", voiceChat="yes")
        self.assertEqual(len({voice_chat, typed, loose}), 3)

    async def test_a_task_spoken_while_the_voice_chat_runs_is_a_message_to_its_task(self) -> None:
        """While a task of the voice chat runs, the next spoken task is a
        message to it, whichever tab sends it: one another surface opened
        for the same words, and the one the page opens for the chat once its
        tab is closed (a ``resumeSession``, which binds the tab to the chat
        on every surface).  No second task starts beside the running one,
        whose tab stays the chat's until another one is opened for it."""
        voice_chat = user_config.voice_chat_id()
        running, _ = self._register_starting_task("tab-voice", "task-voice", voice_chat)
        registry = self.server._agent_server.tab_registry
        reader, writer = await self._connect()
        await self._send(
            writer, {"type": "resumeSession", "chatId": voice_chat, "tabId": "tab-voice"},
        )

        frames = await self._spoken_frames(reader, writer, "tab-other-surface", "first")
        self.assertEqual(frames[-1].get("steer"), True, frames)
        self.assertEqual(registry.bindings(), {"tab-voice": voice_chat})
        self.assertFalse(running.frontend_closed)

        await self._send(
            writer, {"type": "resumeSession", "chatId": voice_chat, "tabId": "tab-reopened"},
        )
        frames = await self._spoken_frames(reader, writer, "tab-reopened", "second")
        self.assertEqual(frames[-1].get("steer"), True, frames)
        self.assertEqual(registry.bindings(), {"tab-reopened": voice_chat})

        self.assertEqual([str(m) for m in running.pending_user_messages], ["first", "second"])
        self.assertEqual([s.task_id for s in agent_state.snapshot()], ["task-voice"])

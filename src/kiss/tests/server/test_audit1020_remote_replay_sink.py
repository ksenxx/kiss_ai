# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a remote replay answered without ``task_events`` releases its sink.

A ``resumeSession`` forwarded to a machine registers the asking
connection as the *replay sink* of its answer (``RemoteTab.replay_sinks``,
by the ``replayId`` the remote echoes on every frame of the answer).
The remote does not always reply with ``task_events``: a chat with no
history row and nothing running gets only ``status running:false``, a
finished side channel only ``subagentDone``.  Such an answer used to
leave the sink in place, so the NEXT transcript of the tab (another
connection's resume) was delivered to the stale sink and the connection
that asked never got its transcript, its page stuck in the
"waiting for status" state (audit 2026-10-20 C5-F2).  Now every answer
ends with the remote's ``replayDone``, whatever it consisted of.

Reproduction against a real remote daemon: connection A binds a tab to
the machine with a resume of a chat the remote has no row for (reply:
``status running:false``); connection B then resumes a seeded chat into
the same tab (same machine, same stream).  B must get the
``task_events`` and A must not.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, ClassVar

from kiss.tests.local_ws import open_local_connection
from kiss.tests.server.test_audit1020_remote_replay_correlation import TAB, RemoteReplayCase


class TestRemoteReplaySinkReleased(RemoteReplayCase):
    """One local daemon, one remote daemon seeded with two finished chats.

    ``chat-seeded`` is an ordinary task; ``chat-side`` is turned into the
    finished side channel (``/ask`` answerer) of that task by setting the
    typed columns its ``extra`` is read from, so a resume of it is
    answered with ``subagentDone``.
    """

    SEED: ClassVar[list[dict[str, Any]]] = [
        {"chat_id": "chat-seeded", "task": "Seeded task", "result": "done", "task_id": "seeded-1"},
        {"chat_id": "chat-side", "task": "Side task", "result": "answered", "task_id": "side-1"},
    ]

    def _seeded(self, remote_home: Path) -> None:
        """Make ``side-1`` the finished side channel of ``seeded-1``."""
        with closing(sqlite3.connect(remote_home / "history.db", timeout=10)) as db, db:
            db.execute(
                "UPDATE task_history SET parent_task_id = 'seeded-1', is_side_channel = 1"
                " WHERE id = 'side-1'",
            )

    async def _seeded_transcript_reaches_b_only(self) -> None:
        """B resumes the seeded chat into the tab: its transcript goes to B, not A."""
        await self._send(self.conn_b, self._resume_cmd("chat-seeded"))
        events = await self._until(self.conn_b, "task_events", tabId=TAB)
        self.assertEqual(events["task"], "Seeded task")
        # A asked for nothing more: the seeded transcript must not reach
        # it.  Everything scheduled for A so far (a misrouted transcript
        # among it) precedes the reply to a request sent now.
        await self._fence(self.conn_a, forbidden=("task_events",))

    async def test_status_only_reply_releases_the_sink(self) -> None:
        """A's resume of a chat with no row is answered by a status alone."""
        await self._send(self.conn_a, self._resume_cmd("chat-empty"))
        status = await self._until(self.conn_a, "status", tabId=TAB)
        self.assertFalse(status["running"])
        await self._seeded_transcript_reaches_b_only()

    async def test_subagent_done_reply_releases_the_sink(self) -> None:
        """A's resume of a finished side channel is answered by ``subagentDone`` alone."""
        # A sub-agent's row is not found by chat id: the resume names its task.
        await self._send(self.conn_a, {**self._resume_cmd("chat-side"), "taskId": "side-1"})
        await self._until(self.conn_a, "subagentDone", tab_id=TAB)
        await self._seeded_transcript_reaches_b_only()
        # The tab shows the seeded chat now.  A surface that connects is
        # told of the tab's binding, not of the side channel's end kept
        # for the tab, which would close it there.  The machines' browser
        # pages end what a ``ready`` is answered with.
        late = await open_local_connection(self.server)
        self.addCleanup(late[1].close)
        await self._send(late, {"type": "ready"})
        told = await self._read_until(late, "browserTabs", remote=True)
        self.assertEqual(
            [m["machines"].get(TAB) for m in told if m.get("type") == "tabMachines"], ["box"],
        )
        self.assertEqual([m for m in told if m.get("type") == "subagentDone"], [])

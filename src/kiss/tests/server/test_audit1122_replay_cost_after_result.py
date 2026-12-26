# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""2026-11-22 cost audit: a reopened chat shows the row's cost after a ``result`` too.

A task that is killed while its sub-agents run keeps the ``usage_info``
of its last step as its last cost event; the orphan sweep then raises
its row by what the sub-agents spent.  ``with_synthesized_events`` appends
the row's totals to the replay of such a task, so the reopened chat's
header shows the row's cost.  It did so only for a stream without any
``result`` event.  A task that ran on after ``finish(is_continue=True)``
has a ``result`` from every session it closed, and its replay ended on
the stale figure: on 2026-11-21 a task of $3,972.21 (its row, and what
the Spend panel sums) reopened as "Cost: $3,515.19".

The rule is now what the page does: its header takes the cost of each
``usage_info`` and ``result`` event that carries one, so the replay of
a finished task ends on the row's cost whenever its last such event
shows less.  Since 2026-11-26 the sweep raises a killed row's tokens
and steps too, so the same holds for each of those two figures.

Every case is a task of a private history database: its row is written
with ``_add_task`` and its events with ``_append_chat_event``, and a
client of a loopback server reopens it with ``resumeSession``.  What is
compared is the transcript that client receives.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

import kiss.agents.sorcar.persistence as th
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import _generate_self_signed_cert, open_local_connection
from kiss.tests.persistence_helpers import redirect_db, restore_db

_FINISHED = 1795280341000

# What is compared of a replayed event: the loader and the wire add when it was recorded.
_COMPARED = (
    "type", "text", "taskId", "settings", "total_tokens", "cost", "cost_usd", "total_steps",
    "step_count",
)


def _settings(task: str) -> dict[str, Any]:
    return {"type": "task_settings", "settings": {"task_id": task}, "taskId": task}


def _usage(task: str, cost: float) -> dict[str, Any]:
    return {
        "type": "usage_info",
        "text": "",
        "taskId": task,
        "total_tokens": 1000,
        "cost": f"${cost:.4f}",
        "cost_usd": cost,
        "total_steps": 10,
    }


def _result(task: str, cost: float | None) -> dict[str, Any]:
    event: dict[str, Any] = {"type": "result", "text": "done", "taskId": task, "step_count": 10}
    if cost is not None:
        event.update(cost=f"${cost:.4f}", cost_usd=cost)
    return event


def _ran_on(task: str) -> list[dict[str, Any]]:
    """The stream of a task that closed a session at $3 and ran on to $4."""
    return [_settings(task), _usage(task, 3.0), _result(task, 3.0), _usage(task, 4.0)]


class ReplayCostAfterResult(unittest.IsolatedAsyncioTestCase):
    """The transcript a client receives when it reopens a task, for each row and stream."""

    async def asyncSetUp(self) -> None:
        # Each resource's cleanup is registered as it is acquired: a setup
        # failing half-way still restores the process-wide database.
        tmp = tempfile.mkdtemp(prefix="kiss-replay-cost-")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.addCleanup(restore_db, redirect_db(Path(tmp) / ".kiss"))
        certfile, keyfile = Path(tmp) / "cert.pem", Path(tmp) / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        remote = RemoteAccessServer(
            host="127.0.0.1", port=0, certfile=str(certfile), keyfile=str(keyfile),
            url_file=Path(tmp) / "remote-url.json",
            local_endpoint_file=Path(tmp) / "sorcar-local.json",
        )
        await remote.start_async()
        self.addAsyncCleanup(remote.stop_async)
        self.reader, self.writer = await open_local_connection(remote)
        self.addCleanup(self.writer.close)
        # Per seeded task: its chat and the totals its row was given.
        self.seeded: dict[str, tuple[str, dict[str, object]]] = {}

    def _task(
        self, cost: float, end_ts: int = _FINISHED, tokens: int = 1000, steps: int = 10,
    ) -> str:
        """Add the row of a task that holds *cost*, *tokens* and *steps*, and return its id.

        The default tokens and steps are those the events of this module show;
        an *end_ts* of 0 is the row of a task that still runs.
        """
        totals: dict[str, object] = {
            "cost": cost, "tokens": tokens, "steps": steps, "endTs": end_ts,
        }
        task, chat = th._add_task(
            "t", extra={"model": "claude-opus-5-5", "startTs": 1795255807000, **totals}
        )
        self.seeded[task] = (chat, totals)
        return task

    async def _replay(self, task: str, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Record *events* under *task*, reopen it as a client and return the transcript received.

        The task is reopened with ``resumeSession`` on a tab and a replay id
        of its own.  One 30 s deadline covers every frame up to the replay's
        ``replayDone`` (heartbeats do not restart it).  The transcript frame
        must carry the row as it was seeded; its events are returned by the
        fields of ``_COMPARED``.
        """
        for event in events:
            th._append_chat_event(event, task_id=task)
        chat, totals = self.seeded[task]
        tab, replay_id = f"tab-{task}", f"replay-{task}"
        command = {
            "type": "resumeSession", "chatId": chat, "taskId": task, "tabId": tab,
            "replayId": replay_id,
        }
        self.writer.write(json.dumps(command).encode("utf-8") + b"\n")
        await self.writer.drain()
        transcripts: list[dict[str, Any]] = []
        async with asyncio.timeout(30):
            for _ in range(500):
                line = await self.reader.readline()
                self.assertTrue(line, "the connection closed")
                frame: dict[str, Any] = json.loads(line.decode("utf-8"))
                if frame.get("type") == "replayDone" and frame.get("replayId") == replay_id:
                    break
                if frame.get("type") == "task_events" and frame.get("tabId") == tab:
                    transcripts.append(frame)
            else:
                self.fail(f"no end of the replay of {task}")
        self.assertEqual([frame["task_id"] for frame in transcripts], [task])
        row = json.loads(transcripts[0]["extra"])
        self.assertEqual({key: row[key] for key in totals}, totals)
        return [
            {key: event[key] for key in _COMPARED if key in event}
            for event in transcripts[0]["events"]
        ]

    async def test_a_killed_task_that_closed_a_session_reopens_on_the_row_cost(self) -> None:
        """The 2026-11-21 case: result of session 1, later steps, row raised by the sweep."""
        task = self._task(3972.21, tokens=1300, steps=13)
        events = [
            _settings(task), _usage(task, 3253.49), _result(task, 3253.49), _usage(task, 3515.19),
        ]

        replay = await self._replay(task, events)

        self.assertEqual(replay[:-1], events)
        self.assertEqual(
            replay[-1],
            {
                "type": "usage_info",
                "text": "",
                "taskId": task,
                "total_tokens": 1300,
                "cost": "$3972.2100",
                "cost_usd": 3972.21,
                "total_steps": 13,
            },
        )

    async def test_a_stream_that_ends_on_a_result_below_the_row_gets_the_row_cost(self) -> None:
        """A late charge after the result that left no event of its own."""
        task = self._task(5.0)
        events = [_settings(task), _usage(task, 4.0), _result(task, 4.0)]

        self.assertEqual(await self._replay(task, events), [*events, _usage(task, 5.0)])

    async def test_a_result_without_usage_events_below_the_row_gets_the_row_cost(self) -> None:
        task = self._task(5.0)
        events = [_settings(task), _result(task, 4.0)]

        self.assertEqual(await self._replay(task, events), [*events, _usage(task, 5.0)])

    async def test_a_finished_task_whose_events_show_the_row_cost_is_left_alone(self) -> None:
        a, b, c, d = (self._task(4.0) for _ in range(4))
        for task, events in (
            (a, [_settings(a), _usage(a, 4.0), _result(a, 4.0)]),
            (b, _ran_on(b)),
            (c, [_settings(c), _result(c, 4.0)]),
            # A usage event after the result (a late charge that was published).
            (d, [*_ran_on(d), _result(d, 4.0)]),
        ):
            with self.subTest(types=[event["type"] for event in events]):
                self.assertEqual(await self._replay(task, events), events)

    async def test_the_last_cost_event_decides_not_the_largest(self) -> None:
        """An older, larger figure earlier in the stream does not hide a stale end."""
        task = self._task(5.0)
        events = [_settings(task), _usage(task, 9.0), _result(task, 9.0), _usage(task, 4.0)]

        self.assertEqual(await self._replay(task, events), [*events, _usage(task, 5.0)])

    async def test_a_running_task_is_left_to_its_live_events(self) -> None:
        task = self._task(223.5, end_ts=0)
        events = _ran_on(task)

        self.assertEqual(await self._replay(task, events), events)

    async def test_a_row_below_its_events_never_lowers_the_header(self) -> None:
        for cost, tokens, steps in ((3.5, 1000, 10), (4.0, 900, 9)):
            task = self._task(cost, tokens=tokens, steps=steps)
            events = _ran_on(task)
            self.assertEqual(await self._replay(task, events), events)
        # A row above its events in one figure and below them in another raises the one alone.
        for (cost, tokens, steps), header in (
            ((3.5, 1300, 13), (4.0, 1300, 13)),
            ((4.0, 900, 13), (4.0, 1000, 13)),
            ((4.0, 1300, 9), (4.0, 1300, 10)),
        ):
            with self.subTest(row=(cost, tokens, steps)):
                task = self._task(cost, tokens=tokens, steps=steps)
                events = _ran_on(task)

                replay = await self._replay(task, events)

                self.assertEqual(replay[:-1], events)
                self.assertEqual(
                    replay[-1],
                    {
                        **_usage(task, header[0]),
                        "total_tokens": header[1],
                        "total_steps": header[2],
                    },
                )

    async def test_a_row_raised_in_tokens_or_steps_alone_reopens_on_the_row_totals(self) -> None:
        """A killed parent of sub-agents that cost nothing (a subscription CLI model).

        The sweep raises its row's tokens and steps by theirs and leaves its
        cost, so the cost alone does not tell that the stream ends stale.  The
        tokens the page shows are the usage event's, the steps the result's.
        """
        for tokens, steps in ((1300, 10), (1000, 13), (1300, 13)):
            with self.subTest(tokens=tokens, steps=steps):
                task = self._task(4.0, tokens=tokens, steps=steps)
                events = [_settings(task), _usage(task, 4.0), _result(task, 4.0)]

                replay = await self._replay(task, events)

                self.assertEqual(replay[:-1], events)
                self.assertEqual(
                    replay[-1],
                    {**_usage(task, 4.0), "total_tokens": tokens, "total_steps": steps},
                )

    async def test_events_without_a_cost_are_passed_over(self) -> None:
        """An event that sets no cost keeps the header: the one before it is compared."""
        task = self._task(4.0)
        events = [_settings(task), _usage(task, 4.0), _result(task, None)]
        self.assertEqual(await self._replay(task, events), events)
        task = self._task(223.5)
        events = [_settings(task), _usage(task, 4.0), _result(task, None)]
        self.assertEqual(await self._replay(task, events), [*events, _usage(task, 223.5)])
        # No event of the stream carries a cost: the header would show none, so the
        # replay ends on the row's totals (cost audit 2026-12-15).
        task = self._task(223.5)
        bare = [_settings(task), _result(task, None)]
        self.assertEqual(await self._replay(task, bare), [*bare, _usage(task, 223.5)])
        # The page reads a usage event without a cost field from its text, so it does
        # not show the tokens of this one.
        task = self._task(4.0)
        unread = {"type": "usage_info", "text": "", "taskId": task, "total_tokens": 1200}
        events = [_settings(task), _usage(task, 4.0), unread]
        self.assertEqual(await self._replay(task, events), events)
        task = self._task(4.0, tokens=1100)
        unread = {"type": "usage_info", "text": "", "taskId": task, "total_tokens": 1200}
        events = [_settings(task), _usage(task, 4.0), unread]
        self.assertEqual(
            await self._replay(task, events),
            [*events, {**_usage(task, 4.0), "total_tokens": 1100}],
        )

    async def test_an_older_usage_event_is_compared_by_its_text_after_a_result(self) -> None:
        """The page takes from such a text the context's size, the cost and the session's steps."""
        for tokens_text in (
            "Context: 800/200,000 tokens, Total tokens: 1,000",
            "Tokens: 800/200000",
        ):
            for row, appended in (
                ((4.0, 800, 3), None),
                ((223.5, 800, 3), (223.5, 800, 3)),
                # The row's task totals replace the context's size and the session's steps.
                ((4.0, 1000, 10), (4.0, 1000, 10)),
                ((3.0, 700, 10), (4.0, 800, 10)),
            ):
                with self.subTest(text=tokens_text, row=row):
                    cost, tokens, steps = row
                    task = self._task(cost, tokens=tokens, steps=steps)
                    text_only = {
                        "type": "usage_info",
                        "text": f"Steps: 3/100, {tokens_text}, Budget: $4.0000/$500.00, ",
                        "taskId": task,
                    }
                    events = [_settings(task), _result(task, 3.0), text_only]

                    replay = await self._replay(task, events)

                    if appended is None:
                        self.assertEqual(replay, events)
                        continue
                    self.assertEqual(replay[:-1], events)
                    self.assertEqual(
                        replay[-1],
                        {
                            **_usage(task, appended[0]),
                            "total_tokens": appended[1],
                            "total_steps": appended[2],
                        },
                    )

    async def test_a_stream_without_cost_events_still_gets_the_row_totals(self) -> None:
        """Unchanged: neither a usage_info nor a result, finished or running."""
        for end_ts in (0, _FINISHED):
            with self.subTest(end_ts=end_ts):
                task = self._task(2.5, end_ts=end_ts)

                replay = await self._replay(task, [_settings(task)])

                self.assertEqual(
                    [event["type"] for event in replay], ["task_settings", "usage_info"]
                )
                self.assertEqual(replay[-1]["cost_usd"], 2.5)


if __name__ == "__main__":
    unittest.main()

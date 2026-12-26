# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A "Reset Server" from a page that knows of no running task asks before it ends one.

The page asks its user before it sends ``serverReset`` while one of
its own tabs runs a task.  A task of another window, or one the daemon
admitted since the page looked, is not the page's to know: its click
arrives as ``serverReset`` with ``confirmed: false``, and the daemon,
which knows every task in flight, answers that connection with
``server_reset_confirm`` instead of restarting.  The page asks then,
and its OK sends ``confirmed: true``.

A real :class:`RemoteAccessServer` and real local connections.  The
restart itself is not under test: with a delay of a minute the server
is stopped, which calls the restart off, long before it would signal
this process.
"""

from __future__ import annotations

from typing import Any

import kiss.server.web_server as web_server_mod
from kiss.tests.local_ws import LocalReader, LocalWriter
from kiss.tests.server.test_server_liveness_and_run_refusals import (
    _UNAVAILABLE_MODEL,
    _ServerHarness,
)

_TAB = "tab-of-the-asking-window"
_HELD = "A restart is under way; wait for the daemon to restart."


def _asks(msg: dict[str, Any]) -> bool:
    """Whether *msg* tells the page to ask its user before the restart."""
    return msg.get("type") == "server_reset_confirm"


def _restarts(msg: dict[str, Any]) -> bool:
    """Whether *msg* is the acknowledgement of a reset that the daemon took."""
    return msg.get("type") == "notification" and msg.get("id") == "server-reset-restarting"


def _answers_the_reset(msg: dict[str, Any]) -> bool:
    """Whether *msg* is either answer to a ``serverReset``."""
    return _asks(msg) or _restarts(msg)


def _settles_the_run(msg: dict[str, Any]) -> bool:
    """Whether *msg* says what became of the run of :data:`_TAB`: refused, or run to its end."""
    return msg.get("tabId") == _TAB and msg.get("type") in ("error", "result")


def _answers_the_probe(msg: dict[str, Any]) -> bool:
    """Whether *msg* is the daemon's answer to an ``activeTasksQuery``."""
    return msg.get("type") == "activeTasksResponse"


class TestUnconfirmedReset(_ServerHarness):
    """``serverReset`` with ``confirmed: false``, with and without a task in flight."""

    async def asyncSetUp(self) -> None:
        self.addCleanup(
            setattr, web_server_mod, "_SERVER_RESET_DELAY", web_server_mod._SERVER_RESET_DELAY
        )
        web_server_mod._SERVER_RESET_DELAY = 60.0
        await super().asyncSetUp()

    async def _reset(self, reader: LocalReader, writer: LocalWriter, confirmed: bool) -> str:
        """Send a ``serverReset`` and return the type of the daemon's answer to it."""
        await self._send(writer, {"type": "serverReset", "confirmed": confirmed})
        frames = await self._collect_frames(reader, _answers_the_reset)
        self.assertTrue(frames and _answers_the_reset(frames[-1]), frames)
        return str(frames[-1]["type"])

    async def _run(self, reader: LocalReader, writer: LocalWriter) -> dict[str, Any]:
        """Send a task for :data:`_TAB` and return the frame that says what became of it."""
        await self._send(
            writer,
            {"type": "run", "prompt": "a task", "tabId": _TAB, "model": _UNAVAILABLE_MODEL},
        )
        frames = await self._collect_frames(reader, _settles_the_run)
        self.assertTrue(frames and _settles_the_run(frames[-1]), frames)
        return frames[-1]

    async def test_a_task_of_another_window_is_asked_about_first(self) -> None:
        """The asking page alone is told to ask, nothing restarts and no run is held; the
        confirmed reset then restarts, and a run sent after it is refused for the restart."""
        self._register_starting_task("tab-of-another-window", "task-of-another-window")
        other_reader, other_writer = await self._connect()
        reader, writer = await self._connect()
        self.assertEqual(await self._reset(reader, writer, False), "server_reset_confirm")
        self.assertFalse(self.server._server_reset_flag_path().exists())
        started = await self._run(reader, writer)
        self.assertEqual(started.get("type"), "result", started)
        await self._send(other_writer, {"type": "activeTasksQuery"})
        others = await self._collect_frames(other_reader, _answers_the_probe)
        self.assertEqual([frame for frame in others if _answers_the_reset(frame)], [])
        self.assertEqual(await self._reset(reader, writer, True), "notification")
        refused = await self._run(reader, writer)
        self.assertEqual((refused.get("type"), refused.get("text")), ("error", _HELD))

    async def test_an_idle_daemon_restarts_without_a_question(self) -> None:
        """With no task in flight the unconfirmed reset is taken as it is."""
        reader, writer = await self._connect()
        self.assertEqual(await self._reset(reader, writer, False), "notification")
        self.assertTrue(self.server._server_reset_flag_path().exists())
        refused = await self._run(reader, writer)
        self.assertEqual((refused.get("type"), refused.get("text")), ("error", _HELD))

    async def test_the_idle_verdict_admits_no_run_before_the_restart(self) -> None:
        """The verdict "no task in flight" and the hold are one step: a run that reaches
        admission after the verdict, before the restart is armed, is refused, not started
        and then ended by the restart."""
        reader, writer = await self._connect()
        self.assertFalse(self.server._ask_before_reset(""))
        refused = await self._run(reader, writer)
        self.assertEqual((refused.get("type"), refused.get("text")), ("error", _HELD))

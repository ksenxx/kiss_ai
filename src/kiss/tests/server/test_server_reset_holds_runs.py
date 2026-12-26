"""A task sent once the daemon has taken a "Reset Server" is refused, not started.

The daemon restarts a moment after it takes the ``serverReset`` (the
acknowledgement must reach the page first).  A task admitted in that
moment was started and then ended by the restart.

A real :class:`RemoteAccessServer` and real local connections.  The
restart itself is not under test: with a delay of a minute the server
is stopped, which calls the restart off, long before it would signal
this process.
"""

from __future__ import annotations

import asyncio
from typing import Any

import kiss.server.web_server as web_server_mod
from kiss.tests.server.test_server_liveness_and_run_refusals import (
    _UNAVAILABLE_MODEL,
    _ServerHarness,
)

_TAB = "tab-after-reset"


def _settles_the_run(msg: dict[str, Any]) -> bool:
    """Whether *msg* says what became of the run of :data:`_TAB`: refused, or run to its end."""
    return msg.get("tabId") == _TAB and msg.get("type") in ("error", "result")


def _answers_the_probe(msg: dict[str, Any]) -> bool:
    """Whether *msg* is the daemon's answer to an ``activeTasksQuery``."""
    return msg.get("type") == "activeTasksResponse"


class TestResetHoldsNewRuns(_ServerHarness):
    """The ``run`` behind a ``serverReset`` on one connection, which the daemon takes in order."""

    async def asyncSetUp(self) -> None:
        self.addCleanup(
            setattr, web_server_mod, "_SERVER_RESET_DELAY", web_server_mod._SERVER_RESET_DELAY
        )
        web_server_mod._SERVER_RESET_DELAY = 60.0
        await super().asyncSetUp()

    async def test_a_run_sent_after_the_reset_is_refused(self) -> None:
        """The run is answered with the refusal of a daemon about to restart; no task ran."""
        reader, writer = await self._connect()
        await self._send(writer, {"type": "serverReset"})
        await self._send(
            writer,
            {"type": "run", "prompt": "a task", "tabId": _TAB, "model": _UNAVAILABLE_MODEL},
        )
        frames = await self._collect_frames(reader, _settles_the_run)
        self.assertEqual(frames[-1].get("type"), "error", frames[-1])
        self.assertIn("wait for the daemon to restart", str(frames[-1].get("text")))

    async def test_an_installer_probe_does_not_shorten_the_hold_of_the_reset(self) -> None:
        """An idle probe that asks for a hold of a moment arrives after the reset; a run sent
        once that moment has passed is still refused (the probe's hold used to replace the
        reset's, and the run was started)."""
        reader, writer = await self._connect()
        await self._send(writer, {"type": "serverReset"})
        await self._send(writer, {"type": "activeTasksQuery", "holdSeconds": 0.05})
        await self._collect_frames(reader, _answers_the_probe)
        await asyncio.sleep(0.2)
        await self._send(
            writer,
            {"type": "run", "prompt": "a task", "tabId": _TAB, "model": _UNAVAILABLE_MODEL},
        )
        frames = await self._collect_frames(reader, _settles_the_run)
        self.assertEqual(frames[-1].get("type"), "error", frames[-1])
        self.assertIn("wait for the daemon to restart", str(frames[-1].get("text")))

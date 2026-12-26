# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The ``retry_after`` of an ``auth_locked`` refusal is when the lock really ends.

An IP is locked while it has :data:`_AUTH_FAIL_MAX` failed logins
within the last :data:`_AUTH_FAIL_WINDOW` seconds, so the lock ends
when the oldest of those failures leaves the window.  The refusal used
to report a full minute after the LAST failure instead: with failures
spread over 40 s the page counted down 60 s for a lock that ended
after 20.

A real ``RemoteAccessServer`` answers real WSS handshakes.  Four
earlier failures (40, 30, 20 and 10 s ago) are seeded into the
server's failure log; the fifth is a real wrong guess.  Time passing
is simulated by moving the logged failures back.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import tempfile
import time
from typing import Any
from unittest import IsolatedAsyncioTestCase

from websockets.asyncio.client import connect

from kiss.core.user_config import CONFIG_PATH, save_config
from kiss.server.web_server import _AUTH_FAIL_MAX, _AUTH_FAIL_WINDOW, RemoteAccessServer
from kiss.tests.server.conftest import FORWARDED_VISITOR, find_free_port, no_verify_ssl

_PASSWORD = "correct-horse-battery-staple"
_VISITOR_IP = FORWARDED_VISITOR["X-Forwarded-For"]


def _restore_config(original: str | None) -> None:
    """Put back the config file text *original* (``None``: there was no file)."""
    if original is not None:
        CONFIG_PATH.write_text(original)
    elif CONFIG_PATH.exists():
        CONFIG_PATH.unlink()


class TestLockoutRetryAfter(IsolatedAsyncioTestCase):
    """A locked visitor is told the real time left on its lock."""

    async def asyncSetUp(self) -> None:
        # Each resource gets its cleanup as it is acquired: unittest runs
        # cleanups even when asyncSetUp fails part-way.
        self._port = find_free_port()
        self.addCleanup(_restore_config, CONFIG_PATH.read_text() if CONFIG_PATH.exists() else None)
        save_config({"remote_password": _PASSWORD})
        work_dir = tempfile.TemporaryDirectory()
        self.addCleanup(work_dir.cleanup)
        self._server = RemoteAccessServer(
            host="127.0.0.1", port=self._port, work_dir=work_dir.name, use_tunnel=False,
        )
        await self._server.start_async()
        self.addAsyncCleanup(self._server.stop_async)

    async def _auth(self, password: str) -> dict[str, Any]:
        """Open one WSS connection, send one ``auth`` frame, return the first reply."""
        async with connect(
            f"wss://127.0.0.1:{self._port}/ws",
            ssl=no_verify_ssl(),
            additional_headers=FORWARDED_VISITOR,
        ) as ws:
            with contextlib.suppress(Exception):
                await ws.send(json.dumps({"type": "auth", "password": password}))
            reply: dict[str, Any] = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
            return reply

    def _move_lock_end(self, seconds_from_now: float) -> float:
        """Shift the visitor's logged failures so its lock ends *seconds_from_now*.

        Returns:
            The new lock end on the ``time.monotonic()`` clock.
        """
        lock_end = time.monotonic() + seconds_from_now
        failures = self._server._auth_failures[_VISITOR_IP]
        shift = lock_end - (failures[-_AUTH_FAIL_MAX] + _AUTH_FAIL_WINDOW)
        self._server._auth_failures[_VISITOR_IP] = [t + shift for t in failures]
        return lock_end

    async def _assert_locked_until(self, password: str, lock_end: float) -> None:
        """Assert a login with *password* is refused until monotonic *lock_end*.

        The server rounds the time left up at the moment it checks, which
        lies between the two timestamps around the login.
        """
        earliest = time.monotonic()
        reply = await self._auth(password)
        latest = time.monotonic()
        self.assertEqual(reply.get("type"), "auth_locked")
        self.assertGreaterEqual(reply["retry_after"], math.ceil(lock_end - latest))
        self.assertLessEqual(reply["retry_after"], math.ceil(lock_end - earliest))

    async def test_retry_after_is_when_the_oldest_failure_leaves_the_window(self) -> None:
        now = time.monotonic()
        self._server._auth_failures[_VISITOR_IP] = [
            now - age for age in (40.0, 30.0, 20.0, 10.0)
        ]
        self.assertEqual(_AUTH_FAIL_MAX, 5)

        # The lock ends 60 s after the oldest failure, 20 s from *now*.
        await self._assert_locked_until("wrong-guess", now + 20.0)

        # Shortly before the lock ends the visitor is still locked out...
        await self._assert_locked_until(_PASSWORD, self._move_lock_end(5.0))
        # ...and once it has ended the right password gets in.
        self._move_lock_end(-0.5)
        self.assertEqual((await self._auth(_PASSWORD)).get("type"), "auth_ok")

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for the IP-change watchdog debounce.

These tests reproduce the spurious-restart bug in
:meth:`kiss.server.web_server.RemoteAccessServer._watchdog`
and verify the debounce fix.

Background
----------
Before the fix, the watchdog branch that detects local-IP changes
restarted the kiss web server on **any** single tick where
``_get_local_ips()`` returned a value different from
``self._last_ips``.  The discovery helper wraps both its UDP probe
and its ``getaddrinfo`` lookup in bare ``try/except: pass`` blocks,
so any transient WiFi roam, DHCP renewal, VPN flap, or post-sleep
DNS hiccup briefly returns ``frozenset()`` — which the old code
interpreted as a real change and used to (1) close the WebSocket
server (forcing a daemon restart) and (2) poison ``_last_ips`` so
subsequent comparisons saw the wrong baseline.

The fix:

1. Treat an empty :func:`_get_local_ips` result as "discovery
   failed, skip this tick" rather than as a network change.
2. Require :data:`_IP_CHANGE_DEBOUNCE_TICKS` consecutive ticks with
   the *same* new non-empty set before acting.
3. Defer the ``_last_ips`` update until the candidate is confirmed,
   so a transient flake cannot corrupt the baseline.
4. When the baseline is empty (initial discovery failed at startup),
   adopt the first non-empty result without restarting.

The debounce decisions are driven tick by tick through
:meth:`RemoteAccessServer._watchdog_check_ip_change` on a real running
server, so every decision (and the exact threshold) is asserted; one
wiring test runs the live ``_watchdog`` loop to show that a confirmed
change ends it with the listener closed.
"""

from __future__ import annotations

import asyncio
import tempfile
from unittest import IsolatedAsyncioTestCase

import kiss.server.web_server as ws_mod
from kiss.core.user_config import CONFIG_PATH, save_config
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server._ntfy_emulator import unroutable_base_url
from kiss.tests.server.conftest import find_free_port

BASE = frozenset({"192.168.1.42"})
NEW = frozenset({"10.0.0.7"})
OTHER = frozenset({"172.20.0.5"})
EMPTY: frozenset[str] = frozenset()
TICKS = ws_mod._IP_CHANGE_DEBOUNCE_TICKS


def _restore_config(original: str | None) -> None:
    """Put the user config back as it was before the test."""
    if original is not None:
        CONFIG_PATH.write_text(original)
    else:
        CONFIG_PATH.unlink(missing_ok=True)


class _IpWatchdogTestBase(IsolatedAsyncioTestCase):
    """A real :class:`RemoteAccessServer` on ``127.0.0.1`` without its own watchdog.

    The auto-started ``_watchdog_task`` is cancelled so only the test
    feeds IP readings to the server.
    """

    async def asyncSetUp(self) -> None:
        self.addCleanup(_restore_config, CONFIG_PATH.read_text() if CONFIG_PATH.exists() else None)
        save_config({"remote_password": ""})
        work_dir = tempfile.TemporaryDirectory()
        self.addCleanup(work_dir.cleanup)
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=find_free_port(),
            work_dir=work_dir.name,
            ntfy_base_url=unroutable_base_url(),
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        task = self.server._watchdog_task
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self.server._watchdog_task = None

    def _feed(self, readings: list[frozenset[str]]) -> list[bool]:
        """Return the restart decision of each reading, fed in order."""
        return [self.server._watchdog_check_ip_change(ips) for ips in readings]

    def _assert_no_pending(self) -> None:
        self.assertIsNone(self.server._pending_ip_change)
        self.assertEqual(self.server._pending_ip_change_count, 0)


class TestDebounceDecisions(_IpWatchdogTestBase):
    """Each scripted reading sequence leads to the expected decisions."""

    async def test_transient_readings_never_restart(self) -> None:
        """An empty or one-off divergent reading, or A/B flapping, keeps the baseline."""
        flapping = [NEW, OTHER] * (2 * TICKS)
        short_run = [NEW] * (TICKS - 1)
        cases = {
            "single empty tick": [BASE, EMPTY, BASE, BASE],
            "single divergent tick": [BASE, OTHER, BASE, BASE],
            "one short of the threshold, then back": short_run + [BASE],
            # The empty tick resets the count: the second run is short too.
            "short run broken by an empty tick": short_run + [EMPTY] + short_run,
            "alternating candidates": flapping,
        }
        for name, readings in cases.items():
            with self.subTest(name):
                self.server._last_ips = BASE
                self.server._pending_ip_change = None
                self.server._pending_ip_change_count = 0
                self.assertEqual(self._feed(readings), [False] * len(readings))
                self.assertEqual(self.server._last_ips, BASE)
                self.assertTrue(self.server._ws_server.is_serving())
        self.assertEqual(self.server._pending_ip_change, OTHER)
        self.assertEqual(self.server._pending_ip_change_count, 1)
        self._feed([BASE])
        self._assert_no_pending()

    async def test_sustained_change_restarts_exactly_at_threshold(self) -> None:
        """The TICKS-th consecutive reading of the same new set closes the listener."""
        self.server._last_ips = BASE
        self.assertEqual(self._feed([NEW] * (TICKS - 1)), [False] * (TICKS - 1))
        self.assertEqual(self.server._pending_ip_change_count, TICKS - 1)
        self.assertEqual(self.server._last_ips, BASE)
        self.assertTrue(self.server._ws_server.is_serving())
        with self.assertLogs("kiss.server.web_server", level="INFO") as logs:
            self.assertTrue(self.server._watchdog_check_ip_change(NEW))
        self.assertIn("restarting server", "\n".join(logs.output))
        self.assertEqual(self.server._last_ips, NEW)
        self._assert_no_pending()
        self.assertFalse(self.server._ws_server.is_serving())

    async def test_tunnel_mode_adopts_without_restart(self) -> None:
        """A confirmed change in tunnel mode re-publishes the URLs and keeps serving."""
        self.server._last_ips = BASE
        self.server.use_tunnel = True
        self.server._republish_task = None
        self.assertEqual(self._feed([NEW] * (TICKS + 2)), [False] * (TICKS + 2))
        self.assertEqual(self.server._last_ips, NEW)
        self._assert_no_pending()
        self.assertTrue(self.server._ws_server.is_serving())
        assert self.server._republish_task is not None
        await asyncio.wait_for(self.server._republish_task, 10)

    async def test_empty_baseline_adopts_first_reading(self) -> None:
        """A server that booted before the network came up adopts the first real set."""
        self.server._last_ips = EMPTY
        self.server._republish_task = None
        self.assertEqual(self._feed([EMPTY, BASE, BASE]), [False, False, False])
        self.assertEqual(self.server._last_ips, BASE)
        self._assert_no_pending()
        self.assertTrue(self.server._ws_server.is_serving())
        assert self.server._republish_task is not None
        await asyncio.wait_for(self.server._republish_task, 10)


class TestLiveWatchdogRestarts(_IpWatchdogTestBase):
    """The live watchdog loop feeds the probe's readings to the debounce."""

    async def test_sustained_change_ends_the_watchdog(self) -> None:
        """A watchdog seeing a new IP set every tick returns with the listener closed."""
        self.server._last_ips = BASE
        self.addCleanup(setattr, ws_mod, "TUNNEL_CHECK_INTERVAL", ws_mod.TUNNEL_CHECK_INTERVAL)
        self.addCleanup(setattr, ws_mod, "_get_local_ips", ws_mod._get_local_ips)
        ws_mod.TUNNEL_CHECK_INTERVAL = 0
        ws_mod._get_local_ips = lambda: NEW  # type: ignore[assignment]
        await asyncio.wait_for(self.server._watchdog(), 60)
        self.assertEqual(self.server._last_ips, NEW)
        self.assertFalse(self.server._ws_server.is_serving())

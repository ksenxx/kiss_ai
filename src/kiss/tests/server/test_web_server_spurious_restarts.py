# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests covering the remaining spurious-restart paths.

These tests reproduce and verify the fix for four residual paths in
:mod:`kiss.server.web_server` that earlier code reviews flagged
as still capable of triggering an unnecessary server / cloudflared
restart, even after the IP-watchdog debounce was hardened:

1.  ``_probe_tunnel_ready`` returned ``False`` for *any* error
    (connection refused, parse error, schema change, slow CPU).  The
    watchdog conflated that with confirmed ``readyConnections == 0``
    and burned a fresh ``*.trycloudflare.com`` URL every ~10 minutes
    whenever the metrics loopback socket flaked.  The fix makes the
    helper return ``None`` on "unknown" and the watchdog skips that
    tick instead of counting it.

2.  ``_get_local_ips`` returned every address ``getaddrinfo`` saw,
    including link-local 169.254.0.0/16 (auto-assigned when DHCP
    drops out) and IPv4-mapped IPv6 (``::ffff:1.2.3.4``).  Either
    one could flap in and out across watchdog ticks and look like a
    real IP change.  The fix filters link-local addresses out and asks
    the resolver for ``AF_INET`` only, which rules out the mapped ones.

3.  ``_IP_CHANGE_DEBOUNCE_TICKS`` was 2 — a 60 s window is not
    enough to ride out a VPN-connect or Ethernet↔WiFi handover that
    briefly holds a new consistent IP set.  The fix raises it to 4
    (≈ 120 s) and these tests pin the new boundary.

4.  When the metrics probe was *chronically* unhealthy the watchdog
    would force-restart cloudflared, wait the startup grace, observe
    unhealthy again, force-restart again — rotating the public URL
    every ~10 minutes forever.  The fix introduces a per-restart
    exponential cool-down (60 s → 120 s → ... cap 1 h) that stops
    the loop until either the tunnel recovers or wall-clock time
    catches up.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import socket
import subprocess
import sys
import threading
import time
import unittest
from typing import Any
from unittest import IsolatedAsyncioTestCase

import pytest

import kiss.server.web_server as ws_mod
from kiss.core.user_config import CONFIG_PATH, save_config
from kiss.server.web_server import (
    _IP_CHANGE_DEBOUNCE_TICKS,
    _TUNNEL_FORCE_RESTART_COOLDOWN_INITIAL,
    _TUNNEL_FORCE_RESTART_COOLDOWN_MAX,
    _TUNNEL_FORCE_RESTART_RESET_AFTER_HEALTHY,
    _TUNNEL_STARTUP_GRACE,
    _TUNNEL_UNHEALTHY_LIMIT_QUICK,
    RemoteAccessServer,
    _get_local_ips,
)
from kiss.tests.conftest import nproc_limit_lowered_to_one, thread_start_can_be_starved
from kiss.tests.server.pause import Pause


def _config_with_password() -> str | None:
    """Configure a remote password; return the prior config text.

    The watchdog terminates a tracked tunnel when ``remote_password``
    is empty, so every test simulating a live tunnel must configure
    one first.
    """
    orig = CONFIG_PATH.read_text() if CONFIG_PATH.exists() else None
    save_config({"remote_password": "test-secret-tunnel"})
    return orig


def _restore_config(orig: str | None) -> None:
    """Restore the config text saved by :func:`_config_with_password`."""
    if orig is None:
        CONFIG_PATH.unlink(missing_ok=True)
    else:
        CONFIG_PATH.write_text(orig)


def _reap(proc: subprocess.Popen[str]) -> None:
    """End a stand-in started by :func:`_spawn_tunnel_stand_in`: close its stdin, then kill."""
    assert proc.stdin is not None
    proc.stdin.close()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _spawn_tunnel_stand_in(test: unittest.TestCase) -> subprocess.Popen[str]:
    """Start a child that lives until its stdin closes, reaped at *test*'s cleanup."""
    proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    test.addCleanup(_reap, proc)
    return proc


class _WatchdogTest(IsolatedAsyncioTestCase):
    """A server tracking a live stand-in tunnel past its startup grace.

    The metrics probe answers :attr:`probe_result`; a live tunnel
    implies a configured password, as the watchdog terminates a
    tracked tunnel when ``remote_password`` is empty.
    """

    probe_result: bool | None = False

    async def asyncSetUp(self) -> None:
        self.addCleanup(_restore_config, _config_with_password())
        self.addCleanup(
            setattr, ws_mod, "_probe_tunnel_ready", ws_mod._probe_tunnel_ready,
        )
        ws_mod._probe_tunnel_ready = self._probe  # type: ignore[assignment]
        self.server = RemoteAccessServer(use_tunnel=False)
        self.server._loop = asyncio.get_running_loop()
        self.addCleanup(setattr, self.server, "_tunnel_proc", None)
        self._proc = self.adopt_stand_in()
        self.server._tunnel_unhealthy_ticks = 0
        self.restart_calls: list[float] = []

    def _probe(self, _port: int) -> bool | None:
        return self.probe_result

    def adopt_stand_in(self) -> subprocess.Popen[str]:
        """Track a fresh stand-in as the server's tunnel, past its startup grace.

        Returns:
            The stand-in process.
        """
        proc = _spawn_tunnel_stand_in(self)
        self.server._tunnel_proc = proc
        self.server._tunnel_metrics_port = 1
        self.server._tunnel_started_at = time.monotonic() - _TUNNEL_STARTUP_GRACE - 1
        return proc

    async def record_restart(self) -> None:
        """Stand in for ``_restart_tunnel_url``: record the call."""
        self.restart_calls.append(time.monotonic())


@pytest.mark.usefixtures("signed_in")
class TestUnreachableMetricsDoesNotCountAsUnhealthy(_WatchdogTest):
    """The "metrics endpoint unreachable" path must NOT count as unhealthy.

    Reproduces the chief remaining quick-tunnel URL-rotation cause: a
    momentarily-unreachable ``/ready`` endpoint (post-sleep socket
    rebind, slow CPU after wake, transient loopback glitch) used to
    increment ``_tunnel_unhealthy_ticks`` exactly like a confirmed
    deregistration.  After the fix, an ``UNKNOWN`` probe result is a
    no-op for the unhealthy counter and the public URL is preserved.
    """

    probe_result = None

    async def test_unknown_state_is_a_noop(self) -> None:
        """Many consecutive ``UNKNOWN`` probes must not trigger any restart."""
        for _ in range(_TUNNEL_UNHEALTHY_LIMIT_QUICK + 5):
            await self.server._check_and_restart_tunnel()
        self.assertEqual(self.server._tunnel_unhealthy_ticks, 0)
        self.assertIsNotNone(self.server._tunnel_proc)
        assert self.server._tunnel_proc is not None
        self.assertIsNone(self.server._tunnel_proc.poll())
        self.assertEqual(self.server._tunnel_force_restart_count, 0)
        self.assertEqual(
            self.server._tunnel_force_restart_next_allowed, 0.0,
        )


@pytest.mark.usefixtures("signed_in")
class TestConfirmedZeroStillRestarts(_WatchdogTest):
    """A confirmed ``readyConnections == 0`` must still drive a force-restart.

    The tri-valued probe is only a no-op for ``None`` (unknown).  A
    deterministic ``False`` (the canonical "edge deregistered"
    signal) must continue to advance the unhealthy counter and, on
    reaching the limit, force-restart cloudflared.
    """

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.server._restart_tunnel_url = self.record_restart  # type: ignore[method-assign]

    async def test_confirmed_zero_increments_and_restarts(self) -> None:
        """``False`` (confirmed) increments ticks; at the limit, restart fires."""
        for _ in range(_TUNNEL_UNHEALTHY_LIMIT_QUICK):
            await self.server._check_and_restart_tunnel()
        self.assertEqual(len(self.restart_calls), 1)
        self.assertIsNotNone(self._proc.poll())
        self.assertEqual(self.server._tunnel_force_restart_count, 1)
        self.assertGreater(
            self.server._tunnel_force_restart_next_allowed,
            time.monotonic(),
        )


class TestLinkLocalAndMappedIpsFiltered(unittest.TestCase):
    """``_get_local_ips`` must drop link-local 169.254/16 and never see ::ffff: mappings.

    These flap in and out across DHCP renewals / dual-stack
    address-family oscillations and would otherwise look like real
    IP changes to the watchdog.
    """

    def setUp(self) -> None:
        self.addCleanup(setattr, socket, "getaddrinfo", socket.getaddrinfo)
        self.addCleanup(setattr, socket, "socket", socket.socket)

        class _NoUdpSocket:
            def __init__(self, *_args: object, **_kwargs: object) -> None:
                raise OSError("UDP discovery disabled in test")

        setattr(socket, "socket", _NoUdpSocket)  # noqa: B010
        # Registered last, so its lookup threads end before the socket
        # functions they call are restored.
        _use_private_hostname_lookup(self)

    def test_link_local_excluded(self) -> None:
        """A link-local address must not appear in the result."""

        def fake_getaddrinfo(
            _host: str, _port: object, _family: object,
        ) -> list[tuple[object, object, object, str, tuple[str, int]]]:
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 0, "",
                 ("192.168.1.42", 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 0, "",
                 ("169.254.10.5", 0)),
            ]

        setattr(socket, "getaddrinfo", fake_getaddrinfo)  # noqa: B010
        ips = _get_local_ips()
        self.assertIn("192.168.1.42", ips)
        self.assertNotIn("169.254.10.5", ips)

    def test_ipv4_mapped_ipv6_excluded(self) -> None:
        """Mapped ``::ffff:1.2.3.4`` addresses are excluded at the source.

        The hostname lookup asks for ``AF_INET`` only, so the resolver
        can never hand back an IPv6 (mapped or not) sockaddr; there is
        no string filter for the ``::ffff:`` prefix any more.
        """
        families: list[object] = []

        def fake_getaddrinfo(
            _host: str, _port: object, family: object,
        ) -> list[tuple[object, object, object, str, tuple[str, int]]]:
            families.append(family)
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 0, "",
                 ("10.0.0.7", 0)),
            ]

        setattr(socket, "getaddrinfo", fake_getaddrinfo)  # noqa: B010
        ips = _get_local_ips()
        self.assertEqual(ips, frozenset({"10.0.0.7"}))
        self.assertEqual(families, [socket.AF_INET])

    def test_only_link_local_yields_empty_set(self) -> None:
        """If every discovered address is link-local, the result is empty.

        An empty set is the canonical "no information" signal the
        watchdog already treats as no-op; this is the *right*
        behaviour during a captive-portal / DHCP-pending window so
        the watchdog does not see a "change" event.
        """

        def fake_getaddrinfo(
            _host: str, _port: object, _family: object,
        ) -> list[tuple[object, object, object, str, tuple[str, int]]]:
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 0, "",
                 ("169.254.10.5", 0)),
            ]

        setattr(socket, "getaddrinfo", fake_getaddrinfo)  # noqa: B010
        ips = _get_local_ips()
        self.assertEqual(ips, frozenset())


def _join_hostname_lookups() -> None:
    """Wait (bounded) for every running hostname lookup thread to end."""
    for thread in threading.enumerate():
        if thread.name == "hostname-lookup":
            thread.join(10)
            assert not thread.is_alive(), "a hostname lookup outlived its test"


def _use_private_hostname_lookup(test: unittest.TestCase) -> None:
    """Give *test* a fresh ``_HOSTNAME_LOOKUP``, its last answer shared with no other test.

    The shared one is put back untouched once the test's lookup
    threads have ended.
    """
    _join_hostname_lookups()
    test.addCleanup(setattr, ws_mod, "_HOSTNAME_LOOKUP", ws_mod._HOSTNAME_LOOKUP)
    test.addCleanup(_join_hostname_lookups)
    ws_mod._HOSTNAME_LOOKUP = ws_mod._HostnameLookup()


_EARLIER_ANSWER = "192.0.2.7"  # TEST-NET-1: never this host's own address


def _resolves_own_name(frame_locals: dict[str, Any]) -> bool:
    """Whether a ``socket.getaddrinfo`` frame looks up this host's own name."""
    return bool(frame_locals.get("host") == socket.gethostname())


class TestStalledResolverDoesNotHoldTheCaller(unittest.TestCase):
    """``_get_local_ips`` waits a bounded time for the host name's lookup.

    ``getaddrinfo`` takes no timeout: a resolver that never answers
    used to keep the daemon's start (before any listener was bound)
    and every watchdog tick for good.
    """

    def setUp(self) -> None:
        _use_private_hostname_lookup(self)
        # The answer of a lookup that finished earlier, seeded rather
        # than resolved: a real baseline lookup slower than the bounded
        # wait would change the cache after the test read it.
        ws_mod._HOSTNAME_LOOKUP._ips = frozenset({_EARLIER_ANSWER})

    def test_callers_return_and_share_one_lookup(self) -> None:
        # The real lookup is held inside ``socket.getaddrinfo`` (the
        # stdlib's Python wrapper), as by a resolver that never answers.
        with (
            Pause(socket.getaddrinfo.__code__, _resolves_own_name) as pause,
            concurrent.futures.ThreadPoolExecutor(2) as pool,
        ):
            calls = [pool.submit(_get_local_ips) for _ in range(2)]
            try:
                results = [call.result(timeout=10) for call in calls]
            finally:
                lookups = [t for t in threading.enumerate() if t.name == "hostname-lookup"]
                pause.release()
        for lookup in lookups:
            lookup.join(10)
        self.assertTrue(pause.paused.is_set())
        # Both callers got the addresses of the last lookup that
        # finished, and the second waited for the first's lookup rather
        # than start its own: a dead resolver holds one thread.
        self.assertIn(_EARLIER_ANSWER, results[0])
        self.assertEqual(results[1], results[0])
        self.assertEqual(len(lookups), 1)

    @pytest.mark.skipif(not thread_start_can_be_starved(), reason="Thread.start cannot be starved")
    def test_no_thread_for_the_lookup_leaves_the_last_answer(self) -> None:
        """A lookup thread that cannot start used to raise out of the daemon's start."""
        with nproc_limit_lowered_to_one():
            starved = ws_mod._HOSTNAME_LOOKUP.ips(), _get_local_ips()
        self.assertEqual(starved[0], frozenset({_EARLIER_ANSWER}))
        self.assertIn(_EARLIER_ANSWER, starved[1])


class TestIpDebounceTickConstant(unittest.TestCase):
    """The debounce constant must be at least 4 ticks (≈ 120 s)."""

    def test_debounce_is_at_least_four_ticks(self) -> None:
        """A VPN-connect / Ethernet↔WiFi handover that briefly holds a
        new consistent IP set for ≥ 60 s should *not* restart the
        server.  Earlier code used 2 ticks (60 s); the fix tightens
        this to at least 4."""
        self.assertGreaterEqual(_IP_CHANGE_DEBOUNCE_TICKS, 4)


@pytest.mark.usefixtures("signed_in")
class TestChronicMetricsFlakeCoolsDown(_WatchdogTest):
    """A chronically-flaky ``/ready`` endpoint must not loop force-restarts.

    Reproduces the worst remaining failure mode: a cloudflared whose
    metrics endpoint *successfully* returns ``readyConnections == 0``
    on every probe (so the result is ``False``, not ``None``).
    Without a cool-down, the watchdog would force-restart cloudflared,
    spawn a fresh quick-tunnel URL, observe it as unhealthy again,
    force-restart again — rotating ``*.trycloudflare.com`` URLs
    every ~10 minutes forever.  After the fix, the first force-restart
    starts a 60 s cool-down that doubles on each subsequent attempt
    so wall-clock-bounded test runs see at most one URL rotation.
    """

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.server._restart_tunnel_url = self._respawn_unhealthy  # type: ignore[method-assign]

    async def _respawn_unhealthy(self) -> None:
        """Simulate a successful respawn that is *also* immediately unhealthy."""
        await self.record_restart()
        self.adopt_stand_in()

    async def test_force_restart_loop_is_bounded_by_cooldown(self) -> None:
        """A second crossing of the unhealthy limit inside the cool-down does not restart.

        The first crossing restarts and starts the 60 s initial
        cool-down; the ticks of one more crossing take far less than
        that, so the cool-down is still outstanding when the limit is
        crossed again.  Without it the watchdog restarts twice.
        """
        for _ in range(_TUNNEL_UNHEALTHY_LIMIT_QUICK):
            await self.server._check_and_restart_tunnel()
        self.assertEqual(len(self.restart_calls), 1)
        cooldown_end = self.server._tunnel_force_restart_next_allowed
        for _ in range(_TUNNEL_UNHEALTHY_LIMIT_QUICK):
            await self.server._check_and_restart_tunnel()
        self.assertLess(time.monotonic(), cooldown_end, "the cool-down expired mid-test")
        self.assertEqual(
            len(self.restart_calls), 1,
            f"Expected exactly one force-restart within the initial "
            f"cool-down window; got {len(self.restart_calls)}.  Without "
            f"the cool-down a chronically-unhealthy metrics endpoint "
            f"rotates `*.trycloudflare.com` URLs every ~10 minutes "
            f"forever.",
        )
        self.assertEqual(self.server._tunnel_force_restart_count, 1)
        self.assertGreater(
            self.server._tunnel_force_restart_next_allowed,
            time.monotonic(),
        )

    async def test_cooldown_resets_after_sustained_healthy(self) -> None:
        """A long healthy streak after a force-restart resets the ladder.

        After a force-restart the cool-down counter advances.  Once
        the replacement cloudflared has been *continuously* healthy
        for at least :data:`_TUNNEL_FORCE_RESTART_RESET_AFTER_HEALTHY`
        seconds, an unrelated future flake should not inherit the
        elevated cool-down — the counter must reset to 0.
        """
        self.server._tunnel_force_restart_count = 3
        self.server._tunnel_force_restart_next_allowed = (
            time.monotonic() - 1
        )
        self.server._tunnel_started_at = (
            time.monotonic()
            - _TUNNEL_FORCE_RESTART_RESET_AFTER_HEALTHY
            - 5
        )
        self.probe_result = True

        await self.server._check_and_restart_tunnel()

        self.assertEqual(self.server._tunnel_force_restart_count, 0)
        self.assertEqual(
            self.server._tunnel_force_restart_next_allowed, 0.0,
        )

    async def test_cooldown_schedule_is_exponential(self) -> None:
        """Each consecutive force-restart doubles the cool-down.

        Drives the cool-down arithmetic in isolation: pre-seed
        ``_tunnel_force_restart_count`` and ``_tunnel_unhealthy_ticks``
        at the limit, clear the cool-down (so this tick can fire),
        run one ``_check_and_restart_tunnel``, and check the new
        ``_tunnel_force_restart_next_allowed`` matches the expected
        exponential delay.
        """
        for previous_count, expected_delay in (
            (0, _TUNNEL_FORCE_RESTART_COOLDOWN_INITIAL),
            (1, _TUNNEL_FORCE_RESTART_COOLDOWN_INITIAL * 2),
            (2, _TUNNEL_FORCE_RESTART_COOLDOWN_INITIAL * 4),
            (10, _TUNNEL_FORCE_RESTART_COOLDOWN_MAX),
        ):
            with self.subTest(previous_count=previous_count):
                self.server._tunnel_force_restart_count = previous_count
                self.server._tunnel_force_restart_next_allowed = 0.0
                self.server._tunnel_unhealthy_ticks = (
                    _TUNNEL_UNHEALTHY_LIMIT_QUICK - 1
                )
                self.adopt_stand_in()

                before = time.monotonic()
                await self.server._check_and_restart_tunnel()
                after = time.monotonic()

                self.assertEqual(
                    self.server._tunnel_force_restart_count,
                    previous_count + 1,
                )
                self.assertGreaterEqual(
                    self.server._tunnel_force_restart_next_allowed,
                    before + expected_delay - 0.5,
                )
                self.assertLessEqual(
                    self.server._tunnel_force_restart_next_allowed,
                    after + expected_delay + 0.5,
                )


if __name__ == "__main__":
    unittest.main()

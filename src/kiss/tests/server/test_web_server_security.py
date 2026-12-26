# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for the six HIGH-severity security fixes in web_server.py.

Each test exercises real network sockets, real subprocesses, and the
real ``RemoteAccessServer`` / ``_authenticate_ws`` / ``_spawn_cloudflared``
/ ``tls_certs.issue_server_cert`` / ``_read_url_from_stderr`` code paths
without mocks or test doubles.  The tests are designed to fail if any
of the six fixes is reverted, and pass with the fixes applied.

Coverage:

* H1 — auth-open-by-default: cloudflared tunnel must NOT start when
  ``remote_password`` is empty.
* H2 — ``cloudflared`` stdout pipe must be ``DEVNULL`` so a chatty
  child cannot deadlock on a full pipe buffer.
* H3 — password-hash compare must use :func:`hmac.compare_digest`
  (constant-time), not plain ``!=``.
* H4 — repeated wrong-password attempts from the same source must
  trigger an IP-based rate limit so brute-force is bounded.
* H5 — auto-generated TLS private key must be mode ``0600`` and the
  TLS directory mode ``0700``.
* H6 — when ``_read_url_from_stderr`` times out, the daemon reader
  thread must terminate at its next iteration instead of running
  until process shutdown.
"""

from __future__ import annotations

import asyncio
import json
import os
import ssl
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from kiss.core.user_config import save_config
from kiss.server import web_server as ws_mod
from kiss.server.web_server import (
    RemoteAccessServer,
    _parse_quick_tunnel_url,
    _read_url_from_stderr,
)
from kiss.tests.conftest import posix_only
from kiss.tests.local_ws import _generate_self_signed_cert
from kiss.tests.server._ntfy_emulator import unroutable_base_url
from kiss.tests.server.conftest import (
    FORWARDED_VISITOR,
    environ,
    find_free_port,
    no_verify_ssl,
)


class _FakeCloudflaredTest(IsolatedAsyncioTestCase):
    """A started daemon whose ``PATH`` finds a fake ``cloudflared`` bash script first."""

    async def start_server(self, script: str, *, use_tunnel: bool) -> None:
        """Install *script* as ``cloudflared`` and start ``self.server``.

        Each step's cleanup is registered before the next can fail; they
        run in reverse, so ``stop_async`` kills the tunnel child (off the
        loop) before ``PATH`` comes back and the directories go.
        """
        tool_dir = self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        cf = os.path.join(tool_dir, "cloudflared")
        Path(cf).write_text(script)
        os.chmod(cf, 0o755)
        work_dir = self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        self.enterContext(environ(PATH=tool_dir + ":" + os.environ.get("PATH", "")))
        self.port = find_free_port()
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=self.port, use_tunnel=use_tunnel, work_dir=work_dir,
            ntfy_base_url=unroutable_base_url(),
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()


class TestH1NoTunnelWithoutPassword(IsolatedAsyncioTestCase):
    """The cloudflared tunnel must not start when remote_password is empty."""

    async def asyncSetUp(self) -> None:
        save_config({"remote_password": ""})
        work_dir = self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        self.port = find_free_port()
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=self.port, use_tunnel=True, work_dir=work_dir,
            ntfy_base_url=unroutable_base_url(),
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    @pytest.mark.slow
    async def test_tunnel_proc_is_none_when_no_password(self) -> None:
        """No cloudflared subprocess is spawned when remote_password is empty."""
        self.assertIsNone(self.server._tunnel_proc)

    @pytest.mark.slow
    async def test_active_url_is_local_only(self) -> None:
        """Without a password the active URL is the local URL, not a tunnel URL."""
        self.assertEqual(self.server._active_url, self.server._local_url)

    @pytest.mark.slow
    async def test_watchdog_does_not_start_tunnel_without_password(self) -> None:
        """The watchdog tick must also refuse to spawn the tunnel."""
        self.server._tunnel_proc = None
        self.server._tunnel_next_retry = 0.0
        self.server.use_tunnel = True
        await self.server._check_and_restart_tunnel()
        self.assertIsNone(self.server._tunnel_proc)


@posix_only("fake cloudflared on PATH is a bash script")
@pytest.mark.usefixtures("signed_in")
class TestH1TunnelStartsWhenPasswordSet(_FakeCloudflaredTest):
    """Symmetric check: with a password set and somebody signed in, the tunnel-start path runs."""

    async def asyncSetUp(self) -> None:
        save_config({"remote_password": "real-secret"})
        await self.start_server(
            "#!/bin/bash\n"
            'echo "INF https://h1-ok.trycloudflare.com" >&2\n'
            "exec sleep 60\n",
            use_tunnel=True,
        )

    async def test_tunnel_proc_started_when_password_set(self) -> None:
        """A cloudflared child process IS spawned once a password is configured."""
        self.assertIsNotNone(self.server._tunnel_proc)
        self.assertEqual(
            self.server._active_url, "https://h1-ok.trycloudflare.com",
        )



@posix_only("fake cloudflared on PATH is a bash script")
class TestH2StdoutDevnull(_FakeCloudflaredTest):
    """``_spawn_cloudflared`` must not connect cloudflared's stdout to a pipe."""

    async def asyncSetUp(self) -> None:
        save_config({"remote_password": "pw"})
        await self.start_server(
            "#!/bin/bash\n"
            "yes 'STDOUT_FLOOD_LINE_FOR_H2_TEST' | head -c 262144\n"
            'echo "INF https://h2-ok.trycloudflare.com" >&2\n'
            "exec sleep 30\n",
            use_tunnel=False,
        )

    async def test_stdout_attribute_is_none(self) -> None:
        """``proc.stdout`` is None when stdout is DEVNULL'd in Popen.

        With ``stdout=subprocess.PIPE`` (the bug), proc.stdout is a
        readable file object.  With ``stdout=subprocess.DEVNULL`` (the
        fix), proc.stdout is None.
        """
        url = await asyncio.get_event_loop().run_in_executor(
            None, self.server._start_quick_tunnel,
        )
        self.assertIsNotNone(self.server._tunnel_proc)
        assert self.server._tunnel_proc is not None
        self.assertIsNone(
            self.server._tunnel_proc.stdout,
            "cloudflared stdout must be DEVNULL, not a PIPE",
        )
        self.assertEqual(url, "https://h2-ok.trycloudflare.com")

    async def test_chatty_stdout_does_not_deadlock(self) -> None:
        """The stdout flood does not block tunnel start.

        Even though the fake cloudflared writes >256 KiB to stdout
        (more than the ~64 KiB pipe buffer), `_start_quick_tunnel`
        completes promptly because nothing is blocking on stdout.
        """
        loop = asyncio.get_event_loop()
        start = time.monotonic()
        url = await asyncio.wait_for(
            loop.run_in_executor(None, self.server._start_quick_tunnel),
            timeout=20,
        )
        elapsed = time.monotonic() - start
        self.assertEqual(url, "https://h2-ok.trycloudflare.com")
        self.assertLess(elapsed, 10, "tunnel start should be fast")


class TestH3CompareDigestActuallyCalled(IsolatedAsyncioTestCase):
    """Behavioural check: monkey-patch compare_digest and confirm it's invoked."""

    async def asyncSetUp(self) -> None:
        save_config({"remote_password": "right-password"})
        work_dir = self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        self.port = find_free_port()
        self.server = RemoteAccessServer(host="127.0.0.1", port=self.port, work_dir=work_dir)
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    async def test_compare_digest_invoked_during_auth(self) -> None:
        """Auth with a wrong password invokes hmac.compare_digest on the stored password."""
        import hmac as hmac_mod

        original = hmac_mod.compare_digest
        calls: list[tuple[bytes, bytes]] = []

        def _spy(a: bytes, b: bytes) -> bool:  # type: ignore[override]
            calls.append((a, b))
            return original(a, b)

        hmac_mod.compare_digest = _spy  # type: ignore[assignment]
        try:
            async with connect(
                f"ws://127.0.0.1:{self.port}/ws", additional_headers=FORWARDED_VISITOR,
            ) as ws:
                await ws.send(
                    json.dumps({"type": "auth", "password": "wrong-password"}),
                )
                resp = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                self.assertEqual(resp["type"], "auth_required")
        finally:
            hmac_mod.compare_digest = original  # type: ignore[assignment]

        self.assertIn(
            (b"wrong-password", b"right-password"), calls,
            "compare_digest must compare the typed password with the stored one",
        )



class TestH4AuthRateLimit(IsolatedAsyncioTestCase):
    """Repeated wrong-password attempts must trigger a per-IP cool-down."""

    async def asyncSetUp(self) -> None:
        save_config({"remote_password": "secret-h4"})
        work_dir = self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        self.port = find_free_port()
        self.server = RemoteAccessServer(host="127.0.0.1", port=self.port, work_dir=work_dir)
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    async def _try_auth(
        self, password: str, visitor: str = FORWARDED_VISITOR["X-Forwarded-For"],
    ) -> str:
        """Attempt auth as the relayed *visitor*, return the response 'type' or 'closed'."""
        return await self._try_frame(json.dumps({"type": "auth", "password": password}), visitor)

    async def _try_frame(
        self, raw: str, visitor: str = FORWARDED_VISITOR["X-Forwarded-For"],
    ) -> str:
        """Send *raw* as the first frame of *visitor*, return the reply's ``type`` or ``"closed"``.

        Only the established session's close counts as ``"closed"``: a
        failed handshake, a silent server (30 s) or a reply that is no
        JSON object fails the test.
        """
        async with connect(
            f"wss://127.0.0.1:{self.port}/ws", ssl=no_verify_ssl(),
            close_timeout=2, additional_headers={"X-Forwarded-For": visitor},
        ) as ws:
            await ws.send(raw)
            try:
                reply = await asyncio.wait_for(ws.recv(), timeout=30)
            except ConnectionClosed:
                return "closed"
        return str(json.loads(reply)["type"])

    async def test_rate_limit_kicks_in_after_max_failures(self) -> None:
        """After _AUTH_FAIL_MAX failures, new connections are rejected.

        The lockout is re-checked after every recorded failure, so the
        guess that crosses the brute-force threshold is itself denied its
        remaining retry (``auth_locked``) instead of being re-prompted.
        """
        for i in range(ws_mod._AUTH_FAIL_MAX - 1):
            resp = await self._try_auth("wrong-password")
            self.assertEqual(
                resp, "auth_required",
                f"attempt {i}: expected auth_required, got {resp!r}",
            )

        resp = await self._try_auth("wrong-password")
        self.assertEqual(
            resp, "auth_locked",
            "the threshold-crossing guess must be locked, not re-prompted",
        )

        resp = await self._try_auth("wrong-password")
        self.assertEqual(
            resp, "auth_locked",
            "after lockout the socket must be refused without prompting",
        )

    async def test_a_first_frame_that_is_no_object_closes_without_a_failure(self) -> None:
        """A JSON array or a non-JSON frame is no credential: the socket is closed.

        Neither counts as a failed guess (there was none), so the
        password prompt afterwards is still the ordinary one.
        """
        for raw in ("[]", "42", "not json"):
            self.assertEqual(await self._try_frame(raw), "closed")
        self.assertEqual(await self._try_auth("wrong-password"), "auth_required")

    async def test_correct_password_locked_out_too(self) -> None:
        """Even the correct password is refused while locked out (per-IP).

        The daemon reads the locked peer's first frame (a local token
        would still be honoured) before it answers ``auth_locked``.
        """
        for _ in range(ws_mod._AUTH_FAIL_MAX - 1):
            self.assertEqual(await self._try_auth("wrong-password"), "auth_required")
        self.assertEqual(await self._try_auth("wrong-password"), "auth_locked")

        self.assertEqual(await self._try_auth("secret-h4"), "auth_locked")

    async def test_the_addresses_of_one_ipv6_64_share_one_lockout(self) -> None:
        """Wrong guesses from different addresses of one IPv6 /64 lock that /64.

        A host is routinely given a whole /64: counted per address it
        would have ``_AUTH_FAIL_MAX`` guesses for each of its 2**64
        addresses.  The guess that crosses the threshold, one more, and
        the right password, each from another address of the /64, are
        refused; the /64 next to it is not locked.
        """
        hosts = [f"2001:db8:5:6::{n:x}" for n in range(1, ws_mod._AUTH_FAIL_MAX + 3)]
        for visitor in hosts[: ws_mod._AUTH_FAIL_MAX - 1]:
            self.assertEqual(await self._try_auth("wrong-password", visitor), "auth_required")
        for visitor in hosts[ws_mod._AUTH_FAIL_MAX - 1 : -1]:
            self.assertEqual(await self._try_auth("wrong-password", visitor), "auth_locked")
        self.assertEqual(await self._try_auth("secret-h4", hosts[-1]), "auth_locked")
        self.assertEqual(len(self.server._auth_failures), 1, "one /64 is one entry")
        self.assertEqual(await self._try_auth("secret-h4", "2001:db8:5:7::1"), "auth_ok")

    async def test_an_address_counts_once_however_it_is_written(self) -> None:
        """The spellings of one address share its lockout; its neighbour has its own.

        ``::ffff:198.51.100.7`` is how a dual-stack socket names the IPv4
        peer ``198.51.100.7``; an IPv6 address may be written out, in
        capitals, with a zone id or in brackets.  Text that is no address
        counts as itself.  The wrong guesses go round the spellings: the
        one that reaches ``_AUTH_FAIL_MAX`` locks, and the right password
        is refused under the last spelling.
        """
        locking = ["auth_required"] * (ws_mod._AUTH_FAIL_MAX - 1) + ["auth_locked"]
        for spellings in (
            ("198.51.100.7", "::ffff:198.51.100.7", "::FFFF:C633:6407", "0:0:0:0:0:ffff:c633:6407"),
            ("2001:db8::9:1", "2001:0DB8:0:0:0:0:9:0001", "2001:db8::9:1%eth0", "[2001:db8::9:1]"),
            ("unknown", "unknown", "unknown", "unknown"),
        ):
            with self.subTest(first=spellings[0]):
                replies = [
                    await self._try_auth("wrong-password", spellings[n % len(spellings)])
                    for n in range(ws_mod._AUTH_FAIL_MAX)
                ]
                self.assertEqual(replies, locking)
                self.assertEqual(await self._try_auth("secret-h4", spellings[-1]), "auth_locked")
        for neighbour in ("::ffff:198.51.100.8", "obfuscated"):
            self.assertEqual(await self._try_auth("secret-h4", neighbour), "auth_ok")

    async def test_record_auth_failure_tracks_per_ip(self) -> None:
        """The internal failure tracker is per-source-IP."""
        self.server._record_auth_failure("1.2.3.4")
        self.server._record_auth_failure("1.2.3.4")
        self.server._record_auth_failure("5.6.7.8")
        self.assertEqual(len(self.server._auth_failures["1.2.3.4"]), 2)
        self.assertEqual(len(self.server._auth_failures["5.6.7.8"]), 1)
        self.assertNotIn("9.9.9.9", self.server._auth_failures)
        self.server._record_auth_failure("[::ffff:1.2.3.4%eth0]")
        self.assertEqual(len(self.server._auth_failures["1.2.3.4"]), 3, "brackets, zone id")

    async def test_is_auth_locked_thresholds(self) -> None:
        """_auth_lock_remaining enforces _AUTH_FAIL_MAX within window."""
        ip = "10.0.0.1"
        for _ in range(ws_mod._AUTH_FAIL_MAX - 1):
            self.server._record_auth_failure(ip)
        self.assertEqual(self.server._auth_lock_remaining(ip), 0.0)
        self.server._record_auth_failure(ip)
        self.assertGreater(self.server._auth_lock_remaining(ip), 0.0)

    async def test_is_auth_locked_window_expiry(self) -> None:
        """Old failures outside the window do not contribute to the lock."""
        ip = "10.0.0.2"
        ancient = time.monotonic() - (ws_mod._AUTH_FAIL_WINDOW + 10)
        self.server._auth_failures[ip] = [ancient] * (ws_mod._AUTH_FAIL_MAX + 5)
        self.assertEqual(self.server._auth_lock_remaining(ip), 0.0)
        self.assertNotIn(ip, self.server._auth_failures)



@unittest.skipIf(
    sys.platform == "win32", "POSIX file modes are not meaningful on Windows",
)
class TestH5KeyFilePermissions(unittest.TestCase):
    """The generated TLS private key must be read/write only by the owner."""

    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp())
        self.cert_path = self._tmpdir / "tls" / "cert.pem"
        self.key_path = self._tmpdir / "tls" / "key.pem"

    def tearDown(self) -> None:
        import shutil

        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_key_file_is_mode_0600(self) -> None:
        """``key.pem`` is mode 0600 immediately after generation."""
        _generate_self_signed_cert(self.cert_path, self.key_path)
        mode = stat.S_IMODE(self.key_path.stat().st_mode)
        self.assertEqual(
            mode, 0o600,
            f"key.pem must be 0o600, got 0o{mode:o}",
        )

    def test_key_file_not_world_readable(self) -> None:
        """The world-readable bits must be cleared on the key."""
        _generate_self_signed_cert(self.cert_path, self.key_path)
        mode = stat.S_IMODE(self.key_path.stat().st_mode)
        self.assertEqual(mode & stat.S_IROTH, 0)
        self.assertEqual(mode & stat.S_IRGRP, 0)

    def test_tls_directory_is_mode_0700(self) -> None:
        """The TLS dir is 0700 so listing the dir is also restricted."""
        _generate_self_signed_cert(self.cert_path, self.key_path)
        dir_mode = stat.S_IMODE(self.key_path.parent.stat().st_mode)
        self.assertEqual(
            dir_mode, 0o700,
            f"tls/ must be 0o700, got 0o{dir_mode:o}",
        )

    def test_regenerate_overwrites_existing_key(self) -> None:
        """Calling generate twice replaces the key file (and stays 0600)."""
        _generate_self_signed_cert(self.cert_path, self.key_path)
        first = self.key_path.read_bytes()
        os.chmod(self.key_path, 0o644)
        _generate_self_signed_cert(self.cert_path, self.key_path)
        second = self.key_path.read_bytes()
        self.assertNotEqual(first, second, "key should be regenerated")
        mode = stat.S_IMODE(self.key_path.stat().st_mode)
        self.assertEqual(mode, 0o600)

    def test_real_kiss_tls_key_after_create_ssl_context(self) -> None:
        """End-to-end: ``_create_ssl_context`` produces a 0600 key in ~/.kiss/tls."""
        old_tls_dir = ws_mod._TLS_DIR
        ws_mod._TLS_DIR = self._tmpdir / "kiss_tls"
        try:
            ctx = ws_mod._create_ssl_context(certfile=None, keyfile=None)
            self.assertIsInstance(ctx, ssl.SSLContext)
            key = ws_mod._TLS_DIR / "key.pem"
            self.assertTrue(key.is_file())
            mode = stat.S_IMODE(key.stat().st_mode)
            self.assertEqual(mode, 0o600)
        finally:
            ws_mod._TLS_DIR = old_tls_dir



class TestH6StderrReaderCleanup(unittest.TestCase):
    """The stderr drain thread lives exactly as long as the subprocess.

    One drain thread per live ``cloudflared`` process is expected: the
    callers keep the process after the URL wait times out (metrics
    fallback / named tunnel), so the thread must keep draining stderr
    until EOF or the 64 KiB pipe fills and wedges cloudflared.  It must
    exit promptly once the subprocess dies.
    """

    def test_reader_returns_url_when_present(self) -> None:
        """Sanity: the URL is still returned correctly in the happy path."""
        proc = subprocess.Popen(
            [
                sys.executable, "-c",
                "import sys;"
                "sys.stderr.write('startup line\\n');"
                "sys.stderr.write('"
                "INF https://h6-ok.trycloudflare.com\\n');"
                "sys.stderr.flush();",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            url = _read_url_from_stderr(
                proc, _parse_quick_tunnel_url, timeout=5,
            )
            self.assertEqual(url, "https://h6-ok.trycloudflare.com")
        finally:
            proc.wait(timeout=2)

    @pytest.mark.slow
    def test_reader_keeps_draining_stderr_after_url_found(self) -> None:
        """The reader thread must keep draining stderr after finding URL.

        If the reader exits after finding the URL, cloudflared's
        stderr pipe buffer fills (~64 KiB), blocking the Go process
        and causing a tunnel restart (new URL) every ~8 minutes.
        """
        proc = subprocess.Popen(
            [
                sys.executable, "-u", "-c",
                "import sys, time\n"
                "sys.stderr.write('INF https://drain-test.trycloudflare.com\\n')\n"
                "sys.stderr.flush()\n"
                "for i in range(2000):\n"
                "    sys.stderr.write(f'log line {i} padding' + 'x' * 50 + '\\n')\n"
                "    sys.stderr.flush()\n"
                "sys.stderr.write('DONE\\n')\n"
                "sys.stderr.flush()\n",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            url = _read_url_from_stderr(
                proc, _parse_quick_tunnel_url, timeout=5,
            )
            self.assertEqual(url, "https://drain-test.trycloudflare.com")
            exit_code = proc.wait(timeout=10)
            self.assertEqual(exit_code, 0, "subprocess should exit cleanly")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=2)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

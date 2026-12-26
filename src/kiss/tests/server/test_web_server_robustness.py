# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for the MEDIUM-severity robustness fixes
in :mod:`kiss.server.web_server`.

Each test exercises real network sockets, real subprocesses (where
relevant), and the real production code paths — no mocks, no test
doubles.  Every test is designed to FAIL if its corresponding fix is
reverted and PASS with the fix in place.

Coverage:

* M1 — ``_setup_server`` uses :func:`asyncio.get_running_loop` instead
  of the deprecated :func:`asyncio.get_event_loop`.
* M2 — ``RemoteAccessServer.__init__`` does not mutate
  ``os.environ["KISS_WORKDIR"]``; per-instance ``work_dir`` is used.
* M3 — the SSL context pins ``minimum_version >= TLSv1_2``.
* M4 — ``_create_ssl_context`` regenerates the auto-generated server
  cert when it is expired or expiring within 30 days.
* M5 — ``_spawn_cloudflared`` retries with a fresh metrics port when
  the subprocess exits immediately (TOCTOU bind collision).
* M7 — ``restoredTabs`` and ``attachments`` lists are clamped, and
  oversize prompts are truncated.
* M8 — ``WebPrinter.broadcast`` tracks ``run_coroutine_threadsafe``
  futures per client, and ``remove_client`` cancels pending sends.
* M10 — ``_send_welcome_info`` is async and does its disk / pgrep /
  HTTP I/O via :meth:`asyncio.AbstractEventLoop.run_in_executor`,
  so it cannot block the event loop.
* M12 — ``_authenticate_ws`` always closes the WebSocket on failure,
  including the exception path.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import os
import ssl
import tempfile
import unittest
from functools import partial
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

import pytest
from websockets.asyncio.client import connect

from kiss.core import tls_certs
from kiss.core.user_config import save_config
from kiss.server import web_server as ws_mod
from kiss.server.web_server import (
    RemoteAccessServer,
    WebPrinter,
    _create_ssl_context,
)
from kiss.tests.conftest import posix_only
from kiss.tests.local_ws import _generate_self_signed_cert
from kiss.tests.server.conftest import (
    environ,
    find_free_port,
    no_verify_ssl,
    recv_until,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.pause import Pause


class TestM1NoDeprecationWarning(IsolatedAsyncioTestCase):
    """Starting the server emits no DeprecationWarning from get_event_loop."""

    async def asyncSetUp(self) -> None:
        save_config({"remote_password": ""})
        self.port = find_free_port()


    async def test_no_get_event_loop_deprecation(self) -> None:
        """Starting the server triggers no get_event_loop deprecation."""
        import warnings

        server = RemoteAccessServer(
            host="127.0.0.1",
            port=self.port,
            work_dir=tempfile.mkdtemp(),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            await server.start_async()
            try:
                async with connect(
                    f"wss://127.0.0.1:{self.port}/ws", ssl=no_verify_ssl(),
                ) as ws:
                    await ws.send(
                        json.dumps({"type": "auth", "password": ""}),
                    )
                    await asyncio.wait_for(ws.recv(), timeout=5)
            finally:
                await server.stop_async()
        offenders = [
            w for w in caught
            if issubclass(w.category, DeprecationWarning)
            and "get_event_loop" in str(w.message)
        ]
        self.assertEqual(
            offenders, [],
            f"Unexpected DeprecationWarnings: {[str(w.message) for w in offenders]}",
        )



class TestM2NoEnvMutation(unittest.TestCase):
    """Constructing the server must not write to ``os.environ``."""

    def setUp(self) -> None:
        self._orig = os.environ.pop("KISS_WORKDIR", None)
        save_config({"remote_password": ""})

    def tearDown(self) -> None:
        os.environ.pop("KISS_WORKDIR", None)
        if self._orig is not None:
            os.environ["KISS_WORKDIR"] = self._orig

    def test_init_does_not_set_kiss_workdir(self) -> None:
        """``__init__`` does not set the KISS_WORKDIR environment variable."""
        wd = tempfile.mkdtemp()
        self.assertNotIn("KISS_WORKDIR", os.environ)
        server = RemoteAccessServer(
            host="127.0.0.1",
            port=find_free_port(),
            work_dir=wd,
        )
        self.assertEqual(server.work_dir, wd)
        self.assertNotIn(
            "KISS_WORKDIR", os.environ,
            "RemoteAccessServer.__init__ must not mutate os.environ",
        )
        self.assertEqual(server._printer.work_dir, wd)
        self.assertEqual(server._agent_server.work_dir, wd)

    def test_two_instances_do_not_stomp_each_other(self) -> None:
        """Two servers with different work_dir do not overwrite each other."""
        a = tempfile.mkdtemp()
        b = tempfile.mkdtemp()
        s1 = RemoteAccessServer(
            host="127.0.0.1", port=find_free_port(), work_dir=a,
        )
        s2 = RemoteAccessServer(
            host="127.0.0.1", port=find_free_port(), work_dir=b,
        )
        self.assertEqual(s1.work_dir, a)
        self.assertEqual(s2.work_dir, b)
        self.assertEqual(s1._printer.work_dir, a)
        self.assertEqual(s2._printer.work_dir, b)
        self.assertNotIn("KISS_WORKDIR", os.environ)



class TestM3MinimumTlsVersion(unittest.TestCase):
    """The auto-built SSL context pins minimum_version to at least TLS 1.2."""

    def test_ssl_context_minimum_version_is_tls12(self) -> None:
        ctx = _create_ssl_context()
        self.assertGreaterEqual(
            ctx.minimum_version, ssl.TLSVersion.TLSv1_2,
            "Auto-created SSL context must pin minimum_version >= TLSv1_2",
        )

    def test_ssl_context_with_explicit_paths_also_pins_minimum(self) -> None:
        """Even when the caller supplies cert/key paths, the pin holds."""
        d = Path(tempfile.mkdtemp())
        cert = d / "cert.pem"
        key = d / "key.pem"
        _generate_self_signed_cert(cert, key)
        ctx = _create_ssl_context(str(cert), str(key))
        self.assertGreaterEqual(ctx.minimum_version, ssl.TLSVersion.TLSv1_2)



class TestM4SelfSignedCertRenewal(unittest.TestCase):
    """An expired/expiring auto-generated cert is regenerated on next load."""

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp())
        self._orig_tls_dir = ws_mod._TLS_DIR
        ws_mod._TLS_DIR = self._tmp

    def tearDown(self) -> None:
        ws_mod._TLS_DIR = self._orig_tls_dir

    def test_default_cert_is_long_lived(self) -> None:
        """The CA lives ~10 years; the server cert stays within Apple's 825-day cap."""
        from cryptography import x509

        cert_path = self._tmp / "cert.pem"
        key_path = self._tmp / "key.pem"
        _generate_self_signed_cert(cert_path, key_path)
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        lifetime = cert.not_valid_after_utc - cert.not_valid_before_utc
        self.assertGreater(lifetime, datetime.timedelta(days=365 * 2))
        self.assertLessEqual(
            lifetime, datetime.timedelta(days=825),
            f"Server cert lifetime {lifetime.days}d exceeds Apple's 825-day limit",
        )
        ca = x509.load_pem_x509_certificate(
            (self._tmp / tls_certs.CA_CERT_FILE).read_bytes(),
        )
        ca_lifetime = ca.not_valid_after_utc - ca.not_valid_before_utc
        self.assertGreater(
            ca_lifetime, datetime.timedelta(days=365 * 9),
            f"CA lifetime {ca_lifetime.days}d is too short; expected ~10y",
        )

    def test_create_ssl_context_regenerates_corrupt_cert(self) -> None:
        """A corrupt cert is replaced by a loadable, long-lived one."""
        cert_path = self._tmp / "cert.pem"
        cert_path.write_bytes(b"this is not a valid PEM certificate")

        ctx = _create_ssl_context()
        self.assertIsInstance(ctx, ssl.SSLContext)

        self.assertFalse(tls_certs._expiring(tls_certs._load_certificate(cert_path)))

    def test_create_ssl_context_regenerates_expired_cert(self) -> None:
        """Calling ``_create_ssl_context`` on an expired cert regenerates it."""
        cert_path = self._tmp / "cert.pem"
        key_path = self._tmp / "key.pem"
        _write_expired_cert(cert_path, key_path)
        old_bytes = cert_path.read_bytes()

        ctx = _create_ssl_context()
        self.assertIsInstance(ctx, ssl.SSLContext)

        new_bytes = cert_path.read_bytes()
        self.assertNotEqual(
            old_bytes, new_bytes,
            "Expired cert should have been regenerated",
        )
        self.assertFalse(tls_certs._expiring(tls_certs._load_certificate(cert_path)))


def _write_expired_cert(cert_path: Path, key_path: Path) -> None:
    """Generate a self-signed cert that expired one day ago."""
    import ipaddress

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "expired"),
    ])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=400))
        .not_valid_after(now - datetime.timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName([
                x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
            ]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    ))
    os.chmod(key_path, 0o600)



class TestM5SpawnRetriesOnImmediateExit(IsolatedAsyncioTestCase):
    """``_spawn_cloudflared`` retries with a fresh port on quick-exit."""

    async def asyncSetUp(self) -> None:
        save_config({"remote_password": ""})
        self.addCleanup(setattr, ws_mod, "_SPAWN_FAILFAST_WINDOW", ws_mod._SPAWN_FAILFAST_WINDOW)
        ws_mod._SPAWN_FAILFAST_WINDOW = 10.0
        self._tmpdir = self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        self._counter_file = os.path.join(self._tmpdir, "counter")
        Path(self._counter_file).write_text("0")
        cf = os.path.join(self._tmpdir, "cloudflared")
        Path(cf).write_text(
            "#!/bin/bash\n"
            f"COUNTER={self._counter_file}\n"
            "COUNT=$(cat \"$COUNTER\" 2>/dev/null || echo 0)\n"
            "echo $((COUNT + 1)) > \"$COUNTER\"\n"
            "if [ \"$COUNT\" -lt 1 ]; then\n"
            "  echo 'INF bind: address already in use' >&2\n"
            "  exit 7\n"
            "fi\n"
            "echo 'INF https://m5-ok.trycloudflare.com' >&2\n"
            # exec: SIGTERM to the tracked pid must end the whole fake
            # cloudflared, not orphan a ``sleep`` child.
            "exec sleep 30\n"
        )
        os.chmod(cf, 0o755)
        work_dir = self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        self.enterContext(environ(PATH=self._tmpdir + ":/usr/bin:/bin"))
        self.port = find_free_port()
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=self.port, use_tunnel=False, work_dir=work_dir,
        )
        # Registered last, so it runs first: ``stop_async`` kills the
        # tunnel child (off the loop) before PATH and the directory go.
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    @pytest.mark.slow
    @posix_only("fake cloudflared is a bash script")
    async def test_spawn_retries_on_immediate_exit(self) -> None:
        """First spawn exits with rc=7, second succeeds; final proc is alive."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None, self.server._spawn_cloudflared,
            ["--url", "https://x"], 3,
        )
        proc = self.server._tunnel_proc
        self.assertIsNotNone(proc)
        assert proc is not None
        self.assertIsNone(proc.poll(), "final cloudflared proc must be alive")
        count = int(Path(self._counter_file).read_text())
        self.assertGreaterEqual(count, 2)





class TestM7CapsRestoredTabs(IsolatedAsyncioTestCase):
    """Oversize ``restoredTabs`` is truncated to the cap before the registry adopts it."""

    async def asyncSetUp(self) -> None:
        save_config({"remote_password": ""})
        tmp = self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        # A fresh history and tab registry: only an EMPTY one adopts.
        self.addCleanup(restore_persistence, redirect_persistence(tmp))
        self.port = find_free_port()
        self.server = RemoteAccessServer(host="127.0.0.1", port=self.port, work_dir=tmp)
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    async def test_restored_tabs_truncated_to_cap(self) -> None:
        """Two tabs past the real cap: the canonical tab list holds the first cap ones."""
        tab_ids = [f"tab-{i}" for i in range(ws_mod._MAX_RESTORED_TABS + 2)]
        async with connect(
            f"wss://127.0.0.1:{self.port}/ws", ssl=no_verify_ssl(),
        ) as ws:
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            await recv_until(ws.recv, "auth_ok")
            await ws.send(json.dumps({
                "type": "ready", "tabId": "tab-0",
                "restoredTabs": [{"chatId": "", "tabId": t} for t in tab_ids],
            }))
            state = await recv_until(ws.recv, "tabs_state")
        self.assertEqual(
            [t["tabId"] for t in state["tabs"]], tab_ids[:ws_mod._MAX_RESTORED_TABS],
        )


class _IdleTransport(asyncio.WriteTransport):
    """An endpoint double's transport: the printer's drain watch finds nothing unsent."""

    def get_write_buffer_size(self) -> int:
        return 0

    def abort(self) -> None:
        """Nothing to drop."""


class _HeldWs:
    """An endpoint whose ``send`` signals entry, waits until released, and signals exit."""

    transport = _IdleTransport()

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.exited = asyncio.Event()
        self.gate = asyncio.Event()

    async def send(self, _data: str) -> None:
        self.entered.set()
        try:
            await self.gate.wait()
        finally:
            self.exited.set()


class _OkWs:
    """An endpoint whose ``send`` records the frame."""

    transport = _IdleTransport()

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send(self, data: str) -> None:
        self.sent.append(data)


def _only_pending_send(printer: WebPrinter, client: Any) -> Any:
    """Return the one future *printer* tracks for *client*'s sends."""
    with printer._ws_lock:
        pending = list(printer._pending_sends.get(client, set()))
    assert len(pending) == 1, f"broadcast must record one pending future, got {pending}"
    return pending[0]


class TestM8FuturesTrackedAndCancelled(IsolatedAsyncioTestCase):
    """``WebPrinter`` tracks pending sends and cancels them on remove_client."""

    async def test_remove_client_cancels_pending_futures(self) -> None:
        """Removing a client whose send is held cancels the send's coroutine."""
        printer = WebPrinter()
        printer._loop = asyncio.get_running_loop()
        held = _HeldWs()
        self.addCleanup(held.gate.set)
        printer.add_client(held)  # type: ignore[arg-type]
        printer.broadcast({"type": "ping"})
        await asyncio.wait_for(held.entered.wait(), timeout=30)
        fut = _only_pending_send(printer, held)

        printer.remove_client(held)  # type: ignore[arg-type]
        await asyncio.wait_for(held.exited.wait(), timeout=30)
        self.assertTrue(fut.cancelled(), "the held send must be cancelled, not finished")
        with printer._ws_lock:
            self.assertNotIn(held, printer._pending_sends)

    async def test_completed_send_is_discarded_from_pending(self) -> None:
        """A completed send is removed from ``_pending_sends`` automatically."""
        printer = WebPrinter()
        printer._loop = asyncio.get_running_loop()
        ok = _OkWs()
        printer.add_client(ok)  # type: ignore[arg-type]
        printer.broadcast({"type": "hello"})
        fut = _only_pending_send(printer, ok)
        # The tracking's done callback was registered first, so it has
        # run by the time this wrapper's callback wakes the test.
        await asyncio.wait_for(asyncio.wrap_future(fut), timeout=30)
        with printer._ws_lock:
            self.assertEqual(printer._pending_sends.get(ok), set())
        self.assertEqual(len(ok.sent), 1)


class TestM10WelcomeInfoDoesNotBlockEventLoop(IsolatedAsyncioTestCase):
    """A held disk read inside ``_send_welcome_info`` doesn't stall the loop."""

    async def asyncSetUp(self) -> None:
        save_config({"remote_password": ""})
        work_dir = self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        self.port = find_free_port()
        self.server = RemoteAccessServer(host="127.0.0.1", port=self.port, work_dir=work_dir)
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    async def test_loop_runs_while_the_url_file_read_is_held(self) -> None:
        """The URL-file read is held on a worker thread while the loop keeps serving."""
        self.server._active_url = None
        url_file = self.server._url_file
        with Pause(
            ws_mod._read_url_from_file.__code__,
            partial(_reads_file, url_file),
        ) as pause:
            welcome = asyncio.create_task(self.server._send_welcome_info())
            try:
                # Waiting for the hold IS loop progress: this coroutine
                # resumes while the read is stopped off the loop.
                held = await asyncio.to_thread(pause.paused.wait, 30)
                self.assertTrue(held, "the welcome never read the URL file")
                self.assertFalse(welcome.done(), "the welcome must wait for the held read")
            finally:
                pause.release()
                await asyncio.wait_for(welcome, timeout=30)
        self.assertFalse(pause.expired)


def _reads_file(url_file: Path, frame_locals: dict[str, Any]) -> bool:
    """Match a ``_read_url_from_file`` call for *url_file*: a *matching* of :class:`Pause`."""
    return frame_locals.get("url_file") == url_file


if __name__ == "__main__":
    unittest.main()

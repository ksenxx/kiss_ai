# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""FINDINGS-4 regression tests for web_server.py.

End-to-end tests against a real :class:`RemoteAccessServer` with real
local connections (no mocks):

- F4-02: ``stop_async()`` must close established local client
  connections, and (residual) JOIN the in-flight handler coroutines so
  none touch server state after shutdown returns.
- F4-06: ``_handle_submit`` must refuse new tasks once shutdown began.
- F4-10: concurrent self-signed TLS generation publishes a matched
  cert/key pair.
- F4-13: concurrent ``runUpdate`` requests launch a single installer.
- F4-14: SIGHUP triggers the shutdown path instead of being ignored.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shlex
import signal
import tempfile
import threading
import time
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

import kiss.agents.sorcar.persistence as th
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import posix_only
from kiss.tests.local_ws import (
    LocalReader,
    LocalWriter,
    _generate_self_signed_cert,
    open_local_connection,
)
from kiss.tests.server.conftest import (
    redirect_persistence,
    restore_persistence,
    run_workers,
)


async def _close_writer(writer: LocalWriter) -> None:
    """Close *writer* and wait (bounded) for the close to finish."""
    writer.close()
    with contextlib.suppress(Exception):
        await asyncio.wait_for(writer.wait_closed(), 5)


class TestFindings4WebServer(IsolatedAsyncioTestCase):
    """E2E tests for the F4 web_server fixes."""

    async def asyncSetUp(self) -> None:
        # Cleanups run last-in first-out: clients close, then the server
        # stops, then the history database is restored, then the tree goes.
        self.tmpdir = self.enterContext(tempfile.TemporaryDirectory())
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        self.addCleanup(th._close_thread_db)

        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)

        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        await self.server.start_async()
        self.addAsyncCleanup(self.server.stop_async)

    async def _connect(self) -> tuple[LocalReader, LocalWriter]:
        reader, writer = await open_local_connection(self.server)
        self.addAsyncCleanup(_close_writer, writer)
        return reader, writer

    @staticmethod
    async def _send(writer: LocalWriter, cmd: dict) -> None:
        writer.write((json.dumps(cmd) + "\n").encode("utf-8"))
        await writer.drain()

    async def test_f402_stop_async_closes_established_local_clients(
        self,
    ) -> None:
        """stop_async must disconnect already-accepted local connections."""
        reader, writer = await self._connect()
        await self._send(writer, {"type": "activeTasksQuery"})
        line = await asyncio.wait_for(reader.readline(), timeout=3)
        self.assertTrue(line, "no reply before shutdown")

        await self.server.stop_async()

        # The established stream must reach EOF; a live stream would
        # keep answering queries after shutdown returned.
        async with asyncio.timeout(10):
            while await reader.readline():
                pass

    async def test_f4_stop_async_drains_local_handlers(self) -> None:
        """stop_async must JOIN in-flight local handler coroutines.

        Closing the listener merely unblocks the handler's receive
        loop; without a join the handler (and its cleanup ``finally``,
        which deregisters the peer) may still be running — touching
        server state — after stop_async returns.  The handler's
        ``finally`` is the only place a local client is removed from
        the printer, so an empty registry after ``stop_async`` proves
        every handler ran to completion.
        """
        _reader, writer = await self._connect()
        await self._send(writer, {"type": "stop", "tabId": "f4-drain-tab"})
        deadline = time.monotonic() + 10
        while True:
            with self.server._printer._ws_lock:
                registered = any(
                    "f4-drain-tab" in tabs
                    for tabs in self.server._printer._local_tab_sets.values()
                )
            if registered or time.monotonic() >= deadline:
                break
            await asyncio.sleep(0.01)
        self.assertTrue(registered, "the tab's interest was not recorded")
        self.assertTrue(self.server._printer._local_clients, "local client was not tracked")

        await self.server.stop_async()

        with self.server._printer._ws_lock:
            self.assertFalse(
                self.server._printer._local_clients,
                "a local handler coroutine was still running after "
                "stop_async returned",
            )
            self.assertFalse(self.server._printer._local_tab_sets)

    async def test_f406_submit_refused_after_shutdown_started(self) -> None:
        """A submit after shutdown began starts no task, and its refusal names the prompt."""
        from kiss.server import agent_state

        reader, writer = await self._connect()
        self.server._shutdown_initiated = True
        try:
            await self._send(
                writer,
                {"type": "submit", "tabId": "f406-tab", "prompt": "do work", "promptId": "f406-p"},
            )
            async with asyncio.timeout(10):
                while True:
                    line = await reader.readline()
                    self.assertTrue(line, "the stream ended before the refusal")
                    frame = json.loads(line)
                    if frame.get("type") == "error":
                        break
            self.assertEqual(
                (frame["code"], frame["tabId"], frame["promptIds"]),
                ("prompt_refused", "f406-tab", ["f406-p"]),
            )
            state = agent_state.find_by_tab("f406-tab")
            self.assertTrue(
                state is None or not state.is_task_active,
                "a task was started after shutdown was initiated; the "
                "worker sweep already ran and this task would be "
                "killed abruptly at process exit",
            )
        finally:
            self.server._shutdown_initiated = False

    async def test_f410_concurrent_tls_generation_is_serialised(
        self,
    ) -> None:
        """Sibling generators in an empty TLS folder must publish a matched cert/key pair."""
        import kiss.server.web_server as ws

        tls_dir = Path(self.tmpdir) / "tls-fresh"
        tls_dir.mkdir()
        contexts: list[object] = []
        # All six generate at once; a start that never comes breaks the
        # barrier for the others instead of holding them.
        start = threading.Barrier(6, timeout=10)

        def _gen() -> None:
            start.wait()
            contexts.append(ws._create_ssl_context(lan_ips=()))

        saved_tls_dir = ws._TLS_DIR
        ws._TLS_DIR = tls_dir
        try:
            errors = await asyncio.to_thread(run_workers, [_gen] * 6, 60)
        finally:
            ws._TLS_DIR = saved_tls_dir
        self.assertFalse(
            errors,
            f"concurrent TLS generation failed: {errors!r} — a "
            "mismatched or missing cert/key pair was observed",
        )
        self.assertEqual(len(contexts), 6)
        self.assertTrue(any(tls_dir.iterdir()), "no pair was generated in the empty folder")

    async def test_f410_mismatched_tls_pair_self_heals(self) -> None:
        """A crash-published mismatched cert/key pair must self-heal.

        A daemon that died between writing the new key and the new
        cert leaves a mismatched pair on disk; without recovery every
        subsequent ``_create_ssl_context()`` raises ``SSLError``
        forever (both files exist and the cert is not expiring).
        """
        import ssl as ssl_mod

        import kiss.server.web_server as ws

        tls_dir = Path(self.tmpdir) / "tls-heal"
        pair_b = Path(self.tmpdir) / "tls-other"
        tls_dir.mkdir()
        pair_b.mkdir()
        _generate_self_signed_cert(tls_dir / "cert.pem", tls_dir / "key.pem")
        _generate_self_signed_cert(pair_b / "cert.pem", pair_b / "key.pem")
        # Simulate the crash window: key from pair B, cert from pair A.
        (tls_dir / "key.pem").write_bytes((pair_b / "key.pem").read_bytes())
        probe = ssl_mod.SSLContext(ssl_mod.PROTOCOL_TLS_SERVER)
        with self.assertRaises(ssl_mod.SSLError):
            probe.load_cert_chain(
                str(tls_dir / "cert.pem"), str(tls_dir / "key.pem"),
            )

        saved_tls_dir = ws._TLS_DIR
        ws._TLS_DIR = tls_dir
        try:
            ctx = ws._create_ssl_context()
        finally:
            ws._TLS_DIR = saved_tls_dir
        self.assertIsInstance(ctx, ssl_mod.SSLContext)
        # The healed on-disk pair must now be self-consistent.
        probe = ssl_mod.SSLContext(ssl_mod.PROTOCOL_TLS_SERVER)
        probe.load_cert_chain(
            str(tls_dir / "cert.pem"), str(tls_dir / "key.pem"),
        )

    @posix_only("the updater is a bash script (install.sh)")
    async def test_f413_concurrent_run_update_single_flight(self) -> None:
        """Two concurrent runUpdate requests spawn ONE installer."""
        install_root = Path(self.tmpdir) / "kiss_ai"
        install_root.mkdir()
        marker = install_root / "runs.txt"
        release = install_root / "release"
        # Each launch is recorded, then held until released (30 s at most).
        (install_root / "install.sh").write_text(
            "#!/bin/bash\n"
            f"echo run >> {shlex.quote(str(marker))}\n"
            "for _ in $(seq 600); do\n"
            f"    [ -e {shlex.quote(str(release))} ] && exit 0\n"
            "    sleep 0.05\n"
            "done\n"
            "exit 1\n",
        )
        self.server._install_root = install_root
        self.server._update_log_path = Path(self.tmpdir) / "update.log"

        try:
            # Each handler returns once its spawn (if any) is published.
            await asyncio.gather(
                self.server._handle_run_update(),
                self.server._handle_run_update(),
            )
            proc = self.server._update_proc
            self.assertIsNotNone(proc, "no installer was launched")
            deadline = time.monotonic() + 10
            while not marker.exists() and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
        finally:
            # The installer is detached by design: release and reap it so
            # it does not outlive the test.
            release.write_text("")
            proc = self.server._update_proc
            if proc is not None:
                await asyncio.to_thread(proc.wait, 10)
        runs = marker.read_text().splitlines() if marker.exists() else []
        self.assertEqual(
            len(runs), 1,
            f"{len(runs)} installers were launched concurrently; the "
            "update must be single-flight",
        )

    @posix_only("SIGHUP")
    async def test_f414_sighup_triggers_shutdown_path(self) -> None:
        """SIGHUP must route through shutdown, not be swallowed."""
        srv = RemoteAccessServer(
            host="127.0.0.1", port=0,
            url_file=Path(self.tmpdir) / "unused-url.json",
            local_endpoint_file=Path(self.tmpdir) / "unused-local.json",
        )
        # No running loop: the handler must fall back to raising
        # KeyboardInterrupt (previously SIGHUP returned silently,
        # leaving the daemon running with the OS default replaced).
        with self.assertRaises(KeyboardInterrupt):
            srv._handle_shutdown_signal(signal.SIGHUP)
        self.assertTrue(srv._shutdown_initiated)

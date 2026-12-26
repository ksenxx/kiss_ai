# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The (slow) SSL context build must stay off the constructor and the event loop.

Production symptom
==================
Even after the orphan-task sweep was moved off the startup critical
path (commit adf35874), users still observed a long delay between
``install.sh`` respawning ``kiss-web`` and the "KISS Sorcar Server is
starting …" overlay clearing.  Timing showed ~0.5–2 s spent inside
``RemoteAccessServer.__init__`` in ``_create_ssl_context``
(``ssl.SSLContext.load_cert_chain`` and, on near-expiry auto-generated
certs, key generation) BEFORE ``_setup_server`` bound the listener.
``install.sh`` polls for the daemon's endpoint file and gives up after
15 s, so any noticeable delay before the listener is up is user-visible.

Fix
===
``__init__`` no longer builds the SSL context at all — it stores the
certfile/keyfile paths and defers the work.  ``_bind_listeners`` builds
the context on a worker thread (``asyncio.to_thread(_create_ssl_context,
...)``), hands it to every connection of the listener it then binds
(which serves TLS and, to loopback peers, plain ``ws://`` on one port),
and only then publishes the local endpoint file that same-machine
clients (the ``sorcar`` CLI, ``run_agent``) read.

This is an end-to-end test: the real ``_create_ssl_context`` is held
at its entry (:class:`~kiss.tests.server.pause.Pause`, nothing
replaced) while a real ``RemoteAccessServer`` starts.  It requires
(1) a constructor that never calls ``_create_ssl_context``, (2) a build
on a thread other than the event loop's, with the loop still running
while the build is held, and (3) an endpoint file that appears only
once the listener is bound, with mode 0600 and a token the daemon
accepts as local.
"""

from __future__ import annotations

import asyncio
import json
import stat
import sys
import tempfile
import threading
from functools import partial
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

import kiss.server.web_server as _wsmod
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import open_local_connection
from kiss.tests.server.conftest import find_free_port
from kiss.tests.server.pause import Pause, logged


def _held_on(threads: list[threading.Thread], _frame_locals: dict[str, Any]) -> bool:
    """Hold the first call, noting its thread: a *matching* of :class:`Pause`."""
    threads.append(threading.current_thread())
    return True


class SslBuildOffLoopTest(IsolatedAsyncioTestCase):
    """``_create_ssl_context`` must not run in ``__init__`` or on the loop."""

    async def asyncSetUp(self) -> None:
        tmpdir = tempfile.TemporaryDirectory(prefix="kiss-ssl-off-loop-")
        self.addCleanup(tmpdir.cleanup)
        self.endpoint_file = Path(tmpdir.name) / "sorcar-local.json"
        self.url_file = Path(tmpdir.name) / "remote-url.json"

    async def test_ssl_build_deferred_and_off_loop(self) -> None:
        """Constructor is SSL-free, the loop stays live, the endpoint follows bind."""
        code = _wsmod._create_ssl_context.__code__
        ctor_calls: list[dict[str, Any]] = []
        with Pause(code, partial(logged, ctor_calls)):
            server = RemoteAccessServer(
                host="127.0.0.1",
                port=find_free_port(),
                use_tunnel=False,
                url_file=self.url_file,
                local_endpoint_file=self.endpoint_file,
            )
        self.addAsyncCleanup(server.stop_async)
        self.assertEqual(ctor_calls, [], "__init__ built the SSL context")
        self.assertFalse(self.endpoint_file.exists(), "endpoint published before the bind")

        builders: list[threading.Thread] = []
        with Pause(code, partial(_held_on, builders)) as pause:
            start = asyncio.create_task(server.start_async())
            try:
                # This wait runs on the loop while the build is held.
                self.assertTrue(await asyncio.to_thread(pause.paused.wait, 30))
                self.assertIsNot(builders[0], threading.current_thread(), "built on the loop")
                self.assertFalse(
                    self.endpoint_file.exists(), "endpoint published while the SSL build ran"
                )
                self.assertFalse(start.done())
            finally:
                pause.release()
                await asyncio.wait_for(start, 30)
        self.assertFalse(pause.expired)

        self.assertTrue(self.endpoint_file.exists(), "start_async did not publish the endpoint")
        if sys.platform != "win32":  # NTFS has no POSIX mode bits
            self.assertEqual(stat.S_IMODE(self.endpoint_file.stat().st_mode), 0o600)
        data = json.loads(self.endpoint_file.read_text())
        self.assertEqual(data["url"], f"ws://127.0.0.1:{server.port}/ws")
        self.assertEqual(data["token"], server.local_token)

        reader, writer = await open_local_connection(server)
        try:
            writer.write(json.dumps({"type": "ping"}).encode() + b"\n")
            await writer.drain()
            line = await asyncio.wait_for(reader.readline(), timeout=10.0)
            self.assertEqual(json.loads(line)["type"], "pong", line)
        finally:
            writer.close()
            await writer.wait_closed()

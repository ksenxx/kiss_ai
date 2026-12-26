# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regression tests pinning web_server behavior before simplification.

Covers the exact code paths refactored by the web_server.py
simplification pass:

* ``WebPrinter`` endpoint add/remove + broadcast fan-out over a real
  local WebSocket connection (shared add/remove helper refactor).
* ``_handle_run_update`` connId-stamped ``error`` / ``notice`` events
  (shared stamped-broadcast helper).
* ``stop_async`` cancelling the watchdog and version-check tasks
  (shared cancel helper).
* Tunnel bookkeeping reset via ``_stop_tunnel`` / ``_detach_tunnel``
  (shared reset helper).
* ``_process_request`` routing for ``/``, ``/trajectories`` and 404s.

All tests drive real objects — no mocks, patches, or fakes.
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import shutil
import socket
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

from kiss.core.brand import PRODUCT_NAME
from kiss.core.config import DEV_INSTALL_MARK, machine_home
from kiss.server import agent_state
from kiss.server.web_server import RemoteAccessServer, _drop_installer_git_env
from kiss.tests.conftest import is_root, posix_only
from kiss.tests.local_ws import LocalReader, LocalWriter, open_local_connection
from kiss.tests.server.conftest import redirect_persistence, restore_persistence


class TestTunnelStateReset(unittest.TestCase):
    """_stop_tunnel / _detach_tunnel reset bookkeeping with no proc."""

    def _make_server(self) -> RemoteAccessServer:
        tmpdir = Path(tempfile.mkdtemp(prefix="kiss-simp-tun-"))
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        return RemoteAccessServer(
            url_file=tmpdir / "remote-url.json",
            local_endpoint_file=tmpdir / "sorcar-local.json",
        )

    def _seed(self, server: RemoteAccessServer) -> None:
        server._tunnel_metrics_port = 12345
        server._tunnel_started_at = time.monotonic()
        server._tunnel_unhealthy_ticks = 3
        server._tunnel_failure_count = 2
        server._tunnel_next_retry = time.monotonic() + 60
        server._tunnel_rate_limited = True
        server._active_url = "https://x.trycloudflare.com"
        server._tunnel_adopted_pid = None

    def _assert_reset(self, server: RemoteAccessServer) -> None:
        self.assertIsNone(server._tunnel_proc)
        self.assertIsNone(server._tunnel_adopted_pid)
        self.assertIsNone(server._tunnel_metrics_port)
        self.assertIsNone(server._tunnel_started_at)
        self.assertEqual(server._tunnel_unhealthy_ticks, 0)
        self.assertEqual(server._tunnel_failure_count, 0)
        self.assertEqual(server._tunnel_next_retry, 0.0)
        self.assertFalse(server._tunnel_rate_limited)
        self.assertIsNone(server._active_url)

    def test_stop_tunnel_resets_all_state(self) -> None:
        server = self._make_server()
        self._seed(server)
        server._stop_tunnel()
        self._assert_reset(server)

    def test_detach_tunnel_resets_all_state(self) -> None:
        server = self._make_server()
        self._seed(server)
        server._detach_tunnel()
        self._assert_reset(server)


def _restore_env(name: str, value: str | None) -> None:
    """Give the environment variable *name* back its *value* (None: unset)."""
    os.environ.pop(name, None)
    if value is not None:
        os.environ[name] = value


class TestLiveServerPaths(unittest.IsolatedAsyncioTestCase):
    """E2E tests over a real running RemoteAccessServer (WSS)."""

    async def asyncSetUp(self) -> None:
        # Each cleanup is registered as soon as its resource exists, so a
        # setup that fails part-way undoes what it did (LIFO: the server
        # stops, the database goes back, the registry empties, the
        # directory goes; a test's own later cleanups run before all).
        agent_state.agent_states.clear()
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-simp-live-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(agent_state.agent_states.clear)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        self.server._install_root = Path(self.tmpdir) / "kiss_ai"
        self.server._update_log_path = Path(self.tmpdir) / "update.log"
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    async def _wait_update_settled(self, timeout: float = 30.0) -> None:
        """Return once the runUpdate's installer has exited and its watcher finished.

        Raises:
            AssertionError: When that has not happened within *timeout* seconds.
        """
        deadline = time.monotonic() + timeout
        while True:
            watcher = self.server._update_watch_task
            if not self.server._update_starting and watcher is not None and watcher.done():
                return
            if time.monotonic() >= deadline:
                raise AssertionError(f"the update did not finish within {timeout}s")
            await asyncio.sleep(0.05)

    async def _connect_local(
        self,
    ) -> tuple[LocalReader, LocalWriter]:
        reader, writer = await open_local_connection(
            self.server, limit=16 * 1024 * 1024,
        )
        self.addAsyncCleanup(self._close_writer, writer)
        return reader, writer

    async def _close_writer(self, writer: LocalWriter) -> None:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass

    async def _send(self, writer: LocalWriter, msg: dict) -> None:
        writer.write(json.dumps(msg).encode("utf-8") + b"\n")
        await writer.drain()

    async def _drain_until(
        self,
        reader: LocalReader,
        wanted_type: str,
        max_events: int = 50,
        timeout: float = 2.0,
    ) -> dict[str, Any]:
        for _ in range(max_events):
            line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            assert line, "local connection closed unexpectedly"
            msg: dict[str, Any] = json.loads(line.decode("utf-8"))
            if msg.get("type") == wanted_type:
                return msg
        raise AssertionError(f"no {wanted_type!r} event observed")

    @posix_only("bash install.sh update script")
    async def test_run_update_without_install_script_bootstraps(self) -> None:
        """runUpdate with no install.sh runs the curl bootstrap fallback."""
        marker = Path(self.tmpdir) / "bootstrap-ran.marker"
        fake = Path(self.tmpdir) / "fake-bootstrap.sh"
        fake.write_text(f"#!/bin/bash\necho done > {shlex.quote(str(marker))}\n")
        self._set_env("KISS_UPDATE_BOOTSTRAP_URL", fake.as_uri())
        reader, writer = await self._connect_local()
        await self._send(writer, {"type": "runUpdate"})
        notice = await self._drain_until(reader, "notice")
        self.assertIn(f"update of {PRODUCT_NAME}", str(notice.get("text")))
        await self._wait_update_settled()
        self.assertTrue(marker.exists(), "curl bootstrap was not executed")

    @posix_only("bash install.sh update script")
    async def test_run_update_with_install_script_notices_and_runs(self) -> None:
        """runUpdate with a real install.sh emits notice and spawns it."""
        root = self.server._install_root
        root.mkdir(parents=True, exist_ok=True)
        marker = root / "ran.marker"
        (root / "install.sh").write_text(
            f"#!/bin/bash\necho done > {shlex.quote(str(marker))}\n",
        )
        reader, writer = await self._connect_local()
        await self._send(writer, {"type": "runUpdate"})
        notice = await self._drain_until(reader, "notice")
        self.assertIn(f"update of {PRODUCT_NAME}", str(notice.get("text")))
        await self._wait_update_settled()
        self.assertTrue(marker.exists(), "install.sh was not executed")

    @posix_only("bash install.sh update script")
    async def test_run_update_prefers_clone_bootstrap_over_root_script(
        self,
    ) -> None:
        """runUpdate runs the clone's ``scripts/install.sh`` when present.

        The root ``install.sh`` never touches git, so running it directly
        against an existing clone would rebuild the stale checkout as-is;
        the committed bootstrap synchronizes with origin first and hands
        over.  ``KISS_NONINTERACTIVE=1``
        must reach the bootstrap (it takes no ``--non-interactive`` flag).
        """
        root = self.server._install_root
        (root / "scripts").mkdir(parents=True, exist_ok=True)
        root_marker = root / "root-ran.marker"
        boot_marker = root / "bootstrap-ran.marker"
        (root / "install.sh").write_text(
            f"#!/bin/bash\necho done > {shlex.quote(str(root_marker))}\n",
        )
        (root / "scripts" / "install.sh").write_text(
            f'#!/bin/bash\necho "$KISS_NONINTERACTIVE" > {shlex.quote(str(boot_marker))}\n',
        )
        reader, writer = await self._connect_local()
        await self._send(writer, {"type": "runUpdate"})
        notice = await self._drain_until(reader, "notice")
        self.assertIn(f"update of {PRODUCT_NAME}", str(notice.get("text")))
        # The installer has exited: whatever it was going to run, it ran.
        await self._wait_update_settled()
        self.assertTrue(
            boot_marker.exists(), "scripts/install.sh was not executed",
        )
        self.assertEqual(boot_marker.read_text().strip(), "1")
        self.assertFalse(
            root_marker.exists(), "root install.sh ran despite the bootstrap",
        )

    def _set_env(self, name: str, value: str | None) -> None:
        """Set *name* (unset it for None) for this test; its old value returns after."""
        self.addCleanup(_restore_env, name, os.environ.pop(name, None))
        if value is not None:
            os.environ[name] = value

    async def _run_bootstrap(self, body: str, seconds: float, gitconfig: str = "") -> str:
        """Run *body* as the clone's scripts/install.sh by Update; return what it wrote.

        *body* writes its result to ``$MARKER.tmp``.  The git config is
        *gitconfig* alone and no git transport variable is inherited, so
        the daemon's own git settings are the only others in effect.
        """
        for name in (
            "GIT_HTTP_LOW_SPEED_LIMIT", "GIT_SSH_COMMAND", "GIT_SSH", "GIT_TERMINAL_PROMPT",
            "KISS_INSTALLER_GIT_ENV",
        ):
            self._set_env(name, None)
        config = Path(self.tmpdir) / "gitconfig"
        config.write_text(gitconfig)
        self._set_env("GIT_CONFIG_GLOBAL", str(config))
        self._set_env("GIT_CONFIG_NOSYSTEM", "1")
        root = self.server._install_root
        (root / "scripts").mkdir(parents=True, exist_ok=True)
        (root / "install.sh").write_text("#!/bin/bash\n")
        marker = root / "bootstrap.marker"
        (root / "scripts" / "install.sh").write_text(
            f"#!/bin/bash\nexport MARKER={shlex.quote(str(marker))}\n{body}\n"
            'mv "$MARKER.tmp" "$MARKER"\n',
        )
        reader, writer = await self._connect_local()
        await self._send(writer, {"type": "runUpdate"})
        await self._drain_until(reader, "notice")
        await self._wait_update_settled(seconds)
        return marker.read_text().strip()

    @posix_only("bash install.sh update script")
    async def test_run_update_git_fetch_from_a_stalled_server_gives_up(self) -> None:
        """The installer's git fails on a server that stalls instead of hanging.

        A hung ``git fetch`` would hold the update barrier, refusing
        every new task, for good.  Over HTTP the daemon supplies the
        low-speed limit (this test shortens only its window,
        ``GIT_HTTP_LOW_SPEED_TIME``, which alone bounds nothing); over
        SSH, an ssh that gives up on a server that never answers.  The
        daemon the installer starts drops what was added for it, and
        only that (the user's ``GIT_HTTP_LOW_SPEED_TIME`` stays).
        """
        stalled = socket.create_server(("127.0.0.1", 0))  # listens, never answers
        self.addCleanup(stalled.close)
        port = stalled.getsockname()[1]
        self._set_env("GIT_HTTP_LOW_SPEED_TIME", "2")
        result = await self._run_bootstrap(
            f"git ls-remote http://127.0.0.1:{port}/r.git; http=$?\n"
            f"git ls-remote ssh://127.0.0.1:{port}/r.git; ssh=$?\n"
            'echo "$http $ssh;$KISS_INSTALLER_GIT_ENV;$GIT_SSH" > "$MARKER.tmp"',
            60,
        )
        rcs, added, ssh = result.split(";")
        self.assertEqual(rcs, "128 128")
        self.assertEqual(added, "GIT_HTTP_LOW_SPEED_LIMIT GIT_TERMINAL_PROMPT GIT_SSH")
        os.environ.update(
            KISS_INSTALLER_GIT_ENV=added, GIT_HTTP_LOW_SPEED_LIMIT="1024",
            GIT_TERMINAL_PROMPT="0", GIT_SSH=ssh,
        )
        _drop_installer_git_env()
        left = {os.environ.get(name) for name in [*added.split(), "KISS_INSTALLER_GIT_ENV"]}
        self.assertEqual(left, {None})
        self.assertEqual(os.environ["GIT_HTTP_LOW_SPEED_TIME"], "2")

    @posix_only("bash install.sh update script")
    async def test_run_update_keeps_the_users_own_git_ssh(self) -> None:
        """A checkout's own ``core.sshCommand`` is the ssh the installer's git runs there.

        (The ssh wrapper an unwritable home cannot hold, which leaves
        SSH unbounded, is not driven: that needs a read-only home.)
        """
        brand = shlex.quote(str(Path(self.tmpdir) / "brand"))
        # Stored literally: ``$MARKER`` expands when git runs the ssh.
        ssh_command = shlex.quote("sh -c 'echo brand-ssh > \"$MARKER.tmp\"'")
        result = await self._run_bootstrap(
            f"git init -q {brand}\n"
            f"git -C {brand} config core.sshCommand {ssh_command}\n"
            f"git -C {brand} ls-remote ssh://127.0.0.1:9/r.git",
            30,
        )
        self.assertEqual(result, "brand-ssh")

    @posix_only("bash install.sh update script")
    async def test_run_update_unreadable_scripts_dir_falls_back(
        self,
    ) -> None:
        """An unreadable ``scripts`` dir degrades to the root script.

        The bootstrap probe uses ``os.path.isfile``, which returns False
        on every ``OSError`` (``Path.is_file()`` re-raises the
        ``PermissionError`` an unreadable ``scripts`` directory produces
        on Python 3.13), so the probe treats the bootstrap as absent:
        the update must fall back to running the root ``install.sh``
        directly rather than erroring out or leaving ``_update_starting``
        wedged.
        """
        if is_root():
            self.skipTest("permission bits do not bind root")
        root = self.server._install_root
        scripts = root / "scripts"
        scripts.mkdir(parents=True, exist_ok=True)
        self.addCleanup(scripts.chmod, 0o755)
        marker = root / "fallback.marker"
        (root / "install.sh").write_text(
            f"#!/bin/bash\necho done > {shlex.quote(str(marker))}\n",
        )
        (scripts / "install.sh").write_text("#!/bin/bash\ntrue\n")
        scripts.chmod(0o000)
        reader, writer = await self._connect_local()
        await self._send(writer, {"type": "runUpdate"})
        notice = await self._drain_until(reader, "notice")
        self.assertIn(f"update of {PRODUCT_NAME}", str(notice.get("text")))
        await self._wait_update_settled()
        self.assertTrue(
            marker.exists(), "root install.sh fallback was not executed",
        )

    async def _install_mode_seen_by_update(self) -> str:
        """Run an update; return the ``KISS_DEV_INSTALL`` its installer saw."""
        root = self.server._install_root
        root.mkdir(parents=True, exist_ok=True)
        marker = root / "mode.marker"
        (root / "install.sh").write_text(
            f'#!/bin/bash\necho "mode=${{KISS_DEV_INSTALL-unset}}" > {marker}\n',
        )
        _reader, writer = await self._connect_local()
        await self._send(writer, {"type": "runUpdate"})
        for _ in range(200):
            if marker.exists() and marker.read_text().strip():
                break
            await asyncio.sleep(0.05)
        # Until the daemon has asked its installer how it ended: stopped before that, it
        # leaves a ``Popen`` nobody waited for, which warns in whatever test collects it.
        await self._wait_update_settled()
        return marker.read_text().strip()

    @posix_only("bash install.sh update script")
    async def test_run_update_of_dev_install_stays_dev(self) -> None:
        """A development install's update runs the installer with ``KISS_DEV_INSTALL=1``."""
        mark = machine_home() / DEV_INSTALL_MARK
        mark.touch()
        self.addCleanup(mark.unlink, missing_ok=True)
        self.assertEqual(await self._install_mode_seen_by_update(), "mode=1")

    @posix_only("bash install.sh update script")
    async def test_run_update_of_customer_install_stays_customer(self) -> None:
        """Without the mark the installer gets no ``KISS_DEV_INSTALL``, not even an inherited."""
        (machine_home() / DEV_INSTALL_MARK).unlink(missing_ok=True)
        saved = os.environ.get("KISS_DEV_INSTALL")
        os.environ["KISS_DEV_INSTALL"] = "1"
        if saved is None:
            self.addCleanup(os.environ.pop, "KISS_DEV_INSTALL", None)
        else:
            self.addCleanup(os.environ.__setitem__, "KISS_DEV_INSTALL", saved)
        self.assertEqual(await self._install_mode_seen_by_update(), "mode=unset")

    async def test_stop_async_cancels_background_tasks(self) -> None:
        """stop_async cancels the watchdog and version-check tasks."""
        watchdog = self.server._watchdog_task
        version = self.server._version_check_task
        self.assertIsNotNone(watchdog)
        self.assertIsNotNone(version)
        await self.server.stop_async()
        self.assertIsNone(self.server._watchdog_task)
        self.assertIsNone(self.server._version_check_task)
        assert watchdog is not None and version is not None
        self.assertTrue(watchdog.cancelled() or watchdog.done())
        self.assertTrue(version.cancelled() or version.done())


    async def test_broadcast_reaches_local_clients_and_stops_after_removal(
        self,
    ) -> None:
        """Tab-stamped broadcasts fan out to local clients until removed.

        A second, still-registered client is the fence: the ``fence``
        notice it receives was broadcast after ``gone``, so by then the
        loop has run every send scheduled before it.  The removed
        client's own connection is then closed by the server, which
        writes its close frame after every frame already queued on it,
        and the removed client reads to the end of its stream.
        """
        reader, _ = await self._connect_local()
        first = await self._registered_local_clients(1)
        self.server._printer.broadcast(
            {"type": "notice", "text": "hello", "tabId": "t1"},
        )
        msg = await self._drain_until(reader, "notice")
        self.assertEqual(msg.get("text"), "hello")
        fence_reader, _ = await self._connect_local()
        (removed,) = first
        self.assertEqual(len(await self._registered_local_clients(2)), 2)
        self.server._printer.remove_client(removed)
        self.assertNotIn(removed, self.server._printer._local_clients_for_tab("t1"))
        for text in ("gone", "fence"):
            self.server._printer.broadcast({"type": "notice", "text": text, "tabId": "t1"})
        self.assertIn("fence", await self._notice_texts(fence_reader, until="fence"))
        await removed.close()
        self.assertNotIn("gone", await self._notice_texts(reader))

    async def _registered_local_clients(self, count: int) -> list[Any]:
        """Return the printer's local clients once *count* are registered (2 s at most)."""
        deadline = time.monotonic() + 2.0
        while True:
            with self.server._printer._ws_lock:
                clients = list(self.server._printer._local_clients)
            if len(clients) >= count or time.monotonic() >= deadline:
                return clients
            await asyncio.sleep(0.02)

    async def _notice_texts(self, reader: LocalReader, until: str = "") -> list[Any]:
        """Texts of *reader*'s ``notice`` frames up to the one reading *until*.

        With no *until*, up to the end of the stream.  One 5 s deadline
        for the whole read, however much other traffic comes.
        """
        texts: list[Any] = []
        async with asyncio.timeout(5.0):
            while line := await reader.readline():
                msg = json.loads(line.decode("utf-8"))
                if msg.get("type") == "notice":
                    texts.append(msg.get("text"))
                    if until and msg.get("text") == until:
                        break
        return texts


if __name__ == "__main__":
    unittest.main()

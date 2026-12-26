# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The daemon side of the bottom strip's working directory drop-down.

Tested against a real ``RemoteAccessServer`` over its local endpoint:

* ``getConfig`` reports the daemon's ONE global work_dir to every
  connection (= every browser window and webapp instance): the last
  ``setWorkDir`` from any of them, which also replaces the persisted
  value;
* a ``saveConfig`` carrying ``config.work_dir`` persists it to
  ``config.json`` and moves the global work_dir;
* a ``saveConfig`` that omits ``work_dir`` -- which is what the
  Settings panel sends on every surface, since it has no working
  directory field -- leaves the persisted value alone.

The chat page half (the Settings form never carries ``work_dir``; every
client picks through the bottom strip's drop-down) is covered by the real DOM tests in
``webapp/test/settingsWorkDirField.test.js`` and
``webapp/test/chatWorkDirSelect.test.js``.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

import kiss.agents.sorcar.persistence as th
import kiss.core.user_config as vc
from kiss.server.commands import _CommandsMixin
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import (
    LocalReader,
    LocalWriter,
    _generate_self_signed_cert,
    open_local_connection,
)
from kiss.tests.server.conftest import redirect_persistence, restore_persistence
from kiss.tests.server.pause import Pause, Pauses


def _adopting(new_dir: str, entered: threading.Event, frame_locals: dict[str, Any]) -> bool:
    """Note an adoption of *new_dir* and let it go on: a *matching* of :class:`Pause`."""
    if frame_locals.get("new_dir") == new_dir:
        entered.set()
    return False


class TestWorkDirConfigRoundTrip(IsolatedAsyncioTestCase):
    """getConfig / saveConfig handle ``work_dir`` over a real local connection."""

    async def asyncSetUp(self) -> None:
        # Each cleanup is registered as its resource is taken, so a
        # failed step still undoes the earlier ones (in reverse: the
        # daemon stops before the database and the config come back).
        self.tmpdir = self.enterContext(
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True),
        )
        for name in ("CONFIG_DIR", "CONFIG_PATH"):
            self.addCleanup(setattr, vc, name, getattr(vc, name))
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        self.addCleanup(th._close_thread_db)
        vc.CONFIG_DIR = Path(self.tmpdir) / "config"
        vc.CONFIG_PATH = vc.CONFIG_DIR / "config.json"

        self.dir_a = Path(self.tmpdir) / "ws_a"
        self.dir_b = Path(self.tmpdir) / "ws_b"
        self.dir_a.mkdir()
        self.dir_b.mkdir()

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

    async def _connect(
        self,
    ) -> tuple[LocalReader, LocalWriter]:
        reader, writer = await open_local_connection(
            self.server, limit=16 * 1024 * 1024,
        )
        self.addAsyncCleanup(self._close_writer, writer)
        return reader, writer

    @staticmethod
    async def _close_writer(writer: LocalWriter) -> None:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass

    async def _send(
        self, writer: LocalWriter, cmd: dict[str, Any],
    ) -> None:
        writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await writer.drain()

    async def _drain_until(
        self,
        reader: LocalReader,
        predicate: Callable[[dict[str, Any]], bool],
        max_events: int = 100,
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        for _ in range(max_events):
            line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            assert line, "local connection closed unexpectedly"
            msg = json.loads(line.decode("utf-8"))
            assert isinstance(msg, dict)
            if predicate(msg):
                return msg
        raise AssertionError(
            f"predicate never matched within {max_events} events",
        )

    @staticmethod
    def _config_data_with_work_dir(
        work_dir: str,
    ) -> Callable[[dict[str, Any]], bool]:
        def _pred(msg: dict[str, Any]) -> bool:
            return (
                msg.get("type") == "configData"
                and msg.get("config", {}).get("work_dir") == work_dir
            )
        return _pred

    async def test_get_config_reports_the_one_global_work_dir(
        self,
    ) -> None:
        """``getConfig`` reports the daemon's single global work_dir to
        every connection: the last ``setWorkDir`` from ANY window is
        what both windows see (and scope their history and Explorer
        by), because it is where both windows' tasks run."""
        reader_a, writer_a = await self._connect()
        reader_b, writer_b = await self._connect()
        # Each window's pick is acknowledged (``reply``) before the other
        # window's goes out: the two connections are served by two
        # handlers on the thread pool, so nothing else orders B's
        # adoption after A's and before A's ``getConfig`` (full-suite
        # run of 2026-11-05: A's reply still named ``dir_a``).
        await self._send(
            writer_a, {"type": "setWorkDir", "workDir": str(self.dir_a), "reply": True},
        )
        await self._drain_until(
            reader_a, self._config_data_with_work_dir(str(self.dir_a)),
        )
        await self._send(
            writer_b, {"type": "setWorkDir", "workDir": str(self.dir_b), "reply": True},
        )
        await self._drain_until(
            reader_b, self._config_data_with_work_dir(str(self.dir_b)),
        )

        await self._send(writer_a, {"type": "getConfig"})
        await self._drain_until(
            reader_a, self._config_data_with_work_dir(str(self.dir_b)),
        )

        await self._send(writer_b, {"type": "getConfig"})
        await self._drain_until(
            reader_b, self._config_data_with_work_dir(str(self.dir_b)),
        )

    async def test_get_config_reports_the_server_machine_name(self) -> None:
        """Every ``configData`` reply carries the server machine's short
        host name — the chat page shows it centered in the status bar so
        the user always sees which machine the agent runs on.  It is the
        name the machine registry gives the local daemon (not
        ``platform.node()``, which carries the domain on cloud hosts), so
        the status bar and the bottom strip's machine drop-down agree."""
        from kiss.agents.sorcar.machines import local_machine_name

        reader, writer = await self._connect()
        await self._send(writer, {"type": "getConfig"})
        msg = await self._drain_until(
            reader, lambda m: m.get("type") == "configData",
        )
        self.assertEqual(msg.get("machine"), local_machine_name())
        self.assertNotIn(".", msg["machine"])

    async def test_set_work_dir_replaces_persisted_value_for_everyone(
        self,
    ) -> None:
        """A ``setWorkDir`` (a bottom-strip drop-down pick) replaces
        the persisted work_dir: ``getConfig`` reports the new directory
        both to the picking connection and to a connection opened
        afterwards that announced nothing, and ``config.json`` holds it."""
        vc.save_config({"work_dir": str(self.dir_a)})

        reader_picker, writer_picker = await self._connect()
        await self._send(
            writer_picker,
            {"type": "setWorkDir", "workDir": str(self.dir_b)},
        )
        await self._send(writer_picker, {"type": "getConfig"})
        await self._drain_until(
            reader_picker, self._config_data_with_work_dir(str(self.dir_b)),
        )

        reader_fresh, writer_fresh = await self._connect()
        await self._send(writer_fresh, {"type": "getConfig"})
        await self._drain_until(
            reader_fresh, self._config_data_with_work_dir(str(self.dir_b)),
        )
        self.assertEqual(vc.load_config().get("work_dir"), str(self.dir_b))

    async def test_save_config_work_dir_persists_and_updates_fallback(
        self,
    ) -> None:
        """A ``saveConfig`` carrying ``config.work_dir`` (sent by the
        standalone web client) persists the
        value and moves the daemon-wide fallback work_dir."""
        reader, writer = await self._connect()
        await self._send(
            writer,
            {"type": "saveConfig", "config": {"work_dir": str(self.dir_b)}},
        )
        await self._drain_until(
            reader, self._config_data_with_work_dir(str(self.dir_b)),
        )
        self.assertEqual(
            vc.load_config().get("work_dir"), str(self.dir_b),
        )
        self.assertEqual(
            self.server._agent_server.work_dir, str(self.dir_b),
        )

    async def test_save_config_reply_reports_live_work_dir(self) -> None:
        """The ``configData`` answering a ``saveConfig`` reports the
        daemon's live global work_dir, like ``getConfig`` does -- not
        the raw persisted value, which is empty before anything was
        adopted (the daemon runs in its startup fallback then)."""
        vc.save_config({"work_dir": ""})
        self.server._agent_server.work_dir = str(self.dir_b)
        reader, writer = await self._connect()
        await self._send(
            writer, {"type": "saveConfig", "config": {"max_budget": 42}},
        )
        msg = await self._drain_until(
            reader,
            lambda m: (
                m.get("type") == "configData"
                and m.get("config", {}).get("max_budget") == 42
            ),
        )
        self.assertEqual(msg["config"]["work_dir"], str(self.dir_b))

    async def test_save_config_without_work_dir_keeps_persisted_value(
        self,
    ) -> None:
        """A Settings-panel ``saveConfig`` (which omits ``work_dir``:
        the form has no working directory field) must not clobber a
        previously persisted work_dir."""
        vc.save_config({"work_dir": str(self.dir_a)})
        reader, writer = await self._connect()
        await self._send(
            writer, {"type": "saveConfig", "config": {"max_budget": 42}},
        )
        await self._drain_until(
            reader,
            lambda m: (
                m.get("type") == "configData"
                and m.get("config", {}).get("max_budget") == 42
            ),
        )
        self.assertEqual(
            vc.load_config().get("work_dir"), str(self.dir_a),
        )

    async def test_a_held_config_reply_never_undoes_a_newer_work_dir_on_the_wire(
        self,
    ) -> None:
        """Two live connections: a ``getConfig`` reply held between its
        snapshot and its send (the daemon's own ``_broadcast_to_conn``,
        paused at entry on its handler thread) while the other
        connection's ``setWorkDir`` adopts a new directory.  On the
        viewer's wire the last of ``workDirChanged`` / ``configData``
        must name the adopted directory: an adoption that overtook the
        held reply would leave this one surface on the superseded one
        (its Explorer, its history scope, the directory it advertises
        for the next task) while the daemon and the picker moved on."""
        reader_viewer, writer_viewer = await self._connect()
        reader_picker, writer_picker = await self._connect()
        await self._send(
            writer_viewer, {"type": "setWorkDir", "workDir": str(self.dir_a), "reply": True},
        )
        await self._drain_until(
            reader_viewer, self._config_data_with_work_dir(str(self.dir_a)),
        )
        held = Pause(
            _CommandsMixin._broadcast_to_conn.__code__,
            lambda loc: loc["event"].get("type") == "configData",
        )
        adopting = threading.Event()
        adoption = Pause(
            _CommandsMixin._apply_new_work_dir.__code__,
            partial(_adopting, str(self.dir_b), adopting),
        )
        with Pauses(held, adoption):
            await self._send(writer_viewer, {"type": "getConfig"})
            self.assertTrue(
                await asyncio.to_thread(held.paused.wait, 10), "no configData reply",
            )
            await self._send(
                writer_picker,
                {"type": "setWorkDir", "workDir": str(self.dir_b), "reply": True},
            )
            self.assertTrue(
                await asyncio.to_thread(adopting.wait, 10), "the adoption never started",
            )
            # The adoption is in its critical section while the reply is
            # held: an ordered one waits for the reply, an unordered one
            # completes within this window and its ``workDirChanged``
            # overtakes the stale reply on the wire.
            await asyncio.sleep(0.5)
            held.release()
        self.assertFalse(held.expired, "the held reply was let go by its own timeout")
        seen: list[tuple[str, str]] = []

        def reply_and_change_seen(msg: dict[str, Any]) -> bool:
            if msg.get("type") == "configData":
                seen.append(("configData", msg["config"]["work_dir"]))
            elif msg.get("type") == "workDirChanged":
                seen.append(("workDirChanged", msg["workDir"]))
            return ("workDirChanged", str(self.dir_b)) in seen and "configData" in [
                kind for kind, _ in seen
            ]

        await self._drain_until(reader_viewer, reply_and_change_seen, timeout=10.0)
        self.assertEqual(
            seen[-1][1], str(self.dir_b),
            f"the viewer is left on the superseded directory: {seen}",
        )
        await self._drain_until(
            reader_picker, self._config_data_with_work_dir(str(self.dir_b)), timeout=10.0,
        )
        self.assertEqual(self.server._agent_server.work_dir, str(self.dir_b))

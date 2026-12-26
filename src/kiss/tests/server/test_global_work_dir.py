# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests: the working directory is ONE global value.

Every browser tab shares the daemon's
single working directory: ``setWorkDir`` from any connection -- the
bottom-strip work-dir drop-down, the remote Explorer's check mark -- adopts
it for every task of every connection, persists it as ``config.json``
``work_dir`` and broadcasts ``workDirChanged`` to every client.  A
command carrying its own ``workDir`` (the Python API's ``work_dir=``)
still wins.

These tests bind a loopback WSS listener on an ephemeral port with an
endpoint file under a temp dir (not the production
``~/.kiss/sorcar-local.json``) and open two real local client
connections that simulate two clients.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import os
import shutil
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

import kiss.core.user_config as vc
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import (
    LocalReader,
    LocalWriter,
    _generate_self_signed_cert,
    open_local_connection,
)
from kiss.tests.server.conftest import (
    file_names,
    redirect_persistence,
    restore_persistence,
    run_workers,
)
from kiss.tests.server.pause import Pause


def _after(barrier: threading.Barrier, work: Callable[[], object]) -> None:
    """Run *work* once every party has reached *barrier*."""
    barrier.wait()
    work()


def _restore_environ(saved: dict[str, str | None]) -> None:
    """Give each variable of *saved* its saved value back (``None``: unset)."""
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _is_asked_of(folder: str, local: dict[str, Any]) -> bool:
    """Whether the call entered with the locals *local* asks about the path *folder*."""
    return bool(local.get("path") == folder)


class TestGlobalWorkDir(IsolatedAsyncioTestCase):
    """Two local connections (= two clients) sharing one work dir."""

    async def asyncSetUp(self) -> None:
        # Each cleanup is registered as its resource is acquired: a failed
        # start skips asyncTearDown, never the cleanups (run in reverse).
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))

        self.dir_a = Path(self.tmpdir) / "ws_a"
        self.dir_b = Path(self.tmpdir) / "ws_b"
        self.dir_a.mkdir()
        self.dir_b.mkdir()
        (self.dir_a / "alpha.txt").write_text("alpha")
        (self.dir_b / "beta.txt").write_text("beta")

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

    @staticmethod
    async def _close(writer: LocalWriter) -> None:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()

    async def _connect(
        self,
    ) -> tuple[LocalReader, LocalWriter]:
        """Open one local connection (simulates one client)."""
        reader, writer = await open_local_connection(
            self.server, limit=16 * 1024 * 1024,
        )
        self.addAsyncCleanup(self._close, writer)
        return reader, writer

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
        """Read events until *predicate* matches or the budget expires.

        Broadcasts are fanned out to every connection, so a reader may
        see events triggered by the other window's commands; the
        predicate is responsible for picking out the wanted one.
        """
        for _ in range(max_events):
            line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            assert line, "connection closed unexpectedly"
            msg = json.loads(line.decode("utf-8"))
            assert isinstance(msg, dict)
            if predicate(msg):
                return msg
        raise AssertionError(
            f"predicate never matched within {max_events} events",
        )

    async def _pick_work_dir(
        self, writer: LocalWriter, reader: LocalReader, work_dir: Path,
    ) -> None:
        """Send ``setWorkDir`` on *writer* and wait until *reader* sees
        the ``workDirChanged`` broadcast for it.

        Commands from different connections run concurrently in the
        daemon's executor, so a command sent on another connection right
        after ``setWorkDir`` may otherwise run BEFORE the adoption.
        *reader* must be one whose earlier broadcasts were already
        drained, or a stale ``workDirChanged`` for the same directory
        would be taken for the new one.
        """
        await self._send(
            writer, {"type": "setWorkDir", "workDir": str(work_dir)},
        )
        await self._drain_until(
            reader,
            lambda m: (
                m.get("type") == "workDirChanged"
                and m.get("workDir") == str(work_dir)
            ),
        )

    @staticmethod
    def _files_event_with(name: str) -> Callable[[dict[str, Any]], bool]:
        """Predicate: a populated ``files`` event containing *name*."""
        def _pred(msg: dict[str, Any]) -> bool:
            return (
                msg.get("type") == "files"
                and not msg.get("loading")
                and name in file_names(msg)
            )
        return _pred

    async def test_set_work_dir_from_one_window_applies_to_every_window(
        self,
    ) -> None:
        """The core contract: the LAST ``setWorkDir`` from any connection
        is where every connection's work_dir-dependent commands run.

        Window A picks folder A, window B then picks folder B: a
        ``getFiles`` WITHOUT an explicit ``workDir`` from window A scans
        folder B.  Window A picking folder A again moves window B too.
        """
        reader_a, writer_a = await self._connect()
        reader_b, writer_b = await self._connect()

        await self._pick_work_dir(writer_a, reader_a, self.dir_a)
        await self._pick_work_dir(writer_b, reader_a, self.dir_b)

        await self._send(writer_a, {"type": "getFiles", "prefix": ""})
        ev_a = await self._drain_until(
            reader_a, self._files_event_with("./beta.txt"),
        )
        self.assertNotIn("./alpha.txt", file_names(ev_a))

        await self._pick_work_dir(writer_a, reader_a, self.dir_a)
        await self._send(writer_b, {"type": "getFiles", "prefix": ""})
        ev_b = await self._drain_until(
            reader_b, self._files_event_with("./alpha.txt"),
        )
        self.assertNotIn("./beta.txt", file_names(ev_b))

    async def test_set_work_dir_persists_and_broadcasts(self) -> None:
        """``setWorkDir`` persists ``config.json`` ``work_dir`` (a daemon
        restart keeps it) and every connection -- the picking one and
        the other window -- receives ``workDirChanged``; ``getConfig``
        then reports the same directory to both."""
        reader_a, writer_a = await self._connect()
        reader_b, writer_b = await self._connect()
        # The first pick is seen adopted before the second is sent: the
        # two commands travel on separate connections, whose handlers
        # run concurrently, so nothing else orders B after A (once per
        # ~16k-test run A landed last and the persisted value was A).
        await self._pick_work_dir(writer_a, reader_a, self.dir_a)
        await self._send(
            writer_b, {"type": "setWorkDir", "workDir": str(self.dir_b)},
        )
        for rd in (reader_a, reader_b):
            await self._drain_until(
                rd,
                lambda m: (
                    m.get("type") == "workDirChanged"
                    and m.get("workDir") == str(self.dir_b)
                ),
            )
        self.assertEqual(vc.load_config().get("work_dir"), str(self.dir_b))
        for rd, wr in ((reader_a, writer_a), (reader_b, writer_b)):
            await self._send(wr, {"type": "getConfig"})
            cfg = await self._drain_until(
                rd, lambda m: m.get("type") == "configData",
            )
            self.assertEqual(cfg["config"]["work_dir"], str(self.dir_b))

    async def test_explicit_work_dir_wins_over_global_work_dir(
        self,
    ) -> None:
        """A command carrying its own ``workDir`` must keep it: the
        Python API's ``sorcar.run(work_dir=...)`` and the chat page's
        per-tab file requests take precedence over the global value."""
        reader_a, writer_a = await self._connect()
        await self._send(
            writer_a, {"type": "setWorkDir", "workDir": str(self.dir_a)},
        )
        await self._send(
            writer_a,
            {"type": "getFiles", "prefix": "", "workDir": str(self.dir_b)},
        )
        ev = await self._drain_until(
            reader_a, self._files_event_with("./beta.txt"),
        )
        self.assertNotIn("./alpha.txt", file_names(ev))

    async def test_empty_set_work_dir_keeps_global_work_dir(self) -> None:
        """An empty ``setWorkDir`` must not clear the global value."""
        reader_a, writer_a = await self._connect()
        await self._send(
            writer_a, {"type": "setWorkDir", "workDir": str(self.dir_a)},
        )
        await self._send(writer_a, {"type": "setWorkDir", "workDir": ""})
        await self._send(writer_a, {"type": "getFiles", "prefix": ""})
        ev = await self._drain_until(
            reader_a, self._files_event_with("./alpha.txt"),
        )
        self.assertNotIn("./beta.txt", file_names(ev))

    async def test_concurrent_adoptions_end_in_one_consistent_state(
        self,
    ) -> None:
        """Commands run on a thread pool, so a pick and a settings save
        can race.  Whichever adoption wins, the live value, the
        persisted ``config.json`` value and the last ``workDirChanged``
        every client saw must all name the same directory."""
        reader, _writer = await self._connect()
        backend = self.server._agent_server
        dirs = [str(self.dir_a), str(self.dir_b)]
        # A worker that never starts breaks the barrier for the others.
        barrier = threading.Barrier(16, timeout=30)
        workers: list[Callable[[], object]] = [
            functools.partial(
                _after, barrier, functools.partial(backend._apply_new_work_dir, dirs[i % 2]),
            )
            for i in range(16)
        ]
        self.assertEqual(await asyncio.to_thread(run_workers, workers, 30), [])
        live = backend.work_dir
        self.assertIn(live, dirs)
        self.assertEqual(vc.load_config().get("work_dir"), live)
        # Every adoption broadcast under the work-dir lock before its
        # worker returned, and broadcasts reach a client in order: the
        # fence follows the last ``workDirChanged``.
        self.server._printer.broadcast({"type": "notice", "text": "adoptions done"})
        last = ""
        async with asyncio.timeout(30):
            while (msg := json.loads(await reader.readline())).get("text") != "adoptions done":
                if msg.get("type") == "workDirChanged":
                    last = msg["workDir"]
        self.assertEqual(last, live)

    async def test_an_adoption_decided_on_an_earlier_look_keeps_a_later_choice(self) -> None:
        """An adoption that names the folder it replaces (the owner's Drive home
        decided on while the work folder was the home directory) does not undo
        a folder chosen since."""
        backend = self.server._agent_server
        a, b = str(self.dir_a), str(self.dir_b)
        self.assertTrue(backend._apply_new_work_dir(a))
        self.assertFalse(backend._apply_new_work_dir(b, replacing=os.path.expanduser("~")))
        self.assertEqual((backend.work_dir, vc.load_config().get("work_dir")), (a, a))
        self.assertTrue(backend._apply_new_work_dir(b, replacing=a))
        self.assertEqual((backend.work_dir, vc.load_config().get("work_dir")), (b, b))
        # Another daemon on this KISS_HOME stores a folder of its own: it is kept too.
        vc.save_config({"work_dir": a})
        self.assertFalse(backend._apply_new_work_dir(str(self.tmpdir), replacing=b))
        self.assertEqual((backend.work_dir, vc.load_config().get("work_dir")), (b, a))


class TestStartupWorkDir(IsolatedAsyncioTestCase):
    """The folder a starting daemon adopts: its argument, else the stored one, else the home.

    Each test has a home directory and a ``config.json`` of its own, and
    no ``KISS_WORKDIR`` (the variable the test suite points every other
    daemon's default folder at).
    """

    async def asyncSetUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        self.home = Path(self.tmpdir) / "home"
        self.kept = Path(self.tmpdir) / "kept"
        self.other = Path(self.tmpdir) / "other"
        for folder in (self.home, self.kept, self.other):
            folder.mkdir()
        self.config = Path(self.tmpdir) / "config" / "config.json"
        self.config.parent.mkdir()
        for name in ("CONFIG_DIR", "CONFIG_PATH"):
            self.addCleanup(setattr, vc, name, getattr(vc, name))
        vc.CONFIG_DIR, vc.CONFIG_PATH = self.config.parent, self.config
        self.addCleanup(
            _restore_environ,
            {name: os.environ.get(name) for name in ("HOME", "USERPROFILE", "KISS_WORKDIR")},
        )
        os.environ["HOME"] = os.environ["USERPROFILE"] = str(self.home)
        os.environ.pop("KISS_WORKDIR", None)

    def _daemon(self, work_dir: str | None = None) -> RemoteAccessServer:
        """A daemon started with *work_dir* (``None``: with no folder)."""
        certfile, keyfile = Path(self.tmpdir) / "cert.pem", Path(self.tmpdir) / "key.pem"
        if not certfile.exists():
            _generate_self_signed_cert(certfile, keyfile)
        return RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
            work_dir=work_dir,
        )

    def _store(self, **settings: object) -> bytes:
        """Write *settings* as ``config.json``; return the file's bytes."""
        self.config.write_text(json.dumps(settings))
        return self.config.read_bytes()

    def _stored(self) -> dict[str, Any]:
        stored = json.loads(self.config.read_text())
        assert isinstance(stored, dict)
        return stored

    async def test_a_first_start_stores_the_home_directory_and_the_pages_show_it(self) -> None:
        server = self._daemon()
        self.assertEqual(server._agent_server.work_dir, str(self.home))
        self.assertEqual(self._stored()["work_dir"], str(self.home))
        await server.start_async()
        try:
            reader, writer = await open_local_connection(server, limit=16 * 1024 * 1024)
            writer.write(json.dumps({"type": "getConfig"}).encode("utf-8") + b"\n")
            await writer.drain()
            while True:
                line = await asyncio.wait_for(reader.readline(), timeout=10)
                shown = json.loads(line.decode("utf-8"))
                if shown.get("type") == "configData":
                    break
            writer.close()
            await writer.wait_closed()
        finally:
            await server.stop_async()
        # The folder drop-downs list the home directory and show it selected.
        self.assertEqual(shown["config"]["work_dir"], str(self.home))
        self.assertEqual(
            [row["path"] for row in shown["config"]["recent_work_dirs"]], [str(self.home)],
        )

    async def test_a_stored_folder_is_kept_and_its_file_left_alone(self) -> None:
        before = self._store(work_dir=str(self.kept), max_budget=7)
        self.assertEqual(self._daemon()._agent_server.work_dir, str(self.kept))
        self.assertEqual(self.config.read_bytes(), before)

    async def test_the_retired_default_work_dir_is_folded_in_and_removed(self) -> None:
        # The Settings sheet's former "Default working directory" was a key
        # of its own, applied by the page: it is the working directory now.
        self._store(work_dir=str(self.kept), default_work_dir=str(self.other), max_budget=7)
        self.assertEqual(self._daemon()._agent_server.work_dir, str(self.other))
        self.assertEqual(self._stored(), {"work_dir": str(self.other), "max_budget": 7})
        # One that names no folder, a folder that is gone or a root is dropped.
        for retired in ("", str(self.home / "gone"), os.path.abspath(os.sep), 7):
            self._store(work_dir=str(self.kept), default_work_dir=retired)
            self.assertEqual(self._daemon()._agent_server.work_dir, str(self.kept))
            self.assertEqual(self._stored(), {"work_dir": str(self.kept)})

    async def test_the_folder_a_daemon_is_started_with_wins_and_is_not_stored(self) -> None:
        before = self._store(work_dir=str(self.kept))
        self.assertEqual(self._daemon(str(self.other))._agent_server.work_dir, str(self.other))
        self.assertEqual(self.config.read_bytes(), before)
        # KISS_WORKDIR (the folder of the task whose command starts a
        # daemon) stands in where nothing is stored, and is not stored.
        self.config.unlink()
        os.environ["KISS_WORKDIR"] = str(self.other)
        self.assertEqual(self._daemon()._agent_server.work_dir, str(self.other))
        self.assertFalse(self.config.exists())

    async def test_a_root_is_never_adopted(self) -> None:
        root = os.path.abspath(os.sep)
        self._store(work_dir=root)
        os.environ["KISS_WORKDIR"] = root
        self.assertEqual(self._daemon(root)._agent_server.work_dir, str(self.home))
        self.assertEqual(self._stored()["work_dir"], str(self.home))
        # A home directory that is a root is not adopted either, nor
        # stored: the caller falls back on a folder of its own.
        self.config.unlink()
        os.environ["HOME"] = os.environ["USERPROFILE"] = root
        self.assertEqual(vc.startup_work_dir(), "")
        self.assertFalse(self.config.exists())

    async def test_a_folder_stored_while_a_first_start_looks_is_kept(self) -> None:
        # A first start finds no folder stored and goes on to store the home
        # directory.  The folder another daemon's user picked in between was
        # replaced by it, and the home directory led the recent folders.
        home, picked = str(self.home), str(self.kept)
        looked = Pause(vc.is_root_dir.__code__, functools.partial(_is_asked_of, home))
        with ThreadPoolExecutor(max_workers=1) as pool, looked:
            starting = pool.submit(vc.startup_work_dir)
            self.assertTrue(looked.paused.wait(30))
            vc.record_recent_work_dir(picked, {"work_dir": picked})
            looked.release()
            self.assertEqual(starting.result(30), picked)
        self.assertEqual(self._stored()["work_dir"], picked)
        self.assertEqual([row["path"] for row in vc.recent_work_dirs()], [picked])

    async def test_a_home_directory_that_is_no_folder_is_stored_without_a_row(self) -> None:
        self.home.rmdir()
        self.assertEqual(vc.startup_work_dir(), str(self.home))
        self.assertEqual(self._stored(), {"work_dir": str(self.home)})

    async def test_a_daemon_starts_on_a_config_file_it_cannot_read(self) -> None:
        self.config.mkdir()  # a directory where the file belongs: every read and write fails
        with self.assertLogs("kiss.core.user_config", level="WARNING") as logs:
            self.assertEqual(self._daemon()._agent_server.work_dir, str(self.home))
        self.assertEqual(len(logs.records), 2, logs.output)
        self.assertIn("default_work_dir", logs.output[0])
        self.assertIn(str(self.home), logs.output[1])

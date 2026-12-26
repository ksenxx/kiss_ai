# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The daemon side of the bottom strip drop-down's selected-so-far list.

Every directory adopted as the global working directory -- a
``setWorkDir``, a ``saveConfig`` carrying ``work_dir`` (the Settings
sheet's "Default working directory") -- passes through
``_apply_new_work_dir``, which records it in ``config.json``
(``recent_work_dirs``: ``{path, ts}`` rows).  A folder picked for one
chat in the bottom strip changes no default and is recorded by
``pickWorkDir``.  ``getConfig`` returns the rows most recently opened first,
skipping directories that no longer exist.  Tested against a real
``RemoteAccessServer`` over its local channel plus the config helpers on a
real temporary ``config.json``.

The chat page half (the "..." menu item, the panel) is
covered by ``webapp/test/workDirPanel.test.js``.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import CodeType
from typing import Any
from unittest import IsolatedAsyncioTestCase

import kiss.core.user_config as vc
from kiss.agents.sorcar import chrome_bridge
from kiss.server.commands import _CommandsMixin
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import LocalReader, LocalWriter, open_local_connection
from kiss.tests.server.conftest import redirect_persistence, restore_persistence
from kiss.tests.server.pause import Pause, Pauses, any_call


def _is_free(lock: threading.RLock) -> bool:
    """Whether this thread could take *lock* right now (it is given back at once)."""
    if not lock.acquire(blocking=False):
        return False
    lock.release()
    return True


def _entered_for(folder: str, entered: threading.Event, frame_locals: dict[str, Any]) -> bool:
    """Note that a handler was entered with a command for *folder*, and let it go on.

    A *matching* of :class:`Pause`, bound with ``partial``.
    """
    cmd = frame_locals["cmd"]
    if folder in (cmd.get("workDir"), (cmd.get("config") or {}).get("work_dir")):
        entered.set()
    return False


class _IsolatedConfig:
    """Point ``user_config`` at a throwaway ``config.json``."""

    def enter(self, tmpdir: str) -> None:
        self._orig = (vc.CONFIG_DIR, vc.CONFIG_PATH)
        vc.CONFIG_DIR = Path(tmpdir) / "config"
        vc.CONFIG_PATH = vc.CONFIG_DIR / "config.json"

    def exit(self) -> None:
        vc.CONFIG_DIR, vc.CONFIG_PATH = self._orig


class TestRecentWorkDirHelpers(unittest.TestCase):
    """``record_recent_work_dir`` / ``recent_work_dirs`` on a real file."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, True)
        self.cfg = _IsolatedConfig()
        self.cfg.enter(self.tmpdir)
        self.addCleanup(self.cfg.exit)
        self.dir_a = Path(self.tmpdir) / "a"
        self.dir_b = Path(self.tmpdir) / "b"
        self.dir_a.mkdir()
        self.dir_b.mkdir()

    def _paths(self) -> list[str]:
        return [e["path"] for e in vc.recent_work_dirs()]

    def test_empty_when_nothing_recorded(self) -> None:
        self.assertEqual(vc.recent_work_dirs(), [])

    def test_reopening_moves_to_front_with_a_newer_stamp(self) -> None:
        vc.record_recent_work_dir(str(self.dir_a))
        time.sleep(0.01)
        vc.record_recent_work_dir(str(self.dir_b))
        self.assertEqual(self._paths(), [str(self.dir_b), str(self.dir_a)])
        first_a_ts = vc.recent_work_dirs()[1]["ts"]

        time.sleep(0.01)
        vc.record_recent_work_dir(str(self.dir_a))
        rows = vc.recent_work_dirs()
        self.assertEqual(
            [e["path"] for e in rows], [str(self.dir_a), str(self.dir_b)],
        )
        self.assertGreater(rows[0]["ts"], first_a_ts)
        self.assertGreater(rows[0]["ts"], rows[1]["ts"])
        # One row per directory, persisted in config.json alongside the
        # other settings.
        stored = json.loads(vc.CONFIG_PATH.read_text())["recent_work_dirs"]
        self.assertEqual(len(stored), 2)

    def test_another_spelling_replaces_the_row(self) -> None:
        # The clients tell directories apart by samePath (trailing
        # separator ignored); recording the other spelling must not
        # leave two rows for one directory.
        vc.record_recent_work_dir(str(self.dir_a))
        vc.record_recent_work_dir(str(self.dir_b))
        vc.record_recent_work_dir(str(self.dir_a) + "/")
        self.assertEqual(
            self._paths(), [str(self.dir_a) + "/", str(self.dir_b)],
        )

    def test_recording_keeps_other_settings(self) -> None:
        vc.save_config({"max_budget": 7, "work_dir": str(self.dir_a)})
        vc.record_recent_work_dir(str(self.dir_a))
        cfg = vc.load_config()
        self.assertEqual(cfg["max_budget"], 7)
        self.assertEqual(cfg["work_dir"], str(self.dir_a))
        self.assertEqual(self._paths(), [str(self.dir_a)])

    def test_non_directories_are_not_recorded(self) -> None:
        missing = Path(self.tmpdir) / "missing"
        a_file = Path(self.tmpdir) / "file.txt"
        a_file.write_text("x")
        vc.record_recent_work_dir(str(missing))
        vc.record_recent_work_dir(str(a_file))
        vc.record_recent_work_dir("")
        self.assertEqual(vc.recent_work_dirs(), [])
        self.assertFalse(vc.CONFIG_PATH.exists())

    def test_deleted_directories_disappear_from_the_list(self) -> None:
        vc.record_recent_work_dir(str(self.dir_a))
        vc.record_recent_work_dir(str(self.dir_b))
        shutil.rmtree(self.dir_a)
        self.assertEqual(self._paths(), [str(self.dir_b)])

    def test_malformed_stored_rows_are_skipped_and_order_is_by_ts(self) -> None:
        vc.CONFIG_DIR.mkdir(parents=True)
        vc.CONFIG_PATH.write_text(json.dumps({
            "recent_work_dirs": [
                {"path": str(self.dir_a), "ts": 10},
                {"path": str(self.dir_b), "ts": 20.5},
                {"path": str(self.dir_b)},
                {"path": 5, "ts": 30},
                {"ts": 40},
                "junk",
                None,
                {"path": str(self.dir_a), "ts": "31"},
            ],
        }))
        rows = vc.recent_work_dirs()
        self.assertEqual(
            rows,
            [
                {"path": str(self.dir_b), "ts": 20.5},
                {"path": str(self.dir_a), "ts": 10.0},
            ],
        )
        # Settings that a caller has just read hold the rows as the file
        # does: they are listed from those, and the file is not read again.
        stored = vc.load_config()
        vc.CONFIG_PATH.unlink()
        self.assertEqual(vc.recent_work_dirs(stored), rows)
        self.assertEqual(vc.recent_work_dirs(), [])

    def test_huge_and_non_finite_timestamps_are_skipped(self) -> None:
        """``10**1000`` overflows ``float()``; ``1e309`` parses as
        ``inf`` and would leave ``configData`` unparseable in the
        browser (``json.dumps`` emits ``Infinity``); booleans are not
        stamps.  None of them may poison the list."""
        vc.CONFIG_DIR.mkdir(parents=True)
        vc.CONFIG_PATH.write_text(
            '{"recent_work_dirs": ['
            f'{{"path": {json.dumps(str(self.dir_a))}, "ts": {10**1000}}}, '
            f'{{"path": {json.dumps(str(self.dir_a))}, "ts": 1e309}}, '
            f'{{"path": {json.dumps(str(self.dir_a))}, "ts": NaN}}, '
            f'{{"path": {json.dumps(str(self.dir_a))}, "ts": true}}, '
            f'{{"path": {json.dumps(str(self.dir_b))}, "ts": 5}}'
            "]}"
        )
        rows = vc.recent_work_dirs()
        self.assertEqual(rows, [{"path": str(self.dir_b), "ts": 5.0}])
        json.loads(json.dumps(rows, allow_nan=False))

    def test_non_list_value_is_ignored(self) -> None:
        vc.CONFIG_DIR.mkdir(parents=True)
        vc.CONFIG_PATH.write_text(json.dumps({"recent_work_dirs": "nope"}))
        self.assertEqual(vc.recent_work_dirs(), [])
        # Recording repairs the key.
        vc.record_recent_work_dir(str(self.dir_a))
        self.assertEqual(self._paths(), [str(self.dir_a)])

    def test_list_is_capped(self) -> None:
        dirs = []
        for i in range(vc.MAX_RECENT_WORK_DIRS + 3):
            d = Path(self.tmpdir) / f"d{i:02d}"
            d.mkdir()
            dirs.append(str(d))
            vc.record_recent_work_dir(str(d))
        paths = self._paths()
        self.assertEqual(len(paths), vc.MAX_RECENT_WORK_DIRS)
        # The most recent survive, the oldest three are gone.
        self.assertEqual(paths[0], dirs[-1])
        for gone in dirs[:3]:
            self.assertNotIn(gone, paths)


class TestRecentWorkDirsOverLocalChannel(IsolatedAsyncioTestCase):
    """``setWorkDir`` / ``saveConfig`` record, ``getConfig`` reports."""

    async def asyncSetUp(self) -> None:
        # Each cleanup is registered as soon as its resource exists, so a
        # failing setup undoes what it did; they run last-in first-out.
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, True)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        self.cfg = _IsolatedConfig()
        self.cfg.enter(self.tmpdir)
        self.addCleanup(self.cfg.exit)

        self.dir_a = Path(self.tmpdir) / "ws_a"
        self.dir_b = Path(self.tmpdir) / "ws_b"
        self.dir_a.mkdir()
        self.dir_b.mkdir()

        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        from kiss.tests.local_ws import _generate_self_signed_cert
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
        self._writers: list[LocalWriter] = []
        self.addAsyncCleanup(self._close_writers)

    async def _close_writers(self) -> None:
        for writer in self._writers:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def _connect(
        self,
    ) -> tuple[LocalReader, LocalWriter]:
        reader, writer = await open_local_connection(
            self.server, limit=16 * 1024 * 1024,
        )
        self._writers.append(writer)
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
    ) -> dict[str, Any]:
        # One deadline for the whole wait: a frame that does not match
        # (a heartbeat) must not restart it.
        async with asyncio.timeout(30.0):
            for _ in range(100):
                line = await reader.readline()
                assert line, "local channel closed unexpectedly"
                msg = json.loads(line.decode("utf-8"))
                assert isinstance(msg, dict)
                if predicate(msg):
                    return msg
        raise AssertionError("predicate never matched within 100 events")

    async def _recent_paths(
        self, reader: LocalReader, writer: LocalWriter,
    ) -> list[str]:
        await self._send(writer, {"type": "getConfig"})
        msg = await self._drain_until(
            reader, lambda m: m.get("type") == "configData",
        )
        rows = msg["config"]["recent_work_dirs"]
        self.assertEqual(
            rows, sorted(rows, key=lambda e: e["ts"], reverse=True),
        )
        return [e["path"] for e in rows]

    async def _events_until_config(
        self, reader: LocalReader, writer: LocalWriter, cmd: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Send *cmd*; return every event read up to the next ``configData``, it included."""
        await self._send(writer, cmd)
        events: list[dict[str, Any]] = []
        while not events or events[-1].get("type") != "configData":
            events.append(await self._drain_until(reader, lambda m: True))
        return events

    async def _wait_recorded(self, path: str) -> None:
        # setWorkDir has no reply; the record lands right after the
        # command is handled on the daemon's thread.
        for _ in range(200):
            if any(e["path"] == path for e in vc.recent_work_dirs()):
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"{path} never recorded")

    async def test_windows_and_webapp_share_one_history(self) -> None:
        """Two browser windows announce their folders (``setWorkDir``);
        a third client then picks one of them (``saveConfig``): every
        ``getConfig`` lists the shared history, most recent first."""
        reader_a, writer_a = await self._connect()
        reader_b, writer_b = await self._connect()
        await self._send(
            writer_a, {"type": "setWorkDir", "workDir": str(self.dir_a)},
        )
        await self._wait_recorded(str(self.dir_a))
        await self._send(
            writer_b, {"type": "setWorkDir", "workDir": str(self.dir_b)},
        )
        await self._wait_recorded(str(self.dir_b))

        self.assertEqual(
            await self._recent_paths(reader_a, writer_a),
            [str(self.dir_b), str(self.dir_a)],
        )
        # A fresh connection (the remote webapp) sees the same list.
        reader_c, writer_c = await self._connect()
        self.assertEqual(
            await self._recent_paths(reader_c, writer_c),
            [str(self.dir_b), str(self.dir_a)],
        )

        await self._send(
            writer_c,
            {"type": "saveConfig", "config": {"work_dir": str(self.dir_a)}},
        )
        await self._drain_until(
            reader_c,
            lambda m: (
                m.get("type") == "configData"
                and m.get("config", {}).get("work_dir") == str(self.dir_a)
            ),
        )
        self.assertEqual(
            await self._recent_paths(reader_c, writer_c),
            [str(self.dir_a), str(self.dir_b)],
        )
        # The sheet's folder is adopted as a pick is: stored, and every
        # window told.
        self.assertEqual(self.server._agent_server.work_dir, str(self.dir_a))
        self.assertEqual(vc.load_config()["work_dir"], str(self.dir_a))
        await self._drain_until(
            reader_a,
            lambda m: (
                m.get("type") == "workDirChanged" and m.get("workDir") == str(self.dir_a)
            ),
        )

    async def test_a_settings_save_with_a_refused_folder_saves_the_rest(self) -> None:
        """A ``saveConfig`` whose ``work_dir`` is no existing directory, a
        relative path or a file-system root keeps the folder in use and
        says so to its sender (the ``notice`` of a refused
        ``setWorkDir``); the sheet's other fields are saved all the same."""
        reader, writer = await self._connect()
        reader_other, writer_other = await self._connect()
        before = self.server._agent_server.work_dir
        a_file = Path(self.tmpdir) / "a_file"
        a_file.write_text("")
        refused = [
            str(Path(self.tmpdir) / "missing"), str(a_file), str(Path(self.tmpdir).anchor),
            os.path.relpath(self.dir_a),  # there, but named from where the daemon was started
        ]
        # The model of a custom endpoint: one the daemon offers without a credential.
        vc.save_config({"custom_endpoint": "http://127.0.0.1:9/v1"})
        for budget, folder in enumerate(refused, start=7):
            # ``default_work_dir``: the retired setting a page loaded before
            # the update still sends; it is not stored.
            events = await self._events_until_config(reader, writer, {
                "type": "saveConfig",
                "config": {
                    "work_dir": folder, "default_work_dir": str(self.dir_a),
                    "max_budget": budget, "default_model": "custom/v1",
                },
            })
            (notice,) = [e for e in events if e["type"] == "notice"]
            self.assertIn("cannot be used as the working directory", notice["text"])
            self.assertIn(before, notice["text"])
            config = events[-1]["config"]
            self.assertEqual(
                (config["work_dir"], config["max_budget"], config["default_model"]),
                (before, budget, "custom/v1"),
            )
            self.assertEqual(self.server._agent_server.work_dir, before)
            stored = json.loads(vc.CONFIG_PATH.read_text())
            self.assertNotIn("work_dir", stored)
            self.assertNotIn("default_work_dir", stored)
            self.assertEqual(stored["max_budget"], budget)
        # The folder in use comes back with every save of the sheet and is
        # not a refusal.
        events = await self._events_until_config(
            reader, writer, {"type": "saveConfig", "config": {"work_dir": before}},
        )
        self.assertEqual([e for e in events if e["type"] == "notice"], [])
        # The other window heard of no folder: nothing was adopted.
        seen = await self._events_until_config(reader_other, writer_other, {"type": "getConfig"})
        self.assertEqual(
            [e["type"] for e in seen if e["type"] in ("workDirChanged", "notice")], [],
        )
        self.assertEqual(await self._recent_paths(reader, writer), [before])

    async def test_a_folder_picked_for_one_chat_is_recorded_and_changes_no_default(self) -> None:
        """``pickWorkDir`` puts an existing directory in the list the
        folder drop-downs show and sends every window the list: no
        default folder moves and nothing is stored but the list.
        Anything that is no existing directory is not recorded, and a
        pick for a tab the registry does not list announces no tab."""
        reader, writer = await self._connect()
        reader_other, writer_other = await self._connect()
        before = self.server._agent_server.work_dir
        a_file = Path(self.tmpdir) / "a_file"
        a_file.write_text("")
        root = str(Path(self.tmpdir).anchor)
        pick = {"type": "pickWorkDir", "tabId": "t"}
        for unusable in (str(Path(self.tmpdir) / "missing"), str(a_file), "", 7, None, root):
            await self._send(writer, pick | {"workDir": unusable})
        await self._send(writer, pick)
        # A root the dispatcher did not blank (a caller inside the daemon).
        self.server._agent_server._handle_command(pick | {"workDir": root})
        await self._send(writer, pick | {"workDir": str(self.dir_a)})
        await self._wait_recorded(str(self.dir_a))
        await self._send(writer, pick | {"workDir": str(self.dir_b)})
        await self._wait_recorded(str(self.dir_b))

        for rd, wr in ((reader, writer), (reader_other, writer_other)):
            events = await self._events_until_config(rd, wr, {"type": "getConfig"})
            self.assertEqual(
                [e["type"] for e in events[:-1] if e["type"] in (
                    "workDirChanged", "notice", "configData", "tabs_state",
                )],
                [],
            )
            # Each recorded pick sent the list to both windows.
            lists = [e["dirs"] for e in events if e["type"] == "recentWorkDirs"]
            self.assertEqual(
                [[row["path"] for row in rows] for rows in lists],
                [[str(self.dir_a)], [str(self.dir_b), str(self.dir_a)]],
            )
            # A refusal is told to the window that picked (a field left out
            # or null is turned down before, as any command's); the command
            # from inside the daemon names no window and reaches both.
            refusals = [
                e for e in events
                if e["type"] == "notification" and "keeps the folder it had" in e["message"]
            ]
            self.assertEqual(len(refusals), 6 if rd is reader else 1)
            config = events[-1]["config"]
            self.assertEqual(config["work_dir"], before)
            self.assertEqual(
                [row["path"] for row in config["recent_work_dirs"]],
                [str(self.dir_b), str(self.dir_a)],
            )
        self.assertEqual(self.server._agent_server.work_dir, before)
        # ``voice_chat_id`` is what the first ``configData`` of a daemon draws.
        self.assertEqual(
            set(json.loads(vc.CONFIG_PATH.read_text())), {"recent_work_dirs", "voice_chat_id"},
        )
        # A list that cannot be written (a directory where the file
        # belongs) is logged, and the command still ends quietly.
        vc.CONFIG_PATH.unlink()
        vc.CONFIG_PATH.mkdir()
        with self.assertLogs("kiss.server.commands", level="WARNING") as logs:
            self.server._agent_server._handle_command(pick | {"workDir": str(self.dir_a)})
        self.assertIn("Could not record a picked folder", logs.output[0])

    async def test_deleted_directory_is_not_reported(self) -> None:
        reader, writer = await self._connect()
        await self._send(
            writer, {"type": "setWorkDir", "workDir": str(self.dir_a)},
        )
        await self._wait_recorded(str(self.dir_a))
        shutil.rmtree(self.dir_a)
        self.assertEqual(await self._recent_paths(reader, writer), [])

    async def test_save_config_reply_omits_deleted_directory(self) -> None:
        """The ``configData`` a ``saveConfig`` answers with is what the
        bottom strip's drop-down shows next: like ``getConfig`` it must
        leave out a recorded directory that was deleted since, even
        though the stored list still names it."""
        reader, writer = await self._connect()
        await self._send(
            writer, {"type": "setWorkDir", "workDir": str(self.dir_a)},
        )
        await self._wait_recorded(str(self.dir_a))
        await self._send(
            writer, {"type": "setWorkDir", "workDir": str(self.dir_b)},
        )
        await self._wait_recorded(str(self.dir_b))
        shutil.rmtree(self.dir_a)
        stored = json.loads(vc.CONFIG_PATH.read_text())["recent_work_dirs"]
        self.assertIn(str(self.dir_a), [e["path"] for e in stored])
        await self._send(
            writer, {"type": "saveConfig", "config": {"classify_tasks": True}},
        )
        msg = await self._drain_until(
            reader, lambda m: m.get("type") == "configData",
        )
        self.assertEqual(
            [e["path"] for e in msg["config"]["recent_work_dirs"]],
            [str(self.dir_b)],
        )

    async def test_panel_pick_records_persists_and_broadcasts(self) -> None:
        """A folder picked in any surface's bottom-strip drop-down
        arrives as ``setWorkDir``: it joins the shared history, becomes
        the global working directory, is persisted as ``config.json``
        ``work_dir`` and is broadcast as ``workDirChanged`` to every
        connection (here: the picking one and a second window)."""
        reader, writer = await self._connect()
        reader_other, _writer_other = await self._connect()
        await self._send(
            writer, {"type": "setWorkDir", "workDir": str(self.dir_a)},
        )
        await self._wait_recorded(str(self.dir_a))
        await self._send(
            writer, {"type": "setWorkDir", "workDir": str(self.dir_b)},
        )
        await self._wait_recorded(str(self.dir_b))
        for rd in (reader, reader_other):
            await self._drain_until(
                rd,
                lambda m: (
                    m.get("type") == "workDirChanged"
                    and m.get("workDir") == str(self.dir_b)
                ),
            )
        self.assertEqual(
            await self._recent_paths(reader, writer),
            [str(self.dir_b), str(self.dir_a)],
        )
        self.assertEqual(self.server._agent_server.work_dir, str(self.dir_b))
        self.assertEqual(vc.load_config().get("work_dir"), str(self.dir_b))

    async def test_folder_not_created_yet_is_persisted_but_not_listed(self) -> None:
        """A folder that does not exist yet (the first task creates it)
        is adopted and persisted as ``work_dir`` like any other, so a
        daemon restart keeps it; only the selected-so-far list, which
        holds existing directories, leaves it out."""
        reader, writer = await self._connect()
        missing = str(Path(self.tmpdir) / "not_created_yet")
        await self._send(
            writer, {"type": "setWorkDir", "workDir": missing, "reply": True},
        )
        reply = await self._drain_until(
            reader, lambda m: m.get("type") == "configData",
        )
        self.assertEqual(reply["config"]["work_dir"], missing)
        self.assertEqual(reply["config"]["recent_work_dirs"], [])
        self.assertEqual(self.server._agent_server.work_dir, missing)
        self.assertEqual(vc.load_config().get("work_dir"), missing)

    async def test_folder_removed_while_it_is_adopted_is_still_persisted(self) -> None:
        """The folder is there when the pick arrives and gone when its
        row is written (a peer removed it in between): ``work_dir`` is
        persisted all the same.  It used to be adopted and broadcast
        with nothing written, so a restart went back to the old one."""
        reader, writer = await self._connect()
        doomed = Path(self.tmpdir) / "removed_mid_adoption"
        doomed.mkdir()

        def remove_the_folder(frame_locals: dict[str, Any]) -> bool:
            shutil.rmtree(doomed, ignore_errors=True)
            return False

        with Pause(vc.record_recent_work_dir.__code__, remove_the_folder):
            await self._send(
                writer, {"type": "setWorkDir", "workDir": str(doomed), "reply": True},
            )
            reply = await self._drain_until(
                reader, lambda m: m.get("type") == "configData",
            )
        self.assertFalse(doomed.exists())
        self.assertEqual(reply["config"]["work_dir"], str(doomed))
        self.assertEqual(self.server._agent_server.work_dir, str(doomed))
        self.assertEqual(vc.load_config().get("work_dir"), str(doomed))

    async def test_filesystem_root_is_never_recorded(self) -> None:
        """``_apply_new_work_dir`` refuses a root before recording it."""
        self.server._agent_server._apply_new_work_dir("/")
        self.assertEqual(vc.recent_work_dirs(), [])
        reader, writer = await self._connect()
        self.assertEqual(await self._recent_paths(reader, writer), [])

    async def _list_of_a_page_when_a_pick_is_overtaken(
        self, overtaking: str, handler: CodeType,
    ) -> list[str]:
        """Return the folder list of a page after a pick of ``dir_a`` raced *overtaking* ``dir_b``.

        The pick is held between its read of the stored list and its
        send, where it must hold the lock every such command takes; a
        second window then sends the *overtaking* command
        (``pickWorkDir`` or ``setWorkDir``) for ``dir_b``, and the pick
        goes on once *handler*, the daemon's handler of that command,
        was entered with it.  The page's list is what ``main.js`` makes
        of the events: a ``recentWorkDirs`` replaces it, a
        ``workDirChanged`` puts its folder first.
        """
        reader, writer = await self._connect()
        _reader_other, writer_other = await self._connect()

        def the_list_after_the_first_pick(frame_locals: dict[str, Any]) -> bool:
            rows = frame_locals["stored"].get("recent_work_dirs") or []
            return [row["path"] for row in rows] == [str(self.dir_a)]

        entered = threading.Event()  # the handler of the second command
        held = Pause(vc._parse_recent_work_dirs.__code__, the_list_after_the_first_pick)
        with Pauses(held, Pause(handler, partial(_entered_for, str(self.dir_b), entered))):
            await self._send(
                writer, {"type": "pickWorkDir", "tabId": "t", "workDir": str(self.dir_a)},
            )
            self.assertTrue(await asyncio.to_thread(held.paused.wait, 10))
            # Nothing that stores or sends a list gets in between the read and the send.
            self.assertFalse(_is_free(_CommandsMixin._work_dir_lock))
            await self._send(
                writer_other, {"type": overtaking, "tabId": "t", "workDir": str(self.dir_b)},
            )
            self.assertTrue(await asyncio.to_thread(entered.wait, 10))
        page: list[str] = []
        for _ in range(2):
            event = await self._drain_until(
                reader, lambda m: m.get("type") in ("recentWorkDirs", "workDirChanged"),
            )
            if event["type"] == "recentWorkDirs":
                page = [row["path"] for row in event["dirs"]]
            else:
                page = [event["workDir"]] + [path for path in page if path != event["workDir"]]
        return page

    async def test_the_folder_list_sent_last_is_the_one_stored(self) -> None:
        """A pick read the stored list back outside the lock it recorded
        its folder under: held between that read and its send, it sent
        its older list after a later pick's (or after the
        ``workDirChanged`` of a folder adopted meanwhile) and put every
        folder drop-down back on a list without the later folder."""
        for overtaking, handler in (
            ("pickWorkDir", _CommandsMixin._cmd_pick_work_dir),
            ("setWorkDir", _CommandsMixin._cmd_set_work_dir),
        ):
            with self.subTest(overtaking=overtaking):
                vc.CONFIG_PATH.unlink(missing_ok=True)
                page = await self._list_of_a_page_when_a_pick_is_overtaken(
                    overtaking, handler.__code__,
                )
                self.assertEqual(page, [str(self.dir_b), str(self.dir_a)])
                self.assertEqual(page, [e["path"] for e in vc.recent_work_dirs()])

    async def test_two_saves_leave_the_settings_and_the_folder_of_one_of_them(self) -> None:
        """A save wrote its settings under the config lock and adopted
        its folder after releasing it: a second save landing in between
        left the folder of the first beside the settings of the second,
        a pair nobody saved.  The first save is held there, the second
        is sent and entered, and it lands after the first as a whole."""
        reader, writer = await self._connect()
        reader_other, writer_other = await self._connect()
        first, second = (str(self.dir_a), 11), (str(self.dir_b), 22)
        saves = [
            {"type": "saveConfig", "config": {"work_dir": folder, "max_budget": budget}}
            for folder, budget in (first, second)
        ]

        def stored() -> tuple[Any, Any]:
            config = vc.load_config()
            return config.get("work_dir"), config.get("max_budget")

        def adopting_the_first_folder(frame_locals: dict[str, Any]) -> bool:
            return bool(frame_locals.get("new_dir") == first[0])

        def is_config(event: dict[str, Any]) -> bool:
            return event.get("type") == "configData"

        entered = threading.Event()  # the handler of the second save
        held = Pause(_CommandsMixin._apply_new_work_dir.__code__, adopting_the_first_folder)
        noting = Pause(
            _CommandsMixin._cmd_save_config.__code__, partial(_entered_for, second[0], entered),
        )
        with Pauses(held, noting):
            await self._send(writer, saves[0])
            self.assertTrue(await asyncio.to_thread(held.paused.wait, 10))
            # No other save gets in between the settings of this one and its folder.
            self.assertFalse(_is_free(_CommandsMixin._work_dir_lock))
            await self._send(writer_other, saves[1])
            self.assertTrue(await asyncio.to_thread(entered.wait, 10))
        await self._drain_until(
            reader_other, lambda m: is_config(m) and m["config"]["work_dir"] == second[0],
        )
        await self._send(writer, {"type": "getConfig"})
        events: list[dict[str, Any]] = []
        while len([e for e in events if is_config(e)]) < 2:
            events.append(await self._drain_until(reader, lambda m: True))

        self.assertEqual(stored(), second)
        self.assertEqual(self.server._agent_server.work_dir, stored()[0])
        adopted = [e["workDir"] for e in events if e["type"] == "workDirChanged"]
        self.assertEqual(adopted[-1:], [stored()[0]])

    async def test_a_reply_holds_one_reading_of_the_settings(self) -> None:
        """``getConfig`` read ``config.json`` three times for one reply (settings, voice
        chat, folders), so its folders could be newer than its settings.  Held where it
        lists the folders while something that is not this daemon writes the file, the
        reply holds what was there before, whole, and the next one what is there now.
        The handler waits on its own thread, under the locks of a save: another
        connection is answered meanwhile."""
        reader, writer = await self._connect()
        reader_other, writer_other = await self._connect()
        vc.save_config({"max_budget": 11})
        vc.record_recent_work_dir(str(self.dir_a))
        with Pause(vc.recent_work_dirs.__code__, any_call) as held:
            await self._send(writer, {"type": "getConfig"})
            self.assertTrue(await asyncio.to_thread(held.paused.wait, 10))
            self.assertFalse(_is_free(_CommandsMixin._work_dir_lock))
            vc.save_config({"max_budget": 22})
            vc.record_recent_work_dir(str(self.dir_b))
            await self._send(writer_other, {"type": "ping"})
            await self._drain_until(reader_other, lambda m: m.get("type") == "pong")
        self.assertFalse(held.expired, "the handler was held on the event loop")
        await self._send(writer, {"type": "getConfig"})
        replies = [
            (await self._drain_until(reader, lambda m: m.get("type") == "configData"))["config"]
            for _ in range(2)
        ]
        seen = [(r["max_budget"], [row["path"] for row in r["recent_work_dirs"]]) for r in replies]
        self.assertEqual(seen, [(11, [str(self.dir_a)]), (22, [str(self.dir_b), str(self.dir_a)])])
        # What the three readings gave (the chat was drawn for the first reply).
        settings = vc.load_config()
        settings.update(
            voice_chat_id=vc.voice_chat_id(), recent_work_dirs=vc.recent_work_dirs(),
            work_dir=self.server._agent_server.work_dir,
            chrome_extension_dir=str(chrome_bridge.extension_dir()),
        )
        self.assertEqual(replies[1], settings)
        self.assertEqual(replies[0]["voice_chat_id"], settings["voice_chat_id"])
        self.assertTrue(settings["voice_chat_id"])

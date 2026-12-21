# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: the CHATS panel lists the tasks of every registered machine.

A local daemon runs in this process and a remote one in its own process
(:mod:`kiss.tests.remote_daemon`).  With the remote registered through
:func:`kiss.agents.sorcar.machines.add_and_introduce`, the local daemon's
``getHistory`` reply carries the union of both histories, each remote
row stamped with its machine, a task present on both machines listed
once (the local copy), and the registered machine names for the
panel's filter.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from kiss.agents.sorcar import machines as mach
from kiss.agents.sorcar import persistence as th
from kiss.core.user_config import save_config
from kiss.core.utils import unlink_waiting_for_holders
from kiss.server import sidebar_panels
from kiss.server.commands import BUDGET_NOT_A_BUDGET, BUDGET_NOT_RUNNING
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import find_free_port
from kiss.tests.local_ws import _generate_self_signed_cert, open_local_connection
from kiss.tests.remote_daemon import RemoteDaemon, start_remote_daemon
from kiss.tests.server.conftest import redirect_persistence, restore_persistence

ID_SHARED = "c" * 32


class MachineHistoryCase(IsolatedAsyncioTestCase):
    """One local daemon, one remote daemon, one registry: what the suites of CHATS share."""

    async def asyncSetUp(self) -> None:
        # Cleanups, each registered as its resource starts, not asyncTearDown:
        # unittest skips the tear-down when the set-up fails.
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.saved = redirect_persistence(self.tmpdir)
        self.addCleanup(restore_persistence, self.saved)
        # Local rows: one task shared with the remote (same id) and one of its own.
        self.local_task, _chat = th._add_task("local only", chat_id="chat-local")
        shared, _chat = th._add_task("shared task (local copy)", chat_id="chat-shared")
        db = th._get_db()
        db.execute("UPDATE task_history SET id = ? WHERE id = ?", (ID_SHARED, shared))
        db.execute("UPDATE task_history SET tags = 'coding' WHERE id = ?", (self.local_task,))
        # The local copy of the shared task is the newer one, so it is the
        # copy the merged list keeps (and the newest row overall).
        db.execute(
            "UPDATE task_history SET timestamp = ? WHERE id = ?",
            (time.time() + 100.0, ID_SHARED),
        )
        db.commit()

        # A reply here waits for the machine's page as long as its fetch
        # takes.  The fan-out's own bound is two seconds, after which a
        # machine contributes the page it last answered with: beside 48
        # other test processes one commit of the remote daemon, or one
        # ``mkdir`` of this one, took longer (Windows full run of
        # 2026-11-30), and the reply showed the rows from before the write
        # under test.  The bound has tests of its own (test_machines.py).
        self.addCleanup(setattr, mach, "HISTORY_FANOUT_WAIT", mach.HISTORY_FANOUT_WAIT)
        mach.HISTORY_FANOUT_WAIT = 2 * mach.REQUEST_TIMEOUT

        self.addCleanup(mach.save_machines, [])
        self.remote = await asyncio.to_thread(
            start_remote_daemon, Path(self.tmpdir) / "remote-home", password="pw-remote",
            seed=[
                {"chat_id": "chat-r", "task": "remote alpha"},
                {"chat_id": "chat-shared", "task": "shared task", "task_id": ID_SHARED},
            ],
        )
        self.addCleanup(self.remote.stop)
        await asyncio.to_thread(mach.add_and_introduce, "box", self.remote.url, "pw-remote")

        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=find_free_port(), certfile=str(certfile),
            keyfile=str(keyfile), url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        # Registered before the start: one that fails part-way is stopped too.
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self.reader, self.writer = await open_local_connection(self.server)
        self.addCleanup(self.writer.close)

    async def _history(self, **fields: Any) -> dict[str, Any]:
        cmd = {"type": "getHistory", "query": "", "offset": 0, "generation": 3, **fields}
        self.writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await self.writer.drain()
        for _ in range(100):
            line = await asyncio.wait_for(self.reader.readline(), timeout=20.0)
            assert line, "local connection closed"
            msg: dict[str, Any] = json.loads(line.decode("utf-8"))
            if msg.get("type") == "history" and msg.get("generation") == 3:
                return msg
        raise AssertionError("no history reply")

    async def _redirect_remote_database(self, target: Path | None) -> None:
        """Ask the remote test daemon to use *target*, then wait for its acknowledgement."""
        control = self.remote.home / "history-db-redirect"
        status = self.remote.home / "history-db-redirect.status"
        expected = target or self.remote.home / "history.db"
        if target is None:
            # The daemon's watch opens the file twenty times a second, and
            # Windows deletes no file that another process has open.
            unlink_waiting_for_holders(control)
        else:
            control.write_text(str(target))
        for _ in range(200):
            try:
                if status.read_text() == str(expected):
                    return
            except OSError:
                pass
            await asyncio.sleep(0.05)
        self.fail(f"remote database redirect was not acknowledged: {expected}")

    async def _answers_while_a_write_is_stuck(self, name: str, remote: RemoteDaemon) -> None:
        """Check that machine *name*, daemon *remote*, answers while its daemon waits to write."""
        machine = next(m for m in mach.load_machines() if m.name == name)
        alpha = remote.task_ids["chat-r/remote alpha"]
        holder = sqlite3.connect(remote.home / "history.db", isolation_level=None)
        self.addCleanup(holder.close)
        holder.execute("UPDATE task_history SET cost = 2.5 WHERE id = ?", (alpha,))
        holder.execute("BEGIN IMMEDIATE")
        holder.execute("UPDATE task_history SET cost = 99 WHERE id = ?", (alpha,))
        # On a lane of its own: a connection's commands are served one at a
        # time, and this one is not done until the database is free.
        favorite = {"type": "setFavorite", "taskId": alpha, "isFavorite": True}
        await asyncio.to_thread(mach.link_for(machine, "writer").request, favorite, "")
        await asyncio.sleep(1.0)  # the daemon's write now waits for the database

        link = mach.link_for(machine)
        page = await asyncio.to_thread(mach.fetch_history, machine, "", "", mach.HISTORY_PAGE)
        usage = await asyncio.to_thread(
            link.request, {"type": "getTaskUsage", "taskIds": [alpha]}, "taskUsage",
        )
        await self._more_answers(link, alpha)
        await asyncio.to_thread(link.request, {"type": "ping"}, "pong")
        rows = {s["title"]: s for s in page.rows}
        self.assertEqual(set(rows), {"remote alpha", "shared task"})
        self.assertFalse(rows["remote alpha"]["is_favorite"], "the daemon's write was not stuck")
        self.assertEqual(rows["remote alpha"]["cost"], 2.5)
        self.assertEqual(usage["tasks"][alpha]["cost"], 2.5)

        holder.execute("ROLLBACK")
        # The daemon's write lands once the database is free.
        for _ in range(100):
            page = await asyncio.to_thread(mach.fetch_history, machine, "", "", mach.HISTORY_PAGE)
            if any(s["is_favorite"] for s in page.rows):
                break
            await asyncio.sleep(0.1)
        self.assertEqual([s["title"] for s in page.rows if s["is_favorite"]], ["remote alpha"])

    async def _more_answers(self, link: mach.MachineLink, task_id: str) -> None:
        """Ask over *link* what else a machine answers about *task_id* while its write is stuck.

        Nothing here; a suite of a daemon with more commands asks them.
        """


class TestMachineHistory(MachineHistoryCase):
    """The CHATS panel lists the tasks of both machines."""

    async def test_history_merges_both_machines_without_duplicates(self) -> None:
        """Every machine's tasks are listed once, stamped, with the filter names."""
        reply = await self._history()
        self.assertEqual(reply["machines"], ["box"])
        self.assertEqual(reply["localMachine"], socket.gethostname().split(".")[0])
        rows = {s["title"]: s for s in reply["sessions"]}
        self.assertEqual(
            set(rows), {"local only", "shared task (local copy)", "remote alpha"},
        )
        self.assertEqual(len(reply["sessions"]), 3)
        self.assertNotIn("machine", rows["local only"])
        self.assertNotIn("machine", rows["shared task (local copy)"])
        self.assertEqual(rows["shared task (local copy)"]["task_id"], ID_SHARED)
        self.assertEqual(rows["remote alpha"]["machine"], "box")
        self.assertEqual(rows["remote alpha"]["machine_url"], self.remote.url)
        self.assertEqual(rows["remote alpha"]["id"], "chat-r")
        # The remote row carries the chat-header fields its daemon computed.
        self.assertEqual(rows["remote alpha"]["chat_first_task"], "remote alpha")
        # Newest first across machines.
        self.assertEqual(
            [s["title"] for s in reply["sessions"]],
            ["shared task (local copy)", "remote alpha", "local only"],
        )
        # The date range spans both histories.
        timestamps = [s["timestamp"] for s in reply["sessions"]]
        self.assertLessEqual(reply["dateRange"]["min"], min(timestamps))
        self.assertGreaterEqual(reply["dateRange"]["max"], max(timestamps))

    async def test_a_page_holds_as_many_rows_as_it_asks_for(self) -> None:
        """A page of ``limit`` rows is cut from the union of both histories.

        The CHATS panel asks for the rows that fill it in one request, so the
        machine is asked for as many in one request too.  No reply holds more
        than ``HISTORY_MAX_PAGE`` rows: a longer list of a machine's rows takes
        several.  (A machine too old to grant a ``limit`` sends ``HISTORY_PAGE``
        rows and names none; that reading of its reply needs such a daemon and
        is not exercised here.)
        """
        old = mach.HISTORY_MAX_PAGE + 20
        remote_db = sqlite3.connect(self.remote.home / "history.db")
        self.addCleanup(remote_db.close)
        remote_db.executemany(
            "INSERT INTO task_history (id, timestamp, task, chat_id) VALUES (?, ?, ?, ?)",
            [(f"{i:032x}", 1_000.0 + i, f"old {i}", f"chat-old-{i}") for i in range(old)],
        )
        remote_db.commit()

        reply = await self._history(limit=120)
        titles = [s["title"] for s in reply["sessions"]]
        self.assertEqual((reply["limit"], len(titles)), (120, 120))
        self.assertEqual(titles[3:5], [f"old {old - 1}", f"old {old - 2}"])
        reply = await self._history(offset=120, limit=120)
        self.assertEqual(reply["sessions"][0]["title"], f"old {old - 118}")
        reply = await self._history(limit=10**6)
        self.assertEqual(
            (reply["limit"], len(reply["sessions"])), (mach.HISTORY_MAX_PAGE,) * 2,
        )

        machine = next(m for m in mach.load_machines() if m.name == "box")
        for wanted, got in ((mach.HISTORY_MAX_PAGE + 10,) * 2, (10**4, old + 2)):
            page = await asyncio.to_thread(mach.fetch_history, machine, "", "", wanted)
            self.assertEqual(len({s["task_id"] for s in page.rows}), got)

    async def test_machine_filter_selects_one_source(self) -> None:
        """``machine`` narrows the page to one machine or to this daemon."""
        reply = await self._history(machine="box")
        self.assertEqual(
            sorted(s["title"] for s in reply["sessions"]), ["remote alpha", "shared task"],
        )
        self.assertTrue(all(s["machine"] == "box" for s in reply["sessions"]))
        self.assertEqual(reply["machines"], ["box"])
        reply = await self._history(machine=mach.LOCAL_MACHINE)
        self.assertEqual(
            sorted(s["title"] for s in reply["sessions"]),
            ["local only", "shared task (local copy)"],
        )
        self.assertTrue(all("machine" not in s for s in reply["sessions"]))
        self.assertEqual(reply["machines"], ["box"])
        reply = await self._history(machine="nobody")
        self.assertEqual(reply["sessions"], [])

    async def test_a_synced_row_is_listed_as_the_machine_it_ran_on(self) -> None:
        """A row a history sync copied in from a machine is that machine's, not this daemon's."""
        synced, _chat = th._add_task("synced from box", chat_id="chat-synced")
        stray, _chat = th._add_task("synced from an unregistered host", chat_id="chat-stray")
        db = th._get_db()
        db.execute("UPDATE task_history SET machine = 'box' WHERE id = ?", (synced,))
        db.execute("UPDATE task_history SET machine = 'gone-host' WHERE id = ?", (stray,))
        db.commit()
        reply = await self._history()
        rows = {s["title"]: s for s in reply["sessions"]}
        self.assertEqual(rows["synced from box"]["machine"], "box")
        self.assertEqual(rows["synced from box"]["machine_url"], self.remote.url)
        self.assertNotIn("machine", rows["synced from an unregistered host"])
        self.assertNotIn("machine", rows["local only"])
        self.assertTrue(all("origin" not in s for s in reply["sessions"]))
        # This machine's own rows -- what another daemon's fan-out asks
        # for -- leave out every row that ran elsewhere.
        reply = await self._history(machine=mach.LOCAL_MACHINE)
        self.assertEqual(
            sorted(s["title"] for s in reply["sessions"]),
            ["local only", "shared task (local copy)"],
        )

    async def test_a_daemon_registered_with_itself_does_not_recurse(self) -> None:
        """A machine pointing back at this daemon adds nothing and never loops."""
        # A machine is added with the remote password of its daemon: this
        # daemon gets one (the shared config.json is restored after the test).
        save_config({"remote_password": "pw-self"})
        added = await asyncio.to_thread(
            mach.add_and_introduce, "self", f"https://127.0.0.1:{self.server.port}", "pw-self",
        )
        # The entry holds the key the daemon answered with: this machine's own.
        self.assertEqual(mach.key_fingerprint(added.machine.key), mach.own_fingerprint())
        reply = await self._history()
        self.assertEqual(reply["machines"], ["box", "self"])
        self.assertEqual(
            [s["title"] for s in reply["sessions"]],
            ["shared task (local copy)", "remote alpha", "local only"],
        )
        self.assertTrue(all(s.get("machine", "") != "self" for s in reply["sessions"]))

    async def test_query_tag_and_offset_apply_to_the_union(self) -> None:
        """A search and a tag reach the remote too; offsets page the union."""
        reply = await self._history(query="alpha")
        self.assertEqual([s["title"] for s in reply["sessions"]], ["remote alpha"])
        reply = await self._history(tag="coding")
        self.assertEqual([s["title"] for s in reply["sessions"]], ["local only"])
        page = await self._history(offset=2)
        self.assertEqual(len(page["sessions"]), 1)
        self.assertEqual(page["offset"], 2)
        self.assertEqual(
            page["sessions"][0]["title"], (await self._history())["sessions"][2]["title"],
        )

    async def test_without_machines_the_reply_is_local_only(self) -> None:
        """An empty registry: local rows, no stamps, an empty machine list."""
        self.assertIsNotNone(mach.remove_and_tell("box"))
        reply = await self._history()
        self.assertEqual(reply["machines"], [])
        self.assertEqual(
            sorted(s["title"] for s in reply["sessions"]),
            ["local only", "shared task (local copy)"],
        )
        self.assertTrue(all("machine" not in s for s in reply["sessions"]))

    async def test_the_reply_labels_an_address_named_machine_by_its_host_name(self) -> None:
        """A machine registered by its address is labelled by the host name of its history reply."""
        mach._hosts.clear()
        # The daemon of ``box`` added again by its address alone: a machine
        # has one entry (it is known by its key), so this one replaces ``box``.
        await asyncio.to_thread(mach.add_and_introduce, "", self.remote.url, "pw-remote")
        host = socket.gethostname().split(".")[0]
        reply = await self._history()
        self.assertEqual(reply["machines"], ["127.0.0.1"])
        self.assertEqual(reply["machineLabels"], {"127.0.0.1": host})
        # The label outlives the machine: the host name of its last reply.
        self.remote.stop()
        reply = await self._history()
        self.assertEqual(reply["machineLabels"], {"127.0.0.1": host})

    async def test_a_machine_that_stops_answering_keeps_its_rows(self) -> None:
        """The rows a machine last answered with stay listed while it is down."""
        before = await self._history()
        self.remote.stop()
        reply = await self._history()
        self.assertEqual(
            [s["title"] for s in reply["sessions"]],
            [s["title"] for s in before["sessions"]],
        )
        self.assertEqual(
            [s["title"] for s in reply["sessions"] if s.get("machine") == "box"],
            ["remote alpha"],
        )
        self.assertEqual(reply["dateRange"], before["dateRange"])
        # A search is not remembered: it reaches the machine or shows nothing of it.
        reply = await self._history(query="alpha")
        self.assertEqual(reply["sessions"], [])

    async def test_a_machine_answers_while_a_write_to_its_history_is_stuck(self) -> None:
        """A machine whose daemon waits to write its history still answers CHATS and the spend sync.

        Another connection holds the write lock of the machine's ``history.db`` with a
        change it has not committed (a history sync merging a delta, a CLI run), so a
        write of the machine's daemon waits for the database, as the process's writer.
        What another daemon's link asks for (``getHistory`` for the CHATS rows,
        ``getTaskUsage`` for the spend sync) reads the last committed state and waits
        for neither: each answers within the link's ``REQUEST_TIMEOUT`` (the link
        raises otherwise), and the daemon keeps answering a ``ping``.
        """
        await self._answers_while_a_write_is_stuck("box", self.remote)

    async def test_a_read_of_several_statements_leaves_no_transaction_open_when_it_fails(
        self,
    ) -> None:
        """Whose a chat is and the top of a task's tree are read in a transaction of their own.

        Inside another one SQLite refuses to begin it.  The read then ends what is open
        on the thread's connection: a transaction left there would fail every later
        ``BEGIN`` of the thread and keep a snapshot no checkpoint could pass.
        """
        db = th._get_db()
        db.execute("BEGIN")
        with self.assertRaisesRegex(sqlite3.OperationalError, "within a transaction"):
            th._chat_owners(["chat-local"])
        self.assertFalse(db.in_transaction)
        db.execute("BEGIN")
        with self.assertRaisesRegex(sqlite3.OperationalError, "within a transaction"):
            th._top_level_task(ID_SHARED)
        self.assertFalse(db.in_transaction)
        self.assertEqual(th._chat_owners(["chat-local"]), {"chat-local": ""})
        self.assertEqual(
            th._top_level_task(ID_SHARED), {"id": ID_SHARED, "chat_id": "chat-shared", "user": ""},
        )

    async def _write(
        self, cmd: dict[str, Any], reply_type: str = "tasks_updated",
    ) -> dict[str, Any]:
        """Send the CHATS-panel write *cmd* and return the first *reply_type* message."""
        self.writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await self.writer.drain()
        return await self._next(reply_type)

    async def _next(self, reply_type: str) -> dict[str, Any]:
        """Return the next *reply_type* message of the page's connection."""
        for _ in range(100):
            line = await asyncio.wait_for(self.reader.readline(), timeout=20.0)
            assert line, "local connection closed"
            msg: dict[str, Any] = json.loads(line.decode("utf-8"))
            if msg.get("type") == reply_type:
                return msg
            self.assertNotEqual(msg.get("type"), "notice", msg)
        raise AssertionError(f"no {reply_type}")

    async def test_writes_to_a_remote_row_reach_its_machine(self) -> None:
        """Favourite, rename, chat star and delete stamped ``machine`` change that machine only."""
        rows = {s["title"]: s for s in (await self._history(machine="box"))["sessions"]}
        alpha = rows["remote alpha"]["task_id"]
        await self._write(
            {"type": "setFavorite", "taskId": alpha, "isFavorite": True, "machine": "box"},
        )
        rows = {s["title"]: s for s in (await self._history())["sessions"]}
        self.assertTrue(rows["remote alpha"]["is_favorite"])
        self.assertFalse(rows["local only"].get("is_favorite"))

        await self._write(
            {"type": "setChatSummary", "chatId": "chat-r", "summary": "Renamed", "machine": "box"},
        )
        rows = {s["title"]: s for s in (await self._history())["sessions"]}
        self.assertEqual(rows["remote alpha"]["chat_summary"], "Renamed")

        await self._write(
            {"type": "setChatFavorite", "chatId": "chat-r", "isFavorite": True, "machine": "box"},
        )
        rows = {s["title"]: s for s in (await self._history())["sessions"]}
        self.assertTrue(rows["remote alpha"]["chat_is_favorite"])
        self.assertFalse(rows["local only"]["chat_is_favorite"])

        # The shared chat goes from the machine; this daemon's copy stays.
        await self._write(
            {"type": "deleteChat", "chatId": "chat-shared", "tabId": "t", "machine": "box"},
        )
        await self._write(
            {"type": "deleteTask", "taskId": alpha, "tabId": "t", "machine": "box"},
        )
        self.assertEqual((await self._history(machine="box"))["sessions"], [])
        self.assertEqual(
            sorted(s["title"] for s in (await self._history())["sessions"]),
            ["local only", "shared task (local copy)"],
        )

    async def _listed(self) -> tuple[list[str], dict[str, dict[str, Any]]]:
        """The merged list's titles in order, and its rows by title."""
        sessions = (await self._history())["sessions"]
        return [s["title"] for s in sessions], {s["title"]: s for s in sessions}

    async def test_a_pin_is_written_where_its_row_lives_and_lists_it_first(self) -> None:
        """``setPinned`` / ``setChatPinned`` pin a row here or on its machine; pinned rows lead."""
        order, rows = await self._listed()
        self.assertEqual(order, ["shared task (local copy)", "remote alpha", "local only"])
        self.assertFalse([r for r in rows.values() if r["is_pinned"] or r["chat_is_pinned"]])
        alpha = rows["remote alpha"]["task_id"]

        # A task of this daemon: its oldest row moves over the two newer ones.
        await self._write({"type": "setPinned", "taskId": self.local_task, "isPinned": True})
        order, rows = await self._listed()
        self.assertEqual(order, ["local only", "shared task (local copy)", "remote alpha"])
        self.assertEqual(
            (rows["local only"]["is_pinned"], rows["local only"]["chat_is_pinned"]), (True, False),
        )

        # A chat of the machine is pinned in the machine's database, not
        # here; the pinned rows of both machines are listed newest first.
        await self._write(
            {"type": "setChatPinned", "chatId": "chat-r", "isPinned": True, "machine": "box"},
        )
        order, rows = await self._listed()
        self.assertEqual(order, ["remote alpha", "local only", "shared task (local copy)"])
        self.assertEqual(
            (rows["remote alpha"]["is_pinned"], rows["remote alpha"]["chat_is_pinned"]),
            (False, True),
        )
        self.assertEqual(th._chat_summaries(["chat-r"]), {})

        # Unpinned, a row is listed by its time again.
        await self._write({"type": "setPinned", "taskId": self.local_task, "isPinned": False})
        order, _rows = await self._listed()
        self.assertEqual(order, ["remote alpha", "shared task (local copy)", "local only"])

        # The machine's task keeps its own pin when its chat loses the chat's.
        await self._write(
            {"type": "setPinned", "taskId": alpha, "isPinned": True, "machine": "box"},
        )
        await self._write(
            {"type": "setChatPinned", "chatId": "chat-r", "isPinned": False, "machine": "box"},
        )
        await self._write({"type": "setChatPinned", "chatId": "chat-local", "isPinned": True})
        order, rows = await self._listed()
        self.assertEqual(order, ["remote alpha", "local only", "shared task (local copy)"])
        self.assertEqual(
            (rows["remote alpha"]["is_pinned"], rows["remote alpha"]["chat_is_pinned"]),
            (True, False),
        )
        self.assertEqual(
            (rows["local only"]["is_pinned"], rows["local only"]["chat_is_pinned"]), (False, True),
        )

    async def test_a_machine_whose_history_fails_answers_with_the_failure(self) -> None:
        """A machine that cannot open its ``history.db`` still answers the spend sync and a delete.

        The test daemon redirects its database path to a directory, so
        every open raises ``sqlite3.OperationalError``.  Neither command
        was answered: the asking link waited out its timeout and dropped
        its connection, and the delete's failure read as a machine that
        could not be reached.
        """
        machine = next(m for m in mach.load_machines() if m.name == "box")
        alpha = self.remote.task_ids["chat-r/remote alpha"]
        db_file = self.remote.home / "history.db"
        blocked = db_file.with_name("history.db.blocked")
        blocked.mkdir()
        await self._redirect_remote_database(blocked)

        usage = await asyncio.to_thread(
            mach.link_for(machine).request,
            {"type": "getTaskUsage", "taskIds": [alpha]}, "taskUsage",
        )
        self.assertNotIn("tasks", usage, "a failed read must not pass for 'no such task'")
        self.assertIn("unable to open database file", usage["error"])
        delete = {"type": "deleteTask", "taskId": alpha, "tabId": "tab-9", "machine": "box"}
        notice = await self._write(delete, "notice")
        self.assertEqual(notice["tabId"], "tab-9")
        self.assertIn("box: Cannot delete the task: unable to open database file", notice["text"])
        # The daemon nudges the pages after every write it forwards, a refused
        # one too, once the notice is out.  Read here: the delete below would
        # take this nudge for its own, and its history be asked before the
        # machine has deleted the task (the fetch then overtook the delete on
        # the machine's link in the full-suite run of 2026-11-15).
        await self._next("tasks_updated")

        await self._redirect_remote_database(None)
        blocked.rmdir()
        await self._write(delete)
        self.assertEqual(
            [s["title"] for s in (await self._history(machine="box"))["sessions"]],
            ["shared task"],
        )

    async def test_a_write_to_an_unknown_machine_tells_the_tab(self) -> None:
        """A write naming no registered machine answers with a notice for the tab."""
        notice = await self._write(
            {"type": "deleteTask", "taskId": "x", "tabId": "tab-9", "machine": "nobody"},
            "notice",
        )
        self.assertEqual(notice["tabId"], "tab-9")
        self.assertIn("nobody", notice["text"])

    async def test_the_tags_of_a_machine_task_are_read_and_edited_on_that_machine(self) -> None:
        """``getTaskTags`` / ``setTaskTags`` stamped ``machine`` reach that machine's row.

        The Task Info line's Tags row of a tab bound to a machine.  No
        answer may reach the page as a ``notice`` (:meth:`_next`).
        """
        remote_db = sqlite3.connect(self.remote.home / "history.db")
        self.addCleanup(remote_db.close)
        remote_db.execute("UPDATE task_history SET tags = 'work,coding' WHERE id = ?", (ID_SHARED,))
        remote_db.commit()
        get = {"type": "getTaskTags", "taskId": ID_SHARED, "machine": "box"}
        # The machine's daemon added the row and has not ended it: its task still runs there.
        reply = await self._write(get, "taskTags")
        self.assertEqual((reply["tags"], reply["editable"]), (["work", "coding"], False))
        remote_db.execute("UPDATE task_history SET end_ts = 1000 WHERE id = ?", (ID_SHARED,))
        remote_db.commit()
        reply = await self._write(get, "taskTags")
        self.assertEqual(
            (reply["tags"], reply["editable"], reply["machine"]), (["work", "coding"], True, "box"),
        )
        self.assertNotIn("generation", reply, "the link's generation is not the page's")

        edit = {**get, "type": "setTaskTags", "tags": ["testing", "work"]}
        reply = await self._write(edit, "taskTags")
        self.assertEqual((reply["tags"], reply["machine"]), (["work", "testing"], "box"))
        await self._next("tasks_updated")  # every page refetches the merged history
        stored = remote_db.execute("SELECT tags FROM task_history WHERE id = ?", (ID_SHARED,))
        self.assertEqual(stored.fetchone()[0], "work,testing")
        self.assertEqual(
            th._load_task_tags(ID_SHARED, set())[0], [], "this daemon's copy is not the row",
        )

        # The machine's refusal is the answer, and so is its ``error`` frame
        # (what a daemon from before the Tags row sends): the machine is
        # not counted as down for it, the next command is answered.
        reply = await self._write({**edit, "tags": ["urgent"]}, "taskTags")
        self.assertEqual(
            (reply["tags"], reply["error"]), (["work", "testing"], "There is no tag named urgent."),
        )
        await self._next("tasks_updated")
        refused = await asyncio.to_thread(
            sidebar_panels.machine_task_tags_reply, "box", {"type": "setTaskTags", "taskId": "t"},
        )
        self.assertEqual(
            {**refused, "error": ""},
            {"type": "taskTags", "taskId": "t", "machine": "box", "error": ""},
        )
        self.assertIn("tags", refused["error"])
        self.assertEqual((await self._write(get, "taskTags"))["tags"], ["work", "testing"])

        reply = await self._write({**get, "machine": "nobody"}, "taskTags")
        self.assertEqual((reply["taskId"], reply["machine"]), (ID_SHARED, "nobody"))
        self.assertIn("nobody", reply["error"])
        self.assertNotIn("tags", reply, "the page keeps its row for an answer without tags")

    async def test_the_budget_of_a_machine_task_is_changed_on_that_machine(self) -> None:
        """``setTaskBudget`` stamped ``machine`` is answered by that machine's daemon.

        The Task Info line's Max budget row of a tab bound to a machine.
        No agent runs the task on the machine here, so its daemon's
        answer is its refusal: that answer reaches the page, stamped
        ``machine``, and never as a ``notice`` (:meth:`_next`).  So does
        this daemon's, given for a machine that is not registered or is down.
        """
        change = {"type": "setTaskBudget", "taskId": ID_SHARED, "machine": "box"}
        for budget, error in ((7.5, BUDGET_NOT_RUNNING), (0, BUDGET_NOT_A_BUDGET)):
            reply = await self._write({**change, "maxBudget": budget}, "taskBudget")
            self.assertEqual(
                (reply["taskId"], reply["maxBudget"], reply["error"], reply["machine"]),
                (ID_SHARED, None, error, "box"),
            )
            self.assertNotIn("generation", reply, "the link's generation is not the page's")

        reply = await self._write({**change, "maxBudget": 7.5, "machine": "nobody"}, "taskBudget")
        self.assertEqual(
            (reply["taskId"], reply["maxBudget"], reply["machine"]), (ID_SHARED, None, "nobody"),
        )
        self.assertIn("nobody", reply["error"])

        # The machine's daemon is down: the answer is this daemon's, within the wait of
        # :meth:`_next` for a frame.
        self.remote.stop()
        reply = await self._write({**change, "maxBudget": 7.5}, "taskBudget")
        self.assertEqual(
            (reply["taskId"], reply["maxBudget"], reply["machine"]), (ID_SHARED, None, "box"),
        )
        self.assertIn("box", reply["error"])

    async def test_a_dead_machine_hides_nothing_local(self) -> None:
        """A machine down before it ever answered lists nothing; the local rows stay."""
        self.remote.stop()
        mach._hosts.clear()
        reply = await self._history()
        self.assertEqual(reply["machines"], ["box"])
        self.assertEqual(
            reply["machineLabels"], {"box": "box"}, "a chosen name is the label",
        )
        self.assertEqual(
            sorted(s["title"] for s in reply["sessions"]),
            ["local only", "shared task (local copy)"],
        )

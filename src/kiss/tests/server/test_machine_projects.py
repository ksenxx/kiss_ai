# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: a project is its machine's, whichever daemon the page is served by.

A local daemon (in-process) and a remote one (subprocess) registered
as ``box``, as in ``test_machine_history.py``.  The page's project
commands stamped ``machine: "box"`` are carried out by box's daemon in
its own ``history.db``: ``getProjects``, ``saveProject``,
``setProjectPinned``, ``deleteProject``, ``setChatProject`` and the
``getHistory`` of a project.  What box holds is read back the way a
page reads it, with ``getProjects`` and ``getHistory``.

Not reachable by a command, and so called directly where it is
covered: ``AgentServer._get_history`` without a ``viewer`` (every
command has a sender, ``commands.sender_of``).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import machines as mach
from kiss.agents.sorcar import persistence as th
from kiss.core.user_config import save_config
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.test_machine_history import OWNERS, MachineHistoryCase
from kiss.tests.server.test_remote_tabs import RemoteTabsHarness

BOX = {"machine": "box"}
DOWN = r"box \(https://127\.0\.0\.1:\d+\) (is unreachable|did not answer)"
"""What the link says of box once its daemon is gone: the dial is refused, or the socket it
kept turns out closed only after the request went out."""


class TestMachineProjects(MachineHistoryCase):
    """The project commands of a page, stamped with a registered machine."""

    remote_config = {"default_model": "remote-model", "max_budget": 7}
    # A chat of box that no test puts in a project: a list that forgot the
    # project it was asked for would hold it.
    remote_seed = ({"chat_id": "chat-out", "task": "remote outside"},)

    async def _save(self, **project: Any) -> str:
        """Save *project* on box as a page does and return its id there."""
        saved = await self._write(
            {"type": "saveProject", "project": project, "requestId": "r", **BOX}, "projectSaved",
        )
        self.assertEqual((saved["requestId"], saved["machine"]), ("r", "box"))
        self.assertNotIn("generation", saved)
        await self._next("tasks_updated")
        return str(saved["id"])

    async def _box(self) -> dict[str, Any]:
        """Return box's ``projects`` as this daemon relays it."""
        return await self._write({"type": "getProjects", **BOX}, "projects")

    async def _titles(self, **fields: Any) -> list[str]:
        """Return the titles of the history page *fields* asks for."""
        return [row["title"] for row in (await self._history(**fields))["sessions"]]

    def _copy_here(self, project_id: str) -> None:
        """Give this daemon a project of id *project_id* too, as a copied ``history.db`` does."""
        mine = th._save_project("", "Mine", "", None)
        db = th._get_db()
        db.execute("UPDATE projects SET id = ? WHERE id = ?", (project_id, mine))
        db.commit()

    async def test_the_projects_of_a_machine_are_listed_from_it(self) -> None:
        """``getProjects`` names the machine whose projects it lists; this daemon's are as ever."""
        paper = await self._save(name="Paper", description="draft")
        mine = th._save_project("", "Mine", "", None)
        listed = await self._write({"type": "getProjects", "generation": 7, **BOX}, "projects")
        self.assertEqual(
            [(p["id"], p["name"], p["description"]) for p in listed["projects"]],
            [(paper, "Paper", "draft")],
        )
        self.assertEqual(
            sorted(listed), ["chatProjects", "forwarded", "machine", "projects", "ts", "type"],
        )
        self.assertEqual((listed["machine"], listed["forwarded"]), ("box", True))
        # This daemon's own list says nothing of a machine, and echoes no
        # generation: the page counts no request of this kind.
        own = await self._write({"type": "getProjects", "generation": 7}, "projects")
        self.assertEqual([p["id"] for p in own["projects"]], [mine])
        self.assertEqual(sorted(own), ["chatProjects", "projects", "ts", "type"])
        unknown = await self._write({"type": "getProjects", "machine": "nobody"}, "projects")
        self.assertEqual(unknown, {
            "type": "projects", "error": "no machine named 'nobody'", "machine": "nobody",
            "forwarded": True,
        })

    async def test_a_project_is_saved_on_its_machine_over_that_machines_settings(self) -> None:
        """A save stores the project in box's database, less what box's own settings say."""
        save_config({"default_model": "local-model", "max_budget": 3})
        paper = await self._save(name="Paper", description="draft")
        self.assertEqual(th._list_projects(), [])
        self.assertEqual((await self._box())["projects"][0]["settings"], {})
        # The model is box's default and the budget is not, though here it is the reverse.
        await self._save(
            id=paper, name="Paper", settings={"default_model": "remote-model", "max_budget": 3},
        )
        self.assertEqual((await self._box())["projects"][0]["settings"], {"max_budget": 3.0})
        await self._write({
            "type": "saveProject", "changed": ["description"], "requestId": "r", **BOX,
            "project": {"id": paper, "name": "Other", "description": "final"},
        })
        kept = (await self._box())["projects"][0]
        self.assertEqual(
            (kept["name"], kept["description"], kept["settings"]),
            ("Paper", "final", {"max_budget": 3.0}),
        )
        # A save box does not make, and one no machine was asked to make.
        refused = await self._write(
            {"type": "saveProject", "project": {"id": "gone", "name": "Ghost"}, "requestId": "r4",
             **BOX},
            "projectError",
        )
        self.assertEqual({key: value for key, value in refused.items() if key != "ts"}, {
            "type": "projectError", "id": "gone", "requestId": "r4",
            "text": "This project no longer exists.", "machine": "box",
        })
        await self._next("tasks_updated")
        nowhere = await self._write(
            {"type": "saveProject", "project": "Paper", "requestId": "r5", "machine": "nobody"},
            "projectError",
        )
        self.assertEqual(nowhere, {
            "type": "projectError", "id": "", "requestId": "r5",
            "text": "no machine named 'nobody'", "machine": "nobody",
        })

    async def test_a_pin_and_a_delete_change_the_machines_project_alone(self) -> None:
        """A pin and a delete reach box; a project of the same id here stays as it is."""
        paper = await self._save(name="Paper")
        self._copy_here(paper)
        await self._write({"type": "setProjectPinned", "projectId": paper, "pinned": True, **BOX})
        self.assertTrue((await self._box())["projects"][0]["isPinned"])
        await self._write({"type": "deleteProject", "projectId": paper, **BOX})
        self.assertEqual((await self._box())["projects"], [])
        mine = th._get_project(paper)
        assert mine is not None
        self.assertEqual((mine["name"], mine["isPinned"]), ("Mine", False))
        # A project box no longer has: nothing is done and nothing said, as on this daemon.
        await self._write({"type": "deleteProject", "projectId": paper, "tabId": "tab-9", **BOX})
        notice = await self._write(
            {"type": "setProjectPinned", "projectId": paper, "pinned": True, "tabId": "tab-9",
             "machine": "nobody"},
            "notice",
        )
        self.assertEqual(notice, {
            "type": "notice", "tabId": "tab-9",
            "text": "Could not update the project on nobody: no machine named 'nobody'",
        })

    async def test_a_chat_moves_into_and_out_of_a_project_of_its_machine(self) -> None:
        """``setChatProject`` moves box's chat; the sender is told, as by this daemon."""
        paper = await self._save(name="Paper")
        move = {"type": "setChatProject", "chatId": "chat-shared", **BOX}
        moved = await self._write({**move, "projectId": paper, "moveId": "m1"}, "chatProject")
        self.assertEqual(moved, {
            "type": "chatProject", "chatId": "chat-shared", "projectId": paper, "moveId": "m1",
            "machine": "box",
        })
        await self._next("tasks_updated")
        self.assertEqual((await self._box())["chatProjects"], {"chat-shared": paper})
        # The chat of that id here is another chat.
        self.assertEqual(th._chat_project("chat-shared"), "")
        out = await self._write({**move, "projectId": ""}, "chatProject")
        self.assertEqual(out, {
            "type": "chatProject", "chatId": "chat-shared", "projectId": "", "machine": "box",
        })
        await self._next("tasks_updated")
        self.assertEqual((await self._box())["chatProjects"], {})
        refused = await self._write({**move, "projectId": "gone", "moveId": "m3"}, "error")
        self.assertEqual(refused, {
            "type": "error", "chatId": "chat-shared", "machine": "box", "moveId": "m3",
            "text": "This project no longer exists.", "code": "chat_project_refused",
        })

    async def test_a_write_the_machines_database_fails_is_not_taken_for_made(self) -> None:
        """A move, a pin and a delete box cannot write are answered with its failure.

        Box said nothing of them, and the link read its silence as a
        write that was made: the page was told the chat had moved.
        """
        paper = await self._save(name="Paper")
        blocked = self.remote.home / "history.db.blocked"
        blocked.mkdir()
        await self._redirect_remote_database(blocked)
        move = {"type": "setChatProject", "chatId": "chat-r", "projectId": paper, "moveId": "m1"}
        self.assertEqual(await self._write({**move, **BOX}, "error"), {
            "type": "error", "chatId": "chat-r", "machine": "box", "moveId": "m1",
            "text": "Could not move the chat: unable to open database file.",
            "code": "chat_project_refused",
        })
        await self._next("tasks_updated")
        for write, what in (
            ({"type": "setProjectPinned", "pinned": True}, "pin"),
            ({"type": "deleteProject"}, "delete"),
        ):
            named = {**write, "projectId": paper, "tabId": "tab-9", **BOX}
            self.assertEqual(await self._write(named, "notice"), {
                "type": "notice", "tabId": "tab-9",
                "text": f"Could not update the project on box: Could not {what} the project: "
                "unable to open database file.",
            })
            await self._next("tasks_updated")
        await self._redirect_remote_database(None)
        box = await self._box()
        self.assertEqual(
            ([(p["id"], p["isPinned"]) for p in box["projects"]], box["chatProjects"]),
            ([(paper, False)], {}),
        )

    async def test_the_rows_of_a_machines_project_are_that_machines(self) -> None:
        """``getHistory`` of a project and its machine lists the machine's rows of it, in pages.

        Box's third chat (``remote_seed``) is in no project and in no page asked for here.
        """
        paper = await self._save(name="Paper")
        for chat in ("chat-r", "chat-shared"):
            await self._write({"type": "setChatProject", "chatId": chat, "projectId": paper, **BOX})
        self._copy_here(paper)
        th._set_chat_project("chat-local", paper)
        page = await self._history(project=paper, machine="box")
        self.assertEqual(
            [(row["title"], row["machine"], row["machine_url"]) for row in page["sessions"]],
            [("shared task", "box", self.remote.url), ("remote alpha", "box", self.remote.url)],
        )
        self.assertEqual((page["project"], page["offset"]), (paper, 0))
        self.assertNotIn("error", page)
        box = {"project": paper, "machine": "box"}
        self.assertEqual(
            [await self._titles(**box, limit=1, offset=offset) for offset in (0, 1, 2)],
            [["shared task"], ["remote alpha"], []],
        )
        # The page's search and tag narrow the machine's rows as they narrow this daemon's.
        self.assertEqual(await self._titles(**box, query="alpha"), ["remote alpha"])
        self.assertEqual(await self._titles(**box, tag="coding"), [])
        self.assertEqual(await self._titles(project=paper, tag="coding"), ["local only"])
        # A WORKDIR is a folder of this machine: box has no row under one.
        self.assertEqual(await self._titles(**box, workDir=self.tmpdir), [])
        # Without a registered machine the project is this daemon's, as before.
        self.assertEqual(await self._titles(project=paper), ["local only"])
        self.assertEqual(await self._titles(project=paper, machine="nobody"), ["local only"])
        # The list of every machine is cut from both, as before.
        self.assertIn("remote alpha", await self._titles())
        # Asked by nobody, which no command is: box's rows are listed as box marked them.
        await asyncio.to_thread(
            self.server._agent_server._get_history,
            None,
            generation=3,
            project=paper,
            machine="box",
        )
        unasked = await self._next("history", generation=3)
        self.assertEqual([row["access"] for row in unasked["sessions"]], ["owner", "owner"])

    async def test_a_machine_that_restarted_is_asked_again_and_one_that_is_down_is_named(
        self,
    ) -> None:
        """A save goes out again on a new socket; of a machine that is down the page is told."""
        paper = await self._save(name="Paper")
        port = self.remote.port
        await asyncio.to_thread(self.remote.stop)
        self.remote = await asyncio.to_thread(
            start_remote_daemon, self.remote.home, password="pw-remote", port=port,
        )
        self.addCleanup(self.remote.stop)
        again = await self._save(name="After the restart")
        self.assertEqual([p["id"] for p in (await self._box())["projects"]], [paper, again])

        await asyncio.to_thread(self.remote.stop)
        page = await self._history(project=paper, machine="box")
        self.assertEqual(page["sessions"], [])
        self.assertRegex(page["error"], DOWN)
        listed = await self._box()
        self.assertNotIn("projects", listed)
        self.assertRegex(listed["error"], DOWN)
        refused = await self._write(
            {"type": "saveProject", "project": {"id": paper, "name": "X"}, "requestId": "r3",
             **BOX},
            "projectError",
        )
        self.assertEqual(
            (refused["id"], refused["requestId"], refused["machine"]), (paper, "r3", "box"),
        )
        self.assertRegex(refused["text"], DOWN)
        await self._next("tasks_updated")
        notice = await self._write(
            {"type": "deleteProject", "projectId": paper, "tabId": "tab-9", **BOX}, "notice",
        )
        self.assertEqual(notice["tabId"], "tab-9")
        self.assertRegex(notice["text"], f"^Could not update the project on box: {DOWN}")
        await self._next("tasks_updated")
        refusal = await self._write(
            {"type": "setChatProject", "chatId": "chat-r", "projectId": paper, **BOX}, "error",
        )
        self.assertEqual(
            (refusal["code"], refusal["chatId"], refusal["machine"]),
            ("chat_project_refused", "chat-r", "box"),
        )
        self.assertNotIn("moveId", refusal)
        self.assertRegex(refusal["text"], DOWN)

    async def test_a_links_project_requests_are_answered_under_their_generation(self) -> None:
        """A daemon's ``getProjects`` and ``saveProject`` are answered with the request's number."""
        # The daemon asked is this one, over a link to itself: the lines
        # that answer run in this process, where they are measured.  A
        # machine is added with the remote password of its daemon
        # (``config.json`` is restored after the test).
        save_config({"remote_password": "pw-self"})
        added = await asyncio.to_thread(
            mach.add_and_introduce, "self", f"https://127.0.0.1:{self.server.port}", "pw-self",
        )
        link = mach.link_for(added.machine)
        listed = await asyncio.to_thread(
            link.request, {"type": "getProjects", **OWNERS}, "projects",
        )
        save = {"type": "saveProject", "requestId": "l", **OWNERS}
        saved = await asyncio.to_thread(
            link.request, {**save, "project": {"name": "Linked"}}, "projectSaved",
            also="projectError",
        )
        refused = await asyncio.to_thread(
            link.request, {**save, "project": {"id": "gone", "name": "Ghost"}}, "projectSaved",
            also="projectError",
        )
        self.assertEqual((saved["type"], refused["type"]), ("projectSaved", "projectError"))
        # The link takes no frame of another number for the answer: each names its own request.
        self.assertLess(0, listed["generation"])
        self.assertLess(listed["generation"], saved["generation"])
        self.assertLess(saved["generation"], refused["generation"])


class TestMachineProjectRun(RemoteTabsHarness):
    """A task a tab sends to a machine, with the project its chat is to be in."""

    async def _run_in(self, tab: str, shown: str, **project: Any) -> tuple[str, list[str]]:
        """Save *project* on box and run a task there from *tab*, in a new chat of the project.

        The ``submit`` names *shown* as the folder its page shows for box (``machineWorkDir``).

        Returns:
            The project's id on box, and the folder box starts the task in: the ``workDir`` of
            each ``clear`` of the tab.
        """
        saved = await self._ask(
            {"type": "saveProject", "project": project, "requestId": "r", **BOX}, "projectSaved",
        )
        await self._send({
            "type": "submit", "prompt": "hello box", "tabId": tab, "model": self.model,
            "workDir": self.tmpdir, "machineWorkDir": shown, "projectId": saved["id"], **BOX,
        })
        frames = await self._run_until_idle(tab)
        return saved["id"], [frame["workDir"] for frame in frames if frame["type"] == "clear"]

    async def test_the_chat_of_a_task_sent_to_a_machine_enters_the_project_named(self) -> None:
        """This daemon hands ``projectId`` on with the task; box puts the new chat in it.

        Box runs the task where the project says: in the project's folder, else in box's own.
        The folder the page shows for box, where a task of a chat in no project runs, has no say.
        """
        papers, shown = (str(Path(self.tmpdir) / name) for name in ("papers", "shown"))
        for folder in (papers, shown):
            Path(folder).mkdir()
        # Box's own folder, as a page is told it, before any task names another.
        own = (await self._ask({"type": "getMachineWorkDirs", **BOX}, "machineWorkDirs"))["workDir"]
        paper, ran_in = await self._run_in(
            "tab-1", shown, name="Paper", settings={"default_work_dir": papers},
        )
        self.assertEqual(ran_in, [papers])
        listed = await self._ask({"type": "getProjects", **BOX}, "projects")
        self.assertEqual(list(listed["chatProjects"].values()), [paper])
        (chat,) = listed["chatProjects"]
        page = await self._ask({"type": "getHistory", "project": paper, **BOX}, "history")
        self.assertEqual(
            [(row["title"], row["id"], row["machine"]) for row in page["sessions"]],
            [("hello box", chat, "box")],
        )
        # The project and the chat are box's: this daemon holds neither.
        self.assertIsNone(th._get_project(paper))
        self.assertEqual(th._chat_project(chat), "")
        # A project with no folder of its own: its task runs in box's.
        _, ran_in = await self._run_in("tab-2", shown, name="Notes")
        self.assertEqual(ran_in, [own])

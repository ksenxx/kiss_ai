# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the daemon's door: who may send which command, and on what.

A real daemon serves two people, its owner and a guest the owner lets
sign in, each from a page of their own (a real websocket, as the web
app's).  The tests send the commands the web app sends and read what the
daemon answers and what it wrote to the history database: what a guest
may not send at all, what is checked against the task, chat or project a
command names, what sharing something read-only or in full lets the
other user do, and what a guest reads and writes of the settings.

Two answers of the door are reached by no test, because no page can be made to get them
on purpose.  ``users.NOT_ALLOWED`` for a guest's command that arrives with no address
(``ServerApi._guest_refusal``): the connection of a guest who was taken off the allowed
users is shut out before its next command is read, so the owner's change would have to land
between two statements of the websocket loop.  And the refusal of a machine that cannot
confine a guest's programs (``sandbox.available()`` in ``sorcar._held``): that is the result
of a self-test run once per process, which passes wherever a machine has a sandbox.  Where
it has none (Windows), the tests in which a guest's task runs or a guest's command opens the
guest's store are skipped (``users_harness.needs_sandbox``).
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import persistence
from kiss.core import pqc
from kiss.core.user_config import load_config, save_config
from kiss.server import access, user_store, users
from kiss.server.sidebar_panels import MACHINE_PANEL_REPLIES
from kiss.server.sorcar import API
from kiss.server.tab_registry import _MAX_NOTED, _MAX_TAB_ID_CHARS
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server import test_task_user_attribution as attribution
from kiss.tests.server.conftest import sign_in
from kiss.tests.server.parallel_agent_harness import STANDIN_MODEL, request_text, tool_names
from kiss.tests.server.test_task_user_attribution import (
    QUESTIONS,
    TaskUsersCase,
    stored_events,
    task_rows,
)
from kiss.tests.server.test_visitor_login import PASSWORD
from kiss.tests.server.users_harness import EVENT_SECONDS, GUEST, OWNER, Page, needs_sandbox

STRANGER = "stranger@example.org"
"""Somebody the owner does not let sign in."""

CLASSIFIER_OFF = "KISS_DISABLE_TASK_CLASSIFIER"
"""The variable the suite sets so that a daemon does not ask the model what a new task is."""


def stored(sql: str, *params: object) -> list[tuple[Any, ...]]:
    """Return the rows the history database answers the query *sql* with."""
    with sqlite3.connect(persistence._DB_PATH) as db:
        return db.execute(sql, params).fetchall()


def finished_task(text: str, user: str, chat: str, work_dir: str) -> tuple[str, str]:
    """Record a task *user* sent and its end, as a run does; return ``(task id, chat id)``.

    It cost 1.5 and is tagged ``work``, as the end of a task tags one that says nothing else.
    """
    task_id, chat_id = persistence._add_task(text, chat, {"user": user, "work_dir": work_dir})
    persistence._save_task_result("Done.", task_id, success=True)
    persistence._save_task_extra(
        {"cost": 1.5, "tokens": 10, "endTs": int(time.time() * 1000)}, task_id,
    )
    return task_id, chat_id


class _Model(attribution._Model):
    """The model of ``test_task_user_attribution``, slow to say what a task that says ``LATE`` is.

    The daemon asks the model about a new task (is it a simple one?) once the task is
    admitted, before it writes the task's row.  Asked about a task whose text says ``LATE``,
    the model sets ``asked`` and answers when ``answered`` is set.
    """

    def __init__(self) -> None:
        """Start the endpoint on a free loopback port."""
        self.asked = threading.Event()
        self.answered = threading.Event()
        super().__init__()

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        """Return the model's answer to the chat-completions *request*."""
        if "finish" not in tool_names(request) and "LATE" in request_text(request):
            self.asked.set()
            self.answered.wait(EVENT_SECONDS)
        return super().answer(request)


class SharingCase(TaskUsersCase):
    """The owner and a guest of one daemon, each on a page of their own.

    Attributes:
        owner: The owner's page.
        guest: The page of :data:`GUEST`.
        model: The model the daemon's tasks run on.
    """

    model: _Model

    def settings(self) -> dict[str, Any]:
        """Return the settings that make the daemon run its tasks on :class:`_Model`.

        The decisions classifier is pinned off: where the machine has an OpenRouter key
        the daemon would ask that service what a new task is, and never :class:`_Model`.
        """
        self.model = _Model()
        return {**self._on_the_model(), "classify_with_decisions": False}

    async def asyncSetUp(self) -> None:
        """Start the daemon, let the guest in and open both pages."""
        await super().asyncSetUp()
        self.owner = await self.open_page(PASSWORD)
        self.guest = await self.guest_page(self.owner)
        self._asked = 0

    def _token(self) -> int:
        """Return a number no earlier request of the test carried."""
        self._asked += 1
        return self._asked

    async def _record(self, text: str, user: str, chat: str = "") -> tuple[str, str]:
        """Record a finished task *user* sent and return ``(task id, chat id)``."""
        return await asyncio.to_thread(finished_task, text, user, chat, str(self.tmp_path))

    async def _listed(self, page: Page, scope: str = "") -> dict[str, dict[str, Any]]:
        """Return the rows of the history *page* is listed, by the text of their tasks."""
        asked = self._token()
        await page.send("getHistory", generation=asked, scope=scope)
        listed = await page.event("history", generation=asked)
        return {row["title"]: row for row in listed["sessions"]}

    async def _shares(self, page: Page, command: str, /, **fields: Any) -> dict[str, Any]:
        """Send the share dialog's *command* from *page* and return its ``shares`` answer.

        Args:
            command: ``setShare`` or ``getShares``.
            fields: What it names (``kind``, ``id``; for a ``setShare`` ``grantee`` and
                ``mode``), and what else it carries.
        """
        token = self._token()
        await page.send(command, token=token, **fields)
        answer = await page.event("shares", token=token)
        del answer["token"]
        return answer

    async def _events(self, page: Page, kind: str, /, **fields: Any) -> list[dict[str, Any]]:
        """Return what *page* is sent up to and with its next event *kind* with *fields*."""
        events: list[dict[str, Any]] = []
        async with asyncio.timeout(EVENT_SECONDS):
            while True:
                event = json.loads(await page.socket.recv())
                events.append(event)
                if event.get("type") == kind and fields.items() <= event.items():
                    return events

    async def _refused(self, page: Page, kind: str, /, **fields: Any) -> str:
        """Send the command *kind* from *page* and return the text it is refused with.

        The text of the ``error`` event.  A sidebar subpanel's command is refused in its
        panel: with the ``error`` of the panel's reply (an ``addAllowedUser``'s where the
        address was typed, in the Users subpanel).
        """
        panel = MACHINE_PANEL_REPLIES.get(kind)
        await page.send(kind, **fields)
        try:
            if panel:
                return str((await page.event(panel))["error"])
            return str((await page.event("error"))["text"])
        except TimeoutError:
            self.fail(f"{kind} {fields} was not refused")


class TestTheDoor(SharingCase):
    """What a guest may send, and what a command that names something is checked against."""

    @needs_sandbox
    async def test_a_guest_sends_only_what_is_marked_for_guests(self) -> None:
        """Every command the catalog does not mark is refused, whatever the guest claims to be."""
        # The owner is answered, from the Internet and on the machine itself.
        for page in (self.owner, await self.open_local_page()):
            await page.send("getMachines")
            listed = (await page.event("machines"))["machines"]
            self.assertEqual([row["local"] for row in listed], [True])

        # A guest is not: by default, and not by saying they are the owner either.  A panel
        # of the sidebar, which a page asks for when it loads, is told so in its own reply.
        await self.guest.send("getMachines")
        self.assertEqual(
            await self.guest.event("machines"),
            {"type": "machines", "machines": [], "error": users.OWNER_ONLY},
        )
        await self.guest.send("cronAction", action="delete", jobId="j1", generation=7)
        self.assertEqual(await self.guest.event("cronJobs"), {
            "type": "cronJobs", "jobs": [], "action": "delete", "jobId": "j1", "generation": 7,
            "error": users.OWNER_ONLY,
        })
        await self.guest.send("installSkill", id="owner/skill")
        self.assertEqual(await self.guest.event("skillInstall"), {
            "type": "skillInstall", "status": "error", "name": "", "findings": [],
            "id": "owner/skill", "message": users.OWNER_ONLY, "error": users.OWNER_ONLY,
        })
        unmarked = [name for name, command in API.items() if not command.guest]
        self.assertIn("setAllowedUsers", unmarked)
        self.assertIn("serverReset", unmarked)
        for name in unmarked:
            fields = {field: "x" for field in API[name].required}
            refused = await self._refused(self.guest, name, user=OWNER, isOwner=True, **fields)
            self.assertEqual(refused, users.OWNER_ONLY, name)
        self.assertEqual(load_config()["allowed_users"], [GUEST])

        # Nor is one a guest may send, once it names another machine or the owner's settings.
        owners: tuple[tuple[str, dict[str, Any]], ...] = (
            ("getHistory", {"machine": "box"}),
            ("saveConfig", {"config": {"remote_password": "let-me-in"}}),
            ("saveConfig", {"config": {"allowed_users": [GUEST, STRANGER]}}),
        )
        for kind, named in owners:
            self.assertEqual(await self._refused(self.guest, kind, **named), users.OWNER_ONLY)
        self.assertEqual(load_config()["allowed_users"], [GUEST])

        # Nor does a page say whose sub-agent its task is: the parent it names is dropped,
        # and the task is its sender's own.
        parents = {
            OWNER: (await self._record("Feed the hens.", GUEST))[0],
            GUEST: (await self._record("Paint the fence.", OWNER))[0],
        }
        for page, user in ((self.owner, OWNER), (self.guest, GUEST)):
            tab = f"tab-of-{user}"
            await self._run(
                page, tab, f"Sweep the yard of {user}.", parentTaskId=parents[user],
                parentTabId="tab-1",
            )
            await page.event("task_done", tabId=tab)
        await self._tasks_ended()
        swept = stored(
            "SELECT user, COALESCE(parent_task_id, '') FROM task_history "
            "WHERE task LIKE 'Sweep the yard%' ORDER BY user",
        )
        self.assertEqual(swept, [(GUEST, ""), (OWNER, "")])

    async def test_what_a_command_names_is_checked_before_it_is_handled(self) -> None:
        """A task, a chat or a project of somebody else: unreadable, then read-only, then full."""
        task, chat = await self._record("Paint the fence.", OWNER)
        project = await asyncio.to_thread(
            persistence._save_project, "", "Garden", "", {}, None, OWNER,
        )
        mine, my_chat = await self._record("Feed the hens.", GUEST)
        reads: list[tuple[str, dict[str, Any]]] = [
            ("getTaskTags", {"taskId": task}),
            ("getTaskResult", {"taskId": task}),
            ("getTaskResult", {"taskId": 7}),  # What is no id names nothing.
            ("getTaskEvents", {"taskId": task}),
            ("getReplayImage", {"taskId": task, "index": 0}),
            ("shareChat", {"chatId": chat, "html": "<p>x</p>"}),
            ("shareChatTasks", {"chatId": chat}),
            ("resumeSession", {"chatId": chat, "tabId": "tab-guest"}),
            ("resumeSession", {"chatId": my_chat, "taskId": task, "tabId": "tab-guest"}),
        ]
        writes: list[tuple[str, dict[str, Any]]] = [
            ("setFavorite", {"taskId": task, "isFavorite": True}),
            ("setPinned", {"taskId": task, "isPinned": True}),
            ("setTaskTags", {"taskId": task, "tags": ["chore"]}),
            ("setChatSummary", {"chatId": chat, "summary": "Mine now."}),
            ("setChatFavorite", {"chatId": chat, "isFavorite": True}),
            ("setChatPinned", {"chatId": chat, "isPinned": True}),
            ("setChatProject", {"chatId": chat, "projectId": ""}),
            ("deleteTask", {"taskId": task}),
            ("deleteChat", {"chatId": chat}),
            ("setProjectPinned", {"projectId": project, "pinned": True}),
            ("deleteProject", {"projectId": project}),
            ("setShare", {"kind": "chat", "id": chat, "grantee": GUEST, "mode": "full"}),
        ]

        # Unshared, the guest may not even read them; of a list of tasks, their own are kept.
        for kind, fields in reads + writes[:-1]:
            refused = await self._refused(self.guest, kind, **fields)
            self.assertEqual(refused, access.NO_ACCESS, kind)
        await self.guest.send("getTaskUsage", taskIds=[mine, task])
        self.assertEqual(set((await self.guest.event("taskUsage"))["tasks"]), {mine})
        # Nor are they told what its owner tags it with.
        await self.owner.send("setTaskTags", taskId=task, tags=["personal"])
        self.assertEqual((await self.owner.event("taskTags", taskId=task))["tags"], ["personal"])
        told = await self._events(self.guest, "tasks_updated")
        self.assertEqual([event for event in told if event["type"] == "taskTags"], [])
        mine_now = {"kind": "chat", "id": chat, "grantee": GUEST, "mode": "full"}
        self.assertEqual(
            (await self._shares(self.guest, "setShare", **mine_now))["error"], access.NO_ACCESS,
        )
        # A chat of the guest's own does not go into the owner's project either.
        self.assertEqual(
            await self._refused(self.guest, "setChatProject", chatId=my_chat, projectId=project),
            access.NO_ACCESS,
        )
        await self.guest.send("resumeSession", chatId=chat, tabId="tab-guest", replayId="r1")
        self.assertEqual(
            await self.guest.event("replayDone", replayId="r1"),
            {"type": "replayDone", "replayId": "r1", "error": access.NO_ACCESS},
        )
        # A prompt that is refused goes back to its sender alone, whatever tab it names.
        await self._open(self.owner, "tab-owner", chat)
        await self.guest.send(
            "submit", tabId="tab-owner", prompt="Mine now.", promptId="p1", machine="box",
        )
        back = await self.guest.event("error", code="prompt_refused")
        self.assertEqual((back["text"], back["promptIds"]), (users.OWNER_ONLY, ["p1"]))
        await self.owner.send("getTaskTags", taskId=task)
        told = await self._events(self.owner, "taskTags", taskId=task)
        self.assertEqual([event for event in told if event["type"] == "error"], [])
        # One typed into a tab of their own goes back to that tab.
        await self._open(self.guest, "tab-mine", my_chat)
        await self.guest.send(
            "appendUserMessage", tabId="tab-mine", prompt="And this.", promptId="p2",
            machine="box",
        )
        back = await self.guest.event("error", code="prompt_refused", tabId="tab-mine")
        self.assertEqual((back["text"], back["promptIds"]), (users.OWNER_ONLY, ["p2"]))

        # Shared in full, the guest reads them; what is the owner's alone stays so.
        for kind, object_id in (("chat", chat), ("project", project)):
            await self._share(self.owner, kind, object_id, GUEST, "full")
        await self.guest.send("getTaskTags", taskId=task)
        self.assertEqual((await self.guest.event("taskTags", taskId=task))["tags"], ["personal"])
        await self.guest.send("getTaskUsage", taskIds=[mine, task])
        self.assertEqual(set((await self.guest.event("taskUsage"))["tasks"]), {mine, task})
        await self.guest.send("resumeSession", chatId=chat, tabId="tab-guest", replayId="r2")
        self.assertNotIn("error", await self.guest.event("replayDone", replayId="r2"))
        for kind, fields in writes:
            if kind == "setShare":
                refused = (await self._shares(self.guest, kind, **fields))["error"]
            else:
                refused = await self._refused(self.guest, kind, **fields)
            self.assertEqual(refused, access.OWNER_OF_ITEM_ONLY, kind)

        # Nothing the guest sent was written.
        self.assertEqual(
            stored(
                "SELECT task, is_favorite, is_pinned, tags FROM task_history WHERE id = ?", task,
            ),
            [("Paint the fence.", 0, 0, "personal")],
        )
        self.assertEqual(
            stored(
                "SELECT user_summary, is_favorite, is_pinned, project_id FROM chat_summaries"
                " WHERE chat_id = ?", chat,
            ),
            [("", 0, 0, "")],
        )
        self.assertEqual(stored("SELECT name, is_pinned FROM projects"), [("Garden", 0)])
        # The owner's own commands are.
        await self.owner.send("setTaskTags", taskId=task, tags=["chore"])
        for page in (self.owner, self.guest):
            self.assertEqual((await page.event("taskTags", taskId=task))["tags"], ["chore"])
        await self.owner.event("tasks_updated")
        await self.owner.send("deleteChat", chatId=chat)
        await self.owner.event("tasks_updated")
        self.assertEqual(stored("SELECT task FROM task_history"), [("Feed the hens.",)])

    async def test_a_tab_stays_the_user_s_who_named_it_first(self) -> None:
        """A tab no registry entry lists is its first user's, the owner's as much as a guest's.

        And a tab under another, as a sub-agent's is named, is its own user's before it is
        the user's of the tab above it.
        """
        await self._run(self.owner, "tab-owner", "Mend the roof. HOLD")
        chat = await self._chat_of(self.owner, "tab-owner")
        await asyncio.to_thread(self.model.holding.wait, 60)
        [(task,)] = stored("SELECT id FROM task_history WHERE chat_id = ?", chat)
        # The owner follows the task from a second tab, as a program that lost its connection
        # does: the tab is subscribed to the task and listed nowhere.
        await self.owner.send(
            "resumeSession", tabId="tab-view", chatId=chat, taskId=task, recovery=True,
        )
        await self.owner.event("status", running=True, tabId="tab-view")
        # And from a third, named as a sub-agent's tab under a tab that nobody has.
        await self.owner.send(
            "resumeSession", tabId="lone__sub_1", chatId=chat, taskId=task, recovery=True,
        )
        await self.owner.event("status", running=True, tabId="lone__sub_1")
        # However many tabs that are listed nowhere the two name since, the view stays open
        # and the owner's: the registry used to keep so many of them, whoever's, and forgot
        # the oldest of the user with the most.
        for page, named in ((self.owner, _MAX_NOTED // 2 + 16), (self.guest, _MAX_NOTED // 2)):
            for number in range(named):
                await page.send("stop", tabId=f"gone-{named}-{number}")
            await self._listed(page)
        # The guest, who learnt the tab's name, does not close it ...
        self.assertEqual(
            await self._refused(self.guest, "closeTab", tabId="tab-view"), access.NO_ACCESS,
        )
        # ... nor make it theirs: the owner's next command in it is taken, and the tab is
        # shown the end of the task.
        await self.owner.send("stop", tabId="tab-view")
        self.assertTrue((await self.owner.event("stop_ack", tabId="tab-view"))["accepted"])
        await self.owner.event("status", running=False, tabId="tab-view")
        # Nor does the guest take the view under the tab nobody had by making that tab theirs:
        # the tab above used to say whose a tab is before the tab itself did.
        await self.guest.send("openTab", tabId="lone", title="Gate", ack="g1")
        await self.guest.event("tabs_state", acks=["g1"])
        self.assertEqual(
            await self._refused(self.guest, "closeTab", tabId="lone__sub_1"), access.NO_ACCESS,
        )
        # Nor a tab under that view: the tab right above says before the tab at the top. And
        # an id longer than any page's is nobody's to name, under their own tab either.
        for tab in ("lone__sub_1__sub_9", "lone__sub_" + "9" * _MAX_TAB_ID_CHARS):
            self.assertEqual(
                await self._refused(self.guest, "closeTab", tabId=tab), access.NO_ACCESS,
            )
        # A tab under their own tab is theirs once it is listed, and no tab of the owner's:
        # its entry used to be made for the owner.
        await self.guest.send("openTab", tabId="lone__sub_2", title="Hinges", ack="g2")
        listed = await self.guest.event("tabs_state", acks=["g2"])
        self.assertEqual([tab["tabId"] for tab in listed["tabs"]], ["lone", "lone__sub_2"])
        await self.owner.send("openTab", tabId="tab-next", ack="o1")
        listed = await self.owner.event("tabs_state", acks=["o1"])
        self.assertEqual([tab["tabId"] for tab in listed["tabs"]], ["tab-owner", "tab-next"])
        # Naming a tab first gives no tab that does not hang under it. Every page names the
        # tab of a sub-agent that hangs under none ``task__sub_{task}``: ``task`` is no tab,
        # and nobody names it. And a tab's own id may end in ``__sub``: the tabs under
        # ``door__sub`` do not hang under ``door``. Whoever named ``task`` or ``door`` first
        # used to have those tabs.
        self.assertEqual(await self._refused(self.guest, "stop", tabId="task"), access.NO_ACCESS)
        await self.guest.send("stop", tabId="door")
        await self._listed(self.guest)
        for tab in ("task__sub_1", "door__sub"):
            await self.owner.send("stop", tabId=tab)
        await self._listed(self.owner)
        for tab in ("task__sub_1", "door__sub__sub_1"):
            self.assertEqual(
                await self._refused(self.guest, "closeTab", tabId=tab), access.NO_ACCESS,
            )


class TestSharing(SharingCase):
    """``setShare`` and ``getShares``, and what the other user then lists, reads and may do."""

    @needs_sandbox
    async def test_what_is_shared_is_listed_for_the_other_user(self) -> None:
        """A task, then its whole chat, shared and unshared: the two histories, and who is told."""
        fence, chat = await self._record("Paint the fence.", OWNER)
        gate, _ = await self._record("Paint the gate.", OWNER, chat)
        _, my_chat = await self._record("Feed the hens.", GUEST)
        self.assertEqual(
            set(await self._listed(self.owner)), {"Paint the fence.", "Paint the gate."},
        )
        self.assertEqual(set(await self._listed(self.guest)), {"Feed the hens."})

        # One task of the chat, read-only: the guest lists that task and not its chat's other.
        shared = await self._shares(
            self.owner, "setShare", kind="task", id=gate, grantee=GUEST, mode="read",
            tabId="tab-owner",
        )
        self.assertEqual(shared, {
            "type": "shares", "kind": "task", "id": gate, "tabId": "tab-owner",
            "shares": [{"grantee": GUEST, "mode": "read"}], "users": [GUEST],
        })
        await self.guest.event("tasks_updated")
        rows = await self._listed(self.guest)
        self.assertEqual(
            {title: (row["access"], row["shared_by"]) for title, row in rows.items()},
            {"Feed the hens.": ("owner", ""), "Paint the gate.": ("read", OWNER)},
        )
        self.assertEqual(set(await self._listed(self.guest, "shared")), {"Paint the gate."})
        self.assertEqual(set(await self._listed(self.guest, "mine")), {"Feed the hens."})
        mine = await self._listed(self.owner, "mine")
        self.assertEqual(
            {title: row["shared_with"] for title, row in mine.items()},
            {"Paint the fence.": 0, "Paint the gate.": 1},
        )
        self.assertEqual(await self._listed(self.owner, "shared"), {})

        # They read it in a tab of theirs.  Its export is that task alone, and the chat is
        # not theirs to add a task to (nothing says one runs) nor its work theirs to commit.
        await self._open(self.guest, "tab-guest", chat)
        export = {"chatId": chat, "tabId": "tab-guest"}
        await self.guest.send("shareChatTasks", token="s1", **export)
        exported = await self.guest.event("share_tasks", token="s1")
        self.assertEqual([task["task"] for task in exported["tasks"]], ["Paint the gate."])
        self.assertEqual(
            await self._refused(self.guest, "shareChatTasks", taskId=fence, **export),
            access.NO_ACCESS,
        )
        await self.guest.send(
            "submit", tabId="tab-guest", prompt="And the shed.", promptId="p1",
            model=STANDIN_MODEL, workDir=str(self.tmp_path), useWebTools=False,
        )
        events = await self._events(self.guest, "error", code="prompt_refused")
        self.assertEqual((events[-1]["text"], events[-1]["promptIds"]), (access.READ_ONLY, ["p1"]))
        self.assertEqual([e["running"] for e in events if e["type"] == "status"], [False])
        for kind, answer in (
            ("autocommitAction", "autocommit_done"), ("createPrAction", "pr_done"),
            ("worktreeAction", "worktree_result"),
        ):
            await self.guest.send(kind, tabId="tab-guest", action="merge")
            done = await self.guest.event(answer, tabId="tab-guest")
            self.assertEqual(
                (done["success"], done["message"]), (False, access.OWNER_OF_ITEM_ONLY), kind,
            )

        # The whole chat, in full.  Only its owner reads who it is shared with.
        await self._share(self.owner, "chat", chat, GUEST, "full")
        rows = await self._listed(self.guest, "shared")
        self.assertEqual(
            {title: row["access"] for title, row in rows.items()},
            {"Paint the fence.": "full", "Paint the gate.": "full"},
        )
        named = {"kind": "chat", "id": chat}
        self.assertEqual(
            (await self._shares(self.owner, "getShares", **named))["shares"],
            [{"grantee": GUEST, "mode": "full"}],
        )
        self.assertEqual(await self._shares(self.guest, "getShares", generation=3, **named), {
            "type": "shares", **named, "shares": [], "users": [OWNER],
            "error": access.OWNER_OF_ITEM_ONLY, "generation": 3,
        })

        # What cannot be shared, or not with them, says why and changes nothing.
        for kind, grantee, mode, why in (
            ("chat", STRANGER, "read", access.UNKNOWN_USER),
            ("chat", OWNER, "read", access.OWN_SHARE),
            ("chat", GUEST, "write", access.NOT_SHAREABLE),
            ("folder", GUEST, "read", access.NOT_SHAREABLE),
        ):
            refused = await self._shares(
                self.owner, "setShare", kind=kind, id=chat, grantee=grantee, mode=mode,
            )
            self.assertEqual(refused["error"], why, (kind, grantee, mode))
        self.assertEqual(
            (await self._shares(self.owner, "getShares", kind="folder", id=chat))["error"],
            access.NOT_SHAREABLE,
        )
        self.assertEqual(
            sorted(stored("SELECT kind, grantee, mode, granted_by FROM shares")),
            [("chat", GUEST, "full", OWNER), ("task", GUEST, "read", OWNER)],
        )

        # Unshared, the chat is gone from the guest's history, and the tab they read it in
        # closes.
        await self._share(self.owner, "task", gate, GUEST, "")
        await self._share(self.owner, "chat", chat, GUEST, "")
        await self.guest.event("tabs_state", tabs=[])
        self.assertEqual(set(await self._listed(self.guest)), {"Feed the hens."})
        self.assertEqual(stored("SELECT * FROM shares"), [])

        # A guest shares a chat of theirs with the owner, who sees no chat of a guest otherwise.
        await self._share(self.guest, "chat", my_chat, OWNER, "read")
        row = (await self._listed(self.owner, "shared"))["Feed the hens."]
        self.assertEqual((row["access"], row["shared_by"], row["owner"]), ("read", GUEST, GUEST))

        # What a guest asks about a chat is asked about the task of it they may read: its
        # first here, which is not theirs to write in.
        await self._share(self.owner, "task", fence, GUEST, "read")
        await self._open(self.guest, "tab-guest", chat)
        await self.guest.send(
            "appendUserMessage", tabId="tab-guest", prompt="/ask Which colour?", promptId="p2",
        )
        back = await self.guest.event("error", code="prompt_refused")
        self.assertEqual((back["text"], back["promptIds"]), (access.READ_ONLY, ["p2"]))
        await self._share(self.owner, "task", fence, GUEST, "")
        await self.guest.event("tabs_state", tabs=[])

        # A shared task its owner deletes closes the tab the guest reads it in.
        await self._share(self.owner, "task", gate, GUEST, "read")
        await self._open(self.guest, "tab-guest", chat)
        await self.owner.send("deleteTask", taskId=gate)
        await self.guest.event("tabs_state", tabs=[])
        self.assertEqual(set(await self._listed(self.owner, "mine")), {"Paint the fence."})

    async def test_what_its_owner_deletes_closes_the_tab_the_other_user_reads_it_in(self) -> None:
        """A deleted chat, and the last task of one, leave no tab of another user open on it."""
        hens, coop = await self._record("Feed the hens.", OWNER)
        await self._share(self.owner, "task", hens, GUEST, "read")
        await self._open(self.guest, "tab-guest", coop)
        await self.owner.send("deleteTask", taskId=hens)
        await self.guest.event("tabs_state", tabs=[])
        _, chat = await self._record("Paint the fence.", OWNER)
        await self._share(self.owner, "chat", chat, GUEST, "full")
        await self._open(self.guest, "tab-guest", chat)
        await self._open(self.owner, "tab-owner", chat)
        await self.owner.send("deleteChat", chatId=chat)
        await self.guest.event("tabs_state", tabs=[])
        self.assertEqual(await self._listed(self.guest), {})
        self.assertEqual(stored("SELECT * FROM shares"), [])
        # The owner's own tab on the chat stayed, as it always did: it is there to be closed
        # (the close of a tab that is gone is answered with nothing).
        await self.owner.send("closeTab", tabId="tab-owner", ack="o1")
        await self.owner.event("tabs_state", acks=["o1"], tabs=[])

    async def _adds(self, prompt: str) -> str:
        """Have the guest run the task *prompt* in their tab to its end; return its row's id."""
        await self._run(self.guest, "tab-guest", prompt)
        for running in (True, False):
            await self.guest.event("status", running=running, tabId="tab-guest")
        [(task_id,)] = stored("SELECT id FROM task_history WHERE task = ?", prompt)
        return str(task_id)

    async def _turned_down(self, prompt: str) -> str:
        """Have the guest send the task *prompt* from their tab; return what refuses it."""
        await self._run(self.guest, "tab-guest", prompt, promptId=prompt)
        refused = await self.guest.event("error", code="prompt_refused", promptIds=[prompt])
        return str(refused["text"])

    async def _shown(self) -> tuple[str, str]:
        """Return the task the guest's tab is shown next, and what the guest may do in the tab."""
        shown = await self.guest.event("task_events", tabId="tab-guest")
        return shown["task"], shown["access"]

    @needs_sandbox
    async def test_taking_full_mode_away_ends_what_its_user_sent_with_it(self) -> None:
        """Whoever was let write into a chat, and no longer is, writes no more to it."""
        shared_with_guest = "SELECT object_id, mode FROM shares WHERE grantee = ?"
        fence, chat = await self._record("Paint the fence.", OWNER)
        await self._share(self.owner, "task", fence, GUEST, "full")
        await self._open(self.guest, "tab-guest", chat)
        # What the guest adds to the thread is shared with them in full, by the chat's owner.
        gate = await self._adds("And the gate.")
        self.assertEqual(dict(stored(shared_with_guest, GUEST)), {fence: "full", gate: "full"})
        # The task read-only: their tab shows what they sent, to read, and takes no message.
        await self._share(self.owner, "task", fence, GUEST, "read")
        self.assertEqual(await self._shown(), ("And the gate.", "read"))
        self.assertEqual(await self._turned_down("And the shed."), access.READ_ONLY)
        self.assertEqual(dict(stored(shared_with_guest, GUEST)), {fence: "read"})
        # No longer shared, the task is not theirs to read; what they sent stays so.
        await self._share(self.owner, "task", fence, GUEST, "")
        self.assertEqual(await self._shown(), ("And the gate.", "read"))
        export = {"chatId": chat, "tabId": "tab-guest"}
        self.assertEqual(
            await self._refused(self.guest, "shareChatTasks", taskId=fence, **export),
            access.NO_ACCESS,
        )
        self.assertEqual(set(await self._listed(self.guest)), {"And the gate."})
        self.assertEqual(await self._turned_down("And the shed."), access.READ_ONLY)

        # A chat shared in full, then read-only, then no longer: what the guest sent to it
        # before, with a task of it, gives them no more than to read either.
        hens, coop = await self._record("Feed the hens.", OWNER)
        await self._share(self.owner, "task", hens, GUEST, "full")
        await self._open(self.guest, "tab-guest", coop)
        await self._adds("And collect the eggs.")
        for mode in ("full", "read"):
            await self._share(self.owner, "chat", coop, GUEST, mode)
            self.assertEqual(await self._shown(), ("And collect the eggs.", mode))
        self.assertEqual(await self._turned_down("And the shed."), access.READ_ONLY)
        await self._share(self.owner, "chat", coop, GUEST, "")
        self.assertEqual(await self._shown(), ("And collect the eggs.", "read"))
        self.assertEqual(await self._turned_down("And the shed."), access.READ_ONLY)
        self.assertEqual(dict(stored(shared_with_guest, GUEST)), {hens: "full"})

        # A task shared in full that its owner deletes: what the guest added after it is
        # theirs to read, as it is once the task is no longer shared.
        roof, loft = await self._record("Mend the roof.", OWNER)
        await self._share(self.owner, "task", roof, GUEST, "full")
        await self._open(self.guest, "tab-guest", loft)
        await self._adds("And the gutter.")
        await self.owner.send("deleteTask", taskId=roof)
        self.assertEqual(await self._shown(), ("And the gutter.", "read"))
        self.assertEqual(await self._turned_down("And the shed."), access.READ_ONLY)
        self.assertEqual(dict(stored(shared_with_guest, GUEST)), {hens: "full"})
        self.assertEqual(stored("SELECT task FROM task_history WHERE task = 'And the shed.'"), [])

        # A task made read-only while what the guest adds to its thread starts: it runs, and
        # is shared with the guest no more than the thread is by then.
        lawn, garden = await self._record("Mow the lawn.", OWNER)
        await self._share(self.owner, "task", lawn, GUEST, "full")
        await self._open(self.guest, "tab-guest", garden)
        self.assertEqual(await self._read_only_meanwhile(lawn, "And the edges. LATE"), "read")
        self.assertEqual(
            stored("SELECT user FROM task_history WHERE task = 'And the edges. LATE'"), [(GUEST,)],
        )
        self.assertEqual(dict(stored(shared_with_guest, GUEST)), {hens: "full", lawn: "read"})
        self.assertEqual(await self._turned_down("And the hedge."), access.READ_ONLY)

    async def _two_tasks(self, older: str, latest: str) -> tuple[str, str, str]:
        """Record two tasks of the owner in one chat, each shared with the guest in full.

        The guest's tab is opened on the chat.  Returns the tasks' ids, the older first, and
        the chat's.
        """
        first, chat = await self._record(older, OWNER)
        second, _ = await self._record(latest, OWNER, chat)
        for task in (first, second):
            await self._share(self.owner, "task", task, GUEST, "full")
        await self._open(self.guest, "tab-guest", chat)
        return first, second, chat

    async def _read_only_meanwhile(self, task: str, prompt: str, **named: Any) -> str:
        """Have the owner make *task* read-only while what the guest adds starts.

        The daemon has admitted the guest's *prompt*, which says ``LATE``, and asks the model
        what it is (which the suite otherwise leaves out) before it writes the prompt's row:
        the owner's change lies between the two.

        Returns:
            What the guest may do in their tab once what they added has ended.
        """
        self.addCleanup(os.environ.__setitem__, CLASSIFIER_OFF, os.environ.pop(CLASSIFIER_OFF))
        await self._run(self.guest, "tab-guest", prompt, **named)
        self.assertTrue(await asyncio.to_thread(self.model.asked.wait, EVENT_SECONDS))
        await self._share(self.owner, "task", task, GUEST, "read")
        self.model.answered.set()
        await self.guest.event("task_done", tabId="tab-guest")
        ended = await self.guest.event("status", running=False, tabId="tab-guest")
        return str(ended["access"])

    @needs_sandbox
    async def test_what_is_added_after_a_task_is_shared_as_that_task_is_by_then(self) -> None:
        """A task made read-only meanwhile: an older one still shared in full gives nothing."""
        shared_with_guest = "SELECT object_id, mode FROM shares WHERE grantee = ?"
        roof, door, _ = await self._two_tasks("Mend the roof.", "Oil the door.")
        self.assertEqual(await self._read_only_meanwhile(door, "And the lock. LATE"), "read")
        self.assertEqual(dict(stored(shared_with_guest, GUEST)), {roof: "full", door: "read"})
        self.assertEqual(await self._turned_down("And the bell."), access.READ_ONLY)

    @needs_sandbox
    async def test_what_continues_an_earlier_task_is_shared_as_the_latest_is_by_then(self) -> None:
        """A message the page sends to continue an earlier task writes as far as the latest lets."""
        shared_with_guest = "SELECT object_id, mode FROM shares WHERE grantee = ?"
        hay, horse, _ = await self._two_tasks("Stack the hay.", "Shoe the horse.")
        cart = {"prompt": "And the cart. LATE", "continueTaskId": hay}
        self.assertEqual(await self._read_only_meanwhile(horse, **cart), "read")
        self.assertEqual(
            stored("SELECT chat_parent_id FROM task_history WHERE task = ?", cart["prompt"]),
            [(hay,)],
        )
        self.assertEqual(dict(stored(shared_with_guest, GUEST)), {hay: "full", horse: "read"})
        self.assertEqual(await self._turned_down("And the plough."), access.READ_ONLY)

    @needs_sandbox
    async def test_a_thread_goes_on_from_what_was_added_to_it_while_that_is_shared(self) -> None:
        """What follows a task its user added is shared as that one is, a queued task too."""
        shared_with_guest = "SELECT object_id, mode FROM shares WHERE grantee = ?"
        sty, pen, farm = await self._two_tasks("Clean the sty.", "Mend the pen.")
        trough = await self._adds("And the trough.")
        # The row of a sub-agent of that task is no task of the thread: nothing follows it.
        nails: dict[str, object] = {"parent_task_id": trough}
        await asyncio.to_thread(persistence._add_task, "Sort the nails.", farm, nails)
        rail = await self._adds("And the rail.")
        # So is what the daemon answers itself, the help of a command: a row without a run.
        helped = await self._adds("/bestrouter help")
        self.assertEqual(stored("SELECT steps FROM task_history WHERE id = ?", helped), [(0,)])
        self.assertEqual(
            dict(stored(shared_with_guest, GUEST)),
            dict.fromkeys([sty, pen, trough, rail, helped], "full"),
        )
        # A task the guest types into a task of theirs that runs is run after it.  The owner's
        # latest made read-only meanwhile: the older task still shared in full gives the
        # task that waits nothing, and a task typed from then on is handed back.
        await self._run(self.guest, "tab-guest", "And the yard. HOLD")
        self.assertTrue(await asyncio.to_thread(self.model.holding.wait, EVENT_SECONDS))
        barn = "<task>And the barn.</task>"
        await self.guest.send("appendUserMessage", tabId="tab-guest", prompt=barn)
        await self.guest.event("prompt", steer=True)
        await self._share(self.owner, "task", pen, GUEST, "read")
        byre = {"prompt": "<task>And the byre.</task>", "promptId": "byre"}
        await self.guest.send("appendUserMessage", tabId="tab-guest", **byre)
        refused = await self.guest.event("error", code="prompt_refused", promptIds=["byre"])
        self.assertEqual(refused["text"], access.READ_ONLY)
        self.model.released.set()
        ended = await self.guest.event("status", running=False, tabId="tab-guest")
        self.assertEqual(ended["access"], "read")
        self.assertEqual(
            stored("SELECT user FROM task_history WHERE task = 'And the barn.'"), [(GUEST,)],
        )
        self.assertEqual(stored("SELECT id FROM task_history WHERE task = 'And the byre.'"), [])
        self.assertEqual(dict(stored(shared_with_guest, GUEST)), {sty: "full", pen: "read"})
        self.assertEqual(await self._turned_down("And the hens."), access.READ_ONLY)

    @needs_sandbox
    async def test_a_task_of_one_s_own_takes_no_message_in_a_chat_made_read_only(self) -> None:
        """A running task is its user's to answer and to stop where they may write no more."""
        guest = self.guest
        run = {"model": STANDIN_MODEL, "workDir": str(self.tmp_path), "useWebTools": False}
        _, chat = await self._record("Paint the fence.", OWNER)
        await self._share(self.owner, "chat", chat, GUEST, "full")
        await self._open(guest, "tab-guest", chat)
        await self._run(guest, "tab-guest", "And the gate. HOLD")
        self.assertTrue(await asyncio.to_thread(self.model.holding.wait, EVENT_SECONDS))
        await self._share(self.owner, "chat", chat, GUEST, "read")
        await guest.event("status", running=True, tabId="tab-guest", access="read")
        # A task for after it, a message to it and a question about it are handed back,
        # however they are sent.
        handed_back = (
            ("appendUserMessage", "<task>And the shed.</task>"),
            ("appendUserMessage", "Use the green paint."),
            ("appendUserMessage", "/ask Which paint is it?"),
            ("run", "And the barn."),
            ("submit", "And the byre."),
        )
        for kind, prompt in handed_back:
            await guest.send(kind, tabId="tab-guest", prompt=prompt, promptId=prompt, **run)
            events = await self._events(guest, "error", code="prompt_refused")
            self.assertEqual(
                (events[-1]["text"], events[-1]["promptIds"]), (access.READ_ONLY, [prompt]),
            )
            # Nothing says that their task ended.
            self.assertEqual([e for e in events if e["type"] == "status"], [], prompt)
        self.model.released.set()
        await guest.event("status", running=False, tabId="tab-guest")

        # A question of a task of theirs is still theirs to answer, with a line typed under
        # it too, and the task theirs to stop.  Also from another tab of theirs, which the
        # chat is shown in once it is opened there (a user has one tab for a chat) and which
        # did not start the task.  A question about the task (``/ask``) is no answer to the
        # task's own there: it is answered while they may write into the chat, and handed
        # back afterwards.
        await self._share(self.owner, "chat", chat, GUEST, "full")
        await self._run(guest, "tab-guest", "And the latch. QUIZ")
        await guest.event("askUser", question=QUESTIONS[0], tabId="tab-guest")
        await self._open(guest, "tab-other", chat)
        await guest.send("run", tabId="tab-other", prompt="/ask help", **run)
        self.assertEqual((await guest.event("ask_answer"))["question"], "help")
        await self._share(self.owner, "chat", chat, GUEST, "read")
        for kind, tab, prompt in (
            ("appendUserMessage", "tab-guest", "<task>And the shed.</task>"),
            ("run", "tab-other", "/ask help"),
        ):
            await guest.send(kind, tabId=tab, prompt=prompt, promptId=prompt, **run)
            refused = await guest.event("error", code="prompt_refused", promptIds=[prompt])
            self.assertEqual(refused["text"], access.READ_ONLY)
        await guest.send("run", tabId="tab-other", prompt="Green.", **run)
        asked = await guest.event("askUser", question=QUESTIONS[1], tabId="tab-other")
        answer = {"answer": "The wide one.", "questionId": asked["questionId"]}
        await guest.send("userAnswer", tabId="tab-guest", **answer)
        await guest.event("askUser", question=QUESTIONS[2], tabId="tab-other")
        await guest.send("stop", tabId="tab-guest")
        self.assertEqual((await guest.event("stop_ack", tabId="tab-guest"))["accepted"], True)
        await guest.event("status", running=False, tabId="tab-guest")
        await self._tasks_ended()
        answers = stored_events("And the latch. QUIZ", "tool_result")
        self.assertEqual(
            [(told["content"], told["user"]) for told in answers],
            [("Green.", GUEST), ("The wide one.", GUEST)],
        )
        # What was handed back was never written into the owner's chat.
        self.assertEqual(
            [text for _, text, _ in task_rows()],
            ["Paint the fence.", "And the gate. HOLD", "And the latch. QUIZ"],
        )
        told = "SELECT COUNT(*) FROM events WHERE event_json LIKE ?"
        for _, prompt in handed_back:
            self.assertEqual(stored(told, f"%{prompt.split('.')[0]}%"), [(0,)], prompt)

    @needs_sandbox
    async def test_what_waits_behind_another_user_s_task_is_shared_as_that_task_is(self) -> None:
        """A task typed into the owner's running task, shared alone, runs after it as its user's."""
        await self._run(self.owner, "tab-owner", "Mow the lawn. HOLD")
        chat = await self._chat_of(self.owner, "tab-owner")
        self.assertTrue(await asyncio.to_thread(self.model.holding.wait, EVENT_SECONDS))
        [(lawn,)] = stored("SELECT id FROM task_history WHERE task = 'Mow the lawn. HOLD'")
        await self._share(self.owner, "task", lawn, GUEST, "full")
        await self._open(self.guest, "tab-guest", chat)
        leaves = "<task>Rake the leaves.</task>"
        await self.guest.send("appendUserMessage", tabId="tab-guest", prompt=leaves)
        await self.guest.event("prompt", steer=True)
        self.model.released.set()
        # The owner's task ends, the guest's starts and ends: their tab still takes messages.
        for running in (False, True, False):
            told = await self.guest.event("status", running=running, tabId="tab-guest")
        self.assertEqual(told["access"], "full")
        raked = stored("SELECT id, user FROM task_history WHERE task = 'Rake the leaves.'")
        self.assertEqual([user for _, user in raked], [GUEST])
        self.assertEqual(
            dict(stored("SELECT object_id, mode FROM shares WHERE grantee = ?", GUEST)),
            {lawn: "full", raked[0][0]: "full"},
        )

    async def test_a_task_recorded_for_nobody_is_shared_with_nobody(self) -> None:
        """A scheduler's task in a guest's chat gives the machine's owner nothing to write with."""
        seed, plot = await self._record("Sow the seed.", GUEST)
        await self._share(self.guest, "task", seed, OWNER, "full")
        # A scheduler's task comes from the machine itself and acts for its owner: nobody's.
        job = await self.open_client()
        await self._open(job, "api-job", plot)
        await self._run(job, "api-job", "And water it.", noUser=True)
        for running in (True, False):
            await job.event("status", running=running, tabId="api-job")
        self.assertEqual(
            stored("SELECT user FROM task_history WHERE task = 'And water it.'"), [("",)],
        )
        # The guest's task read-only: that ends what its user sent with it, and the task
        # above is no user's.  It was shared with nobody, so the owner reads the chat.
        await self._share(self.guest, "task", seed, OWNER, "read")
        await self.owner.send("resumeSession", tabId="tab-owner", chatId=plot)
        shown = await self.owner.event("task_events", tabId="tab-owner")
        self.assertEqual((shown["task"], shown["access"]), ("And water it.", "read"))
        await self._run(self.owner, "tab-owner", "And weed it.", promptId="weed")
        refused = await self.owner.event("error", code="prompt_refused", promptIds=["weed"])
        self.assertEqual(refused["text"], access.READ_ONLY)
        self.assertEqual(
            dict(stored("SELECT object_id, mode FROM shares WHERE grantee = ?", OWNER)),
            {seed: "read"},
        )

    @needs_sandbox
    async def test_what_is_added_with_a_mode_on_the_chat_is_shared_with_nobody(self) -> None:
        """A task added while the chat's project lets its user write is no thread of theirs."""
        _, _, plot = await self._two_tasks("Dig the beds.", "Sow the peas.")
        garden = await asyncio.to_thread(
            persistence._save_project, "", "Garden", "", {}, None, OWNER,
        )
        await self.owner.send("setChatProject", chatId=plot, projectId=garden)
        await self.owner.event("chatProject", chatId=plot, projectId=garden)
        await self._share(self.owner, "project", garden, GUEST, "full")
        beans = await self._adds("And the beans.")
        self.assertEqual(stored("SELECT mode FROM shares WHERE object_id = ?", beans), [])
        # The chat leaves the project, which writes and ends no share: what the guest added is
        # the latest task they may read, and it is theirs only to read.
        await self.owner.send("setChatProject", chatId=plot, projectId="")
        await self.guest.event("task_events", task="And the beans.", access="read")
        self.assertEqual(await self._turned_down("And the leeks."), access.READ_ONLY)

    async def test_a_stop_is_done_on_the_task_it_was_checked_for(self) -> None:
        """A Stop sent while its tab comes to show a task its sender only reads stops nothing."""
        await self._run(self.owner, "tab-owner", "Paint the shed. QUIZ")
        chat = await self._chat_of(self.owner, "tab-owner")
        await self.owner.event("askUser", question=QUESTIONS[0])
        await self._share(self.owner, "chat", chat, GUEST, "read")
        other = await self.open_page(self.guest.credential, "203.0.113.51")
        # The guest presses Stop in a tab that shows nothing while another page of theirs
        # opens the running task in that tab: whichever is handled first, neither the task
        # nor the question its agent waits on is stopped.
        taken = []
        for kind, ack in (("interruptTool", "tool_interrupt_ack"), ("stop", "stop_ack")) * 8:
            await self.guest.send(kind, tabId="tab-guest")
            await other.send("resumeSession", tabId="tab-guest", chatId=chat)
            if (await self.guest.event(ack, tabId="tab-guest"))["accepted"]:
                taken.append(kind)
            await other.event("task_events", tabId="tab-guest")
            await other.send("closeTab", tabId="tab-guest")
            await other.event("tabs_state", tabs=[])
        self.assertEqual(taken, [])
        # The task still runs: its owner stops it.
        await self.owner.send("stop", tabId="tab-owner")
        self.assertTrue((await self.owner.event("stop_ack", tabId="tab-owner"))["accepted"])
        await self.owner.event("status", running=False, tabId="tab-owner")

    @needs_sandbox
    async def test_a_running_task_shared_read_only_then_in_full(self) -> None:
        """What a guest may do in a tab on the owner's running task, by how its chat is shared."""
        owner, guest = self.owner, self.guest
        run = {"model": STANDIN_MODEL, "workDir": str(self.tmp_path), "useWebTools": False}
        await self._run(owner, "tab-owner", "Paint the shed. QUIZ")
        chat = await self._chat_of(owner, "tab-owner")
        await owner.event("askUser", question=QUESTIONS[0])

        # Read-only: the guest follows the task, and is refused whatever would drive it.
        await self._share(owner, "chat", chat, GUEST, "read")
        await guest.send("resumeSession", tabId="tab-guest", chatId=chat)
        asked = await guest.event("askUser", question=QUESTIONS[0], tabId="tab-guest")
        answer = {"tabId": "tab-guest", "answer": "Green.", "questionId": asked["questionId"]}
        self.assertEqual(await self._refused(guest, "userAnswer", **answer), access.READ_ONLY)
        for kind in ("appendUserMessage", "run", "submit"):
            await guest.send(kind, tabId="tab-guest", prompt="Blue, please.", promptId=kind, **run)
            events = await self._events(guest, "error", code="prompt_refused")
            self.assertEqual(
                (events[-1]["text"], events[-1]["promptIds"]), (access.READ_ONLY, [kind]),
            )
            # Nothing says that the task they follow ended, or that one of theirs runs.
            self.assertEqual([e for e in events if e["type"] == "status"], [], kind)
        await guest.send("stop", tabId="tab-guest")
        self.assertEqual((await guest.event("stop_ack", tabId="tab-guest"))["accepted"], False)
        self.assertEqual((await guest.event("error"))["text"], access.READ_ONLY)
        await guest.send("interruptTool", tabId="tab-guest")
        interrupt = await guest.event("tool_interrupt_ack", tabId="tab-guest")
        self.assertEqual(interrupt["accepted"], False)
        self.assertEqual((await guest.event("error"))["text"], access.READ_ONLY)

        # In full: the guest writes into the chat and stops the task.  Its agent, which works
        # with the owner's keys, is answered and steered by the owner alone: what the guest
        # types waits for the task's end, also while a question is open, and is not forced.
        await self._share(owner, "chat", chat, GUEST, "full")
        self.assertEqual(
            await self._refused(guest, "userAnswer", **answer), access.OWNER_OF_ITEM_ONLY,
        )
        await guest.send(
            "appendUserMessage", tabId="tab-guest", prompt="The wide one.", promptId="wide",
        )
        for page in (owner, guest):
            waits = await page.event("prompt", text="The wide one.")
            self.assertEqual((waits["user"], waits["queued"]), (GUEST, True))
        forced = {"tabId": "tab-guest", "promptIds": ["wide"]}
        self.assertEqual(
            await self._refused(guest, "forceSteerMessage", **forced), access.OWNER_OF_ITEM_ONLY,
        )
        # Reading only again, they do not take it out of the queue either.
        await self._share(owner, "chat", chat, GUEST, "read")
        self.assertEqual(
            await self._refused(guest, "deleteSteerMessage", **forced), access.READ_ONLY,
        )
        await self._share(owner, "chat", chat, GUEST, "full")
        await owner.send("userAnswer", **{**answer, "tabId": "tab-owner"})
        for page in (owner, guest):
            told = await page.event("tool_result", tool_name="ask_user_question")
            self.assertEqual((told["content"], told["user"]), ("Green.", OWNER))
        await guest.event("askUser", question=QUESTIONS[1], tabId="tab-guest")
        await guest.send("stop", tabId="tab-guest")
        self.assertEqual((await guest.event("stop_ack", tabId="tab-guest"))["accepted"], True)
        await owner.event("status", running=False, tabId="tab-owner")

        # What was refused never reached the task, which is still the owner's alone.
        await self._tasks_ended()
        self.assertEqual(task_rows()[0][1:], ("Paint the shed. QUIZ", OWNER))
        self.assertEqual(len(task_rows()), 1)
        self.assertEqual(
            stored("SELECT COUNT(*) FROM events WHERE event_json LIKE '%Blue, please.%'"), [(0,)],
        )

    async def _projects(self, page: Page) -> dict[str, dict[str, Any]]:
        """Return the projects *page* is listed now, by their names."""
        await page.send("getProjects")
        listed = await page.event("projects", chatProjects=self._in_projects)
        return {project["name"]: project for project in listed["projects"]}

    @needs_sandbox
    async def test_a_project_is_listed_for_those_it_is_shared_with(self) -> None:
        """Each user gets the projects they may see, and a project's keys only its owner."""
        self._in_projects: dict[str, str] = {}
        garden = {"name": "Garden", "settings": {
            "max_budget": 7, "api_keys": {"OPENAI_API_KEY": "sk-garden"},
        }}
        await self.owner.send("saveProject", project=garden, requestId="r1")
        project = (await self.owner.event("projectSaved", requestId="r1"))["id"]
        await self.guest.send("saveProject", project={"name": "Coop"}, requestId="r2")
        coop = (await self.guest.event("projectSaved", requestId="r2"))["id"]
        self.assertEqual(
            sorted(stored("SELECT name, user FROM projects")), [("Coop", GUEST), ("Garden", "")],
        )
        self.assertEqual(set(await self._projects(self.owner)), {"Garden"})
        self.assertEqual(set(await self._projects(self.guest)), {"Coop"})

        # Shared read-only, the guest is sent the project without its keys, and its chats.
        _, chat = await self._record("Paint the fence.", OWNER)
        await self.owner.send("setChatProject", chatId=chat, projectId=project)
        await self.owner.event("chatProject", chatId=chat, projectId=project)
        self._in_projects = {chat: project}
        await self._share(self.owner, "project", project, GUEST, "read")
        sent = await self.guest.event("projects")
        self.assertEqual([view["name"] for view in sent["projects"]], ["Garden", "Coop"])
        # With its chats, as the answer to ``getProjects`` names them: an open page lists them
        # under the project without asking again.
        self.assertEqual(sent["chatProjects"], {chat: project})
        shared = sent["projects"][0]
        self.assertEqual(
            (shared["access"], shared["sharedBy"], shared["owner"], shared["settings"]),
            ("read", OWNER, "", {"max_budget": 7}),
        )
        mine = (await self._projects(self.owner))["Garden"]
        self.assertEqual(
            (mine["access"], mine["sharedWith"], mine["settings"]["api_keys"]),
            ("owner", 1, {"OPENAI_API_KEY": "sk-garden"}),
        )
        self.assertEqual(set(await self._listed(self.guest)), {"Paint the fence."})

        # It is not the guest's to save, nor to start a chat in while it is read-only.
        renamed = {"id": project, "name": "Mine", "settings": {"max_budget": 900}}
        await self.guest.send("saveProject", project=renamed, requestId="r3")
        refused = await self.guest.event("projectError", requestId="r3")
        self.assertEqual(refused["text"], access.OWNER_OF_ITEM_ONLY)
        await self._run(self.guest, "tab-guest", "Mow the lawn.", projectId=project, promptId="p1")
        refused = await self.guest.event("error", code="prompt_refused")
        self.assertEqual((refused["text"], refused["promptIds"]), (access.READ_ONLY, ["p1"]))
        self.assertEqual(stored("SELECT name FROM projects WHERE id = ?", project), [("Garden",)])

        # A chat that leaves the project leaves the guest's history, and their tab on it closes.
        await self._open(self.guest, "tab-guest", chat)
        await self.owner.send("setChatProject", chatId=chat, projectId="")
        await self.guest.event("tabs_state", tabs=[])
        self.assertEqual(await self._listed(self.guest), {})
        self._in_projects = {}
        self.assertEqual(set(await self._projects(self.guest)), {"Garden", "Coop"})

        # Deleted, it is gone for both; the guest's own project was never the owner's to see.
        await self.owner.send("deleteProject", projectId=project)
        self.assertEqual((await self.guest.event("projects"))["projects"][0]["name"], "Coop")
        self.assertEqual(await self._projects(self.owner), {})
        self.assertEqual(stored("SELECT id FROM projects"), [(coop,)])

    @needs_sandbox
    async def test_a_guest_gives_a_project_a_folder_of_their_own_alone(self) -> None:
        """A guest's project takes a folder the guest works in with nothing shared, no other."""
        work = user_store.default().context(GUEST).home / "work"
        coop: dict[str, Any] = {
            "name": "Coop", "settings": {"default_work_dir": str(self.tmp_path / "garden")},
        }
        await self.guest.send("saveProject", project=coop, requestId="r1")
        refused = await self.guest.event("projectError", requestId="r1")
        self.assertEqual(refused["text"], access.FOLDER_NOT_OWN)
        # Nor once the owner opened it to every guest under a name that is a link: no task of
        # a guest runs where a link leads, so no project of a guest hands that folder on.
        (self.tmp_path / "garden").mkdir()
        (self.tmp_path / "linked").symlink_to(self.tmp_path / "garden")
        await asyncio.to_thread(save_config, {"guest_dirs": [str(self.tmp_path / "linked")]})
        await self.guest.send("saveProject", project=coop, requestId="r1-linked")
        refused = await self.guest.event("projectError", requestId="r1-linked")
        self.assertEqual(refused["text"], access.FOLDER_NOT_OWN)
        self.assertEqual(stored("SELECT name FROM projects"), [])
        coop["settings"]["default_work_dir"] = str(work / "coop")
        await self.guest.send("saveProject", project=coop, requestId="r2")
        await self.guest.event("projectSaved", requestId="r2")
        # The owner of the machine, who works anywhere, gives a project any folder.
        garden = {"name": "Garden", "settings": {"default_work_dir": str(self.tmp_path / "garden")}}
        await self.owner.send("saveProject", project=garden, requestId="r3")
        await self.owner.event("projectSaved", requestId="r3")
        self.assertEqual(
            sorted((name, json.loads(settings)) for name, settings in stored(
                "SELECT name, settings FROM projects",
            )),
            [("Coop", coop["settings"]), ("Garden", garden["settings"])],
        )

    async def test_a_chat_that_changes_projects_is_shown_again_to_whoever_reads_it_through_one(
        self,
    ) -> None:
        """A tab on a chat that left or entered a shared project shows what its user reads now."""
        first, chat = await self._record("Paint the fence.", OWNER)
        await self._record("Oil the gate.", OWNER, chat)
        project = await asyncio.to_thread(
            persistence._save_project, "", "Garden", "", {}, None, OWNER,
        )
        await self.owner.send("setChatProject", chatId=chat, projectId=project)
        await self.owner.event("chatProject", chatId=chat, projectId=project)
        for kind, shared in (("project", project), ("task", first)):
            await self._share(self.owner, kind, shared, GUEST, "read")
        # Through the project the guest reads the whole chat: their tab shows its latest task.
        await self.guest.send("resumeSession", tabId="tab-guest", chatId=chat)
        shown = await self.guest.event("task_events", tabId="tab-guest")
        self.assertEqual((shown["task"], shown["access"]), ("Oil the gate.", "read"))
        # Out of the project they read the one task that is shared with them alone, read-only
        # as the chat was: the tab is shown again, with that task.
        await self.owner.send("setChatProject", chatId=chat, projectId="")
        shown = await self.guest.event("task_events", tabId="tab-guest")
        self.assertEqual((shown["task"], shown["access"]), ("Paint the fence.", "read"))
        self.assertEqual(set(await self._listed(self.guest)), {"Paint the fence."})
        # Back in the project they read the whole chat again.
        await self.owner.send("setChatProject", chatId=chat, projectId=project)
        shown = await self.guest.event("task_events", tabId="tab-guest")
        self.assertEqual((shown["task"], shown["access"]), ("Oil the gate.", "read"))


@needs_sandbox
class TestTheGuestsOwn(SharingCase):
    """What a guest reads and writes of the settings, and what is counted for them."""

    def _kept_by_the_machine(self, text: bytes) -> list[Path]:
        """Return the files of the machine, outside the stores of its users, that hold *text*."""
        return [
            path for path in self.home.rglob("*")
            if path.is_file() and "users" not in path.relative_to(self.home).parts
            and text in path.read_bytes()
        ]

    async def _completions(self, page: Page, tab: str, query: str) -> list[str]:
        """Return the texts the tab *tab* of *page* is offered to complete *query* with."""
        await page.send("complete", query=query, tabId=tab)
        offered = await page.event("completions", query=query)
        return [entry["text"] for entry in offered["completions"]]

    async def test_a_guest_reads_and_saves_settings_of_their_own(self) -> None:
        """No credential of the machine reaches a guest, and a guest's key and notes stay theirs."""
        await self.owner.send("getConfig")
        machine = (await self.owner.event("configData"))["config"]
        self.assertEqual((machine["custom_api_key"], bool(machine["remote_password"])), ("k", True))

        await self.guest.send("getConfig")
        sent = await self.guest.event("configData")
        secrets = (
            "remote_password", "custom_api_key", "custom_headers", "tunnel_token", "voice_chat_id",
        )
        self.assertEqual([sent["config"][name] for name in secrets], [""] * 5)
        self.assertEqual((sent["config"]["recent_work_dirs"], sent["user"]), ([], GUEST))
        self.assertEqual(set(sent["apiKeys"].values()), {""})

        # A guest's save stores their keys, in their own store, and nothing else.  A key
        # store that cannot be written says so, and what is no key is skipped.
        before = load_config()
        stores = user_store.default()
        keys_file = stores.context(GUEST).store / "api_keys.env"
        keys_file.mkdir()
        await self.guest.send("saveConfig", config={}, apiKeys={"OPENAI_API_KEY": "sk-lost"})
        self.assertIn("Could not save the settings", (await self.guest.event("error"))["text"])
        self.assertEqual(set((await self.guest.event("configData"))["apiKeys"].values()), {""})
        keys_file.rmdir()
        await self.guest.send(
            "saveConfig", config={"max_budget": 1, "custom_endpoint": "https://example.org/v1"},
            apiKeys={"OPENAI_API_KEY": "sk-guest-key", "GEMINI_API_KEY": 7},
        )
        saved = await self.guest.event("configData")
        self.assertEqual(saved["apiKeys"]["OPENAI_API_KEY"], "sk-guest-key")
        self.assertEqual(set(saved["apiKeys"].values()), {"", "sk-guest-key"})
        self.assertEqual(saved["config"]["custom_api_key"], "")
        self.assertEqual(load_config(), before)
        self.assertNotEqual(os.environ.get("OPENAI_API_KEY"), "sk-guest-key")
        self.assertEqual(self._kept_by_the_machine(b"sk-guest-key"), [])
        await self.owner.send("getConfig")
        theirs = (await self.owner.event("configData"))["apiKeys"]
        self.assertNotEqual(theirs["OPENAI_API_KEY"], "sk-guest-key")
        await self.guest.send("getConfig")
        again = (await self.guest.event("configData"))["apiKeys"]
        self.assertEqual(again["OPENAI_API_KEY"], "sk-guest-key")

        # A note (an Inject promptlet) is kept with its user's own, and the list that an
        # edit sends every page goes to the pages of that user alone.
        await self.guest.send("addTrick", text="Feed the hens first.")
        hers = await self.guest.event("tricksData")
        self.assertEqual((hers["tricks"][1], hers["userCount"]), ("Feed the hens first.", 2))
        self.assertEqual(self._kept_by_the_machine(b"Feed the hens first."), [])
        await self.owner.send("addTrick", text="Paint the fence last.")
        his = await self.owner.event("tricksData")
        self.assertEqual((his["tricks"][1], his["userCount"]), ("Paint the fence last.", 2))
        await self.guest.send("deleteTrick", text="Feed the hens first.")
        hers = await self.guest.event("tricksData")
        self.assertEqual(hers["userCount"], 1)
        self.assertNotIn("Paint the fence last.", hers["tricks"])

        # A store that is not what this machine sealed stays shut.  What its user keeps in
        # it is refused with the reason; what they may read is still listed.
        await self._record("Feed the hens.", GUEST)
        credential, folder = self.guest.credential, stores.context(GUEST).store.parent
        await self.guest.socket.close()
        async with asyncio.timeout(EVENT_SECONDS):
            while (folder / "store").exists():
                await asyncio.sleep(0.05)
                soon = time.monotonic() + user_store.IDLE_SECONDS
                await asyncio.to_thread(stores.seal_idle, soon)
        (folder / "store.kpq").write_bytes(b"not what this machine sealed")
        with self.assertRaises(pqc.Tampered) as damaged:
            await asyncio.to_thread(stores.acquire, GUEST)
        guest = await self.open_page(credential, "203.0.113.50")
        await guest.send("getConfig")
        self.assertEqual((await guest.event("error"))["text"], str(damaged.exception))
        self.assertEqual(set(await self._listed(guest)), {"Feed the hens."})

    async def test_what_is_counted_and_offered_is_each_user_s_own(self) -> None:
        """Spend, typed prompts, completions and running tasks: a user's own and what they read."""
        typed = {OWNER: "Whitewash every fence post.", GUEST: "Feed all hens."}
        words = {OWNER: "every", GUEST: "hens"}
        chats = {user: (await self._record(text, user))[1] for user, text in typed.items()}
        # Each in a tab of their own: a tab is the user's who named it first.
        pages = ((self.owner, "tab-owner", OWNER, GUEST), (self.guest, "tab-1", GUEST, OWNER))
        for page, tab, user, other in pages:
            await page.send("getSpendReport")
            total = (await page.event("spendReport"))["total"]
            self.assertEqual((total["tasks"], total["cost"]), (1, 1.5), user)
            await page.send("getInputHistory")
            self.assertEqual((await page.event("inputHistory"))["tasks"], [typed[user]], user)
            # A user's prompt is offered at once and its words a moment later, when they are
            # indexed.  Nothing of the other user's is offered then either.
            own = [typed[user], words[user]]
            offered: list[str] = []
            waited = time.monotonic() + EVENT_SECONDS
            while offered != own and time.monotonic() < waited:
                offered = await self._completions(page, tab, typed[user][:12])
            self.assertEqual(offered, own, user)
            self.assertEqual(await self._completions(page, tab, typed[other][:12]), [], user)

        # The commands the "/" popup lists first are the ones its user ran.
        await self._record("/cron list the jobs", OWNER)
        for page, ran in ((self.owner, ["cron"]), (self.guest, [])):
            await page.send("getSeaCommands")
            self.assertEqual((await page.event("seaCommands"))["recent"], ran)

        # A guest's file picker and the page they save of a chat stay in the guest's folder,
        # whatever folder the page names, and what they pick is not counted with the owner's.
        (self.tmp_path / "owner-notes.txt").write_text("The owner's.")
        for page in (self.owner, self.guest):
            await page.send("recordFileUsage", path="./owner-notes.txt")
            await page.send("getSeaCommands")
            await page.event("seaCommands")
        self.assertEqual(stored("SELECT path, count FROM file_usage"), [("./owner-notes.txt", 1)])
        await self.guest.send("getFiles", prefix="", workDir=str(self.tmp_path), tabId="tab-1")
        while (files := await self.guest.event("files", tabId="tab-1")).get("loading"):
            pass
        mine = self.home / "users"
        self.assertEqual((files["files"], Path(files["workDir"]).is_relative_to(mine)), ([], True))
        await self.guest.send(
            "shareChat", chatId=chats[GUEST], html="<p>Hens.</p>", title="Hens", tabId="tab-1",
            workDir=str(self.tmp_path),
        )
        saved = await self.guest.event("share_done", tabId="tab-1")
        page_file = Path(saved["path"])
        self.assertEqual((saved["ok"], page_file.is_relative_to(mine)), (True, True))
        self.assertIn("<p>Hens.</p>", page_file.read_text())
        self.assertFalse((self.tmp_path / "reports").exists())
        # The folder a guest picks for a tab is the tab's alone: the machine's list of the
        # folders used last, which the owner's pages show, is the owner's.
        await self.guest.send("pickWorkDir", tabId="tab-1", workDir=files["workDir"], ack="a1")
        await self.guest.event("tabs_state", acks=["a1"])
        await self.owner.send("pickWorkDir", tabId="tab-owner", workDir=str(self.tmp_path))
        recent = (await self.owner.event("recentWorkDirs"))["dirs"]
        self.assertEqual([folder["path"] for folder in recent], [str(self.tmp_path)])
        self.assertEqual(load_config()["recent_work_dirs"], recent)
        # A folder that is not the guest's to work in is no pick of theirs: whether it is
        # there or not, the tab gets the guest's own folder and nothing says which it was.
        await self.guest.send("openTab", tabId="tab-pick")
        for ack, folder in (("a2", self.tmp_path), ("a3", self.tmp_path / "nothing")):
            await self.guest.send("pickWorkDir", tabId="tab-pick", workDir=str(folder), ack=ack)
            events = await self._events(self.guest, "tabs_state", acks=[ack])
            self.assertEqual([e for e in events if e["type"] == "notification"], [], ack)
            picked = [tab["pickedWorkDir"] for tab in events[-1]["tabs"]]
            self.assertEqual(picked, [files["workDir"]], ack)

        # The owner's running task is none of the guest's, until its chat is shared with them.
        await self._run(self.owner, "tab-owner", "Mend the roof. HOLD")
        chat = await self._chat_of(self.owner, "tab-owner")
        await asyncio.to_thread(self.model.holding.wait, 60)
        [(task,)] = stored("SELECT id FROM task_history WHERE chat_id = ?", chat)
        await self.owner.send("activeTasksQuery")
        running = await self.owner.event("activeTasksResponse")
        self.assertEqual((running["count"], running["tabs"]), (1, [f"tab-owner(task={task})"]))
        self.assertTrue(running["restartPendingFile"])
        await self.guest.send("activeTasksQuery")
        self.assertEqual(await self.guest.event("activeTasksResponse"), {
            "type": "activeTasksResponse", "count": 0, "tabs": [], "restartPendingFile": "",
        })
        await self._share(self.owner, "chat", chat, GUEST, "read")
        await self.guest.send("activeTasksQuery")
        self.assertEqual((await self.guest.event("activeTasksResponse"))["count"], 1)
        # Its update is theirs to read, not to have made ahead of its time.
        await self._open(self.guest, "tab-guest", chat)
        await self.guest.send("getTaskUpdate", tabId="tab-guest", refresh=True, token="t1")
        update = await self.guest.event("taskUpdate", token="t1")
        self.assertEqual(
            (update["taskId"], update["exists"], update["running"]), (task, True, False),
        )
        self.model.released.set()
        await self.owner.event("status", running=False, tabId="tab-owner")


class TestAMachineThatKeepsNoStores(SharingCase):
    """A machine whose keys cannot be read seals no store, so it keeps nothing of a guest's."""

    async def asyncSetUp(self) -> None:
        """Leave the machine a private key without its public one, then start as every case."""
        keys = self.home / "keys"
        keys.mkdir()
        (keys / "machine.kem").write_bytes(b"a seed without its public key")
        await super().asyncSetUp()

    async def test_what_a_guest_keeps_is_refused_and_what_is_shared_is_read(self) -> None:
        """A guest's settings and tasks are refused with the reason; viewing needs no store."""
        why = user_store.default().available()
        self.assertIn("the keys of this machine cannot be read", why)
        self.assertEqual(await self._refused(self.guest, "getConfig"), why)
        await self._run(self.guest, "tab-guest", "Feed the hens.", promptId="p1")
        events = await self._events(self.guest, "error", code="prompt_refused", tabId="tab-guest")
        self.assertEqual((events[-1]["text"], events[-1]["promptIds"]), (why, ["p1"]))
        self.assertEqual([e["running"] for e in events if e["type"] == "status"], [False])

        _, chat = await self._record("Paint the fence.", OWNER)
        await self._share(self.owner, "chat", chat, GUEST, "read")
        self.assertEqual(set(await self._listed(self.guest)), {"Paint the fence."})
        await self._open(self.guest, "tab-guest", chat)
        self.assertEqual([row[1:] for row in task_rows()], [("Paint the fence.", OWNER)])
        self.assertFalse((self.home / "users").exists())

    async def test_a_guests_message_no_task_took_is_handed_back_with_the_reason(self) -> None:
        """A message a guest typed into the owner's task, which ended before reading it."""
        why = user_store.default().available()
        await self._run(self.owner, "tab-owner", "Mow the lawn. HOLD")
        chat = await self._chat_of(self.owner, "tab-owner")
        await asyncio.to_thread(self.model.holding.wait, 60)
        await self._share(self.owner, "chat", chat, GUEST, "full")
        await self._open(self.guest, "tab-guest", chat)
        await self.guest.send(
            "appendUserMessage", tabId="tab-guest", prompt="Rake the leaves.", promptId="leaves",
        )
        await self.owner.event("prompt", steer=True, text="Rake the leaves.")
        self.model.released.set()
        # It is no task of the guest's on this machine: it goes back as a refused run does.
        back = await self.owner.event("error", code="prompt_refused")
        self.assertEqual((back["text"], back["promptIds"]), (why, ["leaves"]))
        await self._tasks_ended()
        self.assertEqual([row[1:] for row in task_rows()], [("Mow the lawn. HOLD", OWNER)])


class TestSharingOnAMachine(SharingCase):
    """The share dialog of a row that lives on a registered machine."""

    async def test_a_row_of_a_registered_machine_is_shared_on_that_machine(self) -> None:
        """``setShare`` and ``getShares`` that name a machine are answered by its daemon."""
        home = self.tmp_path / "remote-home"
        sign_in(home, relay=self.relay.url)
        remote = await asyncio.to_thread(
            start_remote_daemon, home, password="pw-remote",
            seed=[{"chat_id": "chat-box", "task": "Mend the roof.", "task_id": "task-box"}],
            config={"kiss_relay_url": self.relay.url, "allowed_users": [GUEST]},
        )
        self.addCleanup(remote.stop)
        await self.owner.send(
            "machineAction", action="add", name="box", address=remote.url,
            machinePassword="pw-remote",
        )
        self.assertEqual((await self.owner.event("machines"))["error"], "")
        named = {"kind": "chat", "id": "chat-box", "machine": "box"}

        # The machine keeps the share, with a user of its own; every page lists again.
        shared = await self._shares(
            self.owner, "setShare", grantee=GUEST, mode="read", tabId="tab-owner", **named,
        )
        self.assertEqual(shared, {
            "type": "shares", **named, "tabId": "tab-owner",
            "shares": [{"grantee": GUEST, "mode": "read"}], "users": [GUEST],
        })
        await self.guest.event("tasks_updated")
        self.assertEqual(
            (await self._shares(self.owner, "getShares", **named))["shares"],
            [{"grantee": GUEST, "mode": "read"}],
        )
        with sqlite3.connect(remote.home / "history.db") as db:
            there = db.execute("SELECT kind, object_id, grantee, mode FROM shares").fetchall()
        self.assertEqual(there, [("chat", "chat-box", GUEST, "read")])
        self.assertEqual(stored("SELECT * FROM shares"), [])

        # What the machine refuses, and a machine that is not there, is the dialog's error.
        refused = await self._shares(
            self.owner, "setShare", grantee=STRANGER, mode="read", **named,
        )
        self.assertEqual(refused["error"], access.UNKNOWN_USER)
        gone = await self._shares(self.owner, "getShares", **{**named, "machine": "barn"})
        self.assertEqual((gone["shares"], gone["users"], bool(gone["error"])), ([], [], True))
        # The registered machines are the owner's: a guest names none.
        self.assertEqual(await self._refused(self.guest, "getShares", **named), users.OWNER_ONLY)
        # Who may sign in to that machine is its daemon's to keep: its answer names the address.
        await self.owner.send("addAllowedUser", email=STRANGER, machine="box")
        added = await self.owner.event("users", machine="box")
        self.assertEqual((added["email"], added["forwarded"]), (STRANGER, True))
        self.assertNotIn("error", added)
        self.assertEqual([user["email"] for user in added["users"]], [OWNER, GUEST, STRANGER])
        self.assertEqual(load_config()["allowed_users"], [GUEST])

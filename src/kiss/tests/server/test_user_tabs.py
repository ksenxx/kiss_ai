# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: every user of a machine has chat tabs of their own.

The daemon of ``users_harness`` runs its tasks on the stand-in model of
``test_task_user_attribution`` and keeps its tab registry (``tabs.json``)
in a KISS directory of the test's own.  The owner's pages get in with the
remote password or from the machine itself, a guest's with the session
token of a user the owner allowed.  Every check is on what a page's socket
is sent, or on the registry file; two tests also ask the daemon whether it
is done with a connection that left.

Not reached here, nor by any test of a daemon:

* the ``except`` of ``RemoteAccessServer._close_removed_users_tabs``, which
  logs the close of a removed guest's tab that raised and goes on with the
  next one.  Nothing a page, a file or a machine does makes a ``closeTab``
  raise, so only a test double could reach it;
* ``json_printer._the_owner``, what a printer says of a tab until an agent
  server gives it its tab registry.  The daemon's printer is given it
  before the first connection is taken, so only a printer driven on its
  own, without a daemon, could reach it;
* ``JsonPrinter.connected_users`` and ``JsonPrinter.broadcast_to_user``,
  what a printer without clients answers.  The daemon's printer has clients
  and answers for itself (``WebPrinter``); an agent server built without
  one, as ``test_server_tabs`` builds it, gets these.
"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import persistence
from kiss.core.user_config import save_config
from kiss.server import access
from kiss.server.tab_registry import _MAX_NOTED, _MAX_TABS
from kiss.server.users import OWNER_ONLY
from kiss.tests.conftest import nproc_limit_lowered_to_one, thread_start_can_be_starved
from kiss.tests.remote_daemon import RemoteDaemon, start_remote_daemon
from kiss.tests.server.parallel_agent_harness import STANDIN_MODEL
from kiss.tests.server.test_task_user_attribution import (
    TaskUsersCase,
    no_task_runs,
    stored_events,
    task_users,
)
from kiss.tests.server.test_visitor_login import PASSWORD
from kiss.tests.server.users_harness import EVENT_SECONDS, GUEST, OWNER, Page, needs_sandbox

# A file sent with a task: a note that reads "Mind the gate."
NOTE = {"name": "note.txt", "mimeType": "text/plain", "data": "TWluZCB0aGUgZ2F0ZS4="}


async def heard(page: Page, kind: str, /, **fields: Any) -> list[dict[str, Any]]:
    """Return what *page* is sent up to its next event of type *kind* whose *fields* are as given.

    That event is the last of them.  Fails after :data:`EVENT_SECONDS`.
    """
    events: list[dict[str, Any]] = []
    async with asyncio.timeout(EVENT_SECONDS):
        while True:
            event = json.loads(await page.socket.recv())
            events.append(event)
            if event.get("type") == kind and all(
                event.get(name) == value for name, value in fields.items()
            ):
                return events


async def heard_so_far(page: Page) -> list[dict[str, Any]]:
    """Return what *page* was sent until now: up to the answer to a question it asks."""
    await page.send("getHistory")
    return await heard(page, "history")


def tabs_told(events: list[dict[str, Any]]) -> set[str]:
    """Return the chat tabs *events* tell a page of, a sub-agent's tab as the tab it hangs under.

    A page is told of a tab by an event stamped with it, by an event of a sub-agent's tab that
    names it, by a snapshot of the tabs and by the binding of a tab to a machine.
    """
    told: set[str] = set()
    for event in events:
        told.update(str(event.get(key) or "") for key in ("tabId", "tab_id", "parent_tab_id"))
        if event["type"] == "tabs_state":
            told.update(row["tabId"] for row in event["tabs"])
        if event["type"] in ("tabMachines", "tabMachine"):
            told.update(event.get("machines", ()))
    return {tab.split("__sub_")[0] for tab in told} - {""}


def machines_told(events: list[dict[str, Any]]) -> dict[str, str]:
    """Return the machine of every tab that the one ``tabMachines`` among *events* names."""
    (told,) = (event["machines"] for event in events if event["type"] == "tabMachines")
    return dict(told)


def last_tabs(events: list[dict[str, Any]]) -> list[str]:
    """Return the tabs of the last snapshot among *events*, in its order."""
    snapshots = [event for event in events if event["type"] == "tabs_state"]
    return [row["tabId"] for row in snapshots[-1]["tabs"]]


def headings(events: list[dict[str, Any]]) -> list[tuple[str, str | None]]:
    """Return the ``(type, text)`` of the events among *events* that start and end a task's view."""
    return [
        (event["type"], event.get("text")) for event in events
        if event["type"] in ("setTaskText", "clear", "result")
    ]


def machine_of(tab: str, machine: str) -> dict[str, str]:
    """Return the event that tells a page the tab *tab* is on *machine* (``""``: on none)."""
    return {"type": "tabMachine", "tabId": tab, "machine": machine}


def unstamped(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return *events* without the time each was sent at."""
    return [{key: value for key, value in event.items() if key != "ts"} for event in events]


def registry_rows(file: Path) -> list[tuple[str, str, str]]:
    """Return the ``(tab, user, chat)`` of every row of the registry *file*, in order."""
    rows = json.loads(file.read_text())["tabs"]
    return [(row["tabId"], row.get("user", ""), row.get("chatId", "")) for row in rows]


class TestUserTabs(TaskUsersCase):
    """The tabs of the owner and of a guest: what their pages are sent, and ``tabs.json``."""

    @property
    def registry_file(self) -> Path:
        """The file the daemon keeps its tabs in."""
        return Path(persistence._KISS_DIR) / "tabs.json"

    def stored_tabs(self) -> list[tuple[str, str, str]]:
        """Return the ``(tab, user, chat)`` of every row of the registry file, in order."""
        return registry_rows(self.registry_file)

    async def box(self, owner: Page) -> RemoteDaemon:
        """Start a second daemon, on the stand-in model, and have *owner* register it as ``box``."""
        remote = await asyncio.to_thread(
            start_remote_daemon, self.tmp_path / "remote-home", password="pw-remote",
            config=self._on_the_model(),
        )
        self.addCleanup(remote.stop)
        await owner.send(
            "machineAction", action="add", name="box", address=remote.url,
            machinePassword="pw-remote",
        )
        self.assertEqual((await owner.event("machines"))["error"], "")
        return remote

    async def run_on_box(self, page: Page, tab: str, prompt: str, **fields: Any) -> None:
        """Have *page* start the task *prompt* on ``box`` in its tab *tab*, with *fields* more."""
        await page.send(
            "submit", tabId=tab, machine="box", prompt=prompt, model=STANDIN_MODEL,
            machineWorkDir=str(self.tmp_path), useWebTools=False, **fields,
        )

    async def restart(self, tabs: list[dict[str, str]] | None = None) -> None:
        """Start the daemon again, on the registry file as it is or holding the rows *tabs*."""
        await self._tasks_ended()
        await self.server.stop_async()
        if tabs is not None:
            self.registry_file.write_text(json.dumps({"tabs": tabs, "acks": []}))
        await self.start_daemon()

    async def ready(self, page: Page, *shown: tuple[str, str]) -> list[str]:
        """Have *page* say it shows the ``(tab, chat)`` pairs *shown*; return the tabs it is told.

        They are the last snapshot the page is sent before the ``tabMachines`` of that ``ready``,
        which the daemon sends once it has taken the tabs of the page for its user's, or has not.
        """
        restored = [{"tabId": tab, "chatId": chat} for tab, chat in shown]
        await page.send("ready", tabId="", restoredTabs=restored)
        return last_tabs(await heard(page, "tabMachines"))

    async def guest_left(self, guest: Page, here: Page) -> None:
        """Close *guest*, the one page of the guest, and wait until the daemon is done with it.

        *here*, a page of the owner, is told that the guest is online, then that they are not.
        """
        await here.users((OWNER, True), (GUEST, True))
        await guest.socket.close()
        await here.users((OWNER, True), (GUEST, False))

    async def program_left(self, program: Page) -> None:
        """Close *program*, the one connection of a program, and wait until the daemon is done."""
        await program.socket.close()
        async with asyncio.timeout(EVENT_SECONDS):
            while self.server._printer._local_clients:
                await asyncio.sleep(0.02)

    async def test_a_page_is_told_the_tabs_of_its_user_alone(self) -> None:
        """Opening, closing and connecting: the pages of a user mirror that user's tabs."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        # A browser of the machine itself and a program with the local token are the owner's.
        owners = [owner, await self.open_local_page(), await self.open_client()]
        await owner.send("openTab", tabId="tab-o", title="Fence", ack="o1")
        await owner.event("tabs_state", acks=["o1"])
        await guest.send("openTab", tabId="tab-g", title="Gate", ack="g1")
        for page in owners:
            sent = await heard(page, "tabs_state", acks=["g1"])
            self.assertEqual((tabs_told(sent), last_tabs(sent)), ({"tab-o"}, ["tab-o"]))
        sent = await heard(guest, "tabs_state", acks=["g1"])
        self.assertEqual((tabs_told(sent), last_tabs(sent)), ({"tab-g"}, ["tab-g"]))
        self.assertEqual(self.stored_tabs(), [("tab-o", "", ""), ("tab-g", GUEST, "")])
        # A tab id is one tab, its maker's: the owner's open of the guest's tab is refused,
        # which the page that named the tab is told, and changes nothing.
        await owner.send("openTab", tabId="tab-g", title="Fence", ack="o2")
        refusal = {"type": "error", "text": access.NO_ACCESS, "tabId": "tab-g"}
        self.assertEqual(unstamped((await heard_so_far(owner))[:-1]), [refusal])
        # A program opens a tab and asks for no answer: the owner's pages show it.
        await owners[2].send("openTab", tabId="tab-api")
        for page in owners:
            sent = await heard(page, "tabs_state", acks=[])
            self.assertEqual(last_tabs(sent), ["tab-o", "tab-api"])
        self.assertEqual(last_tabs(await heard(guest, "tabs_state", acks=[])), ["tab-g"])
        stored = [("tab-o", "", ""), ("tab-g", GUEST, ""), ("tab-api", "", "")]
        self.assertEqual(self.stored_tabs(), stored)

        # Another device of each user starts from that user's tabs.
        for credential, tabs in ((PASSWORD, ["tab-o", "tab-api"]), (guest.credential, ["tab-g"])):
            device = await self.open_page(credential, "203.0.113.77")
            self.assertEqual(await self.ready(device), tabs)

        # A tab is closed for its user's pages alone.
        await guest.send("closeTab", tabId="tab-g", ack="g2")
        self.assertEqual(last_tabs(await heard(guest, "tabs_state", acks=["g2"])), [])
        for page in owners:
            sent = await heard(page, "tabs_state", acks=["g2"])
            self.assertEqual(last_tabs(sent), ["tab-o", "tab-api"])
        self.assertEqual(self.stored_tabs(), [stored[0], stored[2]])

    @needs_sandbox
    async def test_two_users_have_a_tab_each_on_one_chat(self) -> None:
        """A chat shared in full: neither user closes the other's tab, both see what runs there."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        await self._run(owner, "tab-o", "Paint the fence. HOLD")
        await asyncio.to_thread(self.model.holding.wait, 60)
        chat = self.stored_tabs()[0][2]
        await self._share(owner, "chat", chat, GUEST, "full")

        # The guest opens the chat while its task runs: a tab of their own, on the live task.
        await guest.send("resumeSession", tabId="tab-g", chatId=chat)
        opened = await heard(guest, "task_events", tabId="tab-g")
        self.model.released.set()
        live = await heard(guest, "status", running=False, tabId="tab-g")
        self.assertEqual(tabs_told(opened + live), {"tab-g"})
        self.assertIn("result", [event["type"] for event in live])
        # The owner's tab is where it was, and the owner hears nothing of the guest's.
        own = await heard(owner, "status", running=False, tabId="tab-o")
        self.assertEqual(tabs_told(own), {"tab-o"})
        self.assertEqual(self.stored_tabs(), [("tab-o", "", chat), ("tab-g", GUEST, chat)])

        # A task the guest starts in the chat shows in the owner's tab, under its own text.
        await self._run(guest, "tab-g", "The gate too.")
        shown = await heard(owner, "status", running=False, tabId="tab-o")
        self.assertEqual(tabs_told(shown), {"tab-o"})
        self.assertEqual(
            headings(shown)[:2], [("setTaskText", "The gate too."), ("clear", None)],
        )
        self.assertIn("result", [event["type"] for event in shown])
        await guest.event("status", running=False, tabId="tab-g")
        # A task of a file alone has no text to head it with.
        await self._run(guest, "tab-g", "", attachments=[NOTE])
        shown = await heard(owner, "status", running=False, tabId="tab-o")
        self.assertEqual(headings(shown)[0], ("clear", None))
        self.assertIn("result", [event["type"] for event in shown])
        await guest.event("status", running=False, tabId="tab-g")

        # One tab per chat for each user: the owner's other tab on the chat replaces the owner's.
        await owner.send("resumeSession", tabId="tab-o2", chatId=chat)
        moved = await heard(owner, "task_events", tabId="tab-o2")
        self.assertEqual(last_tabs(moved), ["tab-o2"])
        self.assertEqual(self.stored_tabs(), [("tab-g", GUEST, chat), ("tab-o2", "", chat)])
        self.assertEqual(tabs_told(await heard_so_far(guest)), {"tab-g"})

    @needs_sandbox
    async def test_the_events_of_a_tab_stay_with_its_user(self) -> None:
        """Tasks of two users at once, a sub-agent's tab, and a tab closed while its task runs."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        await self._run(owner, "tab-o", "Paint the fence. HOLD")
        parent = await owner.event("prompt", tabId="tab-o", early=None)
        await asyncio.to_thread(self.model.holding.wait, 60)
        # An agent of the owner's task dispatches a sub-task: its tab hangs under the owner's.
        agent = await self.open_client()
        await self._run(
            agent, "api-sub", "Sort the nails.",
            parentTaskId=parent["taskId"], parentTabId="tab-o",
        )
        await agent.event("status", running=False, tabId="api-sub")
        # The guest's task meanwhile, in a tab the daemon first hears of when it runs.
        await self._run(guest, "tab-g", "Paint the gate.")
        theirs = await heard(guest, "status", running=False, tabId="tab-g")
        self.model.released.set()
        own = await heard(owner, "status", running=False, tabId="tab-o")
        self.assertEqual(tabs_told(own), {"tab-o", "api-sub"})
        self.assertEqual(
            {event["type"] for event in own} & {"new_tab", "subagentDone"},
            {"new_tab", "subagentDone"},
        )
        self.assertEqual(tabs_told(theirs + await heard_so_far(guest)), {"tab-g"})
        self.assertEqual([event["type"] for event in theirs].count("setTaskText"), 2)

        # The guest closes a tab while its task runs: what the task still sends is not the owner's.
        self.model.holding.clear()
        self.model.released.clear()
        await self._run(guest, "tab-g2", "Sweep the yard. HOLD")
        await asyncio.to_thread(self.model.holding.wait, 60)
        await guest.send("closeTab", tabId="tab-g2", ack="g1")
        await guest.event("tabs_state", acks=["g1"])
        await self._tasks_ended()
        self.assertEqual(tabs_told(await heard_so_far(owner)), {"tab-o"})

        # An agent of the guest's task dispatches a sub-task: its tab is the guest's, whose
        # page is sent what the sub-task does, and the owner's page none of it.
        await heard_so_far(guest)
        self.model.holding.clear()
        self.model.released.clear()
        await self._run(guest, "tab-g3", "Rake the leaves. HOLD")
        parent = await guest.event("prompt", tabId="tab-g3", early=None)
        await asyncio.to_thread(self.model.holding.wait, 60)
        await self._run(
            agent, "api-sub-g", "Bag the leaves.",
            parentTaskId=parent["taskId"], parentTabId="tab-g3",
        )
        await agent.event("status", running=False, tabId="api-sub-g")
        # So is one that names no tab above it: its end is told in no tab that nobody made.
        await self._run(agent, "api-sub-g2", "Tie the bags.", parentTaskId=parent["taskId"])
        await agent.event("subagentDone", tab_id="api-sub-g2")
        self.model.released.set()
        theirs = await heard(guest, "status", running=False, tabId="tab-g3")
        self.assertEqual(tabs_told(theirs), {"tab-g3", "api-sub-g", "api-sub-g2"})
        self.assertEqual(tabs_told(await heard_so_far(owner)), {"tab-o"})

    @needs_sandbox
    async def test_a_sub_agent_takes_no_tab_of_another_user(self) -> None:
        """An agent's dispatch names the task above its run: the run, and its tab, are that user's.

        The tab the dispatch named used to say first whose the run was: a run under one
        guest's task that named a tab of another guest ran for that guest, in their tab.
        And the tab of a run for the owner was nobody's, so a run under a guest's task that
        named it took it, with what the owner's run sent there from then on.
        """
        other = "other@example.net"
        owner = await self.open_page(PASSWORD)
        await owner.send("setAllowedUsers", emails=[GUEST, other])
        await owner.event("tunnelStatus", allowedUsers=sorted([GUEST, other]))
        guest = await self.open_page((await self.sign_in_as(GUEST))["password"], "203.0.113.50")
        second = await self.open_page((await self.sign_in_as(other))["password"], "203.0.113.51")
        tasks = {"tab-o": "Paint the fence. HOLD", "tab-g": "Rake the leaves. HOLD"}
        parents = {}
        for page, tab in ((owner, "tab-o"), (guest, "tab-g")):
            await self._run(page, tab, tasks[tab])
            parents[tab] = (await page.event("prompt", tabId=tab, early=None))["taskId"]
        await second.send("stop", tabId="tab-s")
        await heard_so_far(second)
        # An agent of the owner's task dispatches a sub-task, in a tab of its own.
        agent = await self.open_client()
        tasks["api-own"] = "Sort the nails. HOLD"
        await self._run(
            agent, "api-own", tasks["api-own"], parentTaskId=parents["tab-o"], parentTabId="tab-o",
        )
        await agent.event("prompt", tabId="api-own", early=None)
        # No run under the guest's task takes that tab or the other guest's, and none under
        # the owner's task a guest's.
        program = await self.open_client()
        refused = {}
        for tab, above in (("api-own", "tab-g"), ("tab-s", "tab-g"), ("tab-s", "tab-o")):
            await self._run(program, tab, f"Bag what {above} left.", parentTaskId=parents[above])
            told = await heard_so_far(program)
            refused[tab, above] = [event["text"] for event in told if event["type"] == "error"]
        self.assertEqual(refused, dict.fromkeys(refused, [access.NO_ACCESS]))
        await self._tasks_ended()
        self.assertEqual(sorted(task_users()), sorted(tasks.values()))
        # What the owner's sub-task sent after that is the owner's still, and no guest's.
        own = await heard_so_far(owner)
        self.assertEqual(tabs_told(own), {"tab-o", "api-own"})
        self.assertIn(("result", "api-own"), [(event["type"], event.get("tabId")) for event in own])
        self.assertEqual(tabs_told(await heard_so_far(guest)), {"tab-g"})
        self.assertNotIn("Bag what", json.dumps(await heard_so_far(second)))

    @needs_sandbox
    async def test_a_program_takes_none_of_the_owners_room(self) -> None:
        """The tab of a program that acts for the owner is the owner's, whatever room is left.

        It was noted as a page's is.  So a page of the owner had room for a tab less for
        every tab a program showed or came back to, and once the owner's pages showed as
        many tabs as the daemon keeps for a user, the tab of an agent's dispatch was
        nobody's, from its start or from when it lost its connection: a run under a guest's
        task that named it took it.
        """
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        parents = {}
        for page, tab in ((owner, "tab-o"), (guest, "tab-g")):
            await self._run(page, tab, f"Rake the leaves of {tab}. HOLD")
            parents[tab] = (await page.event("prompt", tabId=tab, early=None))["taskId"]
        # A program shows a tab, loses its connection and comes back to the tab.  The owner's
        # page names as many tabs as the daemon keeps for a user all the same.
        agent = await self.open_client()
        await agent.send("stop", tabId="api-view")
        await heard_so_far(agent)
        await self.program_left(agent)
        agent = await self.open_client()
        await agent.send("stop", tabId="api-view")
        await heard_so_far(agent)
        for number in range(_MAX_NOTED):
            await owner.send("stop", tabId=f"view-{number}")
        told = await heard_so_far(owner)
        self.assertEqual([event for event in told if event["type"] == "error"], [])
        # The owner has no room left.  The tab of an agent's dispatch is the owner's all the
        # same, and stays it when the dispatch loses its connection: no run under the guest's
        # task takes it, with what the dispatch still sends there.
        await self._run(
            agent, "api-own", "Sort the nails. HOLD",
            parentTaskId=parents["tab-o"], parentTabId="tab-o",
        )
        await agent.event("prompt", tabId="api-own", early=None)
        await self.program_left(agent)
        program = await self.open_client()
        await self._run(program, "api-own", "Bag the leaves.", parentTaskId=parents["tab-g"])
        told = await heard_so_far(program)
        refused = [event["text"] for event in told if event["type"] == "error"]
        self.assertEqual(refused, [access.NO_ACCESS])
        await self._tasks_ended()
        own = await heard_so_far(owner)
        self.assertIn(("result", "api-own"), [(event["type"], event.get("tabId")) for event in own])
        self.assertEqual(tabs_told(await heard_so_far(guest)), {"tab-g"})

    @needs_sandbox
    async def test_the_tabs_of_both_users_survive_a_restart(self) -> None:
        """After a restart each user's page gets its own tabs back, and its own transcript."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        for page, tab, task in ((owner, "tab-o", "Paint the fence."), (guest, "tab-g", "Sweep.")):
            await self._run(page, tab, task)
            await page.event("status", running=False, tabId=tab)
        before = self.stored_tabs()
        self.assertEqual([row[:2] for row in before], [("tab-o", ""), ("tab-g", GUEST)])
        await self.restart()
        self.assertEqual(self.stored_tabs(), before)
        for credential, tab in ((PASSWORD, "tab-o"), (guest.credential, "tab-g")):
            page = await self.open_page(credential, "203.0.113.60")
            await page.send("ready", tabId=tab, restoredTabs=[])
            sent = await heard(page, "task_events", tabId=tab) + await heard_so_far(page)
            self.assertEqual((tabs_told(sent), last_tabs(sent)), ({tab}, [tab]))

        # A file with two tabs of a user on one chat loads with the first: one for each user.
        chat = before[0][2]
        tabs = (("o1", ""), ("g1", GUEST), ("o2", ""), ("g2", GUEST))
        await self.restart([{"tabId": tab, "user": user, "chatId": chat} for tab, user in tabs])
        for credential, tab in ((PASSWORD, "o1"), (guest.credential, "g1")):
            page = await self.open_page(credential, "203.0.113.62")
            self.assertEqual(await self.ready(page), [tab])

    async def test_a_registry_file_without_users_is_the_owners(self) -> None:
        """A ``tabs.json`` of before there were guests loads as the owner's, and stays as it was."""
        row = {
            "tabId": "tab-old", "chatId": "", "title": "Fence", "workDir": "",
            "scopeWorkDir": "", "taskId": "",
        }
        await self.restart([row])
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        await owner.send("openTab", tabId="tab-o", title="Gate", ack="o1")
        self.assertEqual(
            last_tabs(await heard(owner, "tabs_state", acks=["o1"])), ["tab-old", "tab-o"],
        )
        self.assertEqual(last_tabs(await heard(guest, "tabs_state", acks=["o1"])), [])
        # A machine with no guest's tab writes the file as it always did: no user in a row.
        self.assertEqual(
            json.loads(self.registry_file.read_text())["tabs"],
            [row, {**row, "tabId": "tab-o", "title": "Gate"}],
        )

    @needs_sandbox
    async def test_a_removed_guest_loses_their_tabs(self) -> None:
        """Taken off the allowed users, a guest has no tab left; a task of theirs runs on."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        await guest.send("openTab", tabId="tab-idle", ack="g1")
        await guest.event("tabs_state", acks=["g1"])
        await self._run(guest, "tab-g", "Sweep the yard. HOLD")
        await asyncio.to_thread(self.model.holding.wait, 60)
        await owner.send("openTab", tabId="tab-o", ack="o1")
        await owner.send("setAllowedUsers", emails=[])
        await guest.shut_out()
        async with asyncio.timeout(EVENT_SECONDS):
            while [row[0] for row in self.stored_tabs()] != ["tab-o"]:
                await asyncio.sleep(0.05)
        self.assertFalse(no_task_runs())
        await self._tasks_ended()
        self.assertEqual(len(stored_events("Sweep the yard. HOLD", "result")), 1)
        # Allowed again, the guest starts with no tab.
        guest = await self.guest_page(owner)
        self.assertEqual(await self.ready(guest), [])

    async def test_the_tabs_of_a_user_removed_while_the_daemon_was_down_are_closed(self) -> None:
        """A daemon that starts with tabs of a user who may no longer sign in closes them.

        Not the tab that another daemon, which has this machine registered, keeps here for a
        guest of its own: that guest is no user of this machine, and no page here shows the tab.
        """
        elsewhere = f"peer {GUEST}"
        rows = [
            {"tabId": "tab-o"}, {"tabId": "tab-far", "user": elsewhere},
            {"tabId": "tab-gone", "user": "gone@example.org"},
        ]
        await self.restart(rows)
        owner = await self.open_page(PASSWORD)
        await owner.send("openTab", tabId="tab-o2", ack="o1")
        self.assertEqual(
            last_tabs(await heard(owner, "tabs_state", acks=["o1"])), ["tab-o", "tab-o2"],
        )
        self.assertEqual(
            [row[:2] for row in self.stored_tabs()],
            [("tab-o", ""), ("tab-far", elsewhere), ("tab-o2", "")],
        )

    async def test_settings_that_cannot_be_read_take_nobody_off(self) -> None:
        """A damaged ``config.json`` closes no tab; a whole one without the guest closes theirs."""
        here = await self.open_local_page()
        guest = await self.guest_page(here)
        await guest.send("openTab", tabId="tab-g", ack="g1")
        await guest.event("tabs_state", acks=["g1"])
        # With the one page left on the machine itself, no connection ends at an edit below:
        # that page is told of the edit by the watch of the settings, which closes tabs first.
        await self.guest_left(guest, here)
        settings = self.home / "config.json"
        whole = settings.read_text()
        # Cut short, the file names nobody (the tunnel server of the owner's account is in it
        # too): nobody gets in from elsewhere, and nothing says who was let in.
        settings.write_text(whole[: len(whole) // 2])
        await here.users()
        self.assertEqual(self.stored_tabs(), [("tab-g", GUEST, "")])
        # Whole again, the guest gets in with the session they had, to the tab they had.
        settings.write_text(whole)
        guest = await self.open_page(guest.credential, "203.0.113.51")
        self.assertEqual(await self.ready(guest), ["tab-g"])
        await self.guest_left(guest, here)
        # The list edited by hand, without the guest: their tab is closed.
        save_config({"allowed_users": []})
        await here.users((OWNER, True))
        self.assertEqual(self.stored_tabs(), [])

    async def test_each_user_may_have_as_many_tabs_as_one_user_may(self) -> None:
        """A user at the limit opens no further tab; another user does."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        full = [{"tabId": f"g{n}", "user": GUEST} for n in range(_MAX_TABS + 3)]
        await self.restart([{"tabId": "tab-o"}, *full])
        self.assertEqual(len(self.stored_tabs()), _MAX_TABS + 4)
        owner = await self.open_page(PASSWORD)
        guest = await self.open_page(guest.credential, "203.0.113.50")
        await guest.send("openTab", tabId="one-more", ack="g1")
        self.assertEqual((await guest.event("openTabRejected"))["tabId"], "one-more")
        # A task the guest starts in a tab the registry cannot take still reaches the guest.
        await self._run(guest, "one-more", "Sweep.")
        await guest.event("status", running=False, tabId="one-more")
        await owner.send("openTab", tabId="tab-o2", ack="o1")
        sent = await heard(owner, "tabs_state", acks=["o1"])
        self.assertEqual(tabs_told(sent), {"tab-o", "tab-o2"})
        self.assertEqual(last_tabs(sent), ["tab-o", "tab-o2"])
        # The file kept no more of the guest's rows than a user may have.
        self.assertEqual(await self.ready(guest), [f"g{n}" for n in range(_MAX_TABS)])

    async def test_what_a_page_shows_seeds_the_tabs_of_its_user_once(self) -> None:
        """With no registry file, the first page of each user brings that user's tabs back."""
        owner = await self.open_page(PASSWORD)
        await self._run(owner, "tab-o", "Paint the fence.")
        await owner.event("status", running=False, tabId="tab-o")
        chat = self.stored_tabs()[0][2]
        # The guest may read the chat, which the history holds: the share outlives the daemon.
        await owner.send("setAllowedUsers", emails=[GUEST])
        await owner.event("tunnelStatus", allowedUsers=[GUEST])
        await self._share(owner, "chat", chat, GUEST, "read")
        # The daemon starts again, its registry file lost.
        await self._tasks_ended()
        await self.server.stop_async()
        self.registry_file.unlink()
        await self.start_daemon()
        owner = await self.open_page(PASSWORD)
        device = await self.open_page(PASSWORD, "203.0.113.63")
        guest = await self.guest_page(owner)

        self.assertEqual(await self.ready(guest, ("g1", chat)), ["g1"])
        theirs = await heard(guest, "task_events", tabId="g1")
        # The guest's tabs made the registry nobody else's: the owner's page seeds the owner's.
        self.assertEqual(await self.ready(owner, ("o1", chat)), ["o1"])
        # The chat of a tab so brought back is replayed to every page of the tab's user alone.
        for page in (owner, device):
            self.assertEqual(tabs_told(await heard(page, "task_events", tabId="o1")), {"o1"})
        self.assertEqual(tabs_told(theirs + await heard_so_far(guest)), {"g1"})
        self.assertEqual(self.stored_tabs(), [("g1", GUEST, chat), ("o1", "", chat)])

        # The tabs of a user who had one are the daemon's to say.  What another page of the
        # user shows is not added ...
        self.assertEqual(await self.ready(guest, ("g2", "")), ["g1"])
        # ... and the tabs a user closed do not come back, the owner's or the guest's.
        for page, tab in ((owner, "o1"), (guest, "g1")):
            await page.send("closeTab", tabId=tab, ack=f"closed-{tab}")
            await page.event("tabs_state", acks=[f"closed-{tab}"])
        for page, tab in ((owner, "o1"), (guest, "g1")):
            self.assertEqual(await self.ready(page, (tab, chat)), [])
        self.assertEqual(self.stored_tabs(), [])

    @needs_sandbox
    async def test_a_closed_tab_stays_its_guests_for_so_many_tabs(self) -> None:
        """A task goes on in a tab its guest closed: its events are the guest's, up to a limit.

        The daemon keeps the guest of :data:`_MAX_NOTED` tabs it lists no more; past that the
        oldest of them is nobody's, which is the owner's.
        """
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        for tab in ("tab-a", "tab-b"):
            await self._run(guest, tab, f"Sweep the yard for {tab}. HOLD")
            await guest.event("status", running=True, tabId=tab)
            await asyncio.to_thread(self.model.holding.wait, 60)
            await guest.send("closeTab", tabId=tab, ack=f"closed-{tab}")
            await guest.event("tabs_state", acks=[f"closed-{tab}"])
        # The Stop of a tab the daemon does not list: one more tab it keeps the guest of.
        for n in range(_MAX_NOTED - 1):
            await guest.send("stop", tabId=f"gone-{n}")
        await heard_so_far(guest)
        await heard_so_far(owner)
        self.model.released.set()
        await self._tasks_ended()
        self.assertEqual(tabs_told(await heard_so_far(owner)), {"tab-a"})
        self.assertEqual(tabs_told(await heard_so_far(guest)) & {"tab-a", "tab-b"}, {"tab-b"})

    async def turned_down(self, page: Page, kind: str, tab: str) -> str:
        """Have *page* send the command *kind* for the tab *tab*; return what it is refused with."""
        await page.send(kind, tabId=tab)
        return str((await page.event("error", tabId=tab))["text"])

    async def test_the_tabs_a_page_named_make_room_once_it_left(self) -> None:
        """Pages come and go: the tabs they named that the daemon lists nowhere make room.

        A page names the tab it starts with before the daemon lists it, and most are never
        listed.  Each used to stay an open one of its user's until the daemon started again,
        whether or not its page was still there, and a user with :data:`_MAX_NOTED` of them
        was refused the next tab they named: the owner as much as a guest.
        """
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        visits, each = 4, _MAX_NOTED // 4
        for visit in range(visits):
            await guest.users((OWNER, True), (GUEST, True))
            for number in range(each):
                await owner.send("stop", tabId=f"view-{visit}-{number}")
            await heard_so_far(owner)
            # The page leaves.  The daemon is done with it once its user is online no more.
            await owner.socket.close()
            await guest.users((OWNER, False), (GUEST, True))
            owner = await self.open_page(PASSWORD)
        first, second, third, last = "view-0-0", "view-0-1", "view-0-2", f"view-3-{each - 1}"
        # The tabs of the pages that left are still the owner's: no guest names one ...
        for tab in (first, second, third, last):
            self.assertEqual(await self.turned_down(guest, "closeTab", tab), access.NO_ACCESS)
        # ... and one that the owner's next page names again is as open as it ever was.
        await owner.send("stop", tabId=second)
        # The owner, who named as many tabs as the daemon keeps for a user, has room for two
        # more: the oldest tabs of the pages that left make it.
        await owner.send("stop", tabId="one-more")
        await owner.send("openTab", tabId="and-another", ack="o1")
        self.assertEqual(
            last_tabs(await heard(owner, "tabs_state", acks=["o1"])), ["and-another"],
        )
        # What made room is nobody's, and so the guest's who names it now.  The tab the owner
        # named again made none, old as it is, nor did the newest.
        for tab in (first, third):
            await guest.send("openTab", tabId=tab, ack=f"g-{tab}")
            listed = last_tabs(await heard(guest, "tabs_state", acks=[f"g-{tab}"]))
        self.assertEqual(listed, [first, third])
        for tab in (second, last):
            self.assertEqual(await self.turned_down(guest, "closeTab", tab), access.NO_ACCESS)
        # Another daemon's link names tabs too, those of that daemon's pages that ask
        # something of this machine, and shows none: it is sent no copy of a task's events.
        # It stays for as long as both daemons run, and what it named makes room all the same.
        link = await self.open_page(PASSWORD, link=True)
        for number in range(_MAX_NOTED):
            await link.send("stop", tabId=f"asked-{number}")
        self.assertEqual([e for e in await heard_so_far(link) if e["type"] == "error"], [])
        await owner.send("openTab", tabId="yet-another", ack="o2")
        self.assertEqual(
            last_tabs(await heard(owner, "tabs_state", acks=["o2"])),
            ["and-another", "yet-another"],
        )
        # What the link named is the owner's while the owner has room for it: the newest is.
        newest = f"asked-{_MAX_NOTED - 1}"
        self.assertEqual(await self.turned_down(guest, "closeTab", newest), access.NO_ACCESS)

    async def test_a_page_that_leaves_while_no_thread_can_start_leaves_no_tab_open(self) -> None:
        """A guest's page ends while the machine can start no thread: its tab is closed anyway.

        The end of a guest's connection hands the guest's store back on a worker thread.  It
        did so before anything else, and a worker that could not start ended the teardown
        there: the tab the page had named stayed open, and its user online, until the daemon
        started again.
        """
        if not thread_start_can_be_starved():
            pytest.skip("RLIMIT_NPROC cannot starve Thread.start on this host")
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        await guest.send("stop", tabId="view")
        await heard_so_far(guest)
        loop, released = asyncio.get_running_loop(), threading.Event()
        self.addCleanup(released.set)
        with nproc_limit_lowered_to_one():
            # Every worker the daemon has waits here, until one more is needed and cannot start.
            try:
                for _ in range(64):
                    loop.run_in_executor(None, released.wait)
                pytest.skip("the daemon has every worker it may have: none is left to start")
            except RuntimeError:
                pass
            await guest.socket.close()
            # The daemon is done with the page once it counts no page of the guest's.  Its own
            # count is asked, not a page: a roster that a page is sent may be an older one.
            async with asyncio.timeout(EVENT_SECONDS):
                while self.server._users.connections(GUEST):
                    await asyncio.sleep(0.02)
        released.set()
        # The guest comes back and names as many tabs as the daemon keeps for a user, and one
        # more: the tab of the page that left makes room for it.
        again = await self.open_page(guest.credential)
        for number in range(_MAX_NOTED - 1):
            await again.send("stop", tabId=f"more-{number}")
        await again.send("openTab", tabId="one-more", ack="g1")
        self.assertEqual(last_tabs(await heard(again, "tabs_state", acks=["g1"])), ["one-more"])

    async def test_a_chat_of_a_machine_is_opened_by_the_owner_alone(self) -> None:
        """A chat of a registered machine: the owner's tabs on it, and a guest who names it."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        remote = await self.box(owner)
        # Whose tab a tab is, is not a page's to say: the owner's stays the owner's on the machine.
        await self.run_on_box(owner, "tab-o", "Shear the sheep.", tabUser=GUEST)
        await owner.event("status", running=False, tabId="tab-o")
        ((tab, user, chat),) = registry_rows(remote.home / "tabs.json")
        self.assertEqual((tab, user), ("tab-o", ""))

        # A registered machine is the owner's to use.  A guest who names it, to open its chat
        # or to start a task there, is refused, and has no tab on the machine.
        await guest.send("openTab", tabId="tab-g", ack="g1")
        await guest.event("tabs_state", acks=["g1"])
        await guest.send(
            "resumeSession", tabId="tab-g", machine="box", chatId=chat, title="Shear the sheep.",
        )
        refusal = {"type": "error", "text": OWNER_ONLY, "tabId": "tab-g"}
        self.assertEqual(unstamped([await guest.event("error")]), [refusal])
        await self.run_on_box(guest, "tab-g", "The goats too.")
        self.assertEqual(
            unstamped([await guest.event("error")]), [{**refusal, "code": "prompt_refused"}],
        )
        self.assertEqual(self.stored_tabs(), [("tab-o", "", ""), ("tab-g", GUEST, "")])
        self.assertEqual(registry_rows(remote.home / "tabs.json"), [("tab-o", "", chat)])

        # One tab per chat for each user: the owner's other tab on the chat replaces the owner's.
        await owner.send("resumeSession", tabId="tab-o2", machine="box", chatId=chat)
        moved = await heard(owner, "task_events", tabId="tab-o2")
        self.assertEqual(last_tabs(moved), ["tab-o2"])
        self.assertEqual(self.stored_tabs(), [("tab-g", GUEST, ""), ("tab-o2", "", "")])
        self.assertEqual(registry_rows(remote.home / "tabs.json"), [("tab-o2", "", chat)])
        # The guest's pages were sent nothing of the machine's chat.
        sent = await heard_so_far(guest)
        self.assertEqual(tabs_told(sent), {"tab-g"})
        self.assertNotIn("sheep", json.dumps(sent))

    async def told_on_connecting(self, credential: str) -> list[dict[str, Any]]:
        """Return what a page that gets in with *credential* and shows no tab is sent at first."""
        page = await self.open_page(credential, "203.0.113.61")
        await page.send("ready", tabId="", restoredTabs=[])
        return await heard(page, "tabMachines") + await heard_so_far(page)

    async def test_the_machine_of_a_tab_is_told_to_its_user(self) -> None:
        """A tab on a registered machine: its binding, task and sub-agent are its user's alone.

        That user is the owner: a registered machine is the owner's to use.
        """
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        await self.box(owner)
        await self.run_on_box(owner, "tab-box", "Have a sub-agent shear the sheep. DELEGATE")
        # The sub-agent of the machine's task: its tab hangs under the owner's.
        theirs = await heard(owner, "new_tab", parent_tab_id="tab-box")
        self.assertIn(machine_of("tab-box", "box"), unstamped(theirs))
        task = theirs[-1]["task_id"]
        sub = f"tab-box__sub_{task}"
        await asyncio.to_thread(self.model.holding.wait, 60)
        # A page that connects is told the machines of its user's tabs and the sub-agents there.
        told = await self.told_on_connecting(PASSWORD)
        self.assertEqual(machines_told(told), {"tab-box": "box"})
        self.assertIn("new_tab", [event["type"] for event in told])
        self.assertEqual(tabs_told(told), {"tab-box"})
        self.assertEqual(tabs_told(await self.told_on_connecting(guest.credential)), set())
        # One that connects showing the tab is replayed it, with the sub-agent that runs under
        # it: the sub-agent's tab is on the machine too, which the owner's pages are told.
        device = await self.open_page(PASSWORD, "203.0.113.64")
        await device.send("ready", tabId="tab-box", restoredTabs=[])
        self.assertEqual(tabs_told(await heard(device, "openSubagentTab", tab_id=sub)), {"tab-box"})
        theirs += await heard(owner, "tabMachine", tabId=sub)
        self.assertEqual(unstamped(theirs[-1:]), [machine_of(sub, "box")])
        # The owner's page opens the sub-agent's tab, as a page does when it is told of one.
        await owner.send("resumeSession", tabId=sub, taskId=task, lazy=True)
        opened = await heard(owner, "task_events", tabId=sub)
        self.assertIn(machine_of(sub, "box"), unstamped(opened))

        # The sub-agent ends, and its tab with it; then the task.
        self.model.released.set()
        ended = await heard(owner, "status", running=False, tabId="tab-box")
        self.assertIn(machine_of(sub, ""), unstamped(ended))
        self.assertEqual(tabs_told(theirs + opened + ended), {"tab-box"})
        self.assertEqual(tabs_told(await heard_so_far(guest)), set())
        # The sub-agent ended, and then the tab was closed: a page that was away is told the end
        # of the sub-agent's tab when the tab is its user's, by the stream and after it.
        for closed in (False, True):
            if closed:
                await owner.send("closeTab", tabId="tab-box", ack="o1")
                await owner.event("tabs_state", acks=["o1"])
            told = await self.told_on_connecting(PASSWORD)
            self.assertEqual(machines_told(told), {} if closed else {"tab-box": "box"})
            self.assertIn("subagentDone", [event["type"] for event in told])
            self.assertEqual(tabs_told(told), {"tab-box"})
            self.assertEqual(tabs_told(await self.told_on_connecting(guest.credential)), set())

        # A tab closed while a sub-agent runs under it: the sub-agent's tab ends, for the owner.
        self.model.holding.clear()
        self.model.released.clear()
        await self.run_on_box(owner, "tab-pen", "Have a sub-agent shear the goats. DELEGATE")
        penned = await heard(owner, "new_tab", parent_tab_id="tab-pen")
        await asyncio.to_thread(self.model.holding.wait, 60)
        await owner.send("closeTab", tabId="tab-pen", ack="o2")
        left = await heard(owner, "subagentDone")
        self.assertEqual(left[-1]["tab_id"], f"tab-pen__sub_{penned[-1]['task_id']}")
        self.assertEqual(tabs_told(penned + left + await heard_so_far(owner)), {"tab-pen"})
        self.assertEqual(tabs_told(await heard_so_far(guest)), set())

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
is sent, or on the registry file.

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
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import persistence
from kiss.core.user_config import save_config
from kiss.server.tab_registry import _MAX_NOTED, _MAX_TABS
from kiss.tests.remote_daemon import RemoteDaemon, start_remote_daemon
from kiss.tests.server.parallel_agent_harness import STANDIN_MODEL
from kiss.tests.server.test_task_user_attribution import (
    TaskUsersCase,
    no_task_runs,
    stored_events,
)
from kiss.tests.server.test_visitor_login import PASSWORD
from kiss.tests.server.users_harness import EVENT_SECONDS, GUEST, OWNER, Page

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
        # A tab id is one tab, its maker's: the owner's open of the guest's tab changes nothing.
        await owner.send("openTab", tabId="tab-g", title="Fence", ack="o2")
        self.assertEqual(tabs_told(await heard_so_far(owner)), set())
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

    async def test_two_users_have_a_tab_each_on_one_chat(self) -> None:
        """A chat two users have open: neither closes the other's tab, both see what runs there."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        await self._run(owner, "tab-o", "Paint the fence. HOLD")
        await asyncio.to_thread(self.model.holding.wait, 60)
        chat = self.stored_tabs()[0][2]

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

    async def test_two_users_have_a_tab_each_on_a_chat_of_a_machine(self) -> None:
        """A chat of a registered machine: neither user closes the other's tab, both see it run."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        remote = await self.box(owner)
        elsewhere = f"peer {GUEST}"  # the guest's tabs, in the registry of the machine
        # Whose tab a tab is, is not a page's to say: the owner's stays the owner's on the machine.
        await self.run_on_box(owner, "tab-o", "Shear the sheep.", tabUser=GUEST)
        await owner.event("status", running=False, tabId="tab-o")
        ((tab, user, chat),) = registry_rows(remote.home / "tabs.json")
        self.assertEqual((tab, user), ("tab-o", ""))

        # The guest opens the machine's chat: a tab of their own, here and on the machine.
        await guest.send(
            "resumeSession", tabId="tab-g", machine="box", chatId=chat, title="Shear the sheep.",
        )
        opened = await heard(guest, "task_events", tabId="tab-g")
        self.assertEqual(tabs_told(opened), {"tab-g"})
        self.assertEqual(self.stored_tabs(), [("tab-o", "", ""), ("tab-g", GUEST, "")])
        self.assertEqual(
            registry_rows(remote.home / "tabs.json"),
            [("tab-o", "", chat), ("tab-g", elsewhere, chat)],
        )

        # A task either of them starts there shows in the other's tab, under its own text.
        for sender, tab, viewer, viewing, task in (
            (guest, "tab-g", owner, "tab-o", "The goats too."),
            (owner, "tab-o", guest, "tab-g", "And the hens."),
        ):
            await self.run_on_box(sender, tab, task)
            shown = await heard(viewer, "status", running=False, tabId=viewing)
            self.assertEqual(tabs_told(shown), {viewing})
            self.assertEqual(headings(shown)[:2], [("setTaskText", task), ("clear", None)])
            self.assertIn("result", [event["type"] for event in shown])
            self.assertEqual(
                tabs_told(await heard(sender, "status", running=False, tabId=tab)), {tab},
            )

        # One tab per chat for each user: the guest's other tab on the chat replaces the guest's.
        await guest.send("resumeSession", tabId="tab-g2", machine="box", chatId=chat)
        moved = await heard(guest, "task_events", tabId="tab-g2")
        self.assertEqual(last_tabs(moved), ["tab-g2"])
        self.assertEqual(self.stored_tabs(), [("tab-o", "", ""), ("tab-g2", GUEST, "")])
        self.assertEqual(
            registry_rows(remote.home / "tabs.json"),
            [("tab-o", "", chat), ("tab-g2", elsewhere, chat)],
        )
        self.assertEqual(tabs_told(await heard_so_far(owner)), {"tab-o"})

    async def told_on_connecting(self, credential: str) -> list[dict[str, Any]]:
        """Return what a page that gets in with *credential* and shows no tab is sent at first."""
        page = await self.open_page(credential, "203.0.113.61")
        await page.send("ready", tabId="", restoredTabs=[])
        return await heard(page, "tabMachines") + await heard_so_far(page)

    async def test_the_machine_of_a_tab_is_told_to_its_user(self) -> None:
        """A tab on a registered machine: its binding, task and sub-agent are its user's alone."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        await self.box(owner)
        await self.run_on_box(guest, "tab-box", "Have a sub-agent shear the sheep. DELEGATE")
        # The sub-agent of the machine's task: its tab hangs under the guest's.
        theirs = await heard(guest, "new_tab", parent_tab_id="tab-box")
        self.assertIn(machine_of("tab-box", "box"), unstamped(theirs))
        task = theirs[-1]["task_id"]
        sub = f"tab-box__sub_{task}"
        await asyncio.to_thread(self.model.holding.wait, 60)
        # A page that connects is told the machines of its user's tabs and the sub-agents there.
        told = await self.told_on_connecting(guest.credential)
        self.assertEqual(machines_told(told), {"tab-box": "box"})
        self.assertIn("new_tab", [event["type"] for event in told])
        self.assertEqual(tabs_told(told), {"tab-box"})
        self.assertEqual(tabs_told(await self.told_on_connecting(PASSWORD)), set())
        # One that connects showing the tab is replayed it, with the sub-agent that runs under
        # it: the sub-agent's tab is on the machine too, which the guest's pages are told.
        device = await self.open_page(guest.credential, "203.0.113.64")
        await device.send("ready", tabId="tab-box", restoredTabs=[])
        self.assertEqual(tabs_told(await heard(device, "openSubagentTab", tab_id=sub)), {"tab-box"})
        theirs += await heard(guest, "tabMachine", tabId=sub)
        self.assertEqual(unstamped(theirs[-1:]), [machine_of(sub, "box")])
        # The guest's page opens the sub-agent's tab, as a page does when it is told of one.
        await guest.send("resumeSession", tabId=sub, taskId=task, lazy=True)
        opened = await heard(guest, "task_events", tabId=sub)
        self.assertIn(machine_of(sub, "box"), unstamped(opened))

        # The sub-agent ends, and its tab with it; then the task.
        self.model.released.set()
        ended = await heard(guest, "status", running=False, tabId="tab-box")
        self.assertIn(machine_of(sub, ""), unstamped(ended))
        self.assertEqual(tabs_told(theirs + opened + ended), {"tab-box"})
        self.assertEqual(tabs_told(await heard_so_far(owner)), set())
        # The sub-agent ended, and then the tab was closed: a page that was away is told the end
        # of the sub-agent's tab when the tab is its user's, by the stream and after it.
        for closed in (False, True):
            if closed:
                await guest.send("closeTab", tabId="tab-box", ack="g1")
                await guest.event("tabs_state", acks=["g1"])
            told = await self.told_on_connecting(guest.credential)
            self.assertEqual(machines_told(told), {} if closed else {"tab-box": "box"})
            self.assertIn("subagentDone", [event["type"] for event in told])
            self.assertEqual(tabs_told(told), {"tab-box"})
            self.assertEqual(tabs_told(await self.told_on_connecting(PASSWORD)), set())

        # A tab closed while a sub-agent runs under it: the sub-agent's tab ends, for the guest.
        self.model.holding.clear()
        self.model.released.clear()
        await self.run_on_box(guest, "tab-pen", "Have a sub-agent shear the goats. DELEGATE")
        penned = await heard(guest, "new_tab", parent_tab_id="tab-pen")
        await asyncio.to_thread(self.model.holding.wait, 60)
        await guest.send("closeTab", tabId="tab-pen", ack="g2")
        left = await heard(guest, "subagentDone")
        self.assertEqual(left[-1]["tab_id"], f"tab-pen__sub_{penned[-1]['task_id']}")
        self.assertEqual(tabs_told(penned + left + await heard_so_far(guest)), {"tab-pen"})
        self.assertEqual(tabs_told(await heard_so_far(owner)), set())

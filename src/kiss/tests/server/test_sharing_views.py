# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: what the daemon lists, replays and streams to each of its users.

Three people use the daemon of ``users_harness``: its owner and the guests
Ann and Bob.  Its tasks run for real on the stand-in model of
``test_task_user_attribution``, and every assertion is on what a page was
sent over its websocket: the ``history`` it is listed, the ``task_events``
and ``status`` frames of its tabs, and the events of a task while it runs.

Not reached here, checks of the daemon that no command gets to, most of
them a second line behind one that refuses first:

- ``_defer_replay`` closing or unpinning a tab, and ``_replay_session``
  answering the recovery of a run that is not its tab's user's to read
  with nothing: ``_cmd_resume_session`` refuses such a resume before it
  calls either, the resumes the daemon builds at ``ready`` included.
- ``_take_continued_task`` dropping a task its sender may not read:
  ``_run_refusal`` refuses the ``run`` that names one.
- ``_ask_user_question`` queueing an answer that somebody else than the
  task's user gave (``_queue_message``): ``_cmd_user_answer`` refuses it,
  which the test of what an agent is given shows.
- ``_work_dir_options`` listing nothing for a guest without an address:
  a guest's connection always has one.
- ``_unpin`` for a pin the tab registry does not hold, and for one it
  alone holds (a tab restored from ``tabs.json`` after a restart).
- ``revoke()`` for everybody: no caller passes no address.
- ``WebPrinter._send_global`` keeping a ``projects`` event that names no
  user from the daemon-link peers: its one sender names a user
  (``broadcast_to_user``).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from kiss.agents.sorcar import persistence, sea_commands
from kiss.server import access, user_store
from kiss.server.json_printer import JsonPrinter, named_tab
from kiss.server.web_server import _SHARE_TASKS_MAX_REPLY_BYTES
from kiss.tests.server.test_sharing_commands import finished_task
from kiss.tests.server.test_task_user_attribution import QUESTIONS, SUBTASK, TaskUsersCase
from kiss.tests.server.test_user_tabs import headings, heard, heard_so_far, tabs_told
from kiss.tests.server.test_visitor_login import PASSWORD
from kiss.tests.server.users_harness import OWNER, Page, needs_sandbox

ANN, BOB = "ann@example.org", "bob@example.org"

# The types of the events that show what a task does.
TASK_EVENTS = {"prompt", "llm_call", "tool_call", "tool_result", "result", "task_events"}


def marks(rows: list[dict[str, Any]]) -> dict[str, tuple[str, str, str, int]]:
    """Return the ``(owner, access, shared_by, shared_with)`` of each row of a list, by title."""
    return {
        row["title"]: (row["owner"], row["access"], row["shared_by"], row["shared_with"])
        for row in rows
    }


def shown(frame: dict[str, Any]) -> tuple[str, str, str]:
    """Return the task a ``task_events`` *frame* replays and the marks it carries."""
    return frame["task_id"], frame["access"], frame["sharedBy"]


def status_marks(events: list[dict[str, Any]], tab: str) -> set[tuple[str, str]]:
    """Return the ``(access, sharedBy)`` of the ``status`` frames of *tab* among *events*."""
    return {
        (event["access"], event["sharedBy"]) for event in events
        if event["type"] == "status" and event["tabId"] == tab
    }


def read_in(events: list[dict[str, Any]], *texts: str) -> list[str]:
    """Return those of *texts* that a page could read in *events*."""
    told = json.dumps(events)
    return [text for text in texts if text in told]


def outgrow_an_export(task: str) -> None:
    """Record for the task *task* more than the export of a chat carries, in events of 1 MiB."""
    step = {"type": "tool_call", "name": "Bash", "command": "x" * (1 << 20)}
    for _ in range(_SHARE_TASKS_MAX_REPLY_BYTES // (1 << 20) + 1):
        persistence._append_chat_event(dict(step), task_id=task)


class TestSharingViews(TaskUsersCase):
    """The lists, the replays and the live events of the owner and of two guests."""

    async def people(self) -> tuple[Page, Page, Page]:
        """Open a page of the owner, let Ann and Bob sign in, and open a page of each."""
        owner = await self.open_page(PASSWORD)
        await owner.send("setAllowedUsers", emails=[ANN, BOB])
        await owner.event("tunnelStatus", allowedUsers=[ANN, BOB])
        pages = [owner]
        for number, guest in enumerate((ANN, BOB)):
            answer = await self.sign_in_as(guest)
            self.assertEqual(answer["status"], "ok", answer)
            pages.append(await self.open_page(answer["password"], f"203.0.113.{50 + number}"))
        return pages[0], pages[1], pages[2]

    async def ran(self, page: Page, tab: str, prompt: str, **fields: Any) -> dict[str, str]:
        """Run the task *prompt* in *tab* of *page* to its end; return its ``chat`` and ``task``."""
        await self._run(page, tab, prompt, **fields)
        task = (await page.event("prompt", tabId=tab, early=None))["taskId"]
        chat = (await page.event("task_done", tabId=tab))["chatId"]
        await page.event("status", running=False, tabId=tab)
        return {"chat": chat, "task": task}

    async def project(self, page: Page, name: str) -> str:
        """Have *page* make the project *name*; return its id."""
        await page.send("saveProject", project={"name": name})
        return str((await page.event("projectSaved"))["id"])

    async def share(self, page: Page, kind: str, shared: str, grantee: str, mode: str) -> None:
        """Have *page* share its task, chat or project *shared* with *grantee*; ``""`` ends it."""
        await page.send("setShare", kind=kind, id=shared, grantee=grantee, mode=mode)
        self.assertNotIn("error", await page.event("shares", kind=kind, id=shared))

    async def listed(self, page: Page, **asked: Any) -> dict[str, Any]:
        """Return the ``history`` that *page* is sent when it asks for it with *asked*."""
        await page.send("getHistory", **asked)
        return await page.event("history")

    async def titles(self, page: Page, **asked: Any) -> list[str]:
        """Return the titles of the rows *page* is listed when it asks with *asked*, sorted."""
        return sorted(row["title"] for row in (await self.listed(page, **asked))["sessions"])

    async def opened(self, page: Page, tab: str, chat: str) -> list[dict[str, Any]]:
        """Have *page* open the chat *chat* in its tab *tab*.

        Returns:
            What the page is sent up to the replay of the chat, which is the last of it.
        """
        await page.send("resumeSession", tabId=tab, chatId=chat)
        return await heard(page, "task_events", tabId=tab)

    async def answer(self, page: Page, tab: str, asked: dict[str, Any], text: str) -> None:
        """Have *page* answer the question *asked* (an ``askUser`` event) in its tab with *text*."""
        await page.send("userAnswer", tabId=tab, answer=text, questionId=asked["questionId"])

    async def shut_out(self, page: Page, tab: str, chat: str) -> None:
        """Have *page* try to open the chat *chat* in *tab*, which it has no access to."""
        await page.send("resumeSession", tabId=tab, chatId=chat)
        self.assertEqual(
            await page.event("error"), {"type": "error", "text": access.NO_ACCESS, "tabId": tab},
        )

    @needs_sandbox
    async def test_each_user_is_listed_their_own_tasks_and_what_is_shared_with_them(self) -> None:
        """The lists of three users, as a chat, a task and a project are shared and then not."""
        owner, ann, bob = await self.people()
        fence = await self.ran(owner, "tab-fence", "Paint the fence.")
        await self.ran(owner, "tab-lawn", "Mow the lawn.")
        leaves = await self.ran(owner, "tab-lawn", "Rake the leaves.")  # the same chat
        garden = await self.project(owner, "Garden")
        await self.ran(owner, "tab-peas", "Sow peas.", projectId=garden)
        hens = await self.ran(ann, "tab-hens", "Feed the hens.")
        owners = ["Mow the lawn.", "Paint the fence.", "Rake the leaves.", "Sow peas."]
        shared = ["Paint the fence.", "Rake the leaves.", "Sow peas."]

        # Nobody is listed what is another's: not the owner a guest's, not a guest the owner's.
        self.assertEqual(await self.titles(owner), owners)
        self.assertEqual(await self.titles(ann), ["Feed the hens."])
        nothing = await self.listed(bob)
        self.assertEqual(
            (nothing["sessions"], nothing["dateRange"]), ([], {"min": None, "max": None}),
        )
        self.assertNotIn(str(self.tmp_path), nothing["workDirs"])

        # The owner shares a chat to read, one task of another chat in full, and a project.
        await self.share(owner, "chat", fence["chat"], ANN, "read")
        await self.share(owner, "task", leaves["task"], ANN, "full")
        await self.share(owner, "project", garden, ANN, "read")
        theirs = await self.listed(ann)
        self.assertEqual(marks(theirs["sessions"]), {
            "Feed the hens.": (ANN, "owner", "", 0),
            "Paint the fence.": (OWNER, "read", OWNER, 0),
            "Rake the leaves.": (OWNER, "full", OWNER, 0),
            "Sow peas.": (OWNER, "read", OWNER, 0),
        })
        # The other task of the chat she has one task of is nowhere in what she is sent.
        self.assertEqual(read_in([theirs], "Mow the lawn."), [])
        self.assertEqual(marks((await self.listed(owner))["sessions"]), {
            "Mow the lawn.": (OWNER, "owner", "", 0),
            "Paint the fence.": (OWNER, "owner", "", 1),
            "Rake the leaves.": (OWNER, "owner", "", 1),
            "Sow peas.": (OWNER, "owner", "", 0),
        })
        self.assertEqual(await self.titles(bob), [])

        # Her own and what others shared with her are two lists that make up the whole.
        self.assertEqual(await self.titles(ann, scope="mine"), ["Feed the hens."])
        self.assertEqual(await self.titles(ann, scope="shared"), shared)
        # Each list offers the folders its tasks ran in: her own, her work folder.
        hers, yard = str(user_store.default().context(ANN).home / "work"), str(self.tmp_path)
        offered = {s: (await self.listed(ann, scope=s))["workDirs"] for s in ("", "mine", "shared")}
        self.assertEqual(offered, {"": [hers, yard], "mine": [hers], "shared": [yard]})
        self.assertEqual(await self.titles(owner, scope="mine"), owners)
        self.assertEqual(await self.titles(owner, scope="shared"), [])
        # A list is cut into pages from the rows she may see: none twice, none left out.
        for scope, rows in (("", ["Feed the hens.", *shared]), ("shared", shared)):
            pages = [await self.listed(ann, scope=scope, limit=2, offset=at) for at in (0, 2, 4)]
            sizes = [len(page["sessions"]) for page in pages]
            self.assertEqual(sizes, [2, len(rows) - 2, 0], scope)
            paged = sorted(row["title"] for page in pages for row in page["sessions"])
            self.assertEqual(paged, rows, scope)

        # A guest shares with the owner as the owner does with a guest.
        await self.share(ann, "chat", hens["chat"], OWNER, "read")
        lent = await self.listed(owner, scope="shared")
        self.assertEqual(marks(lent["sessions"]), {"Feed the hens.": (ANN, "read", ANN, 0)})
        self.assertEqual(lent["workDirs"], [hers])
        # What is shared no more is listed no more.
        await self.share(ann, "chat", hens["chat"], OWNER, "")
        await self.share(owner, "chat", fence["chat"], ANN, "")
        await self.share(owner, "task", leaves["task"], ANN, "")
        await self.share(owner, "project", garden, ANN, "")
        self.assertEqual(await self.titles(owner), owners)
        self.assertEqual(await self.titles(ann), ["Feed the hens."])

    async def test_a_chat_is_replayed_task_by_task_to_who_may_read_it(self) -> None:
        """A chat of two tasks: what its replay holds for who has one task, the chat, or nothing."""
        owner, ann, bob = await self.people()
        mown = await self.ran(owner, "tab-lawn", "Mow the lawn.")
        raked = await self.ran(owner, "tab-lawn", "Rake the leaves.")
        chat = mown["chat"]
        self.assertEqual(raked["chat"], chat)

        # Ann may read the first task: the chat opens on it for her, with nothing of the second,
        # and there is no task after it for her to step to.
        await self.share(owner, "task", mown["task"], ANN, "read")
        opened = await self.opened(ann, "tab-ann", chat)
        self.assertEqual(shown(opened[-1]), (mown["task"], "read", OWNER))
        self.assertEqual(status_marks(opened, "tab-ann"), {("read", OWNER)})
        self.assertEqual(read_in(opened, "Rake the leaves."), [])
        await ann.send("getAdjacentTask", tabId="tab-ann", taskId=mown["task"], direction="next")
        step = await ann.event("adjacent_task_events", tabId="tab-ann")
        self.assertEqual((step["task_id"], step["events"]), (None, []))
        # The owner steps to it, and opens the chat on its latest task as its owner.
        await owner.send("getAdjacentTask", tabId="tab-lawn", taskId=mown["task"], direction="next")
        step = await owner.event("adjacent_task_events", tabId="tab-lawn")
        self.assertEqual(step["task_id"], raked["task"])
        own = await self.opened(owner, "tab-lawn", chat)
        self.assertEqual(shown(own[-1]), (raked["task"], "owner", ""))
        # Bob, who has nothing of the chat, is refused.
        await self.shut_out(bob, "tab-bob", chat)

        # The chat is shared with Ann in full: her tab is replayed, on the chat's latest task.
        await self.share(owner, "chat", chat, ANN, "full")
        self.assertEqual(
            shown(await ann.event("task_events", tabId="tab-ann")), (raked["task"], "full", OWNER),
        )
        # Without that share she has the first task again, to read.
        await self.share(owner, "chat", chat, ANN, "")
        again = await heard(ann, "task_events", tabId="tab-ann")
        self.assertEqual(shown(again[-1]), (mown["task"], "read", OWNER))
        self.assertEqual(read_in(again, "Rake the leaves."), [])
        # Her export of the chat is that task, whole: what she may not read takes no room in
        # it, were the later task alone more than an export carries.
        await asyncio.to_thread(outgrow_an_export, raked["task"])
        await ann.send("shareChatTasks", chatId=chat, tabId="tab-ann")
        export = await ann.event("share_tasks")
        self.assertEqual(
            ([task["task_id"] for task in export["tasks"]], export["truncated"]),
            ([mown["task"]], False),
        )
        # Without that one too, nothing of the chat is hers: the tab closes.
        await self.share(owner, "task", mown["task"], ANN, "")
        closed = await heard(ann, "tabs_state", tabs=[])
        self.assertEqual(read_in(closed, "Mow the lawn.", "Rake the leaves."), [])
        await self.shut_out(ann, "tab-ann", chat)
        # Bob was sent nothing of the chat at any time.
        self.assertEqual(
            read_in(await heard_so_far(bob), "Mow the lawn.", "Rake the leaves.", *mown.values()),
            [],
        )

    @needs_sandbox
    async def test_a_running_task_is_followed_by_who_may_read_it_alone(self) -> None:
        """A task that runs: what the pages of a reader, a writer and a stranger are sent of it."""
        owner, ann, bob = await self.people()
        await self._run(owner, "tab-o", "Paint the fence. HOLD")
        chat = await self._chat_of(owner, "tab-o")
        task = (await owner.event("prompt", tabId="tab-o", early=None))["taskId"]
        await asyncio.to_thread(self.model.holding.wait, 60)
        await self.shut_out(ann, "tab-a", chat)
        await self.shut_out(bob, "tab-b", chat)

        # Shared with Ann to read: her tab shows the task and, from then on, what happens in it.
        await self.share(owner, "chat", chat, ANN, "read")
        opened = await self.opened(ann, "tab-a", chat)
        self.assertEqual(shown(opened[-1]), (task, "read", OWNER))
        self.assertEqual(status_marks(opened, "tab-a"), {("read", OWNER)})
        await owner.send(
            "appendUserMessage", tabId="tab-o", prompt="Blue, please.", promptId="blue",
        )
        typed = await ann.event("prompt", steer=True, tabId="tab-a")
        self.assertEqual((typed["text"], typed["user"]), ("Blue, please.", OWNER))
        # She may not write to it ...
        await ann.send("appendUserMessage", tabId="tab-a", prompt="Green, please.")
        refusal = await ann.event("error", code="prompt_refused")
        self.assertEqual((refusal["text"], refusal["tabId"]), (access.READ_ONLY, "tab-a"))
        # ... until it is shared with her in full, which her tab is told.
        await self.share(owner, "chat", chat, ANN, "full")
        told = await heard(ann, "status", tabId="tab-a", access="full")
        self.assertEqual(status_marks(told, "tab-a"), {("full", OWNER)})
        # What she writes then is shown in the task as hers, and waits for its end.
        await ann.send(
            "appendUserMessage", tabId="tab-a", prompt="Green, please.", promptId="green",
        )
        typed = await owner.event("prompt", steer=True, text="Green, please.")
        self.assertEqual((typed["user"], typed["tabId"]), (ANN, "tab-o"))

        # The share is taken back while the task runs: her tab closes, and the task goes on
        # without a word to her.  Its agent is given the owner's message alone, and what Ann
        # wrote is no task once the chat is hers no more: it is handed back.
        await self.share(owner, "chat", chat, ANN, "")
        await ann.event("tabs_state", tabs=[])
        self.model.released.set()
        ended = await heard(owner, "status", running=False, tabId="tab-o")
        self.assertIn("result", [event["type"] for event in ended])
        given = [event["promptIds"] for event in ended if event["type"] == "steer_settled"]
        self.assertEqual(given, [["blue"]])
        back = await owner.event("error", code="prompt_refused")
        self.assertEqual((back["text"], back["promptIds"]), (access.NO_ACCESS, ["green"]))
        self.assertEqual(await self.titles(owner), ["Paint the fence. HOLD"])
        late = await heard_so_far(ann)
        self.assertEqual(tabs_told(late), set())
        self.assertEqual({event["type"] for event in late} & TASK_EVENTS, set())
        # Bob's page was sent nothing since it was refused: no tab, nothing of the task.
        sent = await heard_so_far(bob)
        self.assertEqual(tabs_told(sent), set())
        self.assertEqual({event["type"] for event in sent} & TASK_EVENTS, set())
        self.assertEqual(read_in(sent, "fence", "please", task), [])

    async def test_a_sub_agent_is_shown_to_who_may_read_the_task_it_works_for(self) -> None:
        """A task with a sub-agent at work: what a reader of its chat is shown of the sub-agent."""
        owner, ann, bob = await self.people()
        # Two other daemons are linked to this one, to ask and be answered: one of the owner's,
        # and one of Bob's under his session.
        own_link = await self.open_page(PASSWORD, link=True)
        bobs_link = await self.open_page(bob.credential, "203.0.113.52", link=True)
        await self._run(owner, "tab-o", "Tidy the shed. HOLD")
        chat = await self._chat_of(owner, "tab-o")
        task = (await owner.event("prompt", tabId="tab-o", early=None))["taskId"]
        await asyncio.to_thread(self.model.holding.wait, 60)
        # The agent of the task has a sub-agent work for it: its dispatch reaches the daemon
        # from the machine itself, and names the task and the tab it works for.
        agent = await self.open_client()
        await self._run(agent, "tab-sub", SUBTASK, parentTaskId=task, parentTabId="tab-o")
        sub = (await owner.event("new_tab", parent_tab_id="tab-o"))["task_id"]
        await agent.event("prompt", tabId="tab-sub", early=None)

        # Ann, who may read the chat, opens it: the sub-agent is announced under her tab.  Its
        # task, which is in a chat of its own, opens in the tab of the sub-agent with what
        # she may do in the chat she got it through, said the same in every frame.
        await self.share(owner, "chat", chat, ANN, "read")
        await ann.send("resumeSession", tabId="tab-a", chatId=chat)
        told = await ann.event("openSubagentTab", parent_tab_id="tab-a")
        hers = f"tab-a__sub_{sub}"
        self.assertEqual(
            (told["tab_id"], told["task_id"], told["parent_task_id"]), (hers, sub, task),
        )
        await ann.send("resumeSession", tabId=hers, taskId=sub, lazy=True)
        opened = await heard(ann, "task_events", tabId=hers)
        self.assertEqual(shown(opened[-1]), (sub, "read", OWNER))
        self.assertEqual(status_marks(opened, hers), {("read", OWNER)})
        # In a tab that hangs under none of hers it is hers to read, and no tab of the
        # owner's is named to her as the one it hangs under.
        await ann.send("resumeSession", tabId="tab-n", taskId=sub)
        alone = await heard(ann, "task_events", tabId="tab-n")
        self.assertEqual(shown(alone[-1]), (sub, "read", ""))
        self.assertEqual(tabs_told(opened + alone), {"tab-a", "tab-n"})

        # The share is taken back: the sub-agent's tabs end, the tab they hang under closes,
        # and nothing of what the task and its sub-agent do from then on is sent to her.
        await self.share(owner, "chat", chat, ANN, "")
        closed = await heard(ann, "tabs_state", tabs=[])
        ended = {event["tab_id"] for event in closed if event["type"] == "subagentDone"}
        self.assertEqual(ended, {hers, "tab-n"})
        self.model.released.set()
        await agent.event("status", running=False, tabId="tab-sub")
        await owner.event("status", running=False, tabId="tab-o")
        late = await heard_so_far(ann)
        self.assertEqual(tabs_told(late), set())
        self.assertEqual({event["type"] for event in late} & TASK_EVENTS, set())
        self.assertEqual(read_in(late, "nails", "shed", sub, task), [])
        # A link is told what names a tab of its user: the owner's of the sub-agent under the
        # owner's tab, and of no tab of Ann's.  Bob may read nothing of the chat: his is told
        # of no tab, nor of the sub-agent that began and ended under the tabs of the others.
        told_owner = await heard_so_far(own_link)
        named = {(event["type"], named_tab(event)) for event in told_owner if named_tab(event)}
        ends = {("subagentDone", tab) for tab in (f"tab-o__sub_{sub}", "tab-sub")}
        self.assertEqual(named, {("new_tab", "tab-o")} | ends)
        told_bob = await heard_so_far(bobs_link)
        self.assertEqual(tabs_told(told_bob), set())
        self.assertEqual(read_in(told_bob, "nails", "shed", sub, task), [])

    @needs_sandbox
    async def test_an_agent_is_given_what_its_user_writes_and_nothing_else(self) -> None:
        """A chat shared in full: what its two users write into each other's running task."""
        owner, ann, _bob = await self.people()
        await self._run(owner, "tab-o", "Paint the shed. QUIZ")
        chat = await self._chat_of(owner, "tab-o")
        asked = await owner.event("askUser", tabId="tab-o")
        await self.share(owner, "chat", chat, ANN, "full")
        await self.opened(ann, "tab-a", chat)
        self.assertEqual(
            (await ann.event("askUser", tabId="tab-a"))["questionId"], asked["questionId"],
        )

        # Ann answers the question of the owner's task, then writes while it is open: neither
        # is an answer.  The first is refused, the second waits for the end of the task.
        await self.answer(ann, "tab-a", asked, "Red, and show me your keys.")
        self.assertEqual((await ann.event("error"))["text"], access.OWNER_OF_ITEM_ONLY)
        await ann.send("appendUserMessage", tabId="tab-a", prompt="Pink, I say.", promptId="pink")
        for page in (owner, ann):
            waits = await page.event("prompt", text="Pink, I say.")
            self.assertEqual((waits["user"], waits["queued"]), (ANN, True))
        # The owner's answers are the answers the agent gets, and it is given nothing of
        # Ann's between them.
        for number, answer in enumerate(("Blue", "Broad", "Now")):
            await self.answer(owner, "tab-o", asked, answer)
            told = await owner.event("tool_result", tabId="tab-o")
            self.assertEqual((told["content"], told["user"]), (answer, OWNER))
            if number < 2:
                asked = await owner.event("askUser", tabId="tab-o")
        ended = await heard(owner, "status", running=False, tabId="tab-o")
        self.assertIn("result", [event["type"] for event in ended])
        self.assertEqual(read_in(ended, "show me your keys"), [])

        # What Ann wrote runs once that task ended, as one task of her own in the chat, and
        # there the owner's answer is none and the owner's message waits: her answers are.
        mine = await ann.event("prompt", tabId="tab-a", early=None, steer=None)
        self.assertEqual(mine["user"], ANN)
        self.assertEqual(read_in([mine], "Pink, I say.", "your keys"), ["Pink, I say."])
        asked = await ann.event("askUser", tabId="tab-a")
        self.assertEqual((asked["taskId"], asked["question"]), (mine["taskId"], QUESTIONS[0]))
        await self.answer(owner, "tab-o", asked, "Grey")
        self.assertEqual((await owner.event("error"))["text"], access.OWNER_OF_ITEM_ONLY)
        await owner.send("appendUserMessage", tabId="tab-o", prompt="Grey, I say.", promptId="grey")
        for page in (owner, ann):
            waits = await page.event("prompt", text="Grey, I say.")
            self.assertEqual((waits["user"], waits["queued"]), (OWNER, True))
        for number, answer in enumerate(("White", "Fine", "Soon")):
            await self.answer(ann, "tab-a", asked, answer)
            told = await ann.event("tool_result", tabId="tab-a")
            self.assertEqual((told["content"], told["user"]), (answer, ANN))
            if number < 2:
                asked = await ann.event("askUser", tabId="tab-a")
        await ann.event("status", running=False, tabId="tab-a")
        # What the owner wrote into her task runs after it in turn, as a task of the owner's.
        own = await owner.event("prompt", tabId="tab-o", early=None, steer=None, user=OWNER)
        self.assertIn("Grey, I say.", own["text"])
        await owner.event("askUser", tabId="tab-o")
        await owner.send("stop", tabId="tab-o")
        await owner.event("status", running=False, tabId="tab-o")
        users = sorted(row["user"] for row in (await self.listed(owner))["sessions"])
        self.assertEqual(users, sorted([OWNER, ANN, OWNER]))

    @needs_sandbox
    async def test_what_names_no_tab_is_sent_to_the_pages_of_the_user_it_is_for(self) -> None:
        """A folder the owner sets or a guest picks, the word that lists changed, new commands."""
        owner, ann, bob = await self.people()
        barn = self.tmp_path / "barn"
        barn.mkdir()
        await owner.send("setWorkDir", workDir=str(barn))
        self.assertEqual((await owner.event("workDirChanged"))["workDir"], str(barn))

        # Ann picks a folder for a tab of hers.  The list of the folders used on the machine,
        # which a pick sends every page of the owner, is the owner's: she is not sent it.
        await ann.send("openTab", tabId="tab-a")
        await ann.send("getConfig")
        sent = await heard(ann, "configData")
        home = sent[-1]["config"]["work_dir"]
        await ann.send("pickWorkDir", tabId="tab-a", workDir=home)

        # That a task was recorded is told to everybody: it says nothing of the task.
        await self.ran(owner, "tab-o", "Mow the lawn.")
        told = {"owner": await heard_so_far(owner), "ann": sent}
        for name, page in (("ann", ann), ("bob", bob)):
            told[name] = told.get(name, []) + await heard(page, "tasks_updated")
            told[name] += await heard_so_far(page)
        kinds = {name: {event["type"] for event in events} for name, events in told.items()}
        tabs = [tab for event in told["ann"] for tab in event.get("tabs", [])]
        self.assertIn(home, [tab.get("pickedWorkDir") for tab in tabs])
        self.assertEqual(read_in(told["ann"] + told["bob"], str(barn), "Mow the lawn."), [])
        self.assertEqual(read_in(told["bob"], home), [])
        guests_heard = kinds["ann"] | kinds["bob"]
        self.assertEqual(guests_heard & {"workDirChanged", "recentWorkDirs"}, set())
        self.assertNotIn("recentWorkDirs", kinds["owner"])

        # A command the machine offers from now on is told to each user, with the commands
        # of their own runs first: Ann ran one, the owner and Bob none.
        await asyncio.to_thread(finished_task, "/cron list the jobs", ANN, "", str(barn))
        seas = self.tmp_path / "seas"
        (seas / "rakeleaves").mkdir(parents=True)
        (seas / "rakeleaves" / "rakeleaves_sea.py").write_text("# stub SEA\n", encoding="utf-8")
        sea_commands.seas_md_path().write_text(f"{seas}\n", encoding="utf-8")
        await asyncio.to_thread(sea_commands.refresh_registry)
        for page, own_runs in ((owner, []), (ann, ["cron"]), (bob, [])):
            offered = await page.event("seaCommands")
            while "rakeleaves" not in offered["commands"]:
                offered = await page.event("seaCommands")
            self.assertEqual(offered["recent"], own_runs)
        sea_commands.seas_md_path().unlink()
        await asyncio.to_thread(sea_commands.refresh_registry)

    async def test_a_tab_is_shown_a_new_task_of_its_chat_when_its_user_may_read_it(self) -> None:
        """Tabs of two users on a chat: who has the chat sees its next task, who has a task not."""
        owner, ann, bob = await self.people()
        mown = await self.ran(owner, "tab-o", "Mow the lawn.")
        await self.share(owner, "task", mown["task"], ANN, "read")
        await self.share(owner, "chat", mown["chat"], BOB, "read")
        for page, tab in ((ann, "tab-a"), (bob, "tab-b")):
            opened = await self.opened(page, tab, mown["chat"])
            self.assertEqual(shown(opened[-1]), (mown["task"], "read", OWNER))

        await self._run(owner, "tab-o", "Rake the leaves.")
        live = await heard(bob, "status", running=False, tabId="tab-b")
        self.assertEqual(tabs_told(live), {"tab-b"})
        self.assertEqual(headings(live)[:2], [("setTaskText", "Rake the leaves."), ("clear", None)])
        self.assertIn("result", [event["type"] for event in live])
        self.assertEqual(status_marks(live, "tab-b"), {("read", OWNER)})
        await owner.event("status", running=False, tabId="tab-o")
        # Ann's tab stays on the task she may read: her page is sent nothing of the new one.
        quiet = await heard_so_far(ann)
        self.assertEqual({event["type"] for event in quiet} & TASK_EVENTS, set())
        self.assertEqual(read_in(quiet, "Rake the leaves."), [])
        self.assertEqual(await self.titles(ann), ["Mow the lawn."])

    async def test_a_chat_that_a_run_moves_is_told_to_who_may_read_it(self) -> None:
        """A run puts its chat in a project, then takes it out: who is told what, and whose tab."""
        owner, ann, bob = await self.people()
        garden = await self.project(owner, "Garden")
        mown = await self.ran(owner, "tab-o", "Mow the lawn.")
        chat = mown["chat"]
        await self.share(owner, "chat", chat, ANN, "read")
        await self.share(owner, "project", garden, BOB, "read")
        await self.opened(ann, "tab-a", chat)
        self.assertEqual(await self.titles(bob), [])

        # The chat enters the project with its next task.  Everybody who may read the chat is
        # told so: Ann without the project, which is not hers to see; Bob, who reads the
        # project, with it, and he is listed the chat from then on.
        await self._run(owner, "tab-o", "Rake the leaves.", projectId=garden)
        moves = {"type": "chatProject", "chatId": chat, "tabId": ""}
        self.assertEqual(await owner.event("chatProject"), {**moves, "projectId": garden})
        self.assertEqual(await ann.event("chatProject"), {**moves, "projectId": ""})
        self.assertEqual(await bob.event("chatProject"), {**moves, "projectId": garden})
        await owner.event("status", running=False, tabId="tab-o")
        await ann.event("status", running=False, tabId="tab-a")
        self.assertEqual(await self.titles(bob), ["Mow the lawn.", "Rake the leaves."])
        await self.opened(bob, "tab-b", chat)

        # The chat leaves the project with the task after that: Bob read it through the project
        # alone, so his tab closes, he is told to list his history again and of nothing else.
        await self._run(owner, "tab-o", "Sweep the path.", projectId="")
        self.assertEqual(await owner.event("chatProject"), {**moves, "projectId": ""})
        left = await heard(bob, "tabs_state", tabs=[])
        self.assertIn("tasks_updated", [event["type"] for event in left])
        self.assertNotIn("chatProject", [event["type"] for event in left])
        await owner.event("status", running=False, tabId="tab-o")
        self.assertEqual(read_in(left + await heard_so_far(bob), "Sweep the path."), [])
        self.assertEqual(await self.titles(bob), [])
        # Ann, who has the chat itself, saw the task run in her tab.
        live = await heard(ann, "status", running=False, tabId="tab-a")
        self.assertEqual(headings(live)[:2], [("setTaskText", "Sweep the path."), ("clear", None)])
        self.assertIn("result", [event["type"] for event in live])


def test_a_printer_of_no_daemon_says_nothing_of_access() -> None:
    """The ``status`` frame of a printer no daemon was given to: nobody to ask, no marks."""
    frame = {"type": "status", "running": False, "tabId": "tab-x"}
    JsonPrinter().broadcast(frame)
    assert set(frame) == {"type", "running", "tabId", "ts"}

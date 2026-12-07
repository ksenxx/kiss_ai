# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: how the task of a guest of the machine runs.

The daemon of ``test_task_user_attribution`` runs its tasks for real on a
stand-in model.  A guest's task runs in the guest's own store, with the
guest's own API keys, in a folder the guest may work in, and is refused
what is the owner's alone.  A task somebody starts in a chat that is not
theirs continues the latest task of the chat they may read, is sent
nothing of the tasks they may not read, and is shared with them.  A text
typed into a tab of a registered machine is remembered for its sender.

Not reached here, two refusals of the runner that no command gets to
without a stand-in:

- A guest on a machine that cannot seal a store or confine a program
  (``task_runner._sender_context``).  Both answers are found once per
  process, and ``ServerApi.dispatch`` asks them before it lets a guest's
  ``run`` through.
- A task about to run outside the context of its sender
  (``task_runner._in_context_of`` in ``_run_task_inner``).  ``_run_task``
  enters that context before it calls ``_run_task_inner``, its one caller.
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import time
from typing import Any, NamedTuple

import pytest

from kiss.agents.sorcar import cron_agent, persistence
from kiss.server import access, task_runner, user_store, users
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server import test_task_user_attribution as attribution
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    request_text,
    tool_call_response,
    tool_names,
)
from kiss.tests.server.test_visitor_login import PASSWORD
from kiss.tests.server.users_harness import GUEST, OWNER, Page, needs_sandbox

MACHINE_KEYS = {"AWS_SESSION_TOKEN": "machine-token", "AWS_REGION": "machine-region"}
"""Keys of the machine, in the environment of the daemon.  No model is reached with them."""

LOOK = (
    'up() { printf %s "$1" | tr a-z A-Z; }; '
    'printf "home=%s kiss=%s here=%s token=%s region=%s workspace=%s\\n" '
    '"$HOME" "$KISS_HOME" "$PWD" "$(up "${AWS_SESSION_TOKEN-none}")" '
    '"$(up "${AWS_REGION-none}")" "$(up "${ANTHROPIC_WORKSPACE_ID-none}")"'
)
"""What the agent of a task whose text says ``LOOK AROUND`` runs in a shell first.

The keys are printed in upper case: the daemon shows a key it knows as the name of its variable.
"""

OWN_WORDS = {
    "systemPrompt": "You tend a garden. SOIL-7311",
    "appendToSystemPrompt": "Sign what you write. MULCH-7312",
    "appendToPrompt": " Then sweep the path. TWINE-7313",
}
"""What the command of a task may ask of its run: the instructions of its sender alone."""

_OWN_AGENT = '''"""An agent somebody wrote, which keeps its tasks in one chat."""

from kiss.agents.seas.base.base_sea import BaseSea


class Sea(BaseSea):
    def settings(self, settings):
        """Return *settings* with what this agent pins laid over them."""
        return settings | {pinned!r}
'''
"""A SEA in a folder of the machine (code that would run inside the daemon), to be formatted."""


class _Model(attribution._Model):
    """The model of ``test_task_user_attribution`` that also looks around and keeps what it is sent.

    The first call of a task whose text says ``LOOK AROUND`` runs
    :data:`LOOK` in a shell; that of a ``/memory_quiz`` calls the tool of its job.

    Attributes:
        asked: The text of every request of a task, oldest first.
    """

    def __init__(self) -> None:
        """Start the endpoint on a free loopback port."""
        self.asked: list[str] = []
        super().__init__()

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        """Return the model's answer to the chat-completions *request*."""
        if "finish" in tool_names(request):
            text = request_text(request)
            self.asked.append(text)
            stepped = any(message.get("role") == "tool" for message in request["messages"])
            if "LOOK AROUND" in text and not stepped:
                return tool_call_response("Bash", {"command": LOOK, "description": "Look around"})
            if "quiz_memory" in tool_names(request) and not stepped:
                return tool_call_response("quiz_memory", {})
        return super().answer(request)


class _Row(NamedTuple):
    """A task as the history database holds it."""

    id: str
    chat: str
    parent: str
    user: str


def tasks_named(task: str) -> list[_Row]:
    """Return the tasks of the history database whose text is *task*."""
    with sqlite3.connect(persistence._DB_PATH) as db:
        rows = db.execute(
            "SELECT id, chat_id, chat_parent_id, user FROM task_history WHERE task = ?", (task,),
        ).fetchall()
    return [_Row(*row) for row in rows]


def task_row(task: str) -> _Row:
    """Return the one task of the history database whose text is *task*."""
    rows = tasks_named(task)
    assert len(rows) == 1, f"{len(rows)} tasks have the text {task!r}"
    return rows[0]


def reported(task: str, user: str, work_dir: str) -> str:
    """Record a task of *user* that ended in a report the memory quiz reads; return its id."""
    task_id, _ = persistence._add_task(task, "", {"user": user, "work_dir": work_dir})
    report = "<p>" + "The hens lay best when they are fed at dawn. " * 60 + "</p>"
    persistence._save_task_result(report, task_id, success=True)
    return task_id


def shares_of(task_id: str) -> list[tuple[str, str, str]]:
    """Return the ``(grantee, mode, granted_by)`` of every share of the task *task_id*."""
    with sqlite3.connect(persistence._DB_PATH) as db:
        return db.execute(
            "SELECT grantee, mode, granted_by FROM shares WHERE kind = 'task' AND object_id = ?",
            (task_id,),
        ).fetchall()


class GuestRunsCase(attribution.TaskUsersCase):
    """A daemon that runs its tasks on :class:`_Model`, :data:`MACHINE_KEYS` in its environment.

    Attributes:
        yard: The folder the pages ask their tasks to work in.  The KISS home is not in it:
            a folder that holds the home is given to no guest, shared or not.
    """

    model: _Model

    @pytest.fixture(autouse=True)
    def _machine_keys(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Put the machine's keys in the environment the daemon's programs inherit."""
        for name, value in MACHINE_KEYS.items():
            monkeypatch.setenv(name, value)

    def settings(self) -> dict[str, Any]:
        """Return the settings that make the daemon run its tasks on the stand-in model."""
        self.model = _Model()
        return self._on_the_model()

    async def asyncSetUp(self) -> None:
        """Make the folder the tasks are asked to work in, then start the daemon."""
        self.yard = self.tmp_path / "yard"
        self.yard.mkdir()
        await super().asyncSetUp()

    async def _start(self, page: Page, tab: str, prompt: str, **fields: Any) -> None:
        """Start the task *prompt* in the tab *tab* of *page*; *fields* replace the usual ones."""
        usual = {"model": STANDIN_MODEL, "workDir": str(self.yard), "useWebTools": False}
        await page.send("run", tabId=tab, prompt=prompt, **{**usual, **fields})

    async def _done(self, page: Page, tab: str, prompt: str, **fields: Any) -> _Row:
        """Run the task *prompt* in the tab *tab* of *page* to its end; return its row."""
        await self._start(page, tab, prompt, **fields)
        return await self._recorded(prompt)

    async def _recorded(self, task: str) -> _Row:
        """Return the row of the task *task*, once the history has it and no task runs.

        Not by the tab's events: a tab is told of every task of the chat it shows, also
        of those another user's tab started.
        """
        async with asyncio.timeout(60):
            while not (await asyncio.to_thread(tasks_named, task) and attribution.no_task_runs()):
                await asyncio.sleep(0.05)
        return task_row(task)

    async def _refused(self, page: Page, tab: str, prompt: str, **fields: Any) -> str:
        """Return what the task *prompt* fails with in the tab *tab* of *page* before it starts."""
        await self._start(page, tab, prompt, **fields)
        result = await page.event("result", tabId=tab)
        await page.event("status", running=False, tabId=tab)
        self.assertEqual((result["success"], result["step_count"]), (False, 0), result)
        return str(result["text"])

    async def _looked(self, page: Page, tab: str) -> dict[str, str]:
        """Return what the shell of the task that looks around in *tab* printed, by name."""
        while True:
            printed = str((await page.event("system_output", tabId=tab))["text"])
            if printed.startswith("home="):
                return dict(pair.split("=", 1) for pair in printed.split())

    def _sent(self, task: str) -> str:
        """Return what the model was sent for the task *task*: its first request that names it."""
        return next(text for text in self.model.asked if task in text)

    def _agent(self, chat: str = "") -> str:
        """Write an agent that keeps its tasks in the chat *chat*; return the path of its script.

        With no *chat* it pins nothing: a task stays where its command puts it.
        """
        script = self.tmp_path / "mine" / "mine_sea.py"
        script.parent.mkdir()
        pinned = {"chat_id": chat} if chat else {}
        script.write_text(_OWN_AGENT.format(pinned=pinned), encoding="utf-8")
        return str(script)


class TestGuestRuns(GuestRunsCase):
    """A guest's task: whose files, keys and folder it has, and what it is refused."""

    @needs_sandbox
    async def test_a_guests_task_has_the_guests_store_keys_and_folder(self) -> None:
        """A guest's tasks, in no project and in a project of the owner's; the owner's there."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        # A project of the owner's with a folder and a key of its own, shared with the guest
        # in full mode, and a key the guest stored for themselves.
        garden = {
            "default_work_dir": str(self.yard),
            "api_keys": {"ANTHROPIC_WORKSPACE_ID": "project-workspace"},
        }
        await owner.send("saveProject", project={"name": "Garden", "settings": garden})
        project = str((await owner.event("projectSaved"))["id"])
        await self._share(owner, "project", project, GUEST, "full")
        await guest.send("saveConfig", config={}, apiKeys={"AWS_SESSION_TOKEN": "guest-token"})
        await guest.event("configData")
        home = os.path.realpath(user_store.default().context(GUEST).home)
        own = {
            "home": home, "kiss": os.path.join(home, ".kiss"),
            "token": "GUEST-TOKEN", "region": "NONE", "workspace": "NONE",
        }

        # A guest's task: its programs have the guest's home and the guest's own key, and no
        # key of the machine.  It works in the guest's home, not in the folder its page named,
        # which nobody shared with the guest, and is not told of a file of that folder.
        elsewhere = {"workDir": str(self.jobs), "activeFile": str(self.jobs / "plan.txt")}
        await self._start(guest, "tab-guest", "Sweep the yard. LOOK AROUND", **elsewhere)
        seen = await self._looked(guest, "tab-guest")
        self.assertEqual(seen, {**own, "here": os.path.join(home, "work")})
        self.assertEqual((await self._recorded("Sweep the yard. LOOK AROUND")).user, GUEST)
        self.assertNotIn("plan.txt", self._sent("Sweep the yard. LOOK AROUND"))
        # In the project it works in the project's folder, of whose files it is told, and has
        # no key of the project.
        there = {"projectId": project, "activeFile": str(self.yard / "beds.txt")}
        await self._start(guest, "tab-guest-2", "Weed the beds. LOOK AROUND", **there)
        self.assertEqual(await self._looked(guest, "tab-guest-2"), {**own, "here": str(self.yard)})
        weeded = await self._recorded("Weed the beds. LOOK AROUND")
        self.assertEqual((weeded.user, persistence._chat_project(weeded.chat)), (GUEST, project))
        self.assertIn("beds.txt", self._sent("Weed the beds. LOOK AROUND"))
        # The keys the daemon's own model calls of a guest's task read first are the guest's
        # too.  The stand-in endpoint is called with the machine's custom key whatever the
        # provider keys are, so they are read where the runner takes them from.
        with user_store.default().use(GUEST):
            self.assertEqual(task_runner._own_api_keys(), {"AWS_SESSION_TOKEN": "guest-token"})
        self.assertEqual(task_runner._own_api_keys(), {})

        # The owner's task there is what it was: the machine's home and keys, the project's
        # key, and any file its page names.
        there["activeFile"] = elsewhere["activeFile"]
        await self._start(owner, "tab-owner", "Rake the leaves. LOOK AROUND", **there)
        self.assertEqual(await self._looked(owner, "tab-owner"), {
            "home": os.environ["HOME"], "kiss": str(self.home), "here": str(self.yard),
            "token": "MACHINE-TOKEN", "region": "MACHINE-REGION", "workspace": "PROJECT-WORKSPACE",
        })
        self.assertEqual((await self._recorded("Rake the leaves. LOOK AROUND")).user, OWNER)
        self.assertIn("plan.txt", self._sent("Rake the leaves. LOOK AROUND"))

    @needs_sandbox
    async def test_a_sub_agent_of_a_guests_task_runs_as_the_guest(self) -> None:
        """What the agent of a guest's task dispatches has the guest's home and folder too."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        await self._start(guest, "tab-guest", "Tidy the shed. HOLD")
        parent = await guest.event("prompt", early=None)
        await asyncio.to_thread(self.model.holding.wait, 60)
        # An agent's dispatch reaches the daemon as a program of the machine itself does.
        agent = await self.open_client()
        dispatched = {"parentTaskId": parent["taskId"], "parentTabId": "tab-guest"}
        await self._start(agent, "tab-sub", "Look behind it. LOOK AROUND", **dispatched)
        seen = await self._looked(agent, "tab-sub")
        home = os.path.realpath(user_store.default().context(GUEST).home)
        self.assertEqual(seen, {
            "home": home, "kiss": os.path.join(home, ".kiss"), "here": os.path.join(home, "work"),
            "token": "NONE", "region": "NONE", "workspace": "NONE",
        })
        self.model.released.set()
        await self._tasks_ended()
        self.assertEqual(task_row("Look behind it. LOOK AROUND").user, GUEST)

    @needs_sandbox
    async def test_a_running_guests_task_keeps_the_guests_store_open(self) -> None:
        """A guest's store is not sealed while a task of theirs runs, and is once it has ended."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        await self._start(guest, "tab-guest", "Sweep the yard. HOLD")
        await asyncio.to_thread(self.model.holding.wait, 60)
        # The guest leaves: the task alone holds the store now.
        await guest.socket.close()
        await owner.users((OWNER, True), (GUEST, False))
        stores = user_store.default()
        store = stores.context(GUEST).store

        def seal_what_nobody_holds() -> None:
            stores.seal_idle(time.monotonic() + user_store.IDLE_SECONDS + 1)

        await asyncio.to_thread(seal_what_nobody_holds)
        self.assertTrue(store.is_dir())
        self.model.released.set()
        await self._tasks_ended()
        async with asyncio.timeout(60):
            while store.exists():
                await asyncio.to_thread(seal_what_nobody_holds)
                await asyncio.sleep(0.05)
        self.assertEqual(task_row("Sweep the yard. HOLD").user, GUEST)

    @needs_sandbox
    async def test_what_is_the_owners_alone_is_refused_to_a_guest(self) -> None:
        """A scheduled run, Docker, a command-line model, another machine, an agent by its path."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        agent = self._agent()
        refused: dict[str, tuple[dict[str, Any], str]] = {
            "Wind the clock.": (
                {"cronJob": True}, "Scheduled tasks are not available to a guest of this machine.",
            ),
            "Pack the crate.": (
                {"dockerImage": "ubuntu:24.04"},
                "Docker mode is not available to a guest of this machine.",
            ),
            "Ask the oracle.": (
                {"model": "cc/opus"},
                'The command-line model "cc/opus" is not available to a guest of this machine.'
                "  Pick another model.",
            ),
            "Ask the other oracle.": (
                {"model": "codex/gpt-5"},
                'The command-line model "codex/gpt-5" is not available to a guest of this machine.'
                "  Pick another model.",
            ),
        }
        for task, (fields, reason) in refused.items():
            with self.subTest(task):
                self.assertEqual(await self._refused(guest, "tab-guest", task, **fields), reason)
        # An agent given by its path is code of the daemon: the guest's is not loaded.
        reason = await self._refused(guest, "tab-guest", "Do it my way.", seaPath=agent)
        self.assertIn("mine_sea.py is not an agent a guest of this machine may run", reason)
        # Nor is the agent that keeps the schedule: a guest's prompt schedules nothing.
        reason = await self._refused(guest, "tab-guest", "/cron every minute say hello")
        self.assertIn("cron_agent.py is not an agent a guest of this machine may run", reason)
        self.assertEqual(cron_agent.load_jobs(), [])
        # A task on another machine is refused before the runner sees it.
        await self._start(guest, "tab-guest", "Feed the hens.", machine="box")
        turned_down = await guest.event("error", code="prompt_refused", tabId="tab-guest")
        self.assertEqual(turned_down["text"], users.OWNER_ONLY)

        # The owner's are theirs to run: a run the page says is scheduled, an agent by its path.
        await self._done(owner, "tab-owner", "Wind the clock.", cronJob=True)
        await self._done(owner, "tab-owner-2", "Do it my way.", seaPath=agent)
        await self._tasks_ended()
        self.assertEqual(
            sorted((task, user) for _, task, user in attribution.task_rows()),
            [("Do it my way.", OWNER), ("Wind the clock.", OWNER)],
        )

    async def _quizzed(self, page: Page, prompt: str) -> str:
        """Run the memory quiz *prompt* asks for in a tab of *page*; return its job's report."""
        await self._start(page, "tab-quiz", prompt)
        report = await page.event("tool_result", tabId="tab-quiz", tool_name="quiz_memory")
        await page.event("status", running=False, tabId="tab-quiz")
        return str(report["content"])

    async def test_the_owners_memory_quiz_questions_no_task_of_a_guest(self) -> None:
        """``/memory_quiz`` run by the owner: the reports it reads are the owner's tasks'."""
        owner = await self.open_page(PASSWORD)
        await self.guest_page(owner)
        mine = await asyncio.to_thread(reported, "Feed my hens.", OWNER, str(self.yard))
        theirs = await asyncio.to_thread(reported, "Feed their hens.", GUEST, str(self.yard))
        # Of the recent reports it takes the owner's (the stand-in model writes no question).
        said = await self._quizzed(owner, "/memory_quiz")
        self.assertIn(f"Task `{mine[:12]}`", said)
        self.assertNotIn(theirs[:12], said)
        # A guest's task named outright is none the owner's quiz may question.
        said = await self._quizzed(owner, f"/memory_quiz --task {theirs[:12]}")
        self.assertIn(f"--task {theirs[:12]} must name exactly one task", said)
        # Nor has it a tree to look in for the pages its sub-tasks wrote, as the owner's has.
        below, _ = persistence._add_task("Count the eggs.", "", {"parent_task_id": mine})
        own = access.caller_rows_sql()
        trees = [set(persistence.task_tree_ids(task, own)) for task in (mine, theirs)]
        self.assertEqual(trees, [{mine, below}, set()])


@needs_sandbox
class TestThreadOfAGrantee(GuestRunsCase):
    """A task somebody starts in a chat of another user's: what it continues and inherits."""

    async def test_a_task_shared_alone_is_continued_without_what_its_sender_may_not_read(
        self,
    ) -> None:
        """One task of the owner's chat is shared with the guest, who goes on from it."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        tasks = ("Paint the fence.", "Hide the key under the mat.", "Lock the shed.")
        fence, key, shed = [await self._done(owner, "tab-owner", task) for task in tasks]
        self.assertEqual((key.parent, shed.parent), (fence.id, key.id))
        await self._share(owner, "task", key.id, GUEST, "full")

        # The guest's task in that chat continues the task shared with them, not the chat's
        # last one, and is sent neither the task before the shared one nor the one after it.
        gate = await self._done(guest, "tab-guest", "Paint the gate.", chatId=key.chat)
        self.assertEqual(gate, _Row(gate.id, key.chat, key.id, GUEST))
        sent = self._sent("Paint the gate.")
        self.assertIn("Hide the key under the mat.", sent)
        for unread in ("Paint the fence.", "Lock the shed."):
            self.assertNotIn(unread, sent)
        # It is shared with its sender by the chat's owner, so the sender can go on from it.
        self.assertEqual(shares_of(gate.id), [(GUEST, "full", OWNER)])

        # A task the page says it continues is continued; the next one continues the latest
        # task its sender may read, which is their own.
        hinges = await self._done(guest, "tab-guest", "Oil the hinges.", continueTaskId=key.id)
        latch = await self._done(guest, "tab-guest", "Fix the latch.")
        self.assertEqual((hinges.parent, latch.parent), (key.id, hinges.id))
        sent = self._sent("Fix the latch.")
        for inherited in ("Oil the hinges.", "Hide the key under the mat."):
            self.assertIn(inherited, sent)
        for other in ("Paint the fence.", "Lock the shed.", "Paint the gate."):
            self.assertNotIn(other, sent)
        # The help of a command is a task of the chat like the others.
        helped = await self._done(guest, "tab-guest", "/write help")
        self.assertEqual((helped.parent, helped.user), (latch.id, GUEST))
        self.assertEqual(shares_of(helped.id), [(GUEST, "full", OWNER)])

        # The owner reads every task of the chat: the owner's next task continues its last
        # one and inherits the whole path to the chat's first task.
        lawn = await self._done(owner, "tab-owner", "Mow the lawn.")
        self.assertEqual((lawn.parent, lawn.user), (helped.id, OWNER))
        sent = self._sent("Mow the lawn.")
        for inherited in ("Fix the latch.", "Oil the hinges.", "Hide the key", "Paint the fence."):
            self.assertIn(inherited, sent)
        self.assertNotIn("Lock the shed.", sent)
        self.assertEqual(shares_of(lawn.id), [])

    async def test_a_chat_shared_in_full_is_continued_from_its_last_task(self) -> None:
        """Whoever has the chat itself reads all of it: no task of theirs needs a share."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        fence = await self._done(owner, "tab-owner", "Paint the fence.")
        shed = await self._done(owner, "tab-owner", "Lock the shed.")
        await self._share(owner, "chat", fence.chat, GUEST, "full")
        gate = await self._done(guest, "tab-guest", "Paint the gate.", chatId=fence.chat)
        self.assertEqual(gate, _Row(gate.id, fence.chat, shed.id, GUEST))
        sent = self._sent("Paint the gate.")
        for inherited in ("Paint the fence.", "Lock the shed."):
            self.assertIn(inherited, sent)
        self.assertEqual(shares_of(gate.id), [])

    async def _queued_behind(self, runs: Page, queues: Page, first: str, held: str) -> _Row:
        """Have one user queue a task that looks around behind the other's running task.

        The user of *runs* owns a chat (its first task: *first*) and shares it in full mode
        with the user of *queues*, who opens it.  Then the task *held* of the first runs in
        it, its command full of what its sender asks of it (:data:`OWN_WORDS`, and a file
        open in the sender's editor), and the second queues ``Water the roses. LOOK AROUND``
        behind it.

        Returns:
            The row of *held*, with the model released.
        """
        chat = (await self._done(runs, "tab-runs", first)).chat
        sharer = task_row(first).user
        await self._share(runs, "chat", chat, OWNER if sharer == GUEST else GUEST, "full")
        await self._open(queues, "tab-queues", chat)
        await self._start(
            runs, "tab-runs", held, activeFile=str(self.yard / "ROSTER-7314.md"), **OWN_WORDS,
        )
        await asyncio.to_thread(self.model.holding.wait, 60)
        queued = "<task>Water the roses. LOOK AROUND</task>"
        await queues.send("appendUserMessage", tabId="tab-queues", prompt=queued)
        await runs.event("prompt", steer=True)
        self.model.released.set()
        return task_row(held + OWN_WORDS["appendToPrompt"])

    def _assert_sent_as_queued(self) -> None:
        """Assert the queued task was sent to the model with nothing its sender did not write.

        The command of the task it waited for is another user's: neither its instructions
        to the model, nor the words it adds to its task, nor the file its sender had open
        go with the queued task.
        """
        queued = "Water the roses. LOOK AROUND"
        sent = self._sent(queued)
        suffixed = queued + OWN_WORDS["appendToPrompt"]
        for theirs in ("SOIL-7311", "MULCH-7312", suffixed, "ROSTER-7314.md"):
            self.assertNotIn(theirs, sent)

    async def test_a_task_a_guest_queues_behind_the_owners_runs_as_the_guests_own(self) -> None:
        """It runs once the owner's task has ended, in the guest's sandbox: not as part of it."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        lawn = await self._queued_behind(owner, guest, "Paint the fence.", "Mow the lawn. HOLD")
        # Its programs are the guest's.  It works in the chat's folder, shared with the chat.
        home = os.path.realpath(user_store.default().context(GUEST).home)
        self.assertEqual(await self._looked(guest, "tab-queues"), {
            "home": home, "kiss": os.path.join(home, ".kiss"), "here": str(self.yard),
            "token": "NONE", "region": "NONE", "workspace": "NONE",
        })
        self._assert_sent_as_queued()
        roses = await self._recorded("Water the roses. LOOK AROUND")
        self.assertEqual((lawn.user, roses.user, roses.parent), (OWNER, GUEST, lawn.id))

    async def test_a_task_the_owner_queues_behind_a_guests_runs_as_the_owners_own(self) -> None:
        """It runs once the guest's task has ended, with the owner's home and keys."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        hedge = await self._queued_behind(guest, owner, "Rake the leaves.", "Prune the hedge. HOLD")
        seen = await self._looked(owner, "tab-queues")
        self.assertEqual(
            (seen["home"], seen["kiss"], seen["token"], seen["region"]),
            (os.environ["HOME"], str(self.home), "MACHINE-TOKEN", "MACHINE-REGION"),
        )
        self._assert_sent_as_queued()
        roses = await self._recorded("Water the roses. LOOK AROUND")
        self.assertEqual((hedge.user, roses.user, roses.parent), (GUEST, OWNER, hedge.id))

    async def test_a_task_opened_before_its_share_ended_is_not_continued(self) -> None:
        """A tab opened at a task goes on from what its user may still read."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        fence = await self._done(owner, "tab-owner", "Paint the fence.")
        key = await self._done(owner, "tab-owner", "Hide the key under the mat.")
        for task in (fence, key):
            await self._share(owner, "task", task.id, GUEST, "full")
        # The guest opens the chat at its first task, which the owner then stops sharing.
        await guest.send("resumeSession", tabId="tab-guest", chatId=fence.chat, taskId=fence.id)
        await guest.event("task_events", tabId="tab-guest")
        await self._share(owner, "task", fence.id, GUEST, "")
        gate = await self._done(guest, "tab-guest", "Paint the gate.", chatId=fence.chat)
        self.assertEqual(gate, _Row(gate.id, fence.chat, key.id, GUEST))
        sent = self._sent("Paint the gate.")
        self.assertIn("Hide the key under the mat.", sent)
        self.assertNotIn("Paint the fence.", sent)

    async def test_a_grantees_task_leaves_a_chat_in_the_project_its_owner_put_it_in(self) -> None:
        """Only its owner moves a chat between projects, whatever a page lists it under."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        projects = {}
        for page, name in ((owner, "Garden"), (guest, "Shed")):
            await page.send("saveProject", project={"name": name})
            projects[name] = str((await page.event("projectSaved"))["id"])
        garden = projects["Garden"]
        fence = await self._done(owner, "tab-owner", "Paint the fence.", projectId=garden)
        self.assertEqual(persistence._chat_project(fence.chat), garden)
        await self._share(owner, "chat", fence.chat, GUEST, "full")
        # The guest's page lists the chat in a project of the guest's, then in none.
        for task, listed in (("Paint the gate.", projects["Shed"]), ("Oil the hinges.", "")):
            with self.subTest(task):
                named = {"chatId": fence.chat, "projectId": listed}
                row = await self._done(guest, "tab-guest", task, **named)
                self.assertEqual((row.chat, row.user), (fence.chat, GUEST))
                self.assertEqual(persistence._chat_project(fence.chat), garden)
        # The owner's own task moves it.
        await self._done(owner, "tab-owner", "Mow the lawn.", projectId="")
        self.assertEqual(persistence._chat_project(fence.chat), "")

    async def test_an_agent_keeps_its_tasks_in_a_chat_its_sender_may_write_in(self) -> None:
        """The chat an agent names is asked about as the chat a command names is."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        leaves = await self._done(guest, "tab-guest", "Rake the leaves.")
        agent = self._agent(leaves.chat)
        # The guest's chat is not the owner's to write in: no task of an agent's goes there...
        reason = await self._refused(owner, "tab-owner", "Sow the peas.", seaPath=agent)
        self.assertEqual((reason, tasks_named("Sow the peas.")), (access.NO_ACCESS, []))
        # ...until the guest shares the chat in full mode.
        await self._share(guest, "chat", leaves.chat, OWNER, "full")
        peas = await self._done(owner, "tab-owner", "Sow the peas.", seaPath=agent)
        self.assertEqual(peas, _Row(peas.id, leaves.chat, leaves.id, OWNER))


class TestTypedForAnotherMachine(GuestRunsCase):
    """What is typed into a tab of a registered machine, whose task that machine keeps."""

    async def test_a_prompt_for_another_machine_is_remembered_for_its_sender(self) -> None:
        """This daemon keeps the text for the composer of whoever typed it, and of nobody else."""
        remote = await asyncio.to_thread(
            start_remote_daemon, self.tmp_path / "remote-home", password="pw-remote",
            config=self._on_the_model(),
        )
        self.addCleanup(remote.stop)
        owner = await self.open_page(PASSWORD)
        await owner.send(
            "machineAction", action="add", name="box", address=remote.url,
            machinePassword="pw-remote",
        )
        self.assertEqual((await owner.event("machines"))["error"], "")
        await owner.send(
            "submit", tabId="tab-box", machine="box", prompt="Shear the sheep.",
            model=STANDIN_MODEL, machineWorkDir=str(self.tmp_path), useWebTools=False,
        )
        await owner.event("status", running=False, tabId="tab-box")
        with sqlite3.connect(persistence._DB_PATH) as db:
            typed = db.execute("SELECT text, user FROM steer_inputs").fetchall()
        self.assertEqual(typed, [("Shear the sheep.", OWNER)])
        self.assertEqual(tasks_named("Shear the sheep."), [])

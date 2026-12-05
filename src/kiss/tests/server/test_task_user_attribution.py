# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: every task and every message is recorded with the user who sent it.

The daemon of ``users_harness`` runs its tasks for real, on a stand-in model
(an OpenAI-compatible endpoint on a real socket, ``parallel_agent_harness``),
and writes a history database of the test's own.  The owner's page gets in
with the remote password, a guest's with the session token of a user the
owner allowed.  A task that no signed-in person sent (the scheduler's, a
sub-task of one) is recorded without a user.
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any

from websockets.asyncio.client import connect

from kiss.agents.sorcar import cron_agent, local_endpoint, persistence, sea_commands
from kiss.server import agent_state
from kiss.tests.agents.sorcar.conftest import reset_sea_registry
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.conftest import (
    clear_agent_states,
    redirect_persistence,
    restore_persistence,
    sign_in,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    OfflineFastModel,
    StandInModelServer,
    finish_response,
    request_text,
    tool_call_response,
    tool_names,
)
from kiss.tests.server.test_task_runner_early_return_followups import _BLOCKING_DESCRIPTION
from kiss.tests.server.test_visitor_login import PASSWORD
from kiss.tests.server.users_harness import GUEST, OWNER, Page, UsersCase

QUESTIONS = ("Which colour?", "Which brush?", "When?")
"""What the agent of a task whose text says ``QUIZ`` asks, one question a step."""

SUBTASK = "Sort the nails. HOLD"
"""What the agent of a task whose text says ``DELEGATE`` has a sub-agent do."""

KEEPER = "keeper@example.net"
"""The account a registered machine of the tests is signed in to the tunnel server with."""

_STARTS_TASKS = '''"""Start two tasks on the daemon; the second says it is no cron run."""

import sys

from kiss.server import sorcar

endpoint_file, work_dir, who = sys.argv[1:]
common = {
    "work_dir": work_dir, "use_web_tools": False, "endpoint_file": endpoint_file, "timeout": 120,
}
sorcar.run(who + ": a script's task", **common)
sorcar.run(who + ": a channel's message", cron_job=False, **common)
'''
"""A script that starts tasks, as a cron command job may run one.

Its second task is sent as the tick of a messaging channel sends the task of a message it
found (``ChannelRunner._launch_task``): as no cron run.
"""


class _Model(StandInModelServer):
    """The model the daemon's tasks run on.

    The first call of a task whose text says ``HOLD`` waits until
    ``released`` is set (``holding`` is set meanwhile) and is answered with
    a shell command that does nothing.  The first calls of a task whose text
    says ``QUIZ`` ask the user :data:`QUESTIONS`.  The first call of a task
    whose text says ``DELEGATE`` starts a sub-agent on :data:`SUBTASK` (the
    daemon starts one on the task's own model for a task that asks for a
    sub-agent in so many words).  Every other call of a task ends it.
    """

    def __init__(self) -> None:
        """Start the endpoint on a free loopback port."""
        self.holding = threading.Event()
        self.released = threading.Event()
        super().__init__(self.answer)

    @property
    def settings(self) -> dict[str, Any]:
        """The settings that make a daemon run its tasks on this model."""
        return {
            "custom_endpoint": self.url, "custom_api_key": "k",
            "default_model": STANDIN_MODEL, "max_budget": 100,
        }

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        """Return the model's answer to the chat-completions *request*."""
        if "finish" not in tool_names(request):
            # The daemon's own question about a new task (is it a simple one?): any answer does.
            return tool_call_response("none", {})
        stepped = sum(message.get("role") == "tool" for message in request["messages"])
        if "QUIZ" in request_text(request) and stepped < len(QUESTIONS):
            return tool_call_response("ask_user_question", {"question": QUESTIONS[stepped]})
        if "HOLD" in request_text(request) and not stepped:
            self.holding.set()
            self.released.wait(120)
            return tool_call_response("Bash", {"command": "true", "description": "Nothing to do"})
        if "DELEGATE" in request_text(request) and not stepped:
            # The sub-agent is shown the task that started it: its own text says ``HOLD``.
            return tool_call_response("run_agent", {"task": SUBTASK})
        return finish_response("<p>Done.</p>")


def no_task_runs() -> bool:
    """Return whether every task thread has ended: each writes the history database."""
    return not any(
        state.task_thread is not None and state.task_thread.is_alive()
        for state in agent_state.snapshot()
    )


def task_rows() -> list[tuple[str, str, str]]:
    """Return the ``(id, text, user)`` of every task in the history database, oldest first."""
    with sqlite3.connect(persistence._DB_PATH) as db:
        return db.execute("SELECT id, task, user FROM task_history ORDER BY rowid").fetchall()


def task_users() -> dict[str, str]:
    """Return the ``user`` of every task in the history database, by the task's text.

    Fails when two tasks have one text: :func:`task_rows` tells those apart, by their ids.
    """
    rows = task_rows()
    users = {task: user for _, task, user in rows}
    assert len(users) == len(rows), f"tasks of one text: {rows}"
    return users


def task_events(task_id: str, kind: str) -> list[dict[str, Any]]:
    """Return the stored events of type *kind* of the task *task_id*, in order."""
    with sqlite3.connect(persistence._DB_PATH) as db:
        stored = db.execute(
            "SELECT event_json FROM events WHERE task_id = ? ORDER BY seq", (task_id,),
        ).fetchall()
    events = [json.loads(row[0]) for row in stored]
    return [event for event in events if event.get("type") == kind]


def stored_events(task: str, kind: str) -> list[dict[str, Any]]:
    """Return the stored events of type *kind* of the one task whose text is *task*, in order."""
    ids = [task_id for task_id, text, _ in task_rows() if text == task]
    assert len(ids) == 1, f"{len(ids)} tasks have the text {task!r}"
    return task_events(ids[0], kind)


class TaskUsersCase(UsersCase):
    """A daemon that runs its tasks on the stand-in model and keeps a history of the test's own."""

    def settings(self) -> dict[str, Any]:
        """Return the settings that make the daemon run its tasks on the stand-in model."""
        self.model = _Model()
        return self._on_the_model()

    def _on_the_model(self) -> dict[str, Any]:
        """Return the settings that make a daemon run its tasks on the stand-in model."""
        return self.model.settings

    async def asyncSetUp(self) -> None:
        """Give the daemon a history database of the test's own, then start it."""
        self.addCleanup(self.model.stop)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmp_path / "history"))
        self.enterContext(OfflineFastModel())
        await super().asyncSetUp()
        self.addAsyncCleanup(self._tasks_ended)

    async def _tasks_ended(self) -> None:
        """Wait until every task thread has ended: each writes the history database."""
        self.model.released.set()
        async with asyncio.timeout(120):
            while not no_task_runs():
                await asyncio.sleep(0.05)
        clear_agent_states()

    async def _run(self, page: Page, tab: str, prompt: str, **fields: Any) -> None:
        """Start the task *prompt* in the tab *tab* of *page*."""
        await page.send(
            "run", tabId=tab, prompt=prompt, model=STANDIN_MODEL, workDir=str(self.tmp_path),
            useWebTools=False, **fields,
        )

    async def _chat_of(self, page: Page, tab: str) -> str:
        """Return the chat the tab *tab* of *page* shows, once the page is told it shows one."""
        while True:
            told = await page.event("tabs_state")
            chats = {row["tabId"]: row["chatId"] for row in told["tabs"]}
            if chats.get(tab):
                return str(chats[tab])

    async def open_client(self) -> Page:
        """Open the connection of a program on the machine itself, which has the local token.

        The command line, the scheduler and an agent that dispatches a sub-task reach the
        daemon so (``daemon_client``).  It is sent the events of the tabs it names.
        """
        endpoint = local_endpoint.read_endpoint(self.tmp_path / "local-endpoint.json")
        assert endpoint is not None
        socket = await connect(
            endpoint.url, ssl=local_endpoint.client_ssl_context(endpoint), proxy=None,
            max_size=None, max_queue=None,
        )
        self.addAsyncCleanup(socket.close)
        client = Page(socket, "")
        await client.send("auth", token=endpoint.token)
        await client.event("auth_ok")
        return client


class TestTaskUserAttribution(TaskUsersCase):
    """Tasks and messages of the owner and of a guest, as ``history.db`` records them."""

    _rows = staticmethod(task_users)

    async def _recorded(self, task: str) -> str:
        """Return the ``user`` of the task whose text is *task*, once the history holds it."""
        async with asyncio.timeout(60):
            while task not in (rows := await asyncio.to_thread(self._rows)):
                await asyncio.sleep(0.05)
        return rows[task]

    def _prompts(self, task: str) -> list[dict[str, Any]]:
        """Return the stored ``prompt`` events of the task whose text is *task*, oldest first."""
        return self._stored(task, "prompt")

    _stored = staticmethod(stored_events)

    async def test_tasks_and_messages_are_recorded_with_their_sender(self) -> None:
        """Two users' tasks, and a message one typed into the other's running task."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)

        # The owner's task runs; the guest, then the owner, type a message into it.
        await self._run(owner, "tab-owner", "Paint the fence. HOLD")
        # Its prompt names the owner: as shown at once, and as the task then records it.
        for early in (True, None):
            shown = await owner.event("prompt", early=early)
            self.assertIn("Paint the fence. HOLD", shown["text"])
            self.assertEqual(shown["user"], OWNER)
        await asyncio.to_thread(self.model.holding.wait, 60)
        for page, user, text in ((guest, GUEST, "Blue, please."), (owner, OWNER, "The gate too.")):
            await page.send("appendUserMessage", tabId="tab-owner", prompt=text)
            typed = await owner.event("prompt", steer=True)
            self.assertEqual((typed["text"], typed["user"]), (text, user))
        self.model.released.set()
        await owner.event("status", running=False, tabId="tab-owner")

        # The guest's own task, with a `user` the page made up.
        await self._run(guest, "tab-guest", "Paint the gate.", user=OWNER)
        settings = await guest.event("task_settings", tabId="tab-guest")
        self.assertEqual(settings["settings"]["user"], GUEST)
        await guest.event("status", running=False, tabId="tab-guest")

        await self._tasks_ended()
        self.assertEqual(self._rows(), {"Paint the fence. HOLD": OWNER, "Paint the gate.": GUEST})
        fence = self._prompts("Paint the fence. HOLD")
        self.assertEqual(
            [(event["user"], event.get("steer")) for event in fence],
            [(OWNER, None), (GUEST, True), (OWNER, True)],
        )
        self.assertEqual([event["text"] for event in fence[1:]], ["Blue, please.", "The gate too."])
        self.assertEqual([event["user"] for event in self._prompts("Paint the gate.")], [GUEST])

    async def test_what_a_page_submits_is_recorded_with_its_sender(self) -> None:
        """A page's ``submit``, typed or spoken: a task, or a message to the running one."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        run = {"model": STANDIN_MODEL, "workDir": str(self.tmp_path), "useWebTools": False}

        # The guest submits a task.  A line the owner submits into its tab meanwhile is a
        # message to that task.
        await guest.send("submit", tabId="tab-guest", prompt="Sweep the yard. HOLD", **run)
        shown = await guest.event("prompt", early=None)
        self.assertEqual(shown["user"], GUEST)
        await asyncio.to_thread(self.model.holding.wait, 60)
        await owner.send("submit", tabId="tab-guest", prompt="The porch too.", **run)
        typed = await guest.event("prompt", steer=True)
        self.assertEqual((typed["text"], typed["user"]), ("The porch too.", OWNER))
        self.model.released.set()
        await guest.event("status", running=False, tabId="tab-guest")

        # What the guest says after the wake word is a task of the daemon's voice chat.
        await guest.send(
            "submit", tabId="tab-voice", prompt="Feed the hens.", voiceChat=True, **run,
        )
        tasks = ("Sweep the yard. HOLD", "Feed the hens.")
        self.assertEqual([await self._recorded(task) for task in tasks], [GUEST, GUEST])
        await self._tasks_ended()
        self.assertEqual(
            [(event["user"], event.get("steer")) for event in self._prompts(tasks[0])],
            [(GUEST, None), (OWNER, True)],
        )
        self.assertEqual([event["user"] for event in self._prompts(tasks[1])], [GUEST])

    async def test_an_answer_to_a_question_names_the_user_who_gave_it(self) -> None:
        """The answers to an agent's questions, as they are shown and as the task records them."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        await self._run(owner, "tab-owner", "Paint the shed. QUIZ")
        chat = await self._chat_of(owner, "tab-owner")

        # The guest opens the chat, in a tab of their own, and answers the first question of
        # the owner's task in its answer box.
        await owner.event("askUser", question=QUESTIONS[0])
        await guest.send("resumeSession", tabId="tab-guest", chatId=chat)
        asked = await guest.event("askUser", question=QUESTIONS[0], tabId="tab-guest")
        await guest.send(
            "userAnswer", tabId="tab-guest", answer="Green.", questionId=asked["questionId"],
        )
        for page in (owner, guest):
            answer = await page.event("tool_result", tool_name="ask_user_question")
            self.assertEqual((answer["content"], answer["user"]), ("Green.", GUEST))

        # The owner types the answer to the second one into the chat box.
        await owner.event("askUser", question=QUESTIONS[1])
        await owner.send("appendUserMessage", tabId="tab-owner", prompt="The wide one.")
        for page in (owner, guest):
            answer = await page.event("tool_result", tool_name="ask_user_question")
            self.assertEqual((answer["content"], answer["user"]), ("The wide one.", OWNER))

        # An answer given while the machine is signed out, when nobody has an address, names
        # nobody.
        asked = await owner.event("askUser", question=QUESTIONS[2])
        await owner.send("tunnelLogout")
        await owner.event("tunnelStatus")
        await owner.send(
            "userAnswer", tabId="tab-owner", answer="Tomorrow.", questionId=asked["questionId"],
        )
        answer = await owner.event("tool_result", tool_name="ask_user_question")
        self.assertEqual(answer["content"], "Tomorrow.")
        self.assertNotIn("user", answer)
        await owner.event("status", running=False, tabId="tab-owner")

        await self._tasks_ended()
        self.assertEqual(self._rows(), {"Paint the shed. QUIZ": OWNER})
        self.assertEqual(
            [
                (event["content"], event.get("user"))
                for event in self._stored("Paint the shed. QUIZ", "tool_result")
            ],
            [("Green.", GUEST), ("The wide one.", OWNER), ("Tomorrow.", None)],
        )

    async def test_a_sub_agent_runs_for_the_user_of_the_task_that_started_it(self) -> None:
        """The task an agent dispatches from the machine itself is its parent's user's."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        await self._run(guest, "tab-guest", "Tidy the shed. HOLD")
        parent = await guest.event("prompt", early=None)
        await asyncio.to_thread(self.model.holding.wait, 60)
        # An agent's dispatch reaches the daemon from the machine itself, as the owner does.
        agent = await self.open_local_page()
        await self._run(
            agent, "tab-sub", "Sort the nails.",
            parentTaskId=parent["taskId"], parentTabId="tab-guest",
        )
        # Its prompt names the guest: as shown at once, and as the task then records it.
        for early in (True, None):
            shown = await agent.event("prompt", tabId="tab-sub", early=early)
            self.assertEqual(shown["user"], GUEST, early)
        self.assertEqual(await self._recorded("Sort the nails."), GUEST)
        await self._tasks_ended()
        self.assertEqual([event["user"] for event in self._prompts("Sort the nails.")], [GUEST])

    async def test_a_registered_machine_records_a_task_with_the_user_who_sent_it(self) -> None:
        """A task a guest sends to a registered machine is that guest's in its history too."""
        remote = await asyncio.to_thread(
            start_remote_daemon, self.tmp_path / "remote-home", password="pw-remote",
            config=self._on_the_model(),
        )
        self.addCleanup(remote.stop)
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        await owner.send(
            "machineAction", action="add", name="box", address=remote.url,
            machinePassword="pw-remote",
        )
        self.assertEqual((await owner.event("machines"))["error"], "")
        await guest.send(
            "submit", tabId="tab-box", machine="box", prompt="Shear the sheep.",
            model=STANDIN_MODEL, machineWorkDir=str(self.tmp_path), useWebTools=False,
        )
        shown = await guest.event("prompt", tabId="tab-box", early=None)
        self.assertEqual(shown["user"], GUEST)
        await guest.event("status", running=False, tabId="tab-box")
        # The machine's daemon keeps the history of the task: this daemon lists it from there.
        await guest.send("getHistory")
        listed = (await guest.event("history"))["sessions"]
        self.assertEqual(
            [(row["title"], row["machine"], row["user"]) for row in listed],
            [("Shear the sheep.", "box", GUEST)],
        )

        # So is the sub-task that the agent of a task of the guest's here sends to the machine,
        # which does not have the parent's row.
        await self._run(guest, "tab-guest", "Count the sheep.")
        parent = await guest.event("prompt", tabId="tab-guest", early=None)
        await guest.event("status", running=False, tabId="tab-guest")
        agent = await self.open_local_page()
        await self._run(
            agent, "api-sub", "Dip the sheep.", machine="box",
            parentTaskId=parent["taskId"], parentTabId="tab-guest",
        )
        for early in (True, None):
            shown = await agent.event("prompt", tabId="api-sub", early=early)
            self.assertEqual(shown["user"], GUEST, early)
        await agent.event("status", running=False, tabId="api-sub")
        with sqlite3.connect(remote.home / "history.db") as db:
            there = dict(db.execute("SELECT task, user FROM task_history"))
        self.assertEqual(there, {"Shear the sheep.": GUEST, "Dip the sheep.": GUEST})

    async def test_tasks_queued_behind_a_running_one_are_their_senders(self) -> None:
        """Tasks one user queues behind another's running task are recorded with their sender."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        await self._run(owner, "tab-owner", "Mow the lawn. HOLD")
        running = await owner.event("prompt", early=None)
        await asyncio.to_thread(self.model.holding.wait, 60)
        await guest.send(
            "appendUserMessage", tabId="tab-owner", continueTaskId=running["taskId"],
            prompt="<task>Rake the leaves.</task><task>Water the roses.</task>",
        )
        await owner.event("prompt", steer=True)
        # The owner queues one behind the guest's.
        await owner.send("appendUserMessage", tabId="tab-owner", prompt="<task>Sow peas.</task>")
        await owner.event("prompt", steer=True)
        self.model.released.set()
        tasks = ("Mow the lawn. HOLD", "Rake the leaves.", "Water the roses.", "Sow peas.")
        users = (OWNER, GUEST, GUEST, OWNER)
        self.assertEqual([await self._recorded(task) for task in tasks], list(users))
        await self._tasks_ended()
        for task, user in zip(tasks[1:], users[1:]):
            self.assertEqual([event["user"] for event in self._prompts(task)], [user], task)

        # The history lists each task with its user, for the owner and for the guest alike.
        for page in (owner, guest):
            await page.send("getHistory")
            listed = (await page.event("history"))["sessions"]
            self.assertEqual(
                {row["title"]: row["user"] for row in listed}, dict(zip(tasks, users)),
            )

    async def test_messages_a_task_never_read_run_next_as_their_senders(self) -> None:
        """Messages typed into a run that ends without an agent step run next, as their senders'."""
        # A command whose help takes a while: its ``description()`` waits for the file
        # ``release``, and no agent step follows the answer.
        sea = self.tmp_path / "seas" / "slowhelp" / "slowhelp_sea.py"
        sea.parent.mkdir(parents=True)
        sea.write_text(_BLOCKING_DESCRIPTION, encoding="utf-8")
        (self.home / "SEAS.md").write_text(f"{sea.parent.parent}\n", encoding="utf-8")
        self.addCleanup(reset_sea_registry)
        sea_commands.refresh_registry()
        self.addCleanup((sea.parent / "release").write_text, "1", encoding="utf-8")
        owner = await self.open_page(PASSWORD)
        pages = {OWNER: owner, GUEST: await self.guest_page(owner)}

        # What the users type into the tab of each help meanwhile.
        typed = {
            "tab-1": [("Bins too.", GUEST), ("And the path.", OWNER)],
            "tab-2": [("Hens too.", GUEST), ("And the geese.", GUEST)],
            "tab-3": [("Pots too.", GUEST), ("And the pans.", OWNER), ("Then the lids.", GUEST)],
        }
        for tab, messages in typed.items():
            await self._run(owner, tab, "/slowhelp help")
            await owner.event("status", running=True, tabId=tab)
            for text, user in messages:
                await pages[user].send("appendUserMessage", tabId=tab, prompt=text)
                self.assertEqual((await owner.event("prompt", text=text))["user"], user)
        (sea.parent / "release").write_text("1", encoding="utf-8")

        # Each help is the owner's task.  The messages of its tab are the task after it, of the
        # user who typed first: what one user typed in a row is one prompt, and a message of
        # another user is a prompt of its own, recorded with its sender.
        stored = {**typed, "tab-2": [("Hens too.\n\nAnd the geese.", GUEST)]}
        tasks = [prompts[0][0] for prompts in stored.values()]
        recorded = [("/slowhelp help", OWNER)] * len(typed) + [(task, GUEST) for task in tasks]
        async with asyncio.timeout(60):  # until the history has each help and each tab's task
            while len(await asyncio.to_thread(task_rows)) < len(recorded):
                await asyncio.sleep(0.05)
        await self._tasks_ended()
        # A task's first prompt is its own, stored among what its chat ran before it: the task
        # is found by that text, and the messages after it are compared as they are stored.
        for tab, prompts in stored.items():
            with self.subTest(tab):
                events = self._prompts(prompts[0][0])
                texts = [prompts[0][0], *(event["text"] for event in events[1:])]
                self.assertEqual(list(zip(texts, [event["user"] for event in events])), prompts)
        # The helps have one text: each is told from the others by its id, and has its own prompt.
        rows = task_rows()
        self.assertCountEqual([(task, user) for _, task, user in rows], recorded)
        for help_id in (task_id for task_id, task, _ in rows if task == "/slowhelp help"):
            self.assertEqual(
                [event["user"] for event in task_events(help_id, "prompt")], [OWNER], help_id,
            )

    async def test_another_daemon_names_the_user_of_the_commands_it_forwards(self) -> None:
        """A daemon link's command keeps the user that daemon stamped it with; no other does."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        link = await self.open_page(PASSWORD, link=True)
        await self._run(link, "tab-link-1", "Feed the cat.", user="carol@peer.example")
        # A command that daemon did not stamp is the owner's, as any other of the connection,
        # unless that daemon says that nobody sent it: a task of its scheduler's.
        await self._run(link, "tab-link-2", "Feed the dog.")
        await self._run(link, "tab-link-3", "Feed the hens.", noUser=True)
        # Saying so of a task it names a user for changes nothing.
        await self._run(link, "tab-link-4", "Feed the pig.", user="carol@peer.example", noUser=True)
        # A guest who says it is a daemon link is still that guest.
        claimed = await self.open_page(guest.credential, "203.0.113.51", link=True)
        await self._run(claimed, "tab-claimed", "Feed the fish.", user=OWNER, noUser=True)
        recorded = {
            "Feed the cat.": "carol@peer.example", "Feed the dog.": OWNER, "Feed the hens.": "",
            "Feed the pig.": "carol@peer.example", "Feed the fish.": GUEST,
        }
        self.assertEqual({task: await self._recorded(task) for task in recorded}, recorded)

    async def test_a_task_the_scheduler_starts_has_no_user(self) -> None:
        """A cron job's tasks are nobody's; a person's at the machine itself are the owner's."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        endpoint = self.tmp_path / "local-endpoint.json"
        # A daemon's scheduler sends the tasks of its jobs to that daemon.
        self.addCleanup(
            setattr, cron_agent, "_daemon_endpoint_file", cron_agent._daemon_endpoint_file,
        )
        cron_agent._daemon_endpoint_file = str(endpoint)
        script = self.tmp_path / "starts_tasks.py"
        script.write_text(_STARTS_TASKS, encoding="utf-8")
        argv = [sys.executable, str(script), str(endpoint), str(self.tmp_path)]
        stored = {"schedule": "every 1d", "enabled": True, "next_run_at": time.time() + 3600}
        cron_agent.save_jobs([
            {"id": "tick", "name": "Tick", "command": shlex.join([*argv, "job"]), **stored},
            {"id": "clock", "name": "Clock", "prompt": "Wind the clock.", **stored},
            {"id": "day", "name": "Day", "prompt": "Greet the day.", "in_chat": True, **stored},
        ])
        # The owner starts each from the Schedule panel: it runs as the scheduler runs it.
        for job in ("tick", "clock", "day"):
            await owner.send("cronAction", jobId=job, action="run_now")
            self.assertEqual((await owner.event("cronJobs", action="run_now"))["error"], "")
            async with asyncio.timeout(300):
                while job in cron_agent.running_job_ids():
                    await asyncio.sleep(0.05)
        self.assertEqual(
            {job["id"]: job["last_status"] for job in cron_agent.load_jobs()},
            {"tick": "silent", "clock": "ok", "day": "ok"},
        )
        # The same script, run by a person at the machine's command line.
        by_hand = {name: value for name, value in os.environ.items() if name != "KISS_CRON_JOB"}
        await asyncio.to_thread(
            subprocess.run, [*argv, "hand"], env=by_hand, check=True, timeout=300,
        )
        # A page is a person's, whatever it writes: a guest's, and one open on the machine.
        local = await self.open_local_page()
        pages = ((guest, "tab-guest", "Oil the hinges."), (local, "tab-local", "Oil the lock."))
        for page, tab, task in pages:
            await self._run(page, tab, task, cronJob=True, noUser=True)
            await page.event("status", running=False, tabId=tab)

        await self._tasks_ended()
        rows = self._rows()
        clock = next(task for task in rows if task.endswith("Wind the clock."))
        self.assertEqual(rows, {
            "job: a script's task": "", "job: a channel's message": "", clock: "",
            "Greet the day.": "",
            "hand: a script's task": OWNER, "hand: a channel's message": OWNER,
            "Oil the hinges.": GUEST, "Oil the lock.": OWNER,
        })
        for task in ("job: a channel's message", clock, "Greet the day."):
            self.assertEqual([event.get("user") for event in self._prompts(task)], [None], task)
        # The task of a channel's message is no cron run, and still nobody's.
        with sqlite3.connect(persistence._DB_PATH) as db:
            cron = dict(db.execute("SELECT task, is_cron FROM task_history WHERE user = ''"))
        self.assertEqual(cron, {
            "job: a script's task": 1, "job: a channel's message": 0, clock: 1, "Greet the day.": 1,
        })

    async def test_a_sub_task_of_a_task_without_a_user_has_none(self) -> None:
        """What the agent of a scheduler's task dispatches is nobody's, on every machine."""
        home = self.tmp_path / "remote-home"
        sign_in(home, relay=self.relay.url, email=KEEPER)
        remote = await asyncio.to_thread(
            start_remote_daemon, home, password="pw-remote",
            config={**self._on_the_model(), "kiss_relay_url": self.relay.url},
        )
        self.addCleanup(remote.stop)
        owner = await self.open_page(PASSWORD)
        await owner.send(
            "machineAction", action="add", name="box", address=remote.url,
            machinePassword="pw-remote",
        )
        self.assertEqual((await owner.event("machines"))["error"], "")

        # The scheduler's task comes from the machine itself and says so (an in-chat job).
        client = await self.open_client()
        await self._run(client, "api-job", "Herd the sheep.", cronJob=True)
        parent = await client.event("prompt", tabId="api-job", early=None)
        self.assertNotIn("user", parent)
        await client.event("status", running=False, tabId="api-job")

        # What its agent dispatches comes the same way and says nothing of the scheduler: it
        # is its parent's user's, nobody's, as shown at once and as the task then records it.
        # On the registered machine too, whose daemon does not have the parent's row and
        # records its own owner for a command that names no user.
        subtask = {"parentTaskId": parent["taskId"], "parentTabId": "api-job"}
        for tab, task, where in (
            ("api-near", "Shear the sheep.", {}), ("api-far", "Dip the sheep.", {"machine": "box"}),
        ):
            await self._run(client, tab, task, **subtask, **where)
            for early in (True, None):
                shown = await client.event("prompt", tabId=tab, early=early)
                self.assertNotIn("user", shown, (tab, early))
            await client.event("status", running=False, tabId=tab)

        # A task without a parent, sent to that machine: the scheduler's is nobody's there
        # too, and one that a person starts at this machine's command line is that person's.
        for tab, task, said in (
            ("api-far-job", "Count the sheep.", {"cronJob": True}),
            ("api-far-hand", "Feed the sheep.", {}),
        ):
            await self._run(client, tab, task, machine="box", **said)
            await client.event("prompt", tabId=tab, early=None)
            await client.event("status", running=False, tabId=tab)

        await self._tasks_ended()
        self.assertEqual(self._rows(), {"Herd the sheep.": "", "Shear the sheep.": ""})
        with sqlite3.connect(remote.home / "history.db") as db:
            there = dict(db.execute("SELECT task, user FROM task_history"))
        self.assertEqual(
            there, {"Dip the sheep.": "", "Count the sheep.": "", "Feed the sheep.": OWNER},
        )

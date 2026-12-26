# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""The Task Info line's Max budget: on the daemon, and from the chat page in a browser.

On the wire, ``setTaskBudget`` changes what a running task may spend:
the daemon answers its sender with ``taskBudget``, publishes the task's
``task_settings`` again with the new budget and stores it on the task's
row.  A sub-agent's task takes a budget the same way, and what its
caller holds back for it follows.  A task started from the page with
``maxBudget`` runs under exactly that budget, whatever else names one.

In a browser (``TestBudgetInTheBrowser``: Chromium on the chat page the
daemon serves), an amount typed into the panel's Max budget row does
the same.  Typed while a task runs, it is that task's budget at once:
on every page that shows the task, in the task's record and for its
agent.  Typed before a task, it is the budget of the task the page
starts next, over the Settings sheet's and the project's.  Typed in a
sub-agent's tab, it is that sub-agent's alone.  What the row says of a
text that is no amount is tested without a browser, in
``src/kiss/webapp/test/taskPanelBudget.test.js``.

Not covered: the answer ``Could not save the task's budget: ...``.  It
needs a history database that cannot be written, a failing disk or
another process holding its write lock for the 30 s SQLite waits.

The daemon, its pages (clients of its WebSocket, and Chromium pages in
the browser tests), the history database and the task's agent are
real; the model is the scripted local endpoint of ``_Daemon``, which
holds a call until the test lets it go, so a command reaches a task
that is running.  A page in a browser that shows a running task has
the daemon run the task's update, whose agent asks that model too, so
the browser test that lets its task take a step keeps the task running
in a tool call instead.  What a changed budget does to the agent's
limit checks is covered by
``kiss.tests.agents.sorcar.test_budget_limit_integration``.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, expect, sync_playwright

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.agent_dispatch import _AGENT_JOBS_LOCK, live_agent_jobs, reserved_budget
from kiss.agents.sorcar.run_config import set_user_budget
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.task_runner import _pending_message_reruns, _prompt_of, _queue_message
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.agents.sorcar.conftest import reset_sea_registry, seed_seas_md
from kiss.tests.conftest import in_call, pick_in_strip
from kiss.tests.server.parallel_agent_harness import restore_env, tool_call_response
from kiss.tests.server.test_sent_file_previews import _Daemon
from kiss.tests.server.test_task_tags import _APPS_ANSWERED_JS
from kiss.tests.server.two_client_harness import Client
from kiss.tests.webapp.test_content_tab_file_links import _open_page

# A SEA that names a budget of its own and locks it.
_FRUGAL_SEA = """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def description(self):
        return 'frugal'

    def settings(self, settings):
        return settings | {'max_budget': 1.5, 'locked': ['max_budget']}
"""

INVALID = "The budget must be a number above zero."
NOT_RUNNING = "This task is not running: its budget cannot be changed."


def _row_budget(task_id: str) -> float:
    """The budget stored on the row of *task_id*."""
    row = th._get_db().execute(
        "SELECT max_budget FROM task_history WHERE id = ?", (task_id,),
    ).fetchone()
    return float(row[0])


def _budget_handlers() -> int:
    """How many threads are inside a ``setTaskBudget`` command right now."""
    return sum(in_call(thread, "_cmd_set_task_budget") for thread in threading.enumerate())


def _settings_budgets(events: list[dict[str, Any]]) -> list[float]:
    """The budget of each ``task_settings`` among *events*, in order."""
    return [e["settings"]["max_budget"] for e in events if e.get("type") == "task_settings"]


class _BudgetDaemon(_Daemon):
    """A daemon whose Settings sheet says $3 and whose model is held."""

    home_prefix = "kiss-task-budget-"

    def setUp(self) -> None:
        super().setUp()
        self.home.write_config(max_budget=3.0)
        self.model.hold()

    def start(self, page: Client, text: str, **fields: Any) -> str:
        """Submit *text* from *page*; return the task's id once its model call waits."""
        calls = len(self.model.requests)
        self.send(page, "submit", text, [], **fields)
        task = self.row(text)
        self.until(lambda: len(self.model.requests) > calls, "the held model call")
        return task

    def set_budget(self, page: Client, task: str, budget: object, **fields: Any) -> dict[str, Any]:
        """Send ``setTaskBudget`` from *page*; return the daemon's answer less its time stamp."""
        answered = len(page.of_type("taskBudget"))
        # ``json.dumps`` writes NaN and Infinity as the daemon's parser reads them.
        page.send({"type": "setTaskBudget", "taskId": task, "maxBudget": budget, **fields})
        answers: list[dict[str, Any]] = self.until(
            lambda: page.of_type("taskBudget")[answered:], f"the answer to {budget!r}",
        )
        return {key: value for key, value in answers[0].items() if key != "ts"}

    def queue(self, page: Client, text: str, **fields: Any) -> None:
        """Send the ``<task>`` message *text* behind the task *page* runs; return once it waits."""
        self.send(page, "appendUserMessage", text, [], **fields)
        self.wait(page, "prompt", text=text)

    def dispatch(self, text: str) -> str:
        """Let the waiting agent call ``run_agent`` on *text*; return the sub-task's id."""
        calls = len(self.model.requests)
        self.model.script = [tool_call_response("run_agent", {"task": text})]
        self.model.step()
        self.until(lambda: len(self.model.requests) > calls, "the sub-agent's model call")
        # The History list, which ``row`` reads, leaves a sub-agent's task out.
        row = th._get_db().execute("SELECT id FROM task_history WHERE task = ?", (text,)).fetchone()
        return str(row[0])


class TestBudgetOfARunningTask(_BudgetDaemon):
    """``setTaskBudget`` for a task that waits for its model."""

    def test_the_task_takes_the_budget_and_its_record_follows(self) -> None:
        a = self.page("a")
        task = self.start(a, "count the files")
        state = agent_state.get(task)
        assert state is not None
        agent = state.agent
        chat_id = self.wait(a, "clear")["chat_id"]
        first = self.wait(a, "task_settings", taskId=task)["settings"]
        self.assertEqual(first["max_budget"], 3.0)
        b = self.second_device("b", a)
        self.model.script = [
            tool_call_response("Bash", {"command": "echo hi", "description": "say hi"}),
        ]
        self.assertEqual(
            self.set_budget(a, task, 7.5),
            {"type": "taskBudget", "taskId": task, "maxBudget": 7.5},
        )
        # Every page that shows the task gets its settings again, whole,
        # with a record that calls the budget a default no more; the
        # answer is the sender's alone.
        self.assertIn("max_budget", first["defaulted"])
        changed = {
            **first, "max_budget": 7.5,
            "defaulted": [key for key in first["defaulted"] if key != "max_budget"],
        }
        self.until(lambda: len(a.of_type("task_settings", taskId=task)) == 2, "the settings")
        self.assertEqual(a.of_type("task_settings", taskId=task)[1]["settings"], changed)
        self.assertEqual(self.wait(b, "task_settings", taskId=task)["settings"], changed)
        self.assertEqual(b.of_type("taskBudget"), [])
        self.assertEqual(_row_budget(task), 7.5)
        # The agent's next step is under the new budget.
        self.model.release()
        self.until(lambda: a.of_type("status", running=False), "the end of the run")
        self.assertIn("/$7.50", json.dumps(self.model.requests[1]["messages"][-1]))
        # The task's end keeps it, and a replay ends on it.
        self.assertEqual(_row_budget(task), 7.5)
        self.assertEqual(_settings_budgets(self.persisted(task, "task_settings")), [3.0, 7.5])
        c = self.page("c")
        c.send({"type": "resumeSession", "chatId": chat_id, "taskId": task, "tabId": c.tab_id})
        replay = self.wait(c, "task_events", task_id=task)
        self.assertEqual(_settings_budgets(replay["events"])[-1], 7.5)
        # A task that has ended has no budget to change: not once the
        # daemon has forgotten its run, and not in the moment before,
        # when its agent has ended it and the run is still registered.
        refused = {"type": "taskBudget", "taskId": task, "maxBudget": None, "error": NOT_RUNNING}
        self.assertEqual(self.set_budget(a, task, 9), refused)
        state.agent = agent
        agent_state.register(state)
        self.addCleanup(agent_state.unregister, task, state)
        self.assertEqual(self.set_budget(a, task, 9), refused)
        self.assertEqual(_row_budget(task), 7.5)

    def test_what_is_not_a_budget_is_refused_with_the_budget_in_force(self) -> None:
        a = self.page("a")
        task = self.start(a, "count the files")
        for refused in ("12", True, 0, -1, None, float("nan"), float("inf"), 10**400, [5]):
            self.assertEqual(
                self.set_budget(a, task, refused),
                {"type": "taskBudget", "taskId": task, "maxBudget": 3.0, "error": INVALID},
                refused,
            )
        # A daemon that forwards the command for a page of its own knows
        # the answer to its request by the number it stamped on it.
        self.assertEqual(self.set_budget(a, task, 0, generation=7)["generation"], 7)
        self.assertEqual(
            self.set_budget(a, "no-such-task", 5),
            {"type": "taskBudget", "taskId": "no-such-task", "maxBudget": None,
             "error": NOT_RUNNING},
        )
        self.assertEqual(len(a.of_type("task_settings", taskId=task)), 1)
        self.assertEqual(_row_budget(task), 3.0)


class TestBudgetOfATaskStartedFromThePage(_BudgetDaemon):
    """``maxBudget`` on the message that starts a task is that task's budget."""

    def settings_of(self, page: Client, task: str) -> dict[str, Any]:
        """The settings the task *task* published first."""
        settings: dict[str, Any] = self.wait(page, "task_settings", taskId=task)["settings"]
        return settings

    def test_it_beats_the_settings_sheet_and_the_project(self) -> None:
        project = th._save_project("", "Garden", "", {"max_budget": 9.0})
        a = self.page("a")
        task = self.start(a, "count the files", maxBudget=4.25, projectId=project)
        self.assertEqual(self.settings_of(a, task)["max_budget"], 4.25)
        self.assertEqual(_row_budget(task), 4.25)
        system_prompt = str(self.model.requests[0]["messages"][0]["content"])
        self.assertIn("Max budget (USD): $4.25", system_prompt)
        # Without one the project's budget is the task's, as before.
        self.model.release()
        self.until(lambda: a.of_type("status", running=False), "the end of the run")
        self.model.hold()
        b = self.page("b")
        other = self.start(b, "count them again", projectId=project)
        self.assertEqual(self.settings_of(b, other)["max_budget"], 9.0)

    def test_it_beats_the_budget_a_sea_names_and_locks(self) -> None:
        reset_sea_registry()
        self.addCleanup(reset_sea_registry)
        seed_seas_md(Path(self.tmpdir) / "user-seas", "frugal", _FRUGAL_SEA)
        a = self.page("a")
        task = self.start(a, "/frugal count the files", maxBudget=4.25)
        settings = self.settings_of(a, task)
        self.assertEqual(settings["max_budget"], 4.25)
        # The record calls it neither the SEA's nor a default.
        self.assertNotIn("max_budget", settings.get("pinned", {}))
        self.assertNotIn("max_budget", settings.get("defaulted", []))
        # A command queued behind the task is a run of its own once the
        # task is over: under the budget its message was sent with, and
        # under the SEA's when the tab's pick was cleared before.
        self.queue(a, "<task>/frugal sort them</task>", maxBudget=6)
        self.queue(a, "<task>/frugal name them</task>")
        self.model.release()
        second, third = self.row("/frugal sort them"), self.row("/frugal name them")
        self.assertEqual(self.settings_of(a, second)["max_budget"], 6.0)
        self.assertEqual(self.settings_of(a, third)["max_budget"], 1.5)

    def test_a_task_queued_behind_a_running_one_runs_under_its_own(self) -> None:
        a, b = self.page("a"), self.page("b")
        first = self.start(a, "count the files")
        self.queue(a, "<task>sort them</task>", maxBudget=6)
        self.queue(a, "<task>name them</task>")
        other = self.start(b, "count them again", maxBudget=4.25)
        self.queue(b, "<task>sort them again</task>")
        self.model.release()
        second, third = self.row("sort them"), self.row("name them")
        self.assertEqual(self.settings_of(a, second)["max_budget"], 6.0)
        # Its record calls that budget no default; the run's own does.
        self.assertNotIn("max_budget", self.settings_of(a, second)["defaulted"])
        for task in (first, third):
            self.assertEqual(self.settings_of(a, task)["max_budget"], 3.0)
            self.assertIn("max_budget", self.settings_of(a, task)["defaulted"])
        # The budget set for one task is not that of a task queued behind
        # it without one: the tab's pick was cleared before it was sent.
        self.assertEqual(self.settings_of(b, other)["max_budget"], 4.25)
        self.assertNotIn("max_budget", self.settings_of(b, other)["defaulted"])
        again = self.settings_of(b, self.row("sort them again"))
        self.assertEqual(again["max_budget"], 3.0)
        self.assertIn("max_budget", again["defaulted"])

    def leave_unread(
        self, page: Client, *messages: tuple[str, float | None], **fields: Any,
    ) -> None:
        """Run a task under $4.25 in the tab of *page* and play its end with *messages* unread.

        An agent reads what is typed before its last step; what comes
        later stays on the run's state, and the daemon runs it as the
        tab's next task when the run is over.  That end is played here
        with *messages*, each a text and the budget it was sent with,
        for a run whose command also carried *fields*.
        """
        self.send(page, "submit", "count the files", [], maxBudget=4.25)
        self.wait(page, "status", running=False)
        finished = {
            "type": "run", "tabId": page.tab_id, "workDir": self.repo, "model": "", **fields,
        }
        set_user_budget(finished, 4.25)
        left = AgentState("finished")
        for text, budget in messages:
            sent = {"type": "appendUserMessage", "prompt": text, "maxBudget": budget}
            _queue_message(left, _prompt_of(sent))
        self.server._agent_server._redispatch_leftover_prompts(
            finished, _pending_message_reruns(left),
        )

    def test_messages_no_agent_read_are_the_next_task_under_their_own(self) -> None:
        reset_sea_registry()
        self.addCleanup(reset_sea_registry)
        seed_seas_md(Path(self.tmpdir) / "user-seas", "frugal", _FRUGAL_SEA)
        self.model.release()
        a, b, c = self.page("a"), self.page("b"), self.page("c")
        # Messages of one sender are one task, under the budget of the last one sent with one.
        self.leave_unread(a, ("sort them", 6), ("name them", None))
        joined = self.row("sort them\n\nname them")
        self.assertEqual(self.settings_of(a, joined)["max_budget"], 6.0)
        # A message sent with none goes on under the budget of the run it was for.
        self.leave_unread(b, ("name them again", None))
        self.assertEqual(self.settings_of(b, self.row("name them again"))["max_budget"], 4.25)
        # A ``<task>`` message sent with none is under no budget of its
        # user's: the one its SEA names is bounded as for any other run.
        self.leave_unread(c, ("<task>/frugal name them</task>", None), budgetCap=1.0)
        self.assertEqual(self.settings_of(c, self.row("/frugal name them"))["max_budget"], 1.0)


class TestBudgetOfASubAgentsTask(_BudgetDaemon):
    """``setTaskBudget`` for the task a running task gave to a sub-agent."""

    def test_what_its_caller_holds_for_it_follows(self) -> None:
        # A task of this daemon sends its ``run_agent`` calls where this names.
        self.addCleanup(restore_env, "KISS_SORCAR_LOCAL", os.environ.get("KISS_SORCAR_LOCAL"))
        os.environ["KISS_SORCAR_LOCAL"] = self.endpoint_file
        a = self.page("a")
        caller = self.start(a, "have a sub-agent count the files", maxBudget=10)
        state = agent_state.get(caller)
        assert state is not None
        agent = state.agent
        sub = self.dispatch("count the files with a sub-agent of your own")
        # The sub-agent got half of what its caller had left, which the
        # caller's job holds back from the sub-agents it starts later.
        self.assertAlmostEqual(_row_budget(sub), 5.0, places=4)
        self.assertEqual(reserved_budget(live_agent_jobs(agent)), _row_budget(sub))
        # A change is the task's budget and what its caller holds for it,
        # together.  One sent from another page while the first is between
        # the two (it waits here for the caller's jobs, which this thread
        # holds) waits its turn: taken at once, it would be whole before
        # the first, which then left the caller holding the older amount.
        b = self.page("b")
        with _AGENT_JOBS_LOCK:
            a.send({"type": "setTaskBudget", "taskId": sub, "maxBudget": 9.0})
            self.until(lambda: _row_budget(sub) == 9.0, "the first change")
            b.send({"type": "setTaskBudget", "taskId": sub, "maxBudget": 4.0})
            # Both changes are inside the command now: the first parked on
            # the caller's jobs, the second on its turn behind it.
            self.until(lambda: _budget_handlers() == 2, "the second change to compete")
            self.assertEqual(_row_budget(sub), 9.0)
        self.assertEqual(self.wait(a, "taskBudget")["maxBudget"], 9.0)
        self.assertEqual(self.wait(b, "taskBudget")["maxBudget"], 4.0)
        self.assertEqual(reserved_budget(live_agent_jobs(agent)), _row_budget(sub))
        self.assertEqual(
            self.set_budget(a, sub, 2.0), {"type": "taskBudget", "taskId": sub, "maxBudget": 2.0},
        )
        self.assertEqual(_row_budget(sub), 2.0)
        self.assertEqual(reserved_budget(live_agent_jobs(agent)), 2.0)
        self.assertEqual(_row_budget(caller), 10.0)
        # The caller's own budget is another matter: nothing is held for it.
        self.assertEqual(self.set_budget(a, caller, 12.0)["maxBudget"], 12.0)
        self.assertEqual(reserved_budget(live_agent_jobs(agent)), 2.0)
        # What the sub-agent hands on is half of what its new budget leaves.
        self.assertAlmostEqual(_row_budget(self.dispatch("name the files")), 1.0, places=4)
        self.model.release()
        self.until(lambda: a.of_type("status", running=False), "the end of the run")
        self.assertEqual(live_agent_jobs(agent), [])
        # The result its caller reads names the budget it ended under.
        self.assertIn("budget=$2.00", json.dumps(self.model.requests[-1]["messages"][-1]))


# The value of the Max budget row once no change of it awaits the daemon's answer.
_VALUE = '#meta-max-budget .meta-budget-value[aria-busy="false"]'


class TestBudgetInTheBrowser(_BudgetDaemon):
    """An amount typed into the Max budget row of the chat page, in Chromium on this daemon."""

    def setUp(self) -> None:
        super().setUp()
        playwright = sync_playwright().start()
        self.addCleanup(playwright.stop)
        self.browser = playwright.chromium.launch(args=["--ignore-certificate-errors"])
        self.addCleanup(self.browser.close)
        # What the pages threw: nothing, by the end of a test.
        self.errors: list[str] = []

    def start_daemon(self) -> None:
        """Serve the daemon on a loopback port: the private one of ``_Daemon`` serves no page."""
        self.loop = asyncio.new_event_loop()
        self.loop_thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.loop_thread.start()
        self.addCleanup(self._stop_loop)
        # Port 0: the listener takes the port the kernel gives it, read back once bound.
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=0, local_endpoint_file=self.endpoint_file, work_dir=self.repo,
        )
        self.addCleanup(self._shutdown_server)
        self.run_on_loop(self.server.start_async(), timeout=60)
        self.base_url = f"https://127.0.0.1:{self.server.port}"
        self.addCleanup(self.join_tasks)
        # The updates a page has the daemon run for the tasks it shows are threads whose
        # agents write to the history, and nothing else waits for them.  Registered here,
        # the wait runs once the model answers every call and before the tasks are joined.
        self.addCleanup(self.until, lambda: not any(
            thread.name.startswith("task-update-") for thread in threading.enumerate()
        ), "the end of the tasks' updates")

    def open_chat(self) -> Page:
        """Open the chat page in a browser of its own."""
        page: Page = _open_page(self.browser, self)[1]
        page.set_viewport_size({"width": 1400, "height": 900})
        page.on("pageerror", lambda error: self.errors.append(str(error)))
        # The page asked for its Connectors subpanel on connecting, and the daemon answers
        # once its probe of the apps, a subprocess, has ended: a daemon stopped before that
        # leaves the probe running.
        self.addCleanup(page.wait_for_function, _APPS_ANSWERED_JS, timeout=60000)
        return page

    def shows(self, page: Page, amount: str) -> None:
        """Wait until the Max budget row of *page* shows *amount* and awaits no answer."""
        expect(page.locator(_VALUE)).to_have_text(amount, timeout=60000)

    def type_budget(self, page: Page, amount: str) -> None:
        """Press the value of the Max budget row of *page*, type *amount* and press Enter.

        The row is one of the Task Info line of the chat on screen, which stands folded
        in each transcript until its reader opens it: at the head of the welcome page of
        a chat with no task yet, among the lines of a task after that.
        """
        if page.locator("#task-info.collapsed").count():
            page.locator("#task-info > .tc-h").click()
        page.locator(_VALUE).click()
        # The box that opens has the keyboard, and its amount is selected: typing replaces it.
        page.keyboard.type(amount)
        page.keyboard.press("Enter")

    def test_an_amount_typed_while_a_task_runs_is_its_budget_at_once(self) -> None:
        a = self.page("a")
        task = self.start(a, "count the files", maxBudget=4.25)
        # A page that shows a running task has the daemon run the task's update, and the
        # agent of that asks this model too: of two calls that wait, the one let go could
        # be its.  So the task's call, the only one while no page is open, is answered
        # with a Bash call that lasts until a file exists, and the model answers every
        # call from here on: the update's with ``finish``.
        gate = Path(self.tmpdir) / "gate"
        self.addCleanup(gate.touch)
        self.model.script = [tool_call_response("Bash", {
            "command": f"until [ -e '{gate}' ]; do sleep 0.1; done; echo over",
            "description": "Wait for the test",
        })]
        self.model.release()
        self.until(lambda: not self.model.script, "the answer to the waiting call")
        # Two browsers of the user show the task: under its own budget, not the sheet's $3.
        one, two = self.open_chat(), self.open_chat()
        for page in (one, two):
            self.shows(page, "$4.25")
        self.type_budget(one, "7.5")
        # Neither page reloads: the one that asked has the daemon's answer, the other
        # the settings the daemon published again.
        for page in (one, two):
            self.shows(page, "$7.50")
        self.assertEqual(_row_budget(task), 7.5)
        # The agent that was told $4.25 at its start takes its next step under $7.50.
        gate.touch()
        step: list[dict[str, Any]] = self.until(lambda: [
            request["messages"] for request in self.model.requests
            if str(request["messages"][-1]["content"]).startswith("over\n")
        ], "the agent's next step")[0]
        self.assertIn("Max budget (USD): $4.25", str(step[0]["content"]))
        self.assertRegex(str(step[-1]["content"]), r"Budget: \$[\d.]+/\$7\.50,")
        self.assertEqual(self.errors, [])

    def test_an_amount_typed_before_a_task_beats_the_settings_sheet_and_the_project(self) -> None:
        project = th._save_project("", "Garden", "", {"max_budget": 9.0})
        page = self.open_chat()
        # What the chat's next task would run under: the Settings sheet's budget, and its
        # project's once it is in one.
        self.shows(page, "$3.00")
        pick_in_strip(page, "chat-project", project)
        self.shows(page, "$9.00")
        self.type_budget(page, "4.25")
        self.shows(page, "$4.25")
        page.fill("#task-input", "count the files")
        page.press("#task-input", "Enter")
        task = self.row("count the files")
        # Its agent was told the user's amount, and its model call waits: the task runs.
        self.until(lambda: [
            request for request in self.model.requests
            if "Max budget (USD): $4.25" in str(request["messages"][0]["content"])
        ], "the agent's first call")
        events = self.persisted(task, "task_settings")
        self.assertEqual(_settings_budgets(events), [4.25])
        settings = events[0]["settings"]
        # Its record calls that no default, and the task is in the project all the same.
        self.assertNotIn("max_budget", settings["defaulted"])
        self.assertEqual(th._chat_project(settings["chat_id"]), project)
        self.assertEqual(_row_budget(task), 4.25)
        # The row says it of that task (the panel shows the start of its id and
        # keeps the whole one), which runs under it still.
        expect(page.locator("#meta-task-id")).to_have_attribute(
            "data-insert-id", task, timeout=60000,
        )
        self.shows(page, "$4.25")
        state = agent_state.get(task)
        assert state is not None and state.agent is not None
        self.assertEqual(state.agent.running_budget(task), 4.25)
        self.assertEqual(self.errors, [])

    def test_an_amount_typed_in_a_sub_agents_tab_is_that_sub_agents_alone(self) -> None:
        # A task of this daemon sends its ``run_agent`` calls where this names.
        self.addCleanup(restore_env, "KISS_SORCAR_LOCAL", os.environ.get("KISS_SORCAR_LOCAL"))
        os.environ["KISS_SORCAR_LOCAL"] = self.endpoint_file
        a = self.page("a")
        caller = self.start(a, "have a sub-agent count the files", maxBudget=10)
        state = agent_state.get(caller)
        assert state is not None and state.agent is not None
        agent = state.agent
        sub = self.dispatch("count the files with a sub-agent of your own")
        page = self.open_chat()
        self.shows(page, "$10.00")
        # The sub-agent's tab, under its caller's: it got half of what the caller had left.
        page.locator(f'.chat-tab[data-tab-id$="__sub_{sub}"]').click()
        self.shows(page, "$5.00")
        self.type_budget(page, "2")
        self.shows(page, "$2.00")
        self.assertEqual(_row_budget(sub), 2.0)
        self.assertEqual(reserved_budget(live_agent_jobs(agent)), 2.0)
        # The caller's own budget is as it was: its agent's, its record's and, back on
        # its tab, its row's.
        self.assertEqual(agent.running_budget(caller), 10.0)
        self.assertEqual(_row_budget(caller), 10.0)
        page.locator(f'.chat-tab[data-tab-id="{a.tab_id}"]').click()
        self.shows(page, "$10.00")
        self.assertEqual(self.errors, [])

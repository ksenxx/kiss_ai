# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Every connected app reaches an agent through ``app_tool_search`` and ``app_tool_call``.

Driven end to end: the two tools as an agent holds them
(:func:`~kiss.agents.third_party_agents.app_tools.make_app_tools`), the
real status probe in its subprocess, the real connectors in the test's
own KISS home, one whole ``SorcarAgent`` run against a scripted
OpenAI-compatible endpoint, and a task run by the daemon's task runner,
which is what hands a run the two tools.  Slack is the app that is signed in, with
two accounts: its Web API is a local server
(``KISS_SLACK_BASE_URL``, which this process and the probe's subprocess
read), and the token a request carries tells which account's tool sent
it.

A build that fails after the probe called the account signed in has no
real cause to bring about here (a connector builds its tool list
without connecting), so :func:`connected_apps` is handed a status that
names an app this installation does not have.  Its guest rule
(``caller_runs_connector``) and the catalog of each user of one pair
are exercised where a guest exists,
``singularity/tests/agents/third_party_agents/test_guest_app_tools.py``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas.base.base_sea import APP_TOOL_NAMES, WorkerSea
from kiss.agents.sorcar import sea_commands
from kiss.agents.sorcar.mcp_tool_search import DeferredTools
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.agents.third_party_agents.app_tools import connected_apps, make_app_tools
from kiss.agents.third_party_agents.slack import slack_sea
from kiss.tests.agents.third_party_agents.recording_http import recording_server
from kiss.tests.agents.third_party_agents.test_recent_messages import (
    _match,
    _Slack,
    _SlackHandler,
)
from kiss.tests.core.test_default_max_steps import _all_text, _ScriptedServer
from kiss.tests.server.parallel_agent_harness import STANDIN_MODEL, tool_call_response
from kiss.tests.server.pause import Pause, on_thread
from kiss.tests.server.test_worktree_tools_e2e import _ScriptedRun

_SLACK_TOOLS = sorted(tool.__name__ for tool in slack_sea.SlackChannelBackend().get_tool_methods())
_FIND_FIRST = "Find the tool with app_tool_search first."
_FINISH = ("finish", {"success": True, "is_continue": False, "summary_in_html": "<p>done</p>"})


@pytest.fixture
def slack(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Slack]:
    """Slack's stand-in, which the Slack tools of this process and the status probe call."""
    with recording_server(_SlackHandler, _Slack) as server:
        monkeypatch.setenv("KISS_SLACK_BASE_URL", server.base_url)
        yield server


def _searched_with(slack: _Slack) -> list[str]:
    """The ``Authorization`` header of every ``search.messages`` call Slack received."""
    return [
        request["authorization"]
        for request in slack.requests
        if request["path"].endswith("search.messages")
    ]


def _texts(result: str) -> list[str]:
    """The texts of the messages a ``search_messages`` tool returned."""
    return [message["text"] for message in json.loads(result)["messages"]]


def _run_agent(server: _ScriptedServer, work_dir: Path, **run: Any) -> None:
    """Run a whole :class:`SorcarAgent` task on the model calls *server* scripts, then stop it."""
    try:
        SorcarAgent("test-app-tools").run(
            model_name="gpt-4o-mini",
            prompt_template="Find what Slack says about the parser, then finish.",
            work_dir=str(work_dir),
            model_config=server.model_config(),
            web_tools=False,
            verbose=False,
            **run,
        )
    finally:
        server.stop()


def test_a_search_lists_the_apps_and_a_call_runs_the_tool_of_its_account(slack: _Slack) -> None:
    search, call = make_app_tools()
    assert (search.__name__, call.__name__) == ("app_tool_search", "app_tool_call")
    # Signed in after the tools were made: the apps are looked at when first asked for.
    slack_sea._save_token("xoxp-home")
    slack_sea._save_token("xoxp-work", workspace="work")
    listing, _, absent = search("").partition("\nNot connected: ")
    assert listing.splitlines() == [
        "The connected apps and their tools:",
        "Slack (15): " + ", ".join(f"slack__{name}" for name in _SLACK_TOOLS),
        "Slack (work) (15): " + ", ".join(f"slack_work__{name}" for name in _SLACK_TOOLS),
        "Name tools exactly, or describe what you need, in app_tool_search.",
    ]
    assert "gmail, " in absent and "slack" not in absent
    assert absent.endswith('or a task does through run_agent(agent="<app>")).')

    # Keywords find a tool; of two equal matches the default account's comes first.
    found = search("slack search messages", limit=1)
    head, definition, tail = found.split("\n\n")
    assert head == "Showing 1 of 30 matches; name a tool exactly or raise limit for the others."
    name, arguments = definition.split("\narguments: ")
    assert name == "slack__search_messages: Slack: Search for messages across the workspace."
    schema = json.loads(arguments)
    assert schema["required"] == ["query"]
    assert schema["properties"]["count"] == {
        "type": "integer", "description": "Number of results to return (1-100). Default: 20.",
    }
    assert tail == "Run one with app_tool_call(name, arguments)."
    assert search("slack work search messages", limit=1).split("\n\n")[1].startswith(
        "slack_work__search_messages: Slack (work): Search for messages"
    )

    # Each tool works on its own account, with arguments as an object or as JSON text.
    slack.matches = [_match(1.0, "The home parser fix")]
    slack.matches_of = {"Bearer xoxp-work": [_match(2.0, "The work parser fix")]}
    assert _texts(call("slack__search_messages", {"query": "parser"})) == ["The home parser fix"]
    assert _texts(call("slack_work__search_messages", '{"query": "parser"}')) == [
        "The work parser fix"
    ]
    assert _searched_with(slack) == ["Bearer xoxp-home", "Bearer xoxp-work"]

    # A tool whose definition was not asked for is not run: the call returns the definition.
    unloaded = call("slack__list_users")
    assert unloaded.startswith(
        "Not run: the definition of slack__list_users was not loaded. Here it is; call "
        "app_tool_call again with arguments that match it.\n\n"
        "slack__list_users: Slack: List users in the Slack workspace.\narguments: {"
    )
    assert [request["path"] for request in slack.requests if "users" in request["path"]] == []
    assert call("slack__search_mesages").startswith(
        "Error: 'slack__search_mesages' is not a tool of a connected app. "
        "Closest: slack__search_messages, slack_work__search_messages, "
    )
    assert call("zzz") == f"Error: 'zzz' is not a tool of a connected app. {_FIND_FIRST}"


def test_a_search_that_finds_nothing_looks_at_the_apps_again(slack: _Slack) -> None:
    search, call = make_app_tools()
    nothing = search("slack post message")
    assert nothing.startswith(
        "No tool of a connected app matches 'slack post message'. No app is connected.\n"
        "Not connected: bluebubbles, brave, "
    )
    assert ", slack, " in nothing
    # The user signs in while the task runs: the same tools find the app.
    slack_sea._save_token("xoxp-home")
    slack_sea._save_token("xoxp-work", workspace="work")
    assert "\n\nslack__post_message: Slack: " in search("slack post message")
    assert "Slack (work) (15): " in search("zzz")
    # Both definitions are given.  The work account is signed out, and the next look
    # (a search with no match) drops its tools; what stays keeps its definition.
    search("slack__search_messages slack_work__search_messages")
    slack_sea._clear_token("work")
    assert "Slack (work)" not in search("")
    assert _texts(call("slack__search_messages", {"query": "parser"})) == []
    assert call("slack_work__search_messages", {"query": "parser"}).startswith(
        "Error: 'slack_work__search_messages' is not a tool of a connected app. Closest: "
    )
    assert _searched_with(slack) == ["Bearer xoxp-home"]
    # Signed in again, the tool runs: the agent still holds the definition it was given.
    slack_sea._save_token("xoxp-work-again", workspace="work")
    assert "Slack (work) (15): " in search("")
    assert _texts(call("slack_work__search_messages", {"query": "parser"})) == []
    assert _searched_with(slack) == ["Bearer xoxp-home", "Bearer xoxp-work-again"]


def test_a_definition_given_while_the_apps_are_looked_at_again_stays_given(slack: _Slack) -> None:
    """Two tool calls of one response: one returns a definition, the other finds nothing."""
    slack_sea._save_token("xoxp-home")
    search, call = make_app_tools()
    search("")
    searching = threading.Thread(target=search, args=("slack__search_messages",))
    # The search has its catalog and has not yet returned the definition from it...
    with Pause(DeferredTools.search.__code__, partial(on_thread, searching)) as chosen:
        searching.start()
        assert chosen.paused.wait(10)
        # ...when the other search replaces that catalog.
        assert search("zzz").startswith("No tool of a connected app matches 'zzz'. ")
        chosen.release()
        searching.join(10)
    assert not chosen.expired and not searching.is_alive()
    assert _texts(call("slack__search_messages", {"query": "parser"})) == []
    assert _searched_with(slack) == ["Bearer xoxp-home"]


def test_a_workspace_that_is_no_account_name_has_tools_a_search_can_name(slack: _Slack) -> None:
    """Slack keeps a workspace under any folder name; a search splits names at spaces."""
    tokens = {"work team": "xoxp-work-team", "team work": "xoxp-team-work"}
    for workspace, token in tokens.items():
        slack_sea._save_token(token, workspace=workspace)
    search, call = make_app_tools()
    listing = search("")
    for workspace in tokens:
        digest = hashlib.sha256(workspace.encode()).hexdigest()[:16]
        name = f"slack_{workspace.replace(' ', '-')}-{digest}__search_messages"
        assert f"Slack ({workspace}) (15): " in listing and f", {name}, " in listing
        # Named exactly, the tool is the one returned, and it works on its workspace.
        assert search(name, limit=1).startswith(
            f"{name}: Slack ({workspace}): Search for messages across the workspace.\n"
        )
        assert _texts(call(name, {"query": "parser"})) == []
    assert _searched_with(slack) == [f"Bearer {token}" for token in tokens.values()]


def test_a_look_that_fails_says_so_and_the_next_search_looks_again(
    slack: _Slack, monkeypatch: pytest.MonkeyPatch
) -> None:
    slack_sea._save_token("xoxp-home")
    search, call = make_app_tools()
    # No interpreter starts from this PYTHONHOME: the probe's subprocess dies before it answers.
    monkeypatch.setenv("PYTHONHOME", os.devnull)
    # A call is the first to ask here, and looks at the apps itself.
    assert call("slack__list_users") == (
        f"Error: 'slack__list_users' is not a tool of a connected app. {_FIND_FIRST}"
    )
    failed = "The apps could not be looked at just now (the status probe failed). Try again."
    assert search("slack users") == failed
    monkeypatch.delenv("PYTHONHOME")
    assert "slack__list_users: Slack: List users" in search("slack users")


def test_an_app_that_cannot_be_built_hides_no_other(
    slack: _Slack, caplog: pytest.LogCaptureFixture
) -> None:
    slack_sea._save_token("xoxp-home")
    statuses: list[dict[str, Any]] = [
        # Signed in, says the probe, but this installation has no such connector.
        {"name": "nosuchapp", "label": "No such app", "authenticated": True,
         "accounts": ["default"]},
        # The probe could not tell (a constructor that hung): nothing is built.
        {"name": "brave", "label": "Brave Search", "authenticated": None, "accounts": []},
        # Of the two accounts the probe named, one was signed out since: it has no tools.
        {"name": "slack", "label": "Slack", "authenticated": True, "accounts": ["gone", "default"]},
        {"name": "gmail", "label": "Gmail", "authenticated": False, "accounts": []},
    ]
    with caplog.at_level(logging.WARNING):
        apps, absent = connected_apps(statuses)
    assert [(app.name, [tool.__name__ for tool in app.tools]) for app in apps] == [
        ("Slack", [f"slack__{name}" for name in _SLACK_TOOLS]),
    ]
    assert absent == ["nosuchapp", "brave", "gmail"]
    assert [record.getMessage() for record in caplog.records] == [
        "the tools of app nosuchapp cannot be built"
    ]
    assert "ModuleNotFoundError" in caplog.text


def test_an_agent_run_reads_an_app_with_two_tools_and_no_definition_of_the_apps(
    slack: _Slack, tmp_path: Path
) -> None:
    """A whole run: the app's definition arrives as a tool result, the toolset never changes."""
    slack_sea._save_token("xoxp-home")
    slack.matches = [_match(1.0, "The parser fix is merged")]
    read = ("app_tool_call", {"name": "slack__search_messages", "arguments": {"query": "parser"}})
    # The first call is written without the definition: answered with it, not run.
    server = _ScriptedServer([read, read, _FINISH])
    _run_agent(server, tmp_path, app_tools=make_app_tools)
    first, second, third = server.request_bodies[:3]
    names = [tool["function"]["name"] for tool in first["tools"]]
    assert APP_TOOL_NAMES <= set(names) and not [name for name in names if "slack" in name]
    assert first["tools"] == second["tools"] == third["tools"]
    assert "Search for messages across the workspace" not in _all_text(first)
    assert "Not run: the definition of slack__search_messages was not loaded." in _all_text(
        second["messages"]
    )
    assert "The parser fix is merged" in _all_text(third["messages"])
    assert _searched_with(slack) == ["Bearer xoxp-home"]


def test_a_restricted_run_is_told_of_the_app_tools_only_where_it_holds_them(tmp_path: Path) -> None:
    """The note of a restricted profile names the run's tools: no app tool no daemon handed in."""
    shell = ["Bash", "Read", "bash_job", "run_commands_parallel"]
    for builder, told in ((make_app_tools, sorted([*shell, *APP_TOOL_NAMES])), (None, shell)):
        server = _ScriptedServer([_FINISH])
        _run_agent(server, tmp_path, tool_profile="shell+apps", app_tools=builder)
        request = server.request_bodies[0]
        note = f"has only these tools plus finish: {', '.join(told)}. Rules above"
        assert note in _all_text(request["messages"])
        offered = {tool["function"]["name"] for tool in request["tools"]}
        assert offered == {*told, "finish"}


def test_a_worker_and_a_channel_agent_hold_no_app_tools(slack: _Slack) -> None:
    """A channel agent may be answering what a third party wrote: it works on its own service."""
    slack_sea._save_token("xoxp-home")
    assert WorkerSea().tools(make_app_tools()) == []
    # Slack's own run, as the daemon folds its toolset: the worker's ``tools`` first.
    sea = sea_commands.load_sea(Path(slack_sea.SlackAgent().sea_path))
    names = {tool.__name__ for tool in sea_commands.base_tools([sea], make_app_tools())}
    assert "search_messages" in names and not names & APP_TOOL_NAMES


class TestADaemonTaskHoldsTheAppTools(_ScriptedRun):
    """The daemon hands each task it runs the two app tools, where its tool profile keeps them."""

    script = [tool_call_response("app_tool_search", {"query": ""})]

    def setUp(self) -> None:
        super().setUp()
        self.offered: list[set[str]] = []

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        self.offered.append({tool["function"]["name"] for tool in request["tools"]})
        return super()._respond(request)

    def _task(self, tab: str, **fields: Any) -> None:
        self.server._run_task({
            "type": "run", "tabId": tab, "prompt": "List my apps.", "model": STANDIN_MODEL,
            "workDir": str(self.repo), "isParallel": False, "useWebTools": False,
            "classifyTasks": False, "maxBudget": 5.0, "modelConfig": self.standin.model_config,
            **fields,
        })

    def test_a_task_looks_at_the_apps_and_a_read_only_task_is_not_offered_them(self) -> None:
        self._task("apps-tab")
        asked, answered = self.offered
        assert APP_TOOL_NAMES <= asked and asked == answered
        # The search ran in the task: its answer, for a home where nobody signed in.
        assert "No app is connected.\nNot connected: bluebubbles, brave, " in self.requests[1]
        self._task("review-tab", toolProfile="review")
        assert len(self.offered) == 3 and not APP_TOOL_NAMES & self.offered[2]

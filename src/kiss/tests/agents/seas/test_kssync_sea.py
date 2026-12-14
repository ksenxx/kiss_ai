# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of ``/kssync`` (:mod:`kiss.agents.seas.kssync.kssync_sea`).

The agent-level test types ``/kssync this machine only`` into a tab of a
real local daemon (with the real ``box`` daemon registered as a machine,
see :class:`TwoDaemonsCase`) on the scripted model: ``/sync`` commits,
merges and pushes a real git clone, ``/sync_history_and_memory`` reports,
and ``/install`` reports that ``box`` has no ssh login, each as a real
sub-task of its own, in that order, after the machine check found that
``box`` answers.  What the machine check does for a machine that does
not answer is tested with the tool (``test_reregister.py``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kiss.agents.seas.kssync import kssync_sea as sea
from kiss.agents.seas.kssync.kssync_sea import KssyncSea
from kiss.agents.seas.kssync.reregister import reregister_machines
from kiss.agents.seas.sync import sync_sea
from kiss.tests.agents.seas.conftest import commit, git, hermetic_git_env, remote_and_clones
from kiss.tests.agents.seas.sea_contract import assert_worker_contract, tool_names, tool_results
from kiss.tests.server.test_run_agent_machine import (
    TwoDaemonsCase,
    _call,
    _DelegatingModel,
    _finish,
)

EVERY = "every registered machine"
"""The task the system prompt gives the history-sync and install steps."""


def test_sea_methods_follow_the_contract() -> None:
    """The three steps' budgets and timeouts add up; the machine check is the one tool added."""
    agent = KssyncSea()
    assert agent.tools([print]) == [print, reregister_machines]
    assert agent.system_prompt("ASSEMBLED") == sea.SYSTEM_PROMPT
    # The machine check comes before the sync.
    assert sea.SYSTEM_PROMPT.index("`reregister_machines()`") < sea.SYSTEM_PROMPT.index(
        '`run_agent(agent="sync"'
    )
    assert sea.SYSTEM_PROMPT.count(f'task="{EVERY}"') == 2
    assert agent.prompt("  this machine only ") == (
        f"{sea.PROMPT}\n\nMessage for /sync: this machine only"
    )
    assert agent.prompt("").endswith("\n\nMessage for /sync: (empty)")
    # No machine registered: /sync $2, /sync_history_and_memory $1, /install $1, own $1;
    # 3600 s for each step without a timeout, /install's 3600 + 600, ten minutes more.
    assert_worker_contract(
        sea,
        agent,
        {"tool_profile": "agents", "max_budget": 5.0, "timeout": 12000, "locked": ["tool_profile"]},
    )
    assert "/sync, then /sync_history_and_memory, then /install" in agent.description()


class TestKssync(TwoDaemonsCase):
    """``/kssync`` checks the machines, then runs its three SEAs in turn."""

    async def asyncSetUp(self) -> None:
        env = pytest.MonkeyPatch()
        self.addCleanup(env.undo)
        hermetic_git_env(env)
        await super().asyncSetUp()

    async def test_the_three_steps_run_in_order_as_sub_tasks(self) -> None:
        mine, colleague = remote_and_clones(Path(self.tmpdir), "mine", "colleague")
        pushed = commit(colleague, "colleague", {"a.txt": "a\n"})
        git(colleague, "push", "-q", "origin", "main")
        (mine / "d.txt").write_text("left uncommitted here\n", encoding="utf-8")
        _DelegatingModel.script = [
            _call("reregister_machines"),
            _call("run_agent", agent="sync", task=sync_sea.THIS_MACHINE_ONLY),
            _call("git_sync", repo=str(mine), ref="origin/main"),
            _finish("<p>sync: committed d.txt, merged and pushed.</p>"),
            _call("run_agent", agent="sync_history_and_memory", task=EVERY),
            _finish("<p>history and memory already in sync.</p>"),
            _call("run_agent", agent="install", task=EVERY),
            _call("install_on_machines"),
            _finish("<p>install: box has no ssh login.</p>"),
            _finish("<p>/sync ok, /sync_history_and_memory ok, /install failed on box.</p>"),
        ]
        tab = "tab-kssync"
        prompt = f"/kssync {sync_sea.THIS_MACHINE_ONLY}"
        seen, child = await self._delegate(tab, prompt=prompt, work_dir=str(mine))
        self.assertTrue(child, f"no new_tab; the model saw {_DelegatingModel.tool_results}")
        result = next(m for m in seen if m["type"] == "result" and m.get("tabId") == tab)
        self.assertIn("/install failed on box", json.dumps(result))
        spawned = [m for m in seen if m["type"] == "new_tab" and m.get("parent_tab_id") == tab]
        self.assertEqual(len(spawned), 3, spawned)

        # /sync really ran here: d.txt committed on top of the colleague's commit, pushed.
        head = git(mine, "rev-parse", "HEAD")
        self.assertEqual(git(mine, "ls-remote", "origin", "refs/heads/main").split()[0], head)
        self.assertEqual(git(mine, "rev-parse", "HEAD^2"), pushed)
        self.assertEqual(git(mine, "status", "--porcelain"), "")

        requests = _DelegatingModel.requests
        self.assertEqual(len(requests), 10)
        first = requests[0]
        self.assertTrue(first["messages"][0]["content"].startswith(sea.SYSTEM_PROMPT))
        self.assertIn(f"Message for /sync: {sync_sea.THIS_MACHINE_ONLY}", json.dumps(first))
        self.assertLessEqual({"reregister_machines", "run_agent", "finish"}, tool_names(first))
        self.assertNotIn("Bash", tool_names(first))
        # Each sub-task is the SEA it names, with its own system prompt.
        self.assertTrue(requests[2]["messages"][0]["content"].startswith(sync_sea.SYSTEM_PROMPT))
        self.assertIn("install_on_machines", tool_names(requests[7]))
        self.assertIn("box (no ssh): FAILED: registered by URL", tool_results(requests[8])[0])
        checked, *reports = tool_results(requests[9])
        # The machine check ran first, in the daemon, and found the box answering.
        self.assertTrue(
            checked.startswith("Dialled 1 registered machine(s): 1 answered, 0 did not.\n"),
            checked,
        )
        self.assertEqual(len(reports), 3, reports)
        for report, name, text in zip(
            reports,
            ("sync", "sync_history_and_memory", "install"),
            ("committed d.txt", "already in sync", "no ssh login"),
            strict=True,
        ):
            self.assertIn(f"ran: {name} ", report)
            self.assertIn(text, report)

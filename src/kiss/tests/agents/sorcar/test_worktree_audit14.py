# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 14: a pending warning reaches the user on every run.

BUG-64: ``ChatSorcarAgent.run()`` used to drop the pending
    ``_merge_conflict_warning`` whenever the run did not go through a
    worktree (not a git repo, detached HEAD, setup failure): the warning
    was only broadcast on the worktree success path.  The warning is now
    flushed by ``_begin_task`` before the first model step, on every run.

BUG-65 (gone, no test here): ``AgentServer._new_chat`` used to call
    ``tab.agent.new_chat()``, whose ``_release_worktree`` auto-committed
    and squash-merged while a merge review was in progress.
    ``_new_chat`` no longer touches the tab's agent: ``newChat`` always
    names a freshly minted tab id.

RED-8 (done): ``GitWorktreeOps.manual_merge_branch`` and
    ``ManualMergeResult`` were dead code and have been removed.
"""

from __future__ import annotations

from pathlib import Path

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve
from kiss.tests.server.parallel_agent_harness import CapturePrinter


def test_pending_warning_flushed_once_on_a_run_outside_a_repo(tmp_path: Path) -> None:
    """A run in a non-repository directory broadcasts the pending warning once."""
    agent = ChatSorcarAgent("t")
    agent.add_warning("Stash pop failed — run git stash pop.")
    printer = CapturePrinter()
    with serve([finish_body("<p>ok</p>", prompt_tokens=10)]) as (url, _requests):
        agent.run(
            prompt_template="x",
            model_name=MODEL,
            work_dir=str(tmp_path),
            printer=printer,
            model_config={"base_url": url, "api_key": "local"},
            max_budget=1.0,
        )

    messages = [e.get("message", "") for e in printer.events_of_type("warning")]
    assert [m for m in messages if "Stash pop failed" in m] == [
        "Stash pop failed — run git stash pop."
    ], messages
    assert agent._merge_conflict_warning is None

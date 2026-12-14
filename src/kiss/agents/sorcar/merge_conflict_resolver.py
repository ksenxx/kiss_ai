# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Resolve a conflicted worktree merge with the merge SEA.

:meth:`~kiss.agents.sorcar.sorcar_agent.SorcarAgent.commit_and_merge`
(the agent's tool) and the server's Merge button pass
:func:`resolve_merge_conflict` to
:meth:`~kiss.agents.sorcar.sorcar_agent.SorcarAgent.merge`
as the ``conflict_resolver``; ``_do_merge`` calls it after the squash
merge returned :attr:`~kiss.agents.sorcar.git_worktree.MergeResult.CONFLICT`.
The branch is re-applied with the conflict markers left in the tree,
the ``merge`` SEA (``src/kiss/agents/seas/merge/merge_sea.py``) runs
in-process as a sub-agent of the task whose merge failed (so the run
shows up as a nested tab and its spend is attributed to that task
through :func:`~kiss.agents.sorcar.sorcar_agent._attribute_sub_usage`),
and the resolved, staged result is verified and committed here.  Any
failure restores the clean tree and reports CONFLICT again, so the
manual-resolution message and branch preservation apply unchanged.

The SEA is loaded by its registered command name (``merge``) through
:func:`~kiss.agents.sorcar.agent_dispatch.resolve_agent`, never
imported: ``kiss.agents.sorcar`` must not import ``kiss.agents.seas``
(see the layering invariants).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.git_worktree import GitWorktree, GitWorktreeOps, MergeResult
from kiss.core.tool_interrupt import call_without_injection

logger = logging.getLogger(__name__)

MergeAgentRunner = Callable[[Any, str, Path], None]
"""``(parent_agent, prompt, repo)``: run the merge agent on *repo*."""

CONFLICT_TASK_OPENING = "Repository: "
"""How :func:`conflict_task` starts: among a task's side-channel history rows, a resolver run."""


def conflict_task(
    repo: Path,
    branch: str,
    original_branch: str,
    conflicted_files: list[str],
    task_prompt: str | None = None,
) -> str:
    """Return the task text of one conflict-resolution run of the merge SEA.

    Args:
        repo: The repository whose checkout holds the conflicted merge.
        branch: The task branch being merged in (the "theirs" side).
        original_branch: The branch checked out in *repo* (the "ours"
            side).
        conflicted_files: Repository-relative paths still unmerged.
        task_prompt: The prompt of the task that produced *branch*, so
            the agent knows what the incoming changes were meant to
            do, or ``None``.

    Returns:
        The task text.
    """
    files = "\n".join(f"- {path}" for path in conflicted_files)
    lines = [
        f"{CONFLICT_TASK_OPENING}{repo}",
        f"Checked-out branch (ours, HEAD): {original_branch}",
        f"Incoming task branch (theirs): {branch}",
        "",
        "A squash merge of the task branch into the checked-out branch stopped "
        "with conflicts in these files:",
        files,
    ]
    if task_prompt:
        lines += [
            "",
            "The task branch was produced by an agent working on this task:",
            "<task>",
            task_prompt.strip(),
            "</task>",
        ]
    return "\n".join(lines)


def run_merge_sea(parent_agent: Any, prompt: str, repo: Path) -> None:
    """Run the merge SEA in-process as a sub-agent of *parent_agent*.

    The child is a :class:`~kiss.agents.sorcar.chat_sorcar_agent.ChatSorcarAgent`
    stamped like a ``run_parallel`` child (``_tab_id`` /
    ``_subagent_info``), so the frontend opens it as a nested tab of the
    parent's tab and its history row nests under the parent's.  It uses
    the parent's model unless the SEA defines ``model()``, the SEA's
    system prompt as its base prompt, and the SEA's budget cap.  Its
    spend is attributed to *parent_agent* whatever way the run ends.

    Args:
        parent_agent: The agent of the task whose merge conflicted.
        prompt: The task text (:func:`conflict_task`), shaped by the
            merge SEA's ``prompt``.
        repo: The repository root holding the conflicted merge.

    Raises:
        RuntimeError: When the ``merge`` SEA cannot be resolved.
    """
    from kiss.agents.sorcar.agent_dispatch import dispatch_epoch, model_snapshot, resolve_agent
    from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
    from kiss.agents.sorcar.sea_commands import evaluate_sea, load_sea
    from kiss.agents.sorcar.sorcar_agent import (
        _attribute_sub_usage,
        _live_agent_usage,
        _notify_subagent_done,
        _persisted_task_id,
        launch_model_config,
        subagent_parent_tab_id_of,
    )

    resolved = resolve_agent("merge", str(repo))
    if isinstance(resolved, str):
        raise RuntimeError(resolved)
    printer = getattr(parent_agent, "printer", None)
    parent_task_id = _persisted_task_id(parent_agent)
    # The tab the chat pages show the parent under — for a sub-agent
    # parent its ``{parent}__sub_{task}`` tab, never its synthetic id.
    parent_tab_id = subagent_parent_tab_id_of(parent_agent)
    sub_tab_id = f"task-{parent_task_id or parent_tab_id}__merge"
    merge = evaluate_sea([load_sea(Path(resolved[0]))], prompt)
    merge_settings = merge.settings
    # One snapshot of the parent's model, configuration and record of whose
    # endpoint that is (its ``set_model`` may be running): the record was
    # made by the read that configured the parent, this launch is later.
    parent_model, parent_config, stated = model_snapshot(parent_agent)
    model_name = str(merge_settings.get("model") or parent_model)
    agent = ChatSorcarAgent("Merge conflict resolver")
    model_config, agent._launch_owns_endpoint = launch_model_config(
        model_name, parent_config if model_name == parent_model else None, stated,
    )
    agent._tab_id = sub_tab_id
    # A side channel like the task-update child: its work is the
    # resolved merge in the parent's repo.
    agent._subagent_info = {
        "parent_task_id": parent_task_id,
        "parent_tab_id": parent_tab_id,
        "reviewer": False,
        "side_channel": True,
    }
    # Bind the attribution to the parent's usage epoch of NOW: an
    # interactive merge can finish after the parent reset for its
    # next task, whose budget must not absorb this one's spend.
    epoch = dispatch_epoch(parent_agent)
    try:
        agent.run(
            prompt_template=merge.prompt,
            model_name=model_name,
            work_dir=str(repo),
            printer=printer,
            max_budget=merge_settings["max_budget"],
            model_config=model_config,
            system_prompt_hook=merge.system_prompt_hook,
            tools_hook=merge.tools_hook,
            llm_call_hook=merge.llm_call_hook,
            tool_call_hook=merge.tool_call_hook,
            llm_response_hook=merge.llm_response_hook,
            web_tools=merge_settings["use_web_tools"],
            use_memory=merge_settings["use_memory"],
            compaction=merge_settings.get("compaction", True),
        )
    finally:
        try:
            budget, tokens, steps = _live_agent_usage(agent)
            _attribute_sub_usage(parent_agent, budget, tokens, steps, epoch=epoch)
        finally:
            # Whatever the accounting did (a Stop can land in reading the
            # spend or in the attribution's lock wait): without
            # ``subagentDone`` every surface watching the parent keeps
            # the resolver's tab open, spinner and all.
            if printer is not None:
                _notify_subagent_done(
                    printer, _persisted_task_id(agent), sub_tab_id, model_name,
                    parent_tab_id,
                )


def _abort_into(taken_back: list[bool], repo: Path, before: str, head_before: str) -> None:
    """Take the conflicted merge back; add to *taken_back* whether it is (:func:`_take_back`)."""
    taken_back.append(GitWorktreeOps.abort_conflicted_merge(repo, before, head_before))


def _take_back(taken_back: list[bool], repo: Path, before: str, head_before: str) -> bool:
    """Take the conflicted merge back, once and to the end, before a Stop goes on.

    :meth:`~kiss.agents.sorcar.git_worktree.GitWorktreeOps.abort_conflicted_merge`
    forgets the merge before it restores its files: cut short it leaves
    the conflict in the user's checkout.  The runner's Stop is
    therefore held while it runs
    (:func:`~kiss.core.tool_interrupt.call_without_injection`), one
    raised before it has run starts it again, and the Stop is raised
    once it has returned.  It is not run a second time: by then it
    knows of no merge, nor of the branch the merge began on, and would
    end a git operation the user began on another branch.

    Args:
        taken_back: What ``abort_conflicted_merge`` returned, once it
            has; empty before.  One list for the whole of a
            :func:`resolve_merge_conflict`, whose two exits both come
            here.

    Returns:
        Whether the merge is taken back (what ``abort_conflicted_merge`` returned).
    """
    stop: KeyboardInterrupt | None = None
    while not taken_back:
        try:
            call_without_injection(_abort_into, taken_back, repo, before, head_before)
        except KeyboardInterrupt as raised:
            stop = raised
    if stop is not None:
        raise stop
    return taken_back[0]


def resolve_merge_conflict(
    parent_agent: Any,
    wt: GitWorktree,
    user_prompt: str | None,
    task_result: str | None,
    run_agent: MergeAgentRunner = run_merge_sea,
) -> MergeResult:
    """Re-apply a conflicted branch, resolve it with the merge SEA, commit.

    Implements the ``conflict_resolver`` callback of
    :meth:`~kiss.agents.sorcar.sorcar_agent.SorcarAgent.merge`
    (the first four parameters are its contract).  Must be called with
    the repository checked out on ``wt.original_branch`` and clean (the
    state ``_do_merge`` is in after a CONFLICT), under the same locks.
    A checkout that has left ``wt.original_branch`` since, or that holds
    a git operation of the user's (a cherry-pick
    sequence, say), conflicts or changes to tracked files (theirs, or a
    merge left in place around a file they saved meanwhile or that
    could not be reset) is not touched.

    Args:
        parent_agent: The agent of the task whose merge conflicted; the
            merge agent's spend is attributed to it.
        wt: The worktree whose branch is being merged.
        user_prompt: The task prompt, for the agent and the commit message.
        task_result: The task result summary, for the commit message.
        run_agent: Runs the merge agent (``(parent_agent, prompt, repo)``);
            :func:`run_merge_sea` by default.  Tests pass scripted
            resolvers here.

    Returns:
        :attr:`MergeResult.SUCCESS` when the branch is merged and
        committed, :attr:`MergeResult.MERGE_FAILED` when the resolved
        merge could not be committed and is taken back, otherwise
        :attr:`MergeResult.CONFLICT`: with the merge taken back, with
        it left in place where git refused to (a warning says what the
        checkout holds), or with a checkout that was not touched.  A
        merge is taken back by its own paths
        (:meth:`~kiss.agents.sorcar.git_worktree.GitWorktreeOps.abort_conflicted_merge`):
        a file the user saved elsewhere while the agent ran stays.
    """
    repo = wt.repo_root
    before = GitWorktreeOps.status_porcelain(repo)
    if GitWorktreeOps.operation_in_progress(repo) or any(
        not line.startswith("??") for line in before.splitlines()
    ):
        # The cleanup below ends any sequence and resets every path the
        # merge writes: what is there before the merge is the user's, or
        # what a merge that could not be taken back left.
        return MergeResult.CONFLICT
    head_before = GitWorktreeOps.head_sha(repo) or ""
    taken_back: list[bool] = []  # what the rollback returned, once it has run
    try:
        # Inside the ``try``: a Stop can land after git applied the
        # conflicting change but before this call returns, or as an
        # unresolved merge is about to be taken back, and only the
        # handler below restores the tree.
        conflicted = GitWorktreeOps.begin_conflicted_merge(
            repo, wt.branch, wt.baseline_commit, onto=wt.original_branch,
        )
        if conflicted is None:
            return MergeResult.CONFLICT
        if conflicted:
            prompt = conflict_task(
                repo, wt.branch, wt.original_branch or "", conflicted, user_prompt,
            )
            try:
                run_agent(parent_agent, prompt, repo)
            except Exception:
                logger.warning(
                    "merge agent failed for branch %s", wt.branch, exc_info=True,
                )
        result = GitWorktreeOps.finish_conflicted_merge(
            repo, wt.branch, conflicted, head_before,
            user_prompt=user_prompt, task_result=task_result,
        )
        if result != MergeResult.SUCCESS:
            logger.warning(
                "the merge of branch %s ended as %s; taking it back", wt.branch, result.value,
            )
            if not _take_back(taken_back, repo, before, head_before):
                result = MergeResult.CONFLICT
    except BaseException:
        _take_back(taken_back, repo, before, head_before)
        raise
    return result

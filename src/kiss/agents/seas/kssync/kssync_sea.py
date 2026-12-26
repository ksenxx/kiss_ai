# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``/kssync``: sync code, sync history between dev installs, then reinstall in place.

``/sync`` gets the user's message (``/kssync this machine only``,
``/kssync upstream/dev``). On a development install only, a second
blocking sub-task runs ``/sync_history_and_memory``, which checks
each peer's install before sharing anything. The final step runs
``install.sh`` here and on the registered ssh machines, preserving
each install's own mode. A failed step does not stop the next one.

Before syncing code, the run dials every registered machine and
registers again the ones that no longer answer
(:func:`~kiss.agents.seas.kssync.reregister.reregister_machines`), so
``/sync`` is not stopped by a registry entry that went stale, and
introduces again the machines that one of them lost.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from kiss.agents.seas.base.base_sea import ALLOW, Verdict, WorkerSea, refuse
from kiss.agents.seas.install.install_sea import INSTALL_TIMEOUT_SECONDS, SEARCH_TIMEOUT_SECONDS
from kiss.agents.seas.kssync.reinstall import reinstall_machines
from kiss.agents.seas.kssync.reregister import reregister_machines
from kiss.agents.seas.sync.sync_sea import SyncSea
from kiss.agents.seas.sync_history_and_memory.sync_history_and_memory_sea import (
    NOT_A_DEV_INSTALL,
    SyncHistoryAndMemorySea,
)
from kiss.core.config import dev_install

OWN_BUDGET_USD = 1.0
"""What this run may spend besides the sub-tasks' own budgets."""

DEFAULT_SUBTASK_TIMEOUT_SECONDS = 3600
"""How long ``run_agent`` blocks for a SEA that sets no ``timeout`` (``/sync`` and
``/sync_history_and_memory``)."""

PROMPT = (
    "Call reregister_machines, run /sync and any eligible history sync as run_agent "
    "sub-tasks, then call reinstall_machines and report each step."
)
"""The task every run gets ahead of the user's message."""

SYSTEM_PROMPT = """\
Check the machines, sync, reinstall and report each step. Nothing else.

1. Call `reregister_machines()`, whatever the message says: it dials every registered
   machine and registers again the ones that no longer answer, then asks the ones that
   answer which machines they reach and introduces each to a machine that lost its entry.
2. Call `run_agent(agent="sync", task=<the message, or "origin/main" when it is empty>)`.
3. {history}
4. Call `reinstall_machines()` once. This is the /install step. It preserves each
   machine's own mode. Never launch standalone /install: it forces a dev install.

Make each call alone and wait for its result before the next one: never `run_parallel`,
never `wait="false"`, never two calls in one step. Pass only `agent` and `task` to
`run_agent`: each agent sets its own budget, timeout and tools. A step that fails is
reported, not retried and not worked around; go on to the next step anyway. A machine
that step 1 leaves unreachable is reported too: never add or remove a machine yourself.

Then call `finish` with a short HTML summary: one heading per step (Machines, /sync,
/sync_history_and_memory, /install) with what its result says it did or why it failed,
machine by machine where the result lists machines. Under Machines, name each machine
that did not answer with its outcome as its second line states it (registered again,
answers again, still unreachable, or no longer registered as it was dialled), the reason,
and any command that line gives, copied exactly; then each line that follows them (a
machine introduced to another, or one machine that cannot reach another), in a few words.
Report skipped history as skipped, not failed. Under /install, include each machine's
mode and outcome. Set success=true only when the steps that ran succeeded.
"""
"""The whole base system prompt of the ``/kssync`` agent (replaces ``SYSTEM.md``)."""


class KssyncSea(WorkerSea):
    """Sync code and eligible history, then preserve each machine's installation type."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/kssync help``."""
        return (
            "Re-registers unreachable ssh machines, runs /sync, runs /sync_history_and_memory "
            "only between development installs, then reinstalls here and on each registered "
            "ssh machine in its own mode (development or customer), reporting each step; "
            "use `/kssync` in the chat (`/kssync this machine only` or `/kssync "
            '<remote>/<branch>` is passed on to /sync) or run_agent(agent="kssync", '
            'task="origin/main").'
        )

    def prompt(self, task: str) -> str:
        """Return :data:`PROMPT` followed by the message the ``/sync`` step gets.

        The text names the ``run_agent`` sub-tasks it asks for, so the
        same-model fan-out guard
        (:func:`kiss.agents.sorcar.fanout_guard.asks_for_sub_agents`) lets
        them run on this run's own model.
        """
        return f"{PROMPT}\n\nMessage for /sync: {task.strip() or '(empty)'}"

    def system_prompt(self, system_prompt: str) -> str:
        """Give a customer a skip report in place of the history sub-task."""
        history = (
            'Call `run_agent(agent="sync_history_and_memory", task="every registered machine")`. '
            "The history tool skips customer machines."
            if dev_install()
            else f"Do not run /sync_history_and_memory. Report: {NOT_A_DEV_INSTALL}"
        )
        return SYSTEM_PROMPT.format(history=history)

    def tool_call_hook(self, name: str, args: dict[str, Any]) -> Verdict:
        """Allow only the local sync sub-tasks, even if given a stale /install instruction."""
        if name not in ("run_agent", "run_parallel"):
            return ALLOW
        if name == "run_agent" and not args.get("machine"):
            agent = str(args.get("agent", "")).lstrip("/")
            if agent == "sync":
                return ALLOW
            if agent == "sync_history_and_memory":
                return ALLOW if dev_install() else refuse(NOT_A_DEV_INSTALL)
        return refuse("Run only the local sync sub-tasks. For /install use reinstall_machines().")

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Budget for the eligible sub-tasks and allow time for the parallel installs."""
        steps = [SyncSea().settings({})]
        if dev_install():
            steps.append(SyncHistoryAndMemorySea().settings({}))
        return settings | {
            "tool_profile": "agents",
            "max_budget": OWN_BUDGET_USD + sum(step["max_budget"] for step in steps),
            "timeout": (
                600 + SEARCH_TIMEOUT_SECONDS + INSTALL_TIMEOUT_SECONDS
                + sum(step.get("timeout", DEFAULT_SUBTASK_TIMEOUT_SECONDS) for step in steps)
            ),
            "locked": ["tool_profile"],
        }

    def tools(self, tools: list[Callable[..., Any]]) -> list[Callable[..., Any]]:
        """Add the machine check and the mode-preserving installer to the worker's tools."""
        return [*super().tools(tools), reregister_machines, reinstall_machines]

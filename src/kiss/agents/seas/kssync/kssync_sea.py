# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``/kssync``: run ``/sync``, then ``/sync_history_and_memory``, then ``/install``.

One command for the routine that keeps every machine on the same
footing: the code (``/sync`` commits, merges origin/main and pushes,
here and on the registered machines), the task history and agent memory
(``/sync_history_and_memory``), and the installed copy on each
registered machine (``/install``).  The three run as blocking
``run_agent`` sub-tasks, one after the other, each with its own
settings, budget and timeout; the user's message (``/kssync this
machine only``, ``/kssync upstream/dev``) goes to ``/sync`` alone.  A
step that fails is reported and the next one still runs: the history
sync does not depend on the code sync, and ``install.sh`` installs
whatever each checkout holds.

Before the three, the run dials every registered machine and registers
again the ones that no longer answer
(:func:`~kiss.agents.seas.kssync.reregister.reregister_machines`), so
``/sync`` is not stopped by a registry entry that went stale.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from kiss.agents.seas.base.base_sea import WorkerSea
from kiss.agents.seas.install.install_sea import InstallSea
from kiss.agents.seas.kssync.reregister import reregister_machines
from kiss.agents.seas.sync.sync_sea import SyncSea
from kiss.agents.seas.sync_history_and_memory.sync_history_and_memory_sea import (
    SyncHistoryAndMemorySea,
)

STEPS = (SyncSea, SyncHistoryAndMemorySea, InstallSea)
"""The SEAs ``/kssync`` runs, in this order."""

OWN_BUDGET_USD = 1.0
"""What the machine check, the three ``run_agent`` calls and the summary of this run
itself may cost."""

DEFAULT_SUBTASK_TIMEOUT_SECONDS = 3600
"""How long ``run_agent`` blocks for a SEA that sets no ``timeout`` (``/sync`` and
``/sync_history_and_memory``)."""

PROMPT = (
    "Call reregister_machines, then run /sync, then /sync_history_and_memory, then /install, "
    "each as a run_agent sub-task of its own, and report what each did."
)
"""The task every run gets ahead of the user's message."""

SYSTEM_PROMPT = """\
You make sure the registered machines can be reached, then run three Sorcar Extension
Agents one after the other, and report what each step did. Nothing else.

1. Call `reregister_machines()`, whatever the message says: it dials every registered
   machine and registers again the ones that no longer answer.
2. Call `run_agent(agent="sync", task=<the message, or "origin/main" when it is empty>)`.
3. Call `run_agent(agent="sync_history_and_memory", task="every registered machine")`.
4. Call `run_agent(agent="install", task="every registered machine")`.

Make each call alone and wait for its result before the next one: never `run_parallel`,
never `wait="false"`, never two calls in one step. Pass only `agent` and `task` to
`run_agent`: each agent sets its own budget, timeout and tools. A step that fails is
reported, not retried and not worked around; go on to the next step anyway. A machine
that step 1 leaves unreachable is reported too: never add, remove or rename a machine
yourself.

Then call `finish` with a short HTML summary: one heading per step (Machines, /sync,
/sync_history_and_memory, /install) with what its result says it did or why it failed,
machine by machine where the result lists machines. Under Machines, name each machine
that did not answer with its outcome as its second line states it (registered again,
answers again, still unreachable, or no longer registered as it was dialled), the reason,
and any command that line gives, copied exactly. success=true only when all three
run_agent steps succeeded.
"""
"""The whole base system prompt of the ``/kssync`` agent (replaces ``SYSTEM.md``)."""


class KssyncSea(WorkerSea):
    """The ``/kssync`` SEA: ``/sync``, ``/sync_history_and_memory`` and ``/install`` in turn."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/kssync help``."""
        return (
            "Registers again, over its ssh login, each registered machine that no longer "
            "answers, then runs /sync, then /sync_history_and_memory, then /install, one after "
            "the other, and reports each step's outcome (a failed step does not stop the next); "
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
        """Return the agent's base system prompt (:data:`SYSTEM_PROMPT`)."""
        return SYSTEM_PROMPT

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """A worker with only the sub-agent tools; budget and timeout cover the three steps.

        ``tool_profile`` is ``locked`` at ``agents``: the run needs
        ``run_agent`` and, of its own (:meth:`tools`), the machine
        check, and nothing else.  The sub-tasks' spend counts in
        this run's, so ``max_budget`` is the sum of the three SEAs' own
        budgets plus :data:`OWN_BUDGET_USD`; ``timeout`` is the sum of
        the three steps' timeouts plus ten minutes.
        """
        steps = [step().settings({}) for step in STEPS]
        return settings | {
            "tool_profile": "agents",
            "max_budget": OWN_BUDGET_USD + sum(step["max_budget"] for step in steps),
            "timeout": 600
            + sum(step.get("timeout", DEFAULT_SUBTASK_TIMEOUT_SECONDS) for step in steps),
            "locked": ["tool_profile"],
        }

    def tools(self, tools: list[Callable[..., Any]]) -> list[Callable[..., Any]]:
        """Return the worker's *tools* plus :func:`reregister_machines`, the first step."""
        return [*super().tools(tools), reregister_machines]

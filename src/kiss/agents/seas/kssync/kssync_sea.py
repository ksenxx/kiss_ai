# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``/kssync``: sync code, sync history between dev installs, then reinstall in place.

The sync step is ``/sync`` with its rounds run on every machine at once
(:mod:`kiss.agents.seas.kssync.checkout_sync`): the registered machines,
this checkout, the machines again, and this checkout and the machines
once more whenever the round before moved, on the remote, the branch
that is merged or the one this checkout is on, so that the checkout a
customer's machine is sent has what a machine pushed late; the user's
message names the branch (``/kssync upstream/dev``) or keeps the machines
out of it (``/kssync this machine only``). On a development install only,
a blocking sub-task runs ``/sync_history_and_memory``, which checks each
peer's install before sharing anything. The final step runs ``install.sh``
here and on the registered ssh machines at once, preserving each
install's own mode (:mod:`kiss.agents.seas.kssync.reinstall`). A
customer's machine that keeps no source code has no clone of the kiss
repository to sync or to install from: a sync of that repository leaves
it out, and the install step sends it the files of this machine's
checkout over ssh and installs those. A failed step does not stop the
next one.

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
from kiss.agents.seas.kssync.checkout_sync import MAX_ROUNDS, ROUND_TIMEOUT_SECONDS, CheckoutSync
from kiss.agents.seas.kssync.reinstall import STAGE_TIMEOUT_SECONDS, reinstall_machines
from kiss.agents.seas.kssync.reregister import reregister_machines
from kiss.agents.seas.sync.sync_sea import MAX_BUDGET_USD
from kiss.agents.seas.sync_history_and_memory.sync_history_and_memory_sea import (
    NOT_A_DEV_INSTALL,
    SyncHistoryAndMemorySea,
)
from kiss.agents.sorcar.machines import load_machines
from kiss.core.config import dev_install

OWN_BUDGET_USD = 1.0
"""What this run may spend besides the sub-tasks' own budgets."""

DEFAULT_SUBTASK_TIMEOUT_SECONDS = 3600
"""How long ``run_agent`` blocks for a SEA that sets no ``timeout``
(``/sync_history_and_memory``)."""

PROMPT = (
    "Call reregister_machines, then sync_checkouts, which runs /sync as run_agent sub-tasks, "
    "run any eligible history sync as a run_agent sub-task, then call reinstall_machines and "
    "report each step."
)
"""The task every run gets ahead of the user's message."""

SYSTEM_PROMPT = """\
Check the machines, sync, reinstall and report each step. Nothing else.

1. Call `reregister_machines()`, whatever the message says: it dials every registered
   machine and registers again the ones that no longer answer, then asks the ones that
   answer which machines they reach and introduces each to a machine that lost its entry.
2. Call `sync_checkouts` once with `repo` = the work dir named below, `ref` = the
   `<remote>/<branch>` the message names ("origin/main" when it names none), `url` = the
   URL the message names after the ref with the word "of" (leave it empty when it names
   none) and `this_machine_only` = true only when the message says "this machine only".
   This is the /sync step: /sync on every registered machine at once, then on this
   checkout, then on every machine at once again, and on this checkout and every
   machine once more whenever that round moved, on the remote, the branch that is
   merged or the one this checkout is on (four rounds at most). When the kiss
   repository is the one synced, a customer's machine that keeps no source code has
   no clone of it and is left out; step 4 updates it. Never launch /sync yourself.
3. {history}
4. Call `reinstall_machines()` once. This is the /install step: it installs here and on
   every registered ssh machine at once, each in its own mode. A customer's machine that
   keeps no source code is sent the files of this machine's checkout over ssh and
   installs those. Never launch standalone /install: it forces a dev install.

Make each call alone and wait for its result before the next one: never `run_parallel`,
never `wait="false"`, never two calls in one step. Pass only `agent` and `task` to
`run_agent`: each agent sets its own budget, timeout and tools. A step that fails is
reported, not retried and not worked around; go on to the next step anyway. A machine
that step 1 leaves unreachable is reported too: never add or remove a machine yourself.

Then call `finish` with a short HTML summary: one heading per step (Machines, /sync,
/sync_history_and_memory, /install) with what its result says it did or why it failed,
machine by machine where the result lists machines. Under /sync, say what each round did
on each machine and on this checkout, give the reason the result states for a round
after the second (the round before pushed to the remote), repeat its advice to run
/kssync again when the last round pushed too, say so when it could not tell whether a
round pushed, and name the customers' machines that were left out because they keep no
source code. Under Machines, name each machine that did not answer
with its outcome as its second line states it (registered again,
answers again, still unreachable, or no longer registered as it was dialled), the reason,
and any command that line gives, copied exactly; then each line that follows them (a
machine introduced to another, or one machine that cannot reach another), in a few words.
Report skipped history as skipped, not failed. Under /install, include each machine's
mode and outcome, and the commit sent to a customer's machine that keeps no source code.
Set success=true only when the steps that ran succeeded.
"""
"""The whole base system prompt of the ``/kssync`` agent (replaces ``SYSTEM.md``)."""


class KssyncSea(WorkerSea):
    """Sync code and eligible history, then preserve each machine's installation type."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/kssync help``."""
        return (
            "Re-registers unreachable ssh machines, runs /sync on every registered machine at "
            "once, then here, then on every machine at once again (and here and on every "
            "machine once more after a round that pushed to the merged branch or to this "
            "checkout's), runs "
            "/sync_history_and_memory only between development installs, then reinstalls here "
            "and on each registered ssh machine at once, in its own mode (development or "
            "customer; a customer install that keeps no source code is sent this machine's "
            "checkout over ssh), reporting each step; use `/kssync` in the chat (`/kssync this "
            "machine only` runs /sync here alone, `/kssync <remote>/<branch>` merges another "
            'branch) or run_agent(agent="kssync", task="origin/main").'
        )

    def prompt(self, task: str) -> str:
        """Return :data:`PROMPT` followed by the message of the sync step.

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
        """Allow only the history sub-task: the sync step and the install are tools."""
        if name not in ("run_agent", "run_parallel"):
            return ALLOW
        agent = str(args.get("agent", "")).lstrip("/")
        if name == "run_agent" and not args.get("machine") and agent == "sync_history_and_memory":
            return ALLOW if dev_install() else refuse(NOT_A_DEV_INSTALL)
        return refuse(
            "Run only the history sub-task. For /sync use sync_checkouts(), for /install "
            "reinstall_machines()."
        )

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Budget for the eligible sub-tasks; time for the sync step and the parallel installs.

        The budget of ``/sync`` covers what the sync step starts at
        most: this checkout alone when no machine is registered, else
        this checkout and every machine once per round
        (:data:`~kiss.agents.seas.kssync.checkout_sync.MAX_ROUNDS`).
        The time is a search of every machine in the sync step and one
        in the install step, those rounds on the machines with ``/sync``
        here after each, the history sync, the making of a payload and
        the installs, which run at once.
        """
        machines = len(load_machines())
        syncs = MAX_ROUNDS * (1 + machines) if machines else 1
        history = [SyncHistoryAndMemorySea().settings({})] if dev_install() else []
        return settings | {
            "tool_profile": "agents",
            "max_budget": (
                OWN_BUDGET_USD + MAX_BUDGET_USD * syncs
                + sum(step["max_budget"] for step in history)
            ),
            "timeout": (
                600 + 2 * SEARCH_TIMEOUT_SECONDS + 2 * MAX_ROUNDS * ROUND_TIMEOUT_SECONDS
                + STAGE_TIMEOUT_SECONDS + INSTALL_TIMEOUT_SECONDS
                + sum(step.get("timeout", DEFAULT_SUBTASK_TIMEOUT_SECONDS) for step in history)
            ),
            "locked": ["tool_profile"],
        }

    def tools(self, tools: list[Callable[..., Any]]) -> list[Callable[..., Any]]:
        """Add the machine check, the sync step and the mode-preserving installer.

        The sync step starts its ``/sync`` sub-tasks with the run's own
        ``run_agent`` and ``agent_job`` (the ``agents`` profile, which is
        locked, has both).
        """
        sync = CheckoutSync(tools)
        return [*super().tools(tools), reregister_machines, sync.sync_checkouts, reinstall_machines]

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The sync step of ``/kssync``: every machine at once, this checkout, every machine again.

``/sync`` syncs the registered machines one after the other. Here each
round starts ``/sync ... this machine only`` on every machine
(``run_agent(..., wait="false")``) and then waits for all of them, so a
round lasts as long as its slowest machine. The order is the one of
``/sync``: the machines, this checkout, the machines again, so every
checkout takes in what the others pushed to the branch that is merged.
Two machines that push the same branch at once are settled by the sync
itself, which merges and pushes again when its push is rejected.

That order alone leaves a commit behind when a machine pushes it in the
second round (its ``/sync`` could not run in the first, or the commit was
made since): this checkout, whose files the install step sends to a
customer's machine, was synced before the push, and so was every machine
whose ``/sync`` of that round fetched before it. So the remote is asked,
before and after each round from the second on, where it has the two
branches a ``/sync`` of this checkout reads and writes: the one that is
merged and the one this checkout is on
(:func:`~kiss.agents.seas.sync.git_sync.remote_tips`). A round that
moved one of them is followed by this checkout and by one more round,
until a round moves neither or :data:`MAX_ROUNDS` have run. A push to
any other branch is not looked for: only a machine that is on that
branch takes it in.

A customer's install deletes its source code, so its machine usually has
no clone of the private repository to sync. When that repository is the
one synced, a customer's machine without a clone is left out, and the
install step (:mod:`kiss.agents.seas.kssync.reinstall`) sends it the
files of this machine's checkout.
"""

from __future__ import annotations

import textwrap
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

from kiss.agents.seas.install import install_sea as install
from kiss.agents.seas.kssync.reinstall import Install, at_once, find_install, head_of
from kiss.agents.seas.sync.git_sync import GitSyncError, remote_tips, remote_url, repo_key
from kiss.agents.seas.sync.sync_sea import DEFAULT_REF, MAX_BUDGET_USD, THIS_MACHINE_ONLY
from kiss.agents.sorcar.agent_dispatch import notice_job_id
from kiss.agents.sorcar.machines import Machine, load_machines

ROUND_TIMEOUT_SECONDS = 3600
"""How long the ``/sync`` runs of a round, or the one of this checkout, are waited for."""

MAX_ROUNDS = 4
"""How many rounds the machines get at most: the sync ends with the first round, from the
second on, that moves neither branch on the remote, and with this one whatever it moved."""

ROUND = "Round {number}, /sync on every machine at once:"
HERE = "This checkout:"
PUSHED = (
    "Round {number} pushed to the remote ({tips}): this checkout and each machine that was "
    "synced before the push lack it, so all are synced once more."
)
LAST_PUSHED = (
    "Round {number}, the last one, pushed to the remote too ({tips}): this checkout is "
    "synced once more, and a machine that was synced before the push may still lack it. "
    "Run /kssync again to sync it."
)
UNCHECKED = (
    "Whether round {number} pushed to the remote is not known, so nothing was synced again "
    "after it: {error}"
)
NOT_SYNCED = (
    "Not synced, customer installs that keep no source code "
    "(the install step sends each the files of this machine's checkout):"
)
"""The headings of the report's sections, and what a round from the second on may add."""


def _tips(repo: str, ref: str, url: str) -> str | GitSyncError:
    """Return where the remote has the branches of a /sync here, or why it did not say."""
    try:
        tips = remote_tips(repo, ref, url)
    except GitSyncError as exc:
        return exc
    return ", ".join(f"{branch} is now at {tip}" for branch, tip in sorted(tips.items()))


class CheckoutSync:
    """The ``sync_checkouts`` tool of one run, on that run's ``run_agent`` and ``agent_job``.

    The two are looked up among the run's tools when the sync starts a
    sub-task, not here: the toolset is also built without them, to
    check the SEA (:func:`kiss.agents.sorcar.sea_commands.check_sea`).
    """

    def __init__(self, tools: list[Callable[..., Any]]) -> None:
        self.tools = {getattr(tool, "__name__", ""): tool for tool in tools}

    def sync_checkouts(
        self, repo: str, ref: str = DEFAULT_REF, url: str = "", this_machine_only: bool = False,
    ) -> str:
        """Run /sync on every registered machine at once, then here, then on every machine again.

        When that round on the machines moves the remote branch that is merged or the one
        this checkout is on, this checkout and every machine are synced once more, four
        rounds at most, so that each takes in what that round pushed. A /sync that is not
        done within an hour is told to stop.

        Args:
            repo: Absolute path of the run's work dir.
            ref: The remote branch every checkout merges, as ``<remote>/<branch>``.
            url: The URL of the repository to sync when the message names
                one (``origin/main of <url>``); empty takes it from *repo*.
            this_machine_only: True when the message says "this machine
                only": /sync runs on no registered machine.

        Returns:
            The result of each /sync, machine by machine and round by
            round, why a round was followed by another one, and the
            customers' machines that were left out because they keep no
            source code.
        """
        url = url.strip()
        machines = [] if this_machine_only else load_machines()
        sourceless: list[Machine] = []
        report: list[str] = []
        task = ""
        if machines:
            try:
                repository = url or remote_url(repo, ref)
            except GitSyncError as exc:
                report.append(f"The registered machines were not synced: {exc}")
                machines = []
            else:
                task = f"{ref} of {repository} {THIS_MACHINE_ONLY}"
                if repo_key(repository) == repo_key(install.PRIVATE_REPO_URL):
                    found = at_once(find_install, machines)
                    sourceless = [
                        machine for machine, there in zip(machines, found, strict=True)
                        if isinstance(there, Install) and not there.dev and not there.checkout
                    ]
                    machines = [machine for machine in machines if machine not in sourceless]
        if machines:
            report.append(self._round(1, machines, task))
        here = f"{ref} of {url} {THIS_MACHINE_ONLY}" if url else f"{ref} {THIS_MACHINE_ONLY}"
        report.append(self._here(here))
        for number in range(2, MAX_ROUNDS + 1) if machines else ():
            before = _tips(repo, ref, url)
            report.append(self._round(number, machines, task))
            after = _tips(repo, ref, url) if isinstance(before, str) else before
            if isinstance(after, GitSyncError):
                report.append(UNCHECKED.format(number=number, error=after))
                break
            if after == before:
                break
            pushed = LAST_PUSHED if number == MAX_ROUNDS else PUSHED
            report += [pushed.format(number=number, tips=after), self._here(here)]
        if sourceless:
            report.append("\n".join([NOT_SYNCED, *map(head_of, sourceless)]))
        return "\n\n".join(report)

    def _here(self, task: str) -> str:
        """Run /sync *task* on this checkout; its part of the report."""
        return f"{HERE}\n{self._sync([None], task)[0].strip()}"

    def _round(self, number: int, machines: list[Machine], task: str) -> str:
        """Run /sync *task* on every one of *machines* at once; the round's part of the report."""
        results = self._sync(machines, task)
        return "\n".join([
            ROUND.format(number=number),
            *(
                f"{machine.name}:\n{textwrap.indent(result.strip(), '  ')}"
                for machine, result in zip(machines, results, strict=True)
            ),
        ])

    def _sync(self, machines: Sequence[Machine | None], task: str) -> list[str]:
        """Run /sync *task* on every one of *machines* at once, ``None`` being this machine.

        Each /sync is started as a job, the next one as soon as it has
        started, and all are then waited for until
        :data:`ROUND_TIMEOUT_SECONDS` have passed. One still running then
        is told to stop, and so is every one when this call is stopped or
        fails. The stop of a job waits for it to end, for at most the
        half minute ``agent_job`` gives it.

        Returns:
            What each /sync answered, in the order of *machines*; for one
            that was told to stop, what the stop answered.
        """
        run_agent, agent_job = self.tools["run_agent"], self.tools["agent_job"]
        deadline = time.monotonic() + ROUND_TIMEOUT_SECONDS
        answers: list[str] = []
        try:
            for machine in machines:
                answers.append(run_agent(
                    task=task, agent="sync", machine=machine.name if machine else "",
                    max_budget=f"{MAX_BUDGET_USD:g}", wait="false",
                ))
            for job_id in filter(None, map(notice_job_id, answers)):
                agent_job(job_id, "wait", f"{max(0.0, deadline - time.monotonic()):g}")
        finally:
            results = at_once(self._result, answers)
        return results

    def _result(self, answer: str, stop: threading.Event) -> str:
        """Return the result of the /sync that one ``run_agent`` *answer* started, stopping it.

        A job that has finished answers a kill with its result, and one
        still running is stopped. An answer that names no job is the
        reason the sub-task was not started.
        """
        job_id = notice_job_id(answer)
        return self.tools["agent_job"](job_id, "kill") if job_id else answer

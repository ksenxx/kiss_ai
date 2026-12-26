# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Task-update agent — reports what a running task has done so far.

``/task_update <task_id>`` in the chat runs it as a sub-task through
``run_agent`` (see :mod:`kiss.agents.sorcar.sea_commands`).  (The
task-info panel's periodic task update is the ``/eta`` agent's answer,
see :mod:`kiss.server.task_update`; :data:`PROMPT_TEMPLATE` still
identifies the rows of the releases in which this agent produced it.)

The agent reads the task's persisted transcript through the
:func:`task_transcript` tool defined here (a thin wrapper over
:func:`kiss.agents.sorcar.task_digest.transcript_page`) and answers
with a short markdown progress report.  The transcript is the task's
row in ``$KISS_HOME/history.db`` and its events in the ``events.db``
beside it; a task of a chat nobody used for a month is read from the
archive of the two (``history.old.db``, ``events.old.db``), where it
stays.
"""

from __future__ import annotations

from typing import Any

from kiss.agents.seas.base.base_sea import WorkerSea
from kiss.core.brand import HOME_DIR

PROMPT_TEMPLATE = (
    "What have the task with {task_id} done so far and what are the partial results?"
)

SYSTEM_PROMPT = """You report the progress of another Sorcar task.

The user's prompt names a task id (32 hex characters). A prompt that is only a
task id means: "What has the task with <task_id> done so far, and what are its
partial results?"

Procedure:
1. Call `task_transcript(task_id)` to read the persisted transcript (prompt, tool
   calls, tool results, periodic `SUMMARY` entries, spend) in pages of 150
   entries. If the transcript has up to 300 entries, read the second page with
   `start=150`. If longer, read only the last page next (`start = total - 150`)
   and say which entries you skipped. Keep `count` at 150 or lower and call
   `task_transcript` at most twice; a `count=400` page alone exceeds the run's
   $1 budget.
2. Call `finish` with `success=true` and, as `summary_in_html`, a report under
   400 words in compact HTML (`<h4>` headings, `<ul><li>`, `<p>`; no
   `<html>`/`<body>` wrapper) with these sections, each a short bullet list:
   - **Goal**: the request in one or two sentences.
   - **Done so far**: the steps taken, in order (files read or changed, commands
     run, findings). Prefer the task's own `SUMMARY` entries; use raw entries
     for the period after the last summary.
   - **Partial results**: numbers, files, answers, decisions, or "None yet".
   - **Current activity**: what the latest entries show the task doing.
   - **Spend**: steps, tokens and cost, from the transcript header.

Rules: report only what the transcript shows. Never guess or embellish. Do not
quote long excerpts. If the task id is missing or unknown, finish with one line
saying so. If the task has finished, say so and report its final result.
`task_transcript` is your tool even though the tool profile lists only Bash.
Never use Bash here: no database queries, log tails, status scripts, `cd` into
other checkouts or `sleep`. If the transcript lacks something, say so.
"""


class TaskUpdateSea(WorkerSea):
    """The ``/task_update`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/task_update help``."""
        return (
            "Reports what a running or finished Sorcar task has done so far and its partial "
            f"results by reading its persisted transcript from the task database in ~/{HOME_DIR} "
            "(history.db with events.db, or their archive for an old chat); use it as "
            '`/task_update <task_id>` in the chat or `run_agent(agent="task_update", '
            'task="<task_id>")`.'
        )

    def system_prompt(self, system_prompt: str) -> str:
        """Return the agent's base system prompt (:data:`SYSTEM_PROMPT`)."""
        return SYSTEM_PROMPT

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """A $1 worker with Bash only, running :data:`SYSTEM_PROMPT`."""
        return settings | {
            "tool_profile": "bash",
            "max_budget": 1.0,
        }

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the agent's tools: :func:`task_transcript`."""
        return tools + [task_transcript]


def task_transcript(task_id: str, start: int = 0, count: int = 150) -> str:
    """Return a page of the digested transcript of a Sorcar task.

    The digest is built from the task's persisted events: every tool
    call and clipped tool result, the task's own periodic ``SUMMARY``
    entries, coalesced assistant text, thoughts and shell output,
    messages the user sent while it ran, and the final result when
    the task has finished.  A header gives the task's prompt, status,
    model, work dir, start time, elapsed time and spend.

    Args:
        task_id: The ``task_history`` row id (32 hex characters).
        start: Index of the first digest entry to return (0-based).
        count: Number of entries to return (at most 400).

    Returns:
        The header followed by the numbered entries ``start`` to
        ``start + count - 1``, and a line telling how many entries
        remain; or an error line when no task has that id.
    """
    from kiss.agents.sorcar.task_digest import no_task, transcript_page, where_task_is
    from kiss.server import access

    # The model chose the id: a task the session's user may not read is none to it.
    # A task of an archived chat is asked about, and read, where it is.
    task_id = str(task_id or "").strip()
    with where_task_is(task_id):
        if not access.caller_reads(task_id):
            return no_task(task_id)
        return transcript_page(task_id, start, count)



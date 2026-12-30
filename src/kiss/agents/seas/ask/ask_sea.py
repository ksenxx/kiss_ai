# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Ask agent — answers questions about the currently-running task.

Dispatched by the ``/ask <question>`` slash command.  The command
rewriter in :mod:`kiss.agents.sorcar.sea_commands` (idle tab) and the
side channel in :mod:`kiss.server.commands` (running tab) hand this
script:

* the user's question as the sub-task prompt,
* ``prompt(question)`` = the question followed by :data:`ADD_TO_PROMPT`,
  whose ``{task_id}`` the daemon substitutes with the calling (parent)
  task's id, so the answering agent knows which task the user is
  asking about,
* ``system_prompt()`` — the SYSTEM_LITE prompt, the no-internet
  directive and the answering playbook.

The answering session is a two-step Q&A, modelled on Guv's "Ask about
this chat" side channel: one call of :func:`task_context` returns the
whole context (the task's status, spend and sub-agents, the tail of
its progress log on disk, and as many of its newest transcript entries
as fit 60k characters, built by :func:`kiss.agents.sorcar.task_digest.context`),
and ``finish`` carries a two-or-three-sentence answer.  An analysis of
155 earlier ``/ask`` runs showed every one of them wasting its first
steps on the missing ``sqlite3`` CLI, a schema dump and raw event JSON
(median 9 steps, $0.91 and 99 s per answer); with no other tool to
reach for, the answer comes straight from the context.

Configuration (:class:`AskSea`): ``settings`` picks the ``worker``
kind with the ``none`` tool profile (no built-in tool besides
``finish`` — the parent task is still running in the same working
tree, so the answerer must never edit files or run commands);
``prompt`` appends :data:`ADD_TO_PROMPT`; ``system_prompt`` replaces
the assembled prompt with the SYSTEM_LITE ablation prompt plus the
playbook; ``tools`` makes :func:`task_context` the only tool.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kiss.agents.seas.base.base_sea import WorkerSea
from kiss.core.brand import render_brand

# The /ask base prompt: the SYSTEM_LITE ablation prompt with the brand
# identity as a ``{{IDENTITY}}`` placeholder (see ``kiss.core.brand``).
# It is packaged next to this file so wheel installs (which exclude
# ``papers/`` per ``pyproject.toml``) work; the frozen copy under
# ``papers/kisssorcar/ablation/prompts/`` records what the ablation
# study actually ran and is not read by the product.
_SYSTEM_LITE_PATH = Path(__file__).resolve().parent / "_ask_system_lite.md"

# The prompt suffix of every ``/ask`` dispatch (appended by ``prompt()``):
# the daemon fills ``{task_id}`` with the calling task's id, for the
# chat command and the side channel (:mod:`kiss.server.commands`) alike.
ADD_TO_PROMPT = (
    "The question above is about the task with id {task_id}. "
    "Call task_context with that task id, then answer the question."
)

_PLAYBOOK = """**MUST FOLLOW: You MUST NOT USE internet or internet search \
at any point. You must answer quickly because the user is waiting.**

## How to answer (read-only side channel of a running task)
You have exactly two tools: `task_context` and `finish`. There is no shell, \
file access, memory or browser; do not look for them, and never read \
~/{{HOME_DIR}}/history.db yourself.
1. Call `task_context(task_id)` once with the task id named in the prompt. It \
returns all you can know: status, elapsed time, spend, the sub-agent tasks, \
what each running sub-agent is doing, the tail of the progress log, and the \
newest transcript entries (TOOL CALL, RESULT, OUTPUT, ASSISTANT, THOUGHT, \
SUMMARY, USER, ASK ANSWER, FINISH, TASK RESULT), oldest first.
2. Call `finish` with the answer as one HTML paragraph (`<p>…</p>`).

## How to write the answer
- Two or three sentences, as a colleague who watched the task would put it. \
Plain words, short sentences; contractions are fine.
- Say what is happening and name the fact that shows it: a file path, a \
command, a number, a timestamp. Give times in UTC and local time.
- Answer only from the context. If it lacks the answer, say so in one \
sentence ("The transcript doesn't show that yet"). Never guess.
- No preamble, bullets, headings, restating of the question, "Based on the \
transcript", hedging filler or emoji.
- "Status: running" means the task hasn't finished; much of the work may \
happen in the listed sub-agent tasks. USER entries are the user's later \
messages; ASK ANSWER entries are earlier /ask answers, so for a repeated \
question say what changed since then.
- If asked to change code or files, you can't: say to type the instruction \
into the running task's chat without /ask, and answer what you can."""


class AskSea(WorkerSea):
    """The ``/ask`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/ask help``."""
        return (
            "Answers a question about the currently running task in two or three plain "
            "sentences, from its status, progress log and latest transcript entries, "
            "without editing files, running commands or using the internet; "
            "type `/ask <question>` into the task's chat tab."
        )

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Configure the answering session: a worker with no built-in tools.

        A ``WorkerSea``: no worktree, auto-commit, classifier, browser or
        memory — the answer comes from ``task_context`` alone, quickly.
        ``tool_profile: "none"`` keeps even the built-in toolset out, so the
        answerer (which shares the running task's tree) cannot run commands
        or touch files; it is ``locked``, so a ``run_agent(agent="ask",
        tool_profile=...)`` that asks for tools is refused instead of
        running an answerer with them.
        """
        return settings | {"tool_profile": "none", "locked": ["tool_profile"]}

    def prompt(self, task: str) -> str:
        """Return the question followed by :data:`ADD_TO_PROMPT`.

        ``{task_id}`` in the result is the calling task's id, filled in by
        the daemon: it names the task the question is about.
        """
        return task + "\n\n" + ADD_TO_PROMPT

    def system_prompt(self, system_prompt: str) -> str:
        """Return the answering agent's whole system prompt, replacing the assembled one.

        The SYSTEM_LITE ablation prompt (the bundled ``_ask_system_lite.md``
        next to this module, brand placeholders filled) followed by the
        no-internet and answer-quickly directives and the answering
        playbook (:data:`_PLAYBOOK`): the two-call recipe (``task_context``
        then ``finish``) and the style of the answer.  Both dispatch paths
        (the ``/ask`` chat command and the running tab's side channel) go
        through this method, so there is exactly one copy of the text.
        The ``{{HOME_DIR}}`` placeholder names the brand's state directory
        (``~/.kiss`` for stock KISS Sorcar).
        """
        lite = render_brand(_SYSTEM_LITE_PATH.read_text(encoding="utf-8"))
        return lite + "\n\n" + render_brand(_PLAYBOOK)

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the only tool: :func:`task_context`.

        With the ``none`` tool profile (see :meth:`settings`) the built-in
        toolset is never built: the parent task is still running in the
        same working tree, so the answerer must not run commands or touch
        files; and every extra tool schema is a temptation to take a step
        the user has to wait for.
        """
        return tools + [task_context]


def task_context(task_id: str) -> str:
    """Return everything known about a Sorcar task, in one call.

    Sections: header (prompt, running/finished status, model, work
    dir, start time, elapsed time, spend, last event time, current
    UTC and local time), the sub-agent tasks it dispatched (id,
    status, steps, cost, task text), the newest part of the progress
    log the task keeps in its work dir, and its transcript entries
    oldest first — numbered TOOL CALL, RESULT, OUTPUT, ASSISTANT,
    THOUGHT, SUMMARY, USER, ASK ANSWER, FINISH and TASK RESULT lines.
    The whole text is capped at 60k characters; when the transcript
    is longer, the oldest entries are dropped and the cut is marked.

    Args:
        task_id: The ``task_history`` row id (32 hex characters) of
            the task to inspect; a sub-agent id works too.

    Returns:
        The context text, or an error line when no task has that id.
    """
    from kiss.agents.sorcar.task_digest import context, no_task
    from kiss.server import access

    # The model chose the id: a task the session's user may not read is none to it.
    task_id = str(task_id or "").strip()
    return context(task_id) if access.caller_reads(task_id) else no_task(task_id)

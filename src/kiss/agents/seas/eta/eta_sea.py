# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Eta agent — estimates when a running task finishes, and learns from how each estimate turned out.

Dispatched every few minutes by the Task Info line of a running task
(:mod:`kiss.server.task_update`), whose line "About 12 min left (8 to
20 min), done around 09:14" is this SEA's answer; by ``/eta <task
id>`` typed into a chat; and by ``run_agent(agent="eta", task="<task
id>")``, where a task that names no id is told about itself.

The estimate is made in two parts:

1. **The agent's judgement.**  The session is one model call, made at
   :data:`EFFORT` and :data:`SPEED`: :meth:`EtaSea.llm_call_hook` adds
   to the prompt what :meth:`EtaSea.task_context` returns, what was
   known about the task at the instant the question is asked (the
   prompt names it, so the same question can be asked again about a
   finished task without showing how it ended), and ``finish`` carries
   the answer to :data:`QUESTION`: what the task has done, then one
   sentence "Time left: <low>-<high> min, most likely <best> min.".
2. **The correction.**  An agent misjudges time in ways that can be
   measured: every earlier estimate is in the task history next to the
   moment its task really ended
   (:mod:`kiss.agents.sorcar.eta_observations`).  When the agent calls
   ``finish``, :meth:`EtaSea.tool_call_hook` reads its numbers, has
   :meth:`EtaSea.calibrate` correct them with the estimates of the tasks that
   have finished by then, and ends the run with the corrected sentence
   (the agent's own numbers stay in it, in brackets, to be scored
   later).  Each task that ends successfully after an estimate of it
   adds scored estimates, so the correction follows the agent's errors
   task by task, with no model call and nothing to retrain.

How a change of this file is measured.  Anything in it may change:
:data:`QUESTION`, :data:`SYSTEM_PROMPT`, what
:meth:`EtaSea.task_context` shows the agent, :meth:`EtaSea.calibrate`
and its constants.  The measure of better is not in this file, so a
change of the file cannot move it: the judge
(:mod:`kiss.agents.sorcar.eta_judge`, run from the checkout)::

    uv run python -m kiss.agents.sorcar.eta_judge scorecard
    uv run python -m kiss.agents.sorcar.eta_judge backtest --sea <this file> --split dev
    uv run python -m kiss.agents.sorcar.eta_judge replay --sea <this file> --split dev --n 40

``scorecard`` is how the shown estimates turned out.  ``backtest``
measures :meth:`EtaSea.calibrate` for free: each past estimate is corrected
with only the tasks that had finished before it was made, and scored
against the real finish.  ``replay`` measures the prompts and
:meth:`EtaSea.task_context`: it asks this file's agent again at past
moments of finished tasks (the context is rebuilt as it was) and costs
a model run per moment.  Read ``mean_log_error`` first (the mean of
``|ln(most likely / real)|``; 0 is exact), then ``range_score`` (lower
is better), ``coverage`` (the share of real finishes inside the range;
the judge wants 0.80) and ``width``.

What the history has shown so far (2026-12-12, the judge's backtest of
1,519 scored estimates of 333 tasks, each corrected with the outcomes
known when it was made):

* The agent's own most likely value is off by a factor of 2.30 (median)
  and too low: the real time left is 1.7 times it; its range, even
  widened by 1.75, holds the real finish 69% of the time.
* A line in log space brings the error to 1.78 and the range to its
  stated coverage (79%, 10 times wide).  Its slope is above 1: the
  longer the agent's estimate, the more it underestimates.
* The estimates miss that line together when they are alike
  (:func:`_alike`): of the same SEA, of a similar size, made as far
  into a run and in the same phase of it.  Reading the correction off
  those (the best of ten variants tried) brings the
  error to 1.71 and the range to 7.4 times wide at 80% coverage; on
  the judge's held-out tasks ``mean_log_error`` fell from 0.814 to
  0.745 and ``range_score`` from 3.63 to 3.34.
* No gain from adding the number of earlier estimates, the previous
  estimate or the agent's range width to the line, from a step-shaped
  map in its place, or from shifting each phase's middle.
* What is left is mostly the agent's own miss per task (a day-long run
  answered "100 to 360 minutes left" all along): an estimate made in a
  task's first tenth is still far too low, one made in its last tenth
  too high.  Only the prompts and what :meth:`EtaSea.task_context`
  shows can change that, and no change of them has been replayed
  yet.
"""

from __future__ import annotations

import math
import re
import time
from concurrent.futures import Future
from typing import Any

import numpy as np

from kiss.agents.seas.base.base_sea import ALLOW, Verdict, WorkerSea, end_run, refuse
from kiss.agents.sorcar import eta_observations, time_left
from kiss.agents.sorcar.time_left import TimeLeft
from kiss.core.brand import render_brand
from kiss.core.tool_interrupt import result_interruptible
from kiss.core.utils import coerce_bool, ensure_html

QUESTION = (
    "What has this task done so far, and what are its partial results? "
    "After the answer, add a last sentence of exactly this form: "
    '"Time left: <low>-<high> min, most likely <best> min." '
    "It is your estimate of the time from now until the task finishes. "
    "This estimate is a judgement, so give numbers even when unsure: work it out from the "
    "task's request and plan, what is done and what clearly remains (reviews, test runs, "
    "fixes, merges and the final report count too), the pace so far, and whatever the task "
    "is waiting on right now. "
    'Use the "Rounds still planned" count the task reported and the pace of comparable rounds. '
    "The count includes any round in progress. Allow only for work left since the report, "
    "count parallel reviews as one cycle and avoid counting the same work twice. "
    "Zero still allows for other work and wrap-up. Missing or unknown is not zero. "
    'Write "Time left: unknown." instead only when no estimate is possible, as when the '
    "task is waiting for the user."
)
"""What the agent is asked about the task: its progress, then the time-left sentence."""

ADD_TO_PROMPT = (
    "The question above is about the task {target}: its id, then the instant the question "
    "is asked at, in epoch seconds. Read its TASK CONTEXT below (call task_context with that "
    "task id only when there is none), then answer the question."
)
"""The prompt's last paragraph; ``{target}`` is the task and the instant (``target_text``)."""

SYSTEM_PROMPT = """{{IDENTITY}}

Your sole goal here is to answer one question about a running task accurately. \
Be honest, direct and rigorous.

**MUST FOLLOW: You MUST NOT USE internet or internet search \
at any point. You must answer quickly because the user is waiting.**

The user cannot see your thoughts, reasoning or tool outputs. Your words reach \
the user only through the string you pass to finish(..., summary_in_html=...): \
the complete answer MUST be in it, formatted as HTML, never Markdown.

## How to answer (read-only side channel of a running task)
You have exactly two tools: `task_context` and `finish`. There is no shell, \
file access, memory or browser; do not look for them, and never read \
~/{{HOME_DIR}}/history.db yourself.
1. The prompt ends with the TASK CONTEXT of the task it names: all that was \
known when the question was asked: status, elapsed time, spend, the latest \
round count the task reported, the sub-agent tasks, what each running \
sub-agent is doing, the tail of the progress log, and the newest transcript entries (TOOL \
CALL, RESULT, OUTPUT, ASSISTANT, THOUGHT, SUMMARY, USER, ASK ANSWER, FINISH, \
TASK RESULT), oldest first. Its "Now" line is the instant your estimate counts \
from. Only when the prompt has no TASK CONTEXT, call `task_context(task_id)` \
once with the task id named in the prompt; it returns the same text.
2. Call `finish` at once with the answer as one HTML paragraph (`<p>…</p>`) \
that ends with the time-left sentence.

## How to write the answer
- Two or three sentences, as a colleague who watched the task would put it. \
Plain words, short sentences; contractions are fine.
- Say what is happening and name the fact that shows it: a file path, a \
command, a number, a timestamp. Give times in UTC and local time.
- Say what the task did only from the context. If it lacks that, say so in \
one sentence ("The transcript doesn't show that yet"). The time-left sentence \
is a judgement: give its numbers even when unsure.
- No preamble, bullets, headings, restating of the question, "Based on the \
transcript", hedging filler or emoji.
- "Status: running" means the task hasn't finished; much of the work may \
happen in its sub-agents. While some run, say what they are doing, and judge \
the time left from them: the slowest one the task waits for, then what the task \
still has to do with their results. USER entries are the user's later \
messages; ASK ANSWER entries are answers to questions the user asked about \
the task earlier."""

HALF_LIFE_DAYS = 7.0
"""A scored estimate counts half as much for every this many days since its task ended."""

PRIOR_WEIGHT = 20.0
"""How many scored estimates the prior below is worth: with fewer, it leads the correction."""

SLOPE_RIDGE = 0.05
"""Pulls the fitted slope to the prior's when the scored estimates barely differ in size."""

RANGE_LOW, RANGE_HIGH = 0.10, 0.90
"""The shares of real finishes that fall under the range's low end and under its high end."""

KIND_WEIGHT = 2.0
"""How many scored estimates of any kind and size stand next to the ones like this estimate.

With fewer of its own kind and size (:func:`_alike`), all of them lead the correction.
"""

NEAR = 1.0
"""How far apart two estimates still count as alike, in ln units of their most likely values.

The width of a Gaussian weight: an estimate e times as long counts 0.6, one e*e times 0.14.
"""

NEAR_RUN = 1.5
"""The same width for how long the two tasks had run when asked, in ln units (:func:`_run`)."""

OTHER_PHASE = 0.3
"""What an estimate made in the other phase of a run counts, next to 1 (:func:`_closing`)."""

OTHER_MACHINE = 0.1
"""What an estimate made on another machine counts for the most likely value (:func:`_alike`)."""

RANGE_NEAR = 0.65
"""The range is read off estimates this many times as near as the most likely value is.

How far the real finishes spread depends more sharply on the estimate than where their
middle lies, so both widths (:data:`NEAR`, :data:`NEAR_RUN`) are narrowed by this for it.
"""

PRIOR_INTERCEPT, PRIOR_SLOPE = -1.63, 1.27
"""The line a new installation starts from: ln(real s) = intercept + slope * ln(agent's best s).

Fitted on the 1,294 scored estimates of 2026-11-20 to 2026-12-12 whose tasks are on the
judge's dev side (``eta_judge.in_split``): its held-out side has not been seen by a constant
of this file.
"""

PRIOR_LOW, PRIOR_HIGH = -1.16, 1.14
"""Where the 10% and the 90% of those estimates' real finishes lay, in ln units off the line."""

_YEAR_S = 365 * 86400.0
"""No estimate reaches further (the time-left sentence states none that does)."""

READ_FIRST = (
    "You have not read the task yet: call task_context with the task id the prompt names, "
    "then give the answer and its time-left sentence."
)
"""What the agent is told, once, when it states an estimate of a task it has not looked at."""

EFFORT = "low"
"""The reasoning effort the agent answers at (the ``run_effort`` of its model configuration).

Measured on 2026-12-17 by replaying moments of the judge's dev side, each on the model
of its task: with two model calls at the task's own effort (up to ``max``) a run took
31.6 s on average and 78 s at the slowest tenth; with one call (the context in the
prompt) at ``low``, 6.5 s and 9.3 s, for half the cost.  On 100 moments the corrected
estimates were as far off either way (mean log error 0.793 and 0.791).
"""

SPEED = "fast"
"""The speed the agent is served at (the ``run_speed`` of its model configuration).

``"fast"`` asks the provider for its faster serving of the same model, where it has
one (the Anthropic API's fast mode, OpenRouter's fast service tier), at about twice
the price of a call; a model without one answers as before.  At :data:`EFFORT` the
Claude models of the measured runs wrote the answer with no reasoning tokens before
it, so what was left of a run's time was the time the provider takes to write it.

Measured on 2026-12-17 on the moments of :data:`EFFORT`, one run after another: 3.5
to 3.8 s on average and 4.7 to 5.8 s at the slowest tenth, for what the two calls it
replaces cost; on 40 moments of the judge's held-out side 3.1 s against 33.0 s.  The
corrected estimates stayed as far off (mean log error 0.768 on the dev side, 0.826
against 0.825 held out).  ``"standard"`` takes 5.6 to 6.7 s for half the cost.
"""

TEXT_BLOCKS = ("text", "input_text")
"""The types of a message's text blocks: Chat Completions' and Anthropic's, the Responses API's."""

CONTEXT_HEADING = "\n\nTASK CONTEXT\n\n"
"""What separates the prompt from the task context :meth:`EtaSea.llm_call_hook` adds to it."""

_TASK_ID = re.compile(r"\b[0-9a-f]{32}\b")


def _estimates_of_caller() -> Future[list[dict[str, Any]]]:
    """Begin to read the estimates in the history rows of the user the calling code runs for."""
    from kiss.server import access

    return eta_observations.reading(access.caller_rows_sql())


class EtaSea(WorkerSea):
    """The ``/eta`` SEA."""

    as_of = 0.0
    """The instant the run's question is asked at (epoch seconds), as its prompt names it."""

    task_id = ""
    """The task the run's ``task_context`` call showed; empty before the call."""

    reminded = False
    """Whether the run's agent has been told to read the task first (:data:`READ_FIRST`)."""

    history: Future[list[dict[str, Any]]] | None = None
    """The history's estimates, read while the model answers; ``None`` when no read is out."""

    optional_hooks = ("llm_call_hook", "tool_call_hook")
    """Both hooks add to the answer and guard nothing: without the first the agent calls
    ``task_context`` itself, without the second its estimate stands uncorrected."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/eta help``."""
        return (
            "Estimates how long a running task still needs, as a range and a most likely "
            "time corrected by how its earlier estimates of finished tasks turned out, "
            "without editing files, running commands or using the internet: `/eta <task id>`. "
            "A running task shows this estimate in its Live card and, with compact mode "
            "off, in its Task Info line."
        )

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Configure the answering session: a worker with no built-in tools, at low effort.

        As for ``/ask``: the task still runs in the same working tree,
        so the ``none`` tool profile keeps every built-in tool but
        ``finish`` out, and it is ``locked`` against a caller's override.
        The model (the task's own unless a caller names one) answers at
        :data:`EFFORT`, when it takes a reasoning effort, at
        :data:`SPEED`, where its provider serves it faster, and without
        the prompt cache: a run of one model call never reads what it
        would pay to write (12% of the cost of 200 replayed runs).
        """
        return settings | {
            "tool_profile": "none",
            "locked": ["tool_profile"],
            "model_config": {"run_effort": EFFORT, "run_speed": SPEED, "enable_cache": False},
        }

    def prompt(self, task: str) -> str:
        """Return :data:`QUESTION` about the task and the instant *task* names.

        *task* names its target as ``<task id> as of <epoch seconds>``
        (:data:`~kiss.agents.sorcar.eta_observations.TARGET`): the panel
        writes it that way, and so does this method, so that the stored
        prompt of an estimate can be asked again as it was (asking the
        result of this method again returns it unchanged; an instant
        named more finely is asked about in its millisecond, never the
        next one).  A bare task id is asked about as of now; without
        one the target is the calling task (``{task_id}``, filled in by
        the daemon), as of now
        (:func:`~kiss.agents.sorcar.eta_observations.instant`).
        The instant is kept (:attr:`as_of`): it is the one
        :meth:`task_context` shows the task at and the one the estimate
        is corrected for, whatever the agent does.
        """
        named = eta_observations.TARGET.search(task)
        if named:
            task_id, self.as_of = named[1], eta_observations.millisecond(named[2])
        else:
            bare = _TASK_ID.search(task)
            task_id = bare[0] if bare else "{task_id}"
            self.as_of = eta_observations.instant(time.time())
        target = eta_observations.target_text(task_id, self.as_of)
        return QUESTION + "\n\n" + ADD_TO_PROMPT.format(target=target)

    def system_prompt(self, system_prompt: str) -> str:
        """Return the answering agent's whole system prompt, replacing the assembled one.

        :data:`SYSTEM_PROMPT` with the brand placeholders filled: who
        the agent is, the two-call recipe and the style of the answer.
        """
        return render_brand(SYSTEM_PROMPT)

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the only tool, :meth:`task_context`, and forget the task of an earlier run."""
        self.task_id, self.reminded, self.history = "", False, None
        return tools + [self.task_context]

    def tool_call_hook(self, name: str, args: dict[str, Any]) -> Verdict:
        """Correct the estimate of the ``finish`` call.

        An answer whose last sentence states the time left in numbers
        ends the run here, as the agent wrote it but for those numbers:
        they become the ones :meth:`corrected` makes of them, and the
        agent's own follow in brackets
        (:func:`~kiss.agents.sorcar.time_left.restate`).  An answer
        without the sentence and "Time left: unknown." are left as
        they are.  Numbers stated before any ``task_context`` call are
        of a task the agent has not looked at: the call is refused
        once (:data:`READ_FIRST`), and an agent that insists is left
        its answer as it is.
        """
        if name != "finish":
            return ALLOW
        answer = ensure_html(str(args.get("summary_in_html") or ""))
        agent = time_left.split(answer).estimate
        if agent is None:
            return ALLOW
        if not self.task_id:
            told, self.reminded = self.reminded, True
            return ALLOW if told else refuse(READ_FIRST)
        now = time.time()
        estimate = self.corrected(self.task_id, min(self.as_of or now, now), agent)
        success = coerce_bool(args.get("success", True))  # as ``finish`` itself reads it
        return end_run(time_left.restate(answer, estimate), success=success)

    def task_context(self, task_id: str) -> str:
        """Return everything that was known about a Sorcar task when the question was asked.

        Sections: header (prompt, running/finished status, model, work
        dir, start time, elapsed time, spend, last event time, planned
        rounds if reported, and "Now", the instant of the question in
        UTC and local time), dispatched sub-agent tasks (id, status,
        steps, cost, task text), the tail of the task's progress log, and
        its transcript entries oldest first — numbered TOOL CALL, RESULT,
        OUTPUT, ASSISTANT, THOUGHT, SUMMARY, USER, ASK ANSWER, FINISH
        and TASK RESULT lines.  The whole text is capped at 60k
        characters; when the transcript is longer, the oldest entries
        are dropped and the cut is marked.

        Args:
            task_id: The ``task_history`` row id (32 hex characters) of
                the task to inspect, as the prompt names it.

        Returns:
            The context text, or an error line when no task has that id.
        """
        from kiss.agents.sorcar.task_digest import context, no_task
        from kiss.server import access

        task_id = str(task_id or "").strip()
        if not access.caller_reads(task_id):
            # The model chose the id.  A task the session's user may not read is none
            # to it, and not the one whose history corrects the estimate either.
            return no_task(task_id)
        self.task_id = task_id
        return context(task_id, as_of_ms=round(self.as_of * 1000))

    def llm_call_hook(self, new_messages: list[Any]) -> list[Any]:
        """Add the task context to the prompt, so that one model call answers.

        The first call's user message names its target last (the
        daemon has filled in the ``{task_id}`` of a bare ``/eta``):
        that message gets :data:`CONTEXT_HEADING` and what
        :meth:`task_context` returns for the target (a text appended to
        a text content; to a list of blocks, a block of the type of its
        text blocks: ``text``, or the Responses API's ``input_text``), and
        the agent can call ``finish`` at once instead of asking for the
        context first, a whole model round trip.  Later calls, and a
        first message with no target, are sent as they are; the
        ``task_context`` tool still serves the latter.

        The estimate of the answer is corrected by the history
        (:meth:`corrected`), half a second to read: the read starts
        here, shared with the other runs that ask for it now
        (:func:`~kiss.agents.sorcar.eta_observations.reading`), and
        goes on while the model answers (:attr:`history`).

        Args:
            new_messages: The messages the next model call adds.

        Returns:
            *new_messages*, the prompt's message with the context added.
        """
        if self.task_id:
            return new_messages
        for index, message in enumerate(new_messages):
            if message.get("role") != "user":
                continue
            content = message.get("content")
            named = eta_observations.TARGET.findall(_text_of(content))
            if named:
                added = CONTEXT_HEADING + self.task_context(named[-1][0])
                self.history = _estimates_of_caller()
                return [
                    *new_messages[:index],
                    {**message, "content": _with_text(content, added)},
                    *new_messages[index + 1:],
                ]
        return new_messages

    def corrected(self, task_id: str, as_of: float, agent: TimeLeft) -> TimeLeft:
        """Return *agent*, the answering agent's estimate for *task_id*, as the history corrects it.

        The correction is :meth:`calibrate`'s, given what is known about
        this estimate and every scored estimate of a task that had ended
        by *as_of*, among those of the user this run is for
        (``kiss.server.access.caller_rows_sql``): how long the tasks of
        somebody else took corrects nothing here.  The history is the
        one :meth:`llm_call_hook` began to read when the model was
        asked, taken once, and read here when there is none.  The agent's own
        estimate is returned for a task the history does not hold and
        when the correction is no estimate
        (:func:`~kiss.agents.sorcar.time_left.is_estimate`), as the
        judge's backtest counts it.

        Args:
            task_id: The task the estimate is about.
            as_of: When the estimate was asked for (epoch seconds).
            agent: The estimate the agent stated.
        """
        history, self.history = self.history, None
        made = result_interruptible(history or _estimates_of_caller())
        known = eta_observations.query(made, task_id, as_of, agent)
        if known is None:
            return agent
        # Copies: other runs correct with the same read, and a script may change its rows.
        past = [dict(one) for one in eta_observations.history(made, as_of)]
        estimate = self.calibrate(known, past)
        return estimate if time_left.is_estimate(estimate) else agent

    def calibrate(self, known: dict[str, Any], past: list[dict[str, Any]]) -> TimeLeft:
        """Return the estimate of the time left that the scored estimates *past* make of *known*.

        Both arguments are observations as
        :mod:`kiss.agents.sorcar.eta_observations` describes them:
        *known* is what is known about the estimate to correct (the
        agent's ``best_s``, ``asked_at``, ...), *past* the estimates of
        tasks that have ended, each with its ``actual_s``.  This method
        is all the judge's backtest calls, so every correction is in
        here.

        The real time left is fitted as a line of the agent's most
        likely value, both in log space, each scored estimate weighted
        by its age (:data:`HALF_LIFE_DAYS`).  Tasks of one kind, and
        estimates of one size made as far into a run and in the same
        phase of it, miss that line together, so the scored estimates
        like this one (:func:`_alike`; a few of the others stand next
        to them, :data:`KIND_WEIGHT`) say where the real finish lies off
        it: the most likely value is the line moved to their median, the
        range runs from their 10% to their 90%.  The prior
        (:data:`PRIOR_INTERCEPT` ...) stands in for :data:`PRIOR_WEIGHT`
        scored estimates, so the first tasks of an installation move the
        correction gradually.
        """
        said = math.log(max(known["best_s"], 1.0))
        centre = PRIOR_INTERCEPT + PRIOR_SLOPE * said
        low, high = PRIOR_LOW, PRIOR_HIGH
        age_days = (known["asked_at"] - np.array([one["ended_at"] for one in past])) / 86400.0
        weight = 0.5 ** (np.maximum(age_days, 0.0) / HALF_LIFE_DAYS)
        if weight.sum() > 0:  # else no scored estimate, or none recent enough to count at all
            x = np.log(np.maximum([one["best_s"] for one in past], 1.0))
            y = np.log(np.maximum([one["actual_s"] for one in past], 1.0))
            x_mean, y_mean = np.average(x, weights=weight), np.average(y, weights=weight)
            spread = np.average((x - x_mean) ** 2, weights=weight)
            together = np.average((x - x_mean) * (y - y_mean), weights=weight)
            slope = (together + SLOPE_RIDGE * PRIOR_SLOPE) / (spread + SLOPE_RIDGE)
            off = y - (y_mean + slope * (x - x_mean))
            trust = float(weight.sum()) / (float(weight.sum()) + PRIOR_WEIGHT)
            others = KIND_WEIGHT / weight.sum()
            order = np.argsort(off)  # one sort for both weightings of the residuals
            alike = weight * (_alike(known, past, x - said, 1.0, True) + others)
            (middle,) = _quantiles(off, alike, order, 0.5)
            centre += trust * (float(y_mean + slope * (said - x_mean)) + middle - centre)
            alike = weight * (_alike(known, past, x - said, RANGE_NEAR, False) + others)
            middle, lowest, highest = _quantiles(off, alike, order, 0.5, RANGE_LOW, RANGE_HIGH)
            low += trust * (lowest - middle - low)
            high += trust * (highest - middle - high)
        best = min(math.exp(min(centre, math.log(_YEAR_S))), _YEAR_S)
        return TimeLeft(best * math.exp(low), best, min(best * math.exp(high), _YEAR_S))


def _alike(
    known: dict[str, Any],
    past: list[dict[str, Any]],
    apart: np.ndarray,
    width: float,
    same_machine: bool,
) -> np.ndarray:
    """Return how much each estimate of *past* is like the estimate *known*, from 0 to 1.

    Alike are the estimates of tasks of the same kind, the ones that
    run the same SEA (``""``: plain Sorcar): the agent misjudges a
    quick ``/kssync`` and a day-long plain task in opposite directions.
    With *same_machine*, an estimate made on another machine counts
    :data:`OTHER_MACHINE` of one made on the same: a machine's tasks
    miss together (its speed, and the work its user sends to it).
    The most likely value is read that way; the spread of the range
    is taken from every machine's alike, as one machine's are too few
    to tell its ends.  An observation of an older build, without a
    ``machine``, counts as one of this history's own machine (``""``).
    Among them, the nearer the agent's most likely value the more
    alike (*apart* is how far each one's lies from this one's, in ln
    units; :data:`NEAR`), and the nearer the time the task had run
    when it was made (:data:`NEAR_RUN`): half an hour into a run the
    agent sees less of what is left than at the start or after hours.
    Both widths are multiplied by *width*.  An estimate made in the
    other phase of a run (:func:`_closing`) counts :data:`OTHER_PHASE`
    of one made in the same.
    """
    kind = np.array([
        (one["sea"] == known["sea"])
        * (
            1.0
            if not same_machine or one.get("machine", "") == known.get("machine", "")
            else OTHER_MACHINE
        )
        for one in past
    ])
    later = np.array([_run(one) for one in past]) - _run(known)
    phase = np.array([_closing(one) for one in past]) == _closing(known)
    near = np.exp(-0.5 * ((apart / NEAR) ** 2 + (later / NEAR_RUN) ** 2) / width**2)
    weights: np.ndarray = kind * np.where(phase, 1.0, OTHER_PHASE) * near
    return weights


def _run(one: dict[str, Any]) -> float:
    """Return how long the task of the estimate *one* had run when it was made, in ln units.

    A minute is added: the panel asks first a minute into a run, and
    the seconds before that make no difference.
    """
    return math.log(one["elapsed_s"] + 60.0)


def _closing(one: dict[str, Any]) -> bool:
    """Return whether the task of the estimate *one* was in its closing phase when it was made.

    It was when the sub-agents it had started had all finished: what
    is left then is the task's own merging, checking and reporting,
    and the agent overestimates it, while with sub-agents still
    running it underestimates what they and the work after them take.
    """
    return bool(one["children"] > 0 and one["children_running"] == 0)


def _quantiles(
    values: np.ndarray, weights: np.ndarray, order: np.ndarray, *shares: float
) -> list[float]:
    """Return, for each of *shares*, the value under which that share of the *weights* lies.

    *order* is ``np.argsort(values)``, sorted once by the caller for every weighting.
    """
    reached = np.cumsum(weights[order])
    at = np.searchsorted(reached, np.array(shares) * reached[-1])
    return [float(value) for value in values[order][at]]


def _text_blocks(content: Any) -> list[dict[str, Any]]:
    """Return the text blocks of a message's *content*; none unless it is a list of blocks."""
    if not isinstance(content, list):
        return []
    return [
        block for block in content
        if isinstance(block, dict) and block.get("type") in TEXT_BLOCKS
    ]


def _text_of(content: Any) -> str:
    """Return the text of a message's *content*: a text, or the text blocks of a list of blocks."""
    if isinstance(content, str):
        return content
    return "".join(str(block.get("text", "")) for block in _text_blocks(content))


def _with_text(content: Any, added: str) -> Any:
    """Return a message's *content* that holds text, with the text *added* at its end.

    A text gets it appended; a list of blocks gets one more block, of
    the type of its text blocks (a Responses API request takes no
    ``text`` block among its ``input_text`` ones).
    """
    if isinstance(content, str):
        return content + added
    return [*content, {"type": _text_blocks(content)[-1]["type"], "text": added}]

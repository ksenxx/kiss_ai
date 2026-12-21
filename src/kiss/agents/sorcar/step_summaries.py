# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Progress summaries written by the provider's small model (the ``summary`` cache lever).

A run with the ``summary`` tool has its model call it at every tenth
step (the root layer's cadence, :mod:`kiss.agents.seas.base.base_sea`):
a whole call of the task's model, which reads the entire context and
writes the summary at its output price.  In the 7 days of history the
audit of 2026-12-06 read
(``reports/2026-12-06-prompt-cache-write-audit.html``) the calls that
did nothing else were 7.5% of the Claude calls, keep-alive pings
aside, and cost 3.35% of the Claude spend without their cache writes.

With ``DEFAULT_CONFIG.cache_small_model_summaries``
(``KISS_CACHE_LEVERS=summary``) such a run has neither the tool nor the
rules that ask for it (:func:`small_model_for` decides which runs).
Its ``llm_call_hook`` is a :class:`StepSummaries` instead, whatever
hooks the caller passed: after every tenth reply of a session it has
one tool-less call write the summary from a digest of the steps
(:func:`~kiss.agents.sorcar.handoff_digest.steps_digest`), never from
the conversation: the small model shares no prompt cache with the
task's model, so it would pay the full input price for every token.

That call is made through the binding of the model object that makes
the task's calls at that moment
(:func:`~kiss.core.models.model_info.bound_like`): its adapter class,
its SDK client (endpoint, credential, headers) and every field of its
configuration that routes a request.  Only the model's name and the
generation settings are the writer's own (:func:`writer_config`), so
the digest reaches no endpoint, account or upstream provider that the
task's own calls do not.

The summary is published as the ``summary`` tool call every client
renders, recorded in the trajectory and appended to the conversation
as a ``user`` message; its call is billed to the task and recorded as
an ``llm_call`` of the model that wrote it.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from kiss.agents.seas.base.base_sea import SUMMARY_EVERY_STEPS
from kiss.agents.sorcar.handoff_digest import (
    SUMMARY_CHARS,
    SUMMARY_NOTE_HEAD,
    steps_digest,
    summary_notes,
)
from kiss.agents.sorcar.task_digest import clip
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_agent import KISSAgent
from kiss.core.llm_reply import LLMReply
from kiss.core.models.model_families import family_of
from kiss.core.models.model_info import (
    bound_like,
    custom_model_config,
    get_fast_model_for,
    get_model_prices,
    is_known_model,
    share_client,
)
from kiss.core.tool_verdict import ALLOW, Verdict
from kiss.core.utils import substitute_prompt_args

if TYPE_CHECKING:
    from kiss.agents.sorcar.sorcar_agent import SorcarAgent

logger = logging.getLogger(__name__)

SUMMARY_TIMEOUT_SECONDS = 20.0
"""How long the writing model may stay silent in its answer before the summary is given up."""
SUMMARY_MAX_TOKENS = 1500
"""Output cap of a summary call: its text (:data:`SUMMARY_CHARS`) and what little it reasons."""
TASK_CHARS = 600
"""Characters of the task text shown to the writing model."""
DIGEST_CHARS = 60_000
"""Characters of the steps' digest shown to the writing model (some 15k tokens), the newest kept."""
OPENROUTER_OPENAI_SMALL_MODEL = "openrouter/openai/gpt-6-luna-medium"
"""The small model of a GPT task on OpenRouter, whose fast model is a Claude model."""

SUMMARY_PROMPT = """\
An AI agent is working on the task below and is not done. The record below holds its steps \
since its last progress summary (earlier steps, if any, were summarized before). Write the \
progress summary of these steps, for the user who watches the task and for the agent's own \
later reference: at most 5 short Markdown bullets, 700 characters in all at most, in the \
order things happened. Say what the steps established and what they changed: what was found, \
what was added or changed in which file and what the change does, what a test or check run \
reported (its counts, its errors), what was decided. Leave out how the tools were used: which \
command read which file, an edit that was retried, a call that was refused and issued again, \
the paths of scratch and worktree directories. Group the steps that belong together instead \
of listing them one by one, and say of several files or commands together only what the \
record shows for each of them. Report figures, names and paths only as the record states \
them, each for the command or the file it belongs to: add up, count, compare and conclude \
nothing yourself. A step's words were written before its calls ran: a count or a total in \
them is the state before that step, and is reported as such or left out. The middle of a \
long argument or result is left out of the record: say nothing about the record itself, \
neither what it leaves out nor what it does not show. Use only the record and write about \
nothing else: not about steps it does not hold, not about what remains to be done. Write the \
bullets alone: no heading, no advice, no closing remark.

## Task
{task}

## Record of the steps (the agent's words, its tool calls, the start and the end of each result)
{steps}
"""
"""The writing model's whole prompt: the task's opening text and the digest of the steps.

It asks for what the steps established, not for how the tools were
used.  Nine runs of the shared bench (2026-12-19, opus-5.5-high, three
summaries of each by ``claude-haiku-5.5``, graded blind against the
complete record by ``gpt-6.2-sol-high`` and by
``gemini-4-hydrogen-high``): with the prompt and the record of the
revision before this one the summaries scored 4.7 and 3.7 of 10 where
the task model's own scored 8.0 and 8.1, and 42% of their text was of
no use to a reader; with this prompt and the record of
:func:`~kiss.agents.sorcar.handoff_digest.steps_digest` as it is now,
7.4 and 6.9 against 7.3 and 8.1.  Two in three still hold a statement
the record does not support, one in three of the task model's own.
"""


def note_costs_the_cache(task_model: str) -> bool:
    """Return whether a summary appended to the conversation costs *task_model* its prompt cache.

    True for a Gemini model, on every route.  In the three live runs of
    2026-12-06 on ``gemini-3.1-pro-preview`` (``evidence/D/gemini_on*.log``
    in ``reports/2026-12-06-prompt-cache-levers/evidence.tar.gz``) the
    call that followed the first note, a ``user`` turn of text behind
    the turn of the function response, had a smaller prompt than the
    call before it, although the conversation had grown, and read
    nothing from the prompt cache: the whole context at the full input
    price, more than the two summaries of the run saved.  The same
    models reached through OpenRouter were not measured and are treated
    like them.

    Args:
        task_model: The model a task runs on.
    """
    return family_of(task_model) == "google"


def usable_small_model(task_model: str, base_url: str | None) -> str:
    """Return the small model that may be sent the steps of a task on *task_model*, else ``""``.

    The fast model of the provider *task_model*'s name routes to
    (:func:`~kiss.core.models.model_info.get_fast_model_for`), when the
    same vendor trained it, the catalog still lists it, nobody registered
    it at an endpoint of its own (``MY_MODELS.json``) and its name routes to the endpoint the
    task's own calls go to: a task's steps are sent to no vendor and to
    no endpoint that does not already receive them.  The task's
    endpoint is the *base_url* it runs with, else where its name
    routes, as ``set_model`` compares two endpoints
    (:func:`~kiss.agents.sorcar.sorcar_agent._endpoint_of`).

    This chooses a name and nothing else: the request that carries it
    is sent through the task's own binding (:meth:`StepSummaries._ask`).

    Args:
        task_model: The model the task runs on.
        base_url: The API root that model's requests go to, when it has
            one of its own (``None``: its name routes it).
    """
    from kiss.agents.sorcar.sorcar_agent import _endpoint_of

    small = get_fast_model_for(task_model)
    if small.startswith("openrouter/") and family_of(task_model) == "openai":
        small = OPENROUTER_OPENAI_SMALL_MODEL
    if (
        not small
        or not is_known_model(small)
        or family_of(small) != family_of(task_model)
        or custom_model_config(small)
    ):
        return ""
    return small if _endpoint_of(small, None) == _endpoint_of(task_model, base_url) else ""


def small_model_for(task_model: str, model_config: dict[str, Any] | None = None) -> str:
    """Return the small model that writes the summaries of a run on *task_model*, else ``""``.

    ``""``, so the run's model keeps its own ``summary`` tool:

    * with the ``summary`` lever off;
    * for a Gemini model (:func:`note_costs_the_cache`);
    * when no small model may be sent the task's steps
      (:func:`usable_small_model`);
    * when the task's model costs no more per output token than that
      small model (the small model itself, a subscription CLI model, a
      model without a price): moving its summaries would save nothing.

    Args:
        task_model: The model the run starts on.
        model_config: The model configuration the run starts with.
    """
    if not DEFAULT_CONFIG.cache_small_model_summaries or note_costs_the_cache(task_model):
        return ""
    small = usable_small_model(task_model, (model_config or {}).get("base_url"))
    if not small or get_model_prices(task_model)[1] <= get_model_prices(small)[1]:
        return ""
    return small


GENERATION_CONFIG_KEYS = frozenset({
    # What the model is told (a conversation kept by the provider included) and may call.
    "system_instruction", "system", "instructions", "plain_io", "previous_response_id",
    "conversation", "tools", "tool_choice", "tool_config", "parallel_tool_calls", "functions",
    "function_call", "max_tool_calls", "automatic_function_calling", "web_search_options",
    "plugins", "mcp_servers", "container",
    # How much it may write and think.
    "max_tokens", "max_completion_tokens", "max_output_tokens", "reasoning_effort", "reasoning",
    "thinking", "thinking_config", "output_config", "verbosity", "text",
    # What it samples and in which form it answers.
    "temperature", "top_p", "top_k", "seed", "stop", "stop_sequences", "frequency_penalty",
    "presence_penalty", "logit_bias", "logprobs", "top_logprobs", "n", "candidate_count",
    "response_format", "response_mime_type", "response_schema", "response_json_schema",
    "response_modalities", "modalities", "audio", "speech_config", "prediction", "output_format",
    # The prompt cache of the task's conversation, and how long its model may stay silent.
    "enable_cache", "cache_control", "cached_content", "prompt_cache_key",
    "prompt_cache_retention", "prompt_cache_options", "context_management", "stream_stall_timeout",
})
"""The keys of a model configuration, and of its ``extra_body``, that shape a model's answer.

They are the task's model's own and are not the summary writer's.  Every
other key is taken to route a request (the endpoint's ``extra_headers``
and ``extra_query``, ``use_responses_api``, an OpenRouter ``provider``
restriction, a ``service_tier``, ``store``, ``metadata``, a CLI's
``work_dir``) and is kept, a key nobody listed included: a generation
key that is kept can at worst fail the summary, which is then skipped,
while a routing key that is dropped sends the task's steps elsewhere.
"""


def writer_config(task_config: dict[str, Any]) -> dict[str, Any]:
    """Return the configuration of a summary's writer on the route of *task_config*.

    Args:
        task_config: The configuration of the model that makes the
            task's calls.

    Returns:
        What of *task_config* and of its ``extra_body`` routes a request
        (all but :data:`GENERATION_CONFIG_KEYS`), with the writer's own
        generation settings: the prompt is read once (nothing of it is
        worth a cache write) and the bullets take little thought.
    """
    config = {key: value for key, value in task_config.items() if key not in GENERATION_CONFIG_KEYS}
    if isinstance(config.get("extra_body"), dict):
        config["extra_body"] = {
            key: value for key, value in config["extra_body"].items()
            if key not in GENERATION_CONFIG_KEYS
        }
    return config | {
        "enable_cache": False,
        "reasoning_effort": "low",
        "max_tokens": SUMMARY_MAX_TOKENS,
        "stream_stall_timeout": SUMMARY_TIMEOUT_SECONDS,
    }


class StepSummaries:
    """The ``llm_call_hook`` of a run whose progress summaries the harness writes.

    Wraps the hook the run was given.  Before a call of the task's
    model that follows every :data:`SUMMARY_EVERY_STEPS`-th reply of the
    running session, it has the summary of the steps since the last
    one written (:meth:`_ask`) and appends it to the messages of that
    call.  The replies are counted in the session's own trajectory, so
    a new session owes nothing for the one before it.  A session whose
    such reply is its last has no next call: :meth:`after_reply`, the
    run's ``llm_response_hook``, has its summary written.

    A summary is asked for once: one that cannot be written (the
    request was refused, the answer was blank, the model went silent
    for :data:`SUMMARY_TIMEOUT_SECONDS` in its answer) is logged and
    skipped, and the next one covers its steps too.  The request itself
    is sent as the model's adapter sends any request, so one the
    provider fails (an HTTP 500) is sent again by the provider's SDK
    before it counts as refused.  A Stop of the task propagates.
    """

    def __init__(
        self,
        agent: SorcarAgent,
        hook: Callable[[list[Any]], list[Any]] | None,
        response_hook: Callable[[LLMReply], Verdict] | None,
    ) -> None:
        self.agent = agent
        self.hook = hook
        self.response_hook = response_hook
        self.asked: tuple[KISSAgent | None, int] = (None, 0)
        """The session and the number of its replies the last summary was asked for."""

    def __call__(self, new_messages: list[Any]) -> list[Any]:
        """Return the new messages of the next model call, with the summary that is due.

        Args:
            new_messages: The messages the conversation gained since the
                last call of the task's model.

        Returns:
            What the wrapped hook makes of *new_messages*, followed by
            the summary's ``user`` message when one was written; a
            Gemini model is sent none (:func:`note_costs_the_cache`).

        Raises:
            BudgetExceededError: When the summary's call used up the
                task's budget.
        """
        if self.hook is not None:
            new_messages = self.hook(new_messages)
        executor = self.agent._current_executor
        # The hook of a running session.
        assert executor is not None
        replies = sum(message.get("role") == "model" for message in executor.messages)
        note = self._summarize(executor, replies)
        if note is None:
            return new_messages
        # The call was paid from the task's budget: a task it used up ends
        # here, as at the top of the step, not after one more call of its model.
        executor._check_limits()
        if not note or note_costs_the_cache(executor.model_name):
            return new_messages
        return [*new_messages, {"role": "user", "content": note}]

    def after_reply(self, reply: LLMReply) -> Verdict:
        """Have the summary written that is due with a reply the session ends on.

        The run's ``llm_response_hook``, around the one it was given.  A
        reply that calls ``finish``, or on which that hook ends the run,
        is followed by no call of the task's model: when it is a
        :data:`SUMMARY_EVERY_STEPS`-th reply, the summary of the steps
        before it is written now, shown and recorded, and appended to no
        conversation.  Should the session go on after all (a refused
        ``finish``), its next summary covers the steps from here on.

        Written only where the account a request is sent as is fixed in
        an SDK client the task's model holds (:meth:`_ask`).  A ``cc/``
        or ``codex/`` CLI resolves its login at every spawn and a
        Bedrock client may sign each request with credentials AWS
        refreshed, and no request of the task's follows here that would
        be sent as the same account: such a session ends without this
        summary.

        Args:
            reply: The reply the task's model just gave; its tool calls
                have not run and it is not in the trajectory yet.

        Returns:
            The verdict of the wrapped hook, ``ALLOW`` without one.
        """
        verdict = self.response_hook(reply) if self.response_hook is not None else ALLOW
        executor = self.agent._current_executor
        # The hook of a running session.
        assert executor is not None
        ends = verdict.ends_run or any(call["name"] == "finish" for call in reply.tool_calls)
        live = executor.model
        if ends and live.client is not None and not getattr(live, "bedrock", False):
            replies = sum(message.get("role") == "model" for message in executor.messages)
            self._summarize(executor, replies + 1)
        return verdict

    def _summarize(self, executor: KISSAgent, replies: int) -> str | None:
        """Have the summary written that is due after *replies* replies of *executor*, once.

        Returns:
            ``None`` when none is due: *replies* is no multiple of
            :data:`SUMMARY_EVERY_STEPS`, or that summary was asked for
            already.  Else what :meth:`_write` returns, ``""`` when the
            summary could not be written (logged).
        """
        if not replies or replies % SUMMARY_EVERY_STEPS or self.asked == (executor, replies):
            return None
        # Before the call: a step that is retried, or whose summary failed, does not ask again.
        self.asked = (executor, replies)
        try:
            return self._write(executor)
        except Exception:
            logger.warning("Progress summary skipped", exc_info=True)
            return ""

    def _write(self, executor: KISSAgent) -> str:
        """Summarize *executor*'s steps since its last summary; publish and record the summary.

        Returns:
            The summary as the ``user`` message the task's model reads,
            ``""`` when the model asked wrote nothing.
        """
        messages = executor.messages
        notes = summary_notes(messages)
        start = notes[-1][0] + 1 if notes else 0
        replies_before = sum(message.get("role") == "model" for message in messages[:start])
        steps = steps_digest(messages[start:], replies_before + 1)
        task = next((str(m.get("content")) for m in messages if m.get("role") == "user"), "")
        text = self._ask(executor, clip(task.strip(), TASK_CHARS), steps[-DIGEST_CHARS:])
        if not text:
            return ""
        # The events of a ``summary`` call, as the model's own makes them:
        # the chat folds the panels above into the summary's.
        arguments = {"description": text}
        self._print("summary", type="tool_call", tool_input=arguments)
        self._print(
            "", type="tool_result", tool_name="summary", tool_input=arguments, is_error=False
        )
        note = SUMMARY_NOTE_HEAD + text
        executor._add_message("user", note)
        return note

    def _ask(self, executor: KISSAgent, task: str, steps: str) -> str:
        """Have the summary of *steps* written; bill the call to the task (:meth:`_bill`).

        The request is made through the binding of the model object that
        makes the session's calls now (a ``set_model`` or a fallback may
        have replaced the one the run started on): a model of its
        adapter class on its SDK client
        (:func:`~kiss.core.models.model_info.bound_like`), configured
        with every routing field of its configuration
        (:func:`writer_config`).  It carries the name of that model's
        small model (:func:`usable_small_model`), else that model's own.

        Args:
            executor: The running session.
            task: The task's opening text.
            steps: The digest of the steps.

        Returns:
            The summary, clipped to :data:`SUMMARY_CHARS`.
        """
        from kiss.agents.sorcar.sorcar_agent import _endpoint_url, side_call_binding

        live = executor.model
        name = usable_small_model(live.model_name, _endpoint_url(live)) or live.model_name
        model = bound_like(live, name, writer_config(live.model_config))
        model.add_message_to_conversation(
            "user", substitute_prompt_args(SUMMARY_PROMPT, {"task": task, "steps": steps})
        )
        writer = KISSAgent("Step Summary Writer")
        writer.model = model
        binding = side_call_binding(self.agent)
        started = time.time()
        try:
            text, _ = writer._billed_model_call(model.generate)
        finally:
            # The client goes back as the call left it: one the adapter
            # closed to abort a silent request is no client of the task's
            # model either, which then builds its next one.
            share_client(model, live)
            # Also for a call that failed or that a Stop ended: what the
            # provider billed of it is the task's spend.
            self._bill(writer, name, executor.step_count, started, binding)
        return clip(text.strip(), SUMMARY_CHARS)

    def _bill(
        self, writer: KISSAgent, model: str, step: int, started: float, binding: tuple[Any, str]
    ) -> None:
        """Charge *writer*'s call to the task and publish the ``llm_call`` event of a billed one.

        The call is charged like any call made for the task outside its
        agent loop (:func:`~kiss.agents.sorcar.sorcar_agent.side_call_binding`),
        but it leaves an ``llm_call`` event of its own, so the split by
        model and the cost reports count it under *model* with its
        tokens; the charge itself is therefore filed under no model.

        Args:
            writer: The agent that made the call.
            model: The model it asked.
            step: The step of the task the call was made in.
            started: ``time.time()`` taken before the call.
            binding: The task the call was made for, as it started.
        """
        from kiss.agents.sorcar.sorcar_agent import _attribute_side_call_usage

        _attribute_side_call_usage(
            self.agent, "", writer.budget_used, writer.total_tokens_used, binding
        )
        if writer.last_call_usage is not None:
            self._print(
                "",
                type="llm_call",
                model=model,
                step=step,
                duration_ms=int((time.time() - started) * 1000),
                **writer.last_call_usage,
            )

    def _print(self, content: str, **event: Any) -> None:
        """Publish one event of the summary through the task's printer, when it has one."""
        if self.agent.printer is not None:
            self.agent.printer.print(content, **event)

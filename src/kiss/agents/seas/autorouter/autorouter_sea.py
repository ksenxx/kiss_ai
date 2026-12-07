# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Autorouter agent — runs a task on the cheapest model tier that will finish it.

Frontier models cost 40 to 100 times more per token than small models, and
most agent tokens go to exploration, file reads, test output and mechanical
edits that a small model handles as well.  This SEA takes a task, splits it
into units of work that each have a mechanical acceptance check, classifies
every unit into a tier (``small``, ``medium``, ``frontier``) with the
non-generative ``decide`` tool, picks the preferred runnable model of that
tier from the single candidate list :data:`MODELS` (a model's tier is its
catalog cost band, :func:`model_tier`), dispatches the unit to that model through the
built-in ``run_agent`` tool (or switches its own model with ``set_model`` at
a phase boundary), verifies the result through the
acceptance check, escalates one tier up on a verified failure, and logs every
decision to the ledger ``$KISS_HOME/MODEL_DECISIONS.md`` (``$KISS_HOME`` when
set), which is shared by every task so it accumulates the routing history of
the installation; each row carries the task id of the run that wrote it.  The
objective is cost per accepted task, not cost per token.

Three ways to run it::

    /autorouter add a --json flag to the export command and cover it with tests

    run_agent(agent="src/kiss/agents/seas/autorouter/autorouter_sea.py", task="...")

    pick ``autorouter`` in the model picker: every task of the tab runs
    through this SEA (see ``register_as_model()`` below)

The routing protocol (:data:`SYSTEM_PROMPT`) is added to the default Sorcar
system prompt by the ``system_prompt`` method; the
deterministic parts — the priced candidate menu, the pick, the cost estimate
and the decision ledger — are the tools this module exposes through
``tools()``.  Candidate order is :data:`MODELS`, ranked by measured coding
quality per dollar (researched 2026-09-24); prices, availability and so the
tier of every candidate come from :mod:`kiss.core.models.model_info` at call
time, so the menu is always the one this installation can run.  The prompt's "Observed model
evidence" section is read from ``$KISS_HOME/AUTOROUTER.md`` (:func:`evidence_path`)
when this file loads: a dated table plus bullets on what this installation's
own task history shows about each model's cost, speed and reliability, at
most :data:`EVIDENCE_MAX_CHARS` characters of it (:func:`observed_evidence`
cuts a longer file at a line boundary).
:mod:`kiss.agents.seas.rsi7d.rsi7d_sea` rewrites that file from
``$KISS_HOME/history.db`` (so refreshing the evidence never edits this SEA),
refusing text over the same cap, and the protocol treats it as the
posterior over the tier-order prior.

``settings()`` (a sequential ``worker`` that picks its model per run) and
the methods ``system_prompt()`` / ``register_as_model()`` /
``on_picked_as_model()`` of :class:`AutorouterSea` follow the SEA contract in
:mod:`kiss.agents.seas.base.base_sea`.  Picking ``autorouter`` in the model picker
also keeps the evidence fresh: the ``on_picked_as_model(work_dir)`` hook
(:func:`schedule_weekly_rsi7d`) makes sure an enabled weekly cron job that
runs ``/rsi7d autorouter`` exists, creating or resuming it when it does not.
"""

from __future__ import annotations

import json
import math
import sqlite3
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kiss.agents.seas.base.base_sea import BaseSea
from kiss.core.brand import HOME_DIR
from kiss.core.config import kiss_home, machine_home
from kiss.core.file_lock import lock_exclusive, unlock
from kiss.core.models.model_info import MODEL_INFO, get_available_models, get_default_model
from kiss.core.utils import seed_file_atomically
from kiss.scripts.sync_kiss_notes import SyncError, read_note
from kiss.server.agent_state import current_agent

RSI7D_SEA_RELATIVE = "src/kiss/agents/seas/rsi7d/rsi7d_sea.py"
"""The rsi7d SEA's path inside a KISS checkout; the weekly job relays to it."""

RSI7D_JOB_NAME = "Weekly rsi7d: autorouter evidence and prompt (Sat 1am PT)"
"""Name of the weekly ``/rsi7d autorouter`` cron job; :func:`schedule_weekly_rsi7d`
recognises the job by this name alone, so a user may retune its budget or schedule."""

RSI7D_JOB_SCHEDULE = "0 1 * * 6"
"""Saturday 01:00 America/Los_Angeles (cron expressions are Pacific-evaluated), a day
before the hand-scheduled full ``/rsi7d all`` sweep so the two never share the checkout."""

RSI7D_JOB_MODEL = "openrouter/anthropic/claude-fable-5.2-max"
"""Model of the job and of the rsi7d run when runnable, else :func:`orchestrator_model`."""

ROUTER_MODEL = "openrouter/anthropic/claude-opus-5.5-medium"
"""Model every routed session runs on (the ``model`` of :meth:`AutorouterSea.settings`)."""

RSI7D_JOB_BUDGET_USD = 25.0
"""Budget (USD) the relay passes explicitly to the nested rsi7d run.

An explicit ``run_agent`` argument wins over the SEA's ``settings()``
(:data:`~kiss.agents.sorcar.sea_settings.PRECEDENCE_RULE`), so this value,
not rsi7d's own ``max_budget`` setting, caps the run; the dollar sentence
of :data:`RSI7D_TASK` tells the run how much of it to spend.
"""

RSI7D_JOB_RELAY_BUDGET_USD = 5.0
"""What the relay session that calls ``run_agent`` may spend on top of the rsi7d run."""

RSI7D_JOB_TIMEOUT_SECONDS = 2 * 3600
"""Timeout of the nested rsi7d run; the job gets ten more minutes for its relay."""

RSI7D_TASK = (
    "autorouter. Work in the current work dir; edit only the autorouter SEA through your "
    "tools. Mine the last 7 days of autorouter runs and of the models it dispatched to, rewrite "
    "the observed model evidence with write_autorouter_evidence, and patch the autorouter "
    "prompt only where its own runs show a repeatable failure. Spend at most $20 in total and "
    "at most $8 on replays; replay only tasks that changed nothing on disk, with "
    "replay_in_place. "
    "Delete <scratch dir>/rsi7d/replays before finishing. Write the report to "
    "./reports/rsi7d-autorouter-<date>.md and, when the work dir is a git checkout, git add it."
)
"""The ``/rsi7d`` task text of the weekly job: the scope ``autorouter`` first, then the
instructions (see ``rsi7d_sea.parse_scope``)."""

RSI7D_JOB_PROMPT = (
    "Call the run_agent tool IMMEDIATELY, as your very first action, with these arguments "
    "and no others:\n"
    "  agent        = {sea!r}\n"
    "  task         = {task!r}\n"
    "  timeout      = {timeout!r}\n"
    "  max_budget   = {max_budget!r}\n"
    "  model        = {model!r}\n"
    "Do not explore source code, paraphrase the task, or call any other tool first. When "
    "run_agent returns, relay its result (the report path, whether the autorouter evidence "
    "was rewritten and whether its prompt was patched) as your final summary."
)
"""Prompt of the weekly job: a ``run_agent`` directive to the rsi7d SEA.

A cron prompt job cannot be the literal text ``/rsi7d autorouter``: the
scheduler prepends its unattended-run preamble, so the text no longer
starts with the slash command and the SEA would not be dispatched.  The
relay calls ``run_agent`` on the rsi7d file next to this one instead, in
the job's own work directory.
"""

DEFAULT_TOKENS_IN = 200_000
"""Prompt tokens a sub-agent that reads a medium codebase and runs tests uses."""

DEFAULT_TOKENS_OUT = 20_000
"""Completion tokens such a sub-agent produces."""

TIER_MAX_USD: dict[str, float] = {"small": 0.10, "medium": 1.00, "frontier": math.inf}
"""Cost bands, cheapest first: a model belongs to the first tier whose ceiling (USD) covers
its catalog cost for a reference unit of :data:`DEFAULT_TOKENS_IN` prompt and
:data:`DEFAULT_TOKENS_OUT` completion tokens (:func:`model_tier`)."""

TIER_NAMES = tuple(TIER_MAX_USD)
"""The routing tiers, cheapest first."""

Candidates = tuple[tuple[str, str], ...]
"""Ordered ``(model, note)`` candidates, preferred first."""

MODELS: Candidates = (
    (
        "openrouter/minimax/minimax-m4",
        "Best open weights and cheap model.",
    ),
    (
        "openrouter/z-ai/glm-5.4",
        "Z.ai flash; #1 on OpenRouter by weekly tokens.  Good at security.",
    ),
    (
        "openrouter/~openai/gpt-luna-latest-xhigh",
        "OpenAI small model, 1M context; cheapest cost per task",
    ),
    ("openrouter/~deepseek/deepseek-flash-latest", "DeepSeek flash"),
    ("openrouter/xiaomi/mimo-v2.6-flash", "Xiaomi's flash model"),
    ("openrouter/qwen/qwen3.8-max-prime", "Qwen's flagship model"),
    (
        "openrouter/anthropic/claude-haiku-5.5-max",
        "Anthropic small; 10x gpt-6-luna, only when Anthropic is required",
    ),
    (
        "openrouter/google/gemini-4-neon-xhigh",
        "Google flagship; best for writing text",
    ),
    ("openrouter/~x-ai/grok-latest", "xAI"),
    (
        "openrouter/openai/gpt-6.1-sol-xhigh",
        "OpenAI mid model, 400k context;",
    ),
    (
        "openrouter/anthropic/claude-sonnet-5.5-max",
        "Anthropic mid model; default when Anthropic is required",
    ),
    (
        "openrouter/~moonshotai/kimi-latest",
        "Moonshot, 1M context. Best cheaper alternative to claude-fable-5.2-max. Go-to model "
        "for security analysis and hardening.",
    ),
    (
        "openrouter/openai/gpt-6.2-astra-xhigh",
        "OpenAI frontier; priciest per step measured, reliable reviewer",
    ),
    (
        "openrouter/anthropic/claude-fable-5.2-max",
        "Anthropic top model; longest, hardest tasks only; measured stalls",
    ),
    (
        "openrouter/anthropic/claude-opus-5.5-max",
        "Anthropic's coding model; best coding model",
    ),
    (
        "openrouter/meta/muse-wonder",
        "Good general purpose model from Meta",
    ),
)
"""Every routing candidate in one list; the first runnable one of the asked tier wins.

The order is by measured coding quality per dollar as of 2026-09-24; the
notes carry what the 7-day task history measured (see the "Observed model
evidence" block of :data:`SYSTEM_PROMPT`, refreshed by ``/rsi7d``).  Edit
the order when models change; no tier is stored here: it follows from the
catalog price (:func:`model_tier`), so a price change moves a model to
another tier by itself.
"""

LEDGER_NAME = "MODEL_DECISIONS.md"
"""File name of the routing ledger inside the KISS home directory (``$KISS_HOME``)."""

LEDGER_HEADER = (
    "# Model routing decisions\n\n"
    "| time (UTC) | task_id | unit | tier | model | reason | outcome |\n"
    "|---|---|---|---|---|---|---|\n"
)
"""Title and table header written when the ledger is created."""

CELL_MAX_CHARS = 120
"""Longest ``unit``, ``reason`` or ``outcome`` cell :func:`log_decision` writes; a longer
one is cut and ends with ``...`` so a ledger row stays one terse line."""

EVIDENCE_NAME = "AUTOROUTER.md"
"""File name, inside the KISS home directory, of the observed model evidence
``/rsi7d`` refreshes: a stamp line, a dated table and bullets."""

EVIDENCE_MAX_CHARS = 2500
"""Most characters of the evidence file that reach the prompt (about 700 tokens).
``/rsi7d``'s ``write_autorouter_evidence`` refuses a longer text; :func:`observed_evidence`
cuts a longer file (hand-edited, or merged across machines) at a line boundary."""

EVIDENCE_CUT = (
    f"_[evidence cut at {EVIDENCE_MAX_CHARS} characters; `/rsi7d` rewrites the file within "
    "that size]_"
)
"""Line appended in place of the part of an over-long evidence file the prompt drops."""

NO_EVIDENCE = (
    f"_No observed evidence yet: `~/{HOME_DIR}/AUTOROUTER.md` is missing or empty. Route on the "
    "tier order alone until `/rsi7d all` has measured this installation's task history._"
)
"""What the prompt says in place of the evidence when the file is missing or empty."""


def evidence_path() -> Path:
    """Return the path of the observed model evidence: ``<KISS home>/AUTOROUTER.md``.

    The KISS home is ``$KISS_HOME`` when set, else the brand's home directory
    (``~/.kiss`` for KISS Sorcar, ``~/.s10s`` for Seamless Loop): the
    directory of ``history.db`` and the ledger, so the evidence ``/rsi7d``
    measures from the task history lives next to that history and travels
    with it.
    """
    return machine_home() / EVIDENCE_NAME


def observed_evidence() -> str:
    """Return the observed-model-evidence Markdown spliced into :data:`SYSTEM_PROMPT`.

    The content of :func:`evidence_path` with surrounding blank lines removed,
    or :data:`NO_EVIDENCE` when the file is missing, unreadable or blank.  A
    file over :data:`EVIDENCE_MAX_CHARS` characters is cut at the last line
    break within the cap (mid-line only when its first line alone exceeds
    the cap) and ends with :data:`EVIDENCE_CUT`, so a hand-edited or
    machine-merged file cannot inflate every prompt.  Evaluated when this
    module loads, which the daemon does for every task the SEA runs, so a
    refreshed file reaches the next task's prompt.

    The file is read under its lock (``sync_kiss_notes.read_note``), which
    a notes sync holds while it rewrites the file in place: it is never
    seen half rewritten.  A file that is not UTF-8, is no regular file or
    stays locked is unreadable.
    """
    try:
        text = (read_note(str(evidence_path())) or "").strip()
    except (OSError, UnicodeError, SyncError):
        text = ""
    if len(text) > EVIDENCE_MAX_CHARS:
        head = text[: EVIDENCE_MAX_CHARS + 1]  # a break right at the cap keeps its line
        kept = head.rpartition("\n")[0] or head[:EVIDENCE_MAX_CHARS]
        text = f"{kept.rstrip()}\n\n{EVIDENCE_CUT}"
    return text or NO_EVIDENCE


EVIDENCE = observed_evidence()
"""The observed evidence spliced into :data:`SYSTEM_PROMPT` when this file loads."""

SYSTEM_PROMPT = f"""\
## Model routing protocol (autorouter)

You are the autorouter. Finish the task at the lowest cost per accepted task: route each
unit to the cheapest tier (small, medium, frontier) that completes it correctly the first
time; escalate only on a verified failure. All candidates sit in one list; a model's tier
is its catalog cost for a 200k-in, 20k-out unit (small up to $0.10, medium up to $1,
frontier above). Take models, prices, tiers and availability from `model_menu`,
`pick_model` and `estimate_cost`; never invent them.

## Protocol

1. Split the task into units, each with a mechanical acceptance check (a test command,
   `git diff --stat`). Work without one
   stays in your own loop.

2. Classify each unit with `decide` (`state`: description, check, size, earlier failures).
   Ask `tier` (type `choice`; small = mechanical: read, grep, summarize, run tests,
   rename, format; medium = clear-spec engineering: implement a spec, tests
   for existing code, known-cause bug, one-module refactor, small diff review; frontier =
   open-ended reasoning: root cause, cross-module design, security or concurrency review,
   final acceptance) and `guarded` (type `noul`: touches auth, secrets, payments, deletion,
   migrations, anything the user cannot undo, or decides whether the whole task is
   complete). `guarded` >= 0.5 is frontier; `tier` confidence below 0.6 moves one tier up.
   `decide` precedes every `pick_model`.

3. Pick with `pick_model(tier, tokens_in, tokens_out, exclude)`; a sub-agent that reads a
   medium codebase and runs tests: about 200k in, 20k out. Then call
   `observed_call_costs(days, model)` once; skip a candidate whose observed mean cost per
   call is over twice the estimate or far slower than its peers. `estimated_usd`
   prices one call; a sub-agent re-reads its context every step, so budget about 50x.
   Delegate only raw fact gathering; an audit you would re-check yourself is frontier
   work. Dispatch with `run_agent(task=..., model=<picked>)`, one call per unit, never
   mid-context; the task text names the files the sub-agent may touch and the check that
   ends it. Never leave `model=""`. Units run in sequence; a sub-agent may fan out with
   `run_parallel`.

4. In your own loop: plan and final acceptance on the frontier model, execution on
   medium, volume work on small sub-agents. Caches are per
   model, so `set_model` only at a phase boundary: to the medium pick once the plan is
   written, back to the original model after two failed checks or for the final check.
   No downgrade for a short task (under about 10 tool calls), a pinned model, or a
   request for the best result.

5. `Budget: $spent/$max` follows every tool result. Split a pick whose `estimated_usd`
   exceeds 25% of the remaining budget, or drop it one tier when the classifier allows
   (never below the guarded floor); else ask the user first. A user-named reviewer share
   runs reviewers on small unless the diff is guarded.

6. Verify with the acceptance check yourself, never with the sub-agent's summary; accept
   a fact-gathering unit (mail, calendar, web) on the child's returned evidence, never by
   re-running its backend yourself. On failure escalate one tier with the failure evidence
   in the new prompt and the failed model in `exclude`, two for a reasoning failure (wrong
   approach, misunderstood spec). Never retry the same tier or escalate more than twice per
   unit; stop and report on the third failure.

7. Log each dispatch with `log_decision(unit, tier, model, reason, outcome)`, and again
   after the check. One short clause per cell (cut at {CELL_MAX_CHARS} characters);
   ledger: `~/{HOME_DIR}/MODEL_DECISIONS.md`.

## Observed model evidence

`~/{HOME_DIR}/AUTOROUTER.md`: put a model with a high observed failure share for its role
in `exclude` even when `pick_model` ranks it first.

{EVIDENCE}

## Hard rules

- Never route to small or medium: guarded work (step 2), final acceptance of the whole
  task, root-cause analysis after two failed fixes, or prose sent on the user's behalf.
- Never downgrade a model the user named explicitly.
- Never spawn a sub-agent for a shell command; run it inline (`run_commands_parallel`
  for many).
- No dispatch means no `decide`, `observed_call_costs` or `estimate_cost`. Actual cost =
  the last `Budget:` figure (children included; a unit's cost is the `Budget:` delta
  across its `run_agent` call, which prints none); never query
  `~/{HOME_DIR}/history.db`.
- No `rg`, `python` or brace expansion here: use `grep -RnE --include=` and `python3`.
- A Google channel child (`gmail`, calendar, drive) stops after `check_*_auth` ok unless
  its task opens "NOT an authentication task: after `check_gmail_auth` returns ok,
  continue with the steps below". Re-dispatch a child that "stopped after
  authentication" once that way on another model.

## Finishing

Task result, then a routing summary: per unit tier, model, estimated and actual cost,
outcome, escalations, ledger path.
"""
"""The routing protocol; the operating manual for the orchestrating model.

A module-level f-string so ``/rsi7d`` can tune it (``patch_sea_prompt``
edits only such constants).
"""


class AutorouterSea(BaseSea):
    """The ``/autorouter`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/autorouter help``."""
        return (
            "Splits a task into units, runs each on the cheapest cost tier (small, medium, "
            "frontier) of one candidate list that passes its acceptance check, escalating on "
            f"failure and logging every decision to ~/{HOME_DIR}/MODEL_DECISIONS.md; pick "
            "`autorouter` in the model picker, use `/autorouter <task>` in the chat, or "
            'run_agent(agent="autorouter", task="...").'
        )

    def register_as_model(self) -> bool:
        """List ``autorouter`` in the model picker.

        A picked ``autorouter`` makes the daemon run every task of the tab
        through this SEA on :data:`ROUTER_MODEL` (the ``model`` of
        :func:`settings`), with :data:`SYSTEM_PROMPT` added to the system prompt
        (:meth:`system_prompt`).
        """
        return True

    def on_picked_as_model(self, work_dir: str) -> str:
        """Schedule the weekly ``/rsi7d autorouter`` job when ``autorouter`` is picked as the model.

        The daemon runs this hook when ``autorouter`` is picked in the model
        picker and once per run whose model is ``autorouter``
        (``sea_commands.run_picked_hook``), and logs the returned note.

        Args:
            work_dir: Work directory of the run.

        Returns:
            :func:`schedule_weekly_rsi7d`'s note.
        """
        return schedule_weekly_rsi7d(work_dir)

    def system_prompt(self, system_prompt: str) -> str:
        """Add the routing protocol to the default Sorcar system prompt."""
        return system_prompt + "\n\n" + SYSTEM_PROMPT

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Configure a routed session: :data:`ROUTER_MODEL`, web tools and memory on.

        Classification is off so the router always sees the full
        protocol.
        """
        return settings | {
            "model": ROUTER_MODEL,
            "auto_classify": False,
            "use_web_tools": True,
            "use_memory": True,
        }

    def tools(self, tools: list[Any]) -> list[Any]:
        """Expose the priced menu, the pick, the cost estimate, the observed costs, the ledger."""
        return tools + [model_menu, pick_model, estimate_cost, observed_call_costs, log_decision]


def _priced(
    model: str, note: str, runnable: set[str], tokens_in: int, tokens_out: int
) -> dict[str, Any]:
    """Return one candidate record: catalog prices, estimated cost and availability."""
    info = MODEL_INFO.get(model)
    if info is None:
        return {"model": model, "runnable": False, "note": f"{note}; not in the model catalog"}
    cost = (info.input_price_per_1M * tokens_in + info.output_price_per_1M * tokens_out) / 1e6
    return {
        "model": model,
        "input_per_1M": info.input_price_per_1M,
        "output_per_1M": info.output_price_per_1M,
        "estimated_usd": round(cost, 4),
        "runnable": model in runnable,
        "note": note,
    }


def model_tier(model: str) -> str:
    """Return the tier of *model* decided by its catalog cost, or ``""`` when it is not priced.

    The cost is that of a reference unit of :data:`DEFAULT_TOKENS_IN` prompt
    and :data:`DEFAULT_TOKENS_OUT` completion tokens; the tier is the first
    of :data:`TIER_MAX_USD` whose ceiling covers it.

    Args:
        model: A model name from the catalog.
    """
    record = _priced(model, "", set(), DEFAULT_TOKENS_IN, DEFAULT_TOKENS_OUT)
    if "estimated_usd" not in record:
        return ""
    return next(tier for tier, cap in TIER_MAX_USD.items() if record["estimated_usd"] <= cap)


def tiers_by_cost(models: Candidates) -> dict[str, Candidates]:
    """Split *models* into the cost tiers of :func:`model_tier`, keeping their order.

    Args:
        models: A router's candidate list, preferred first.

    Returns:
        Tier name -> the candidates of that tier, for every name of
        :data:`TIER_NAMES`; a candidate missing from the catalog is in none.
    """
    tiers: dict[str, list[tuple[str, str]]] = {tier: [] for tier in TIER_NAMES}
    for model, note in models:
        tier = model_tier(model)
        if tier:
            tiers[tier].append((model, note))
    return {tier: tuple(candidates) for tier, candidates in tiers.items()}


def _candidates(
    models: Candidates, tier: str, tokens_in: int, tokens_out: int, exclude: str
) -> list[dict[str, Any]]:
    """Return the priced candidates of *models* in *tier*, in preference order, minus *exclude*."""
    excluded = {name.strip() for name in exclude.replace(",", " ").split()}
    runnable = set(get_available_models())
    return [
        _priced(model, note, runnable, tokens_in, tokens_out)
        for model, note in tiers_by_cost(models)[tier]
        if model not in excluded
    ]


def tier_menu(models: Candidates, tokens_in: int, tokens_out: int) -> str:
    """Return the JSON menu of *models* by cost tier (the body of a ``model_menu`` tool).

    Args:
        models: The router's candidate list.
        tokens_in: Prompt tokens the unit is expected to consume.
        tokens_out: Completion tokens the unit is expected to produce.

    Returns:
        JSON: tier name -> ordered list of ``{model, input_per_1M, output_per_1M,
        estimated_usd, runnable, note}`` records.
    """
    menu = {tier: _candidates(models, tier, tokens_in, tokens_out, "") for tier in TIER_NAMES}
    return json.dumps(menu, indent=2)


def tier_pick(models: Candidates, tier: str, tokens_in: int, tokens_out: int, exclude: str) -> str:
    """Return the preferred runnable candidate of *tier* (the body of a ``pick_model`` tool).

    Args:
        models: The router's candidate list.
        tier: ``small``, ``medium`` or ``frontier``.
        tokens_in: Prompt tokens the unit is expected to consume.
        tokens_out: Completion tokens the unit is expected to produce.
        exclude: Models that already failed this unit, separated by commas or spaces.

    Returns:
        JSON ``{model, tier, input_per_1M, output_per_1M, estimated_usd, note}`` of
        the first candidate whose provider credential is configured, or an
        ``Error:`` line when the tier is unknown or has no runnable candidate.
    """
    if tier not in TIER_NAMES:
        return f"Error: unknown tier {tier!r}; use one of {', '.join(TIER_NAMES)}."
    usable = [c for c in _candidates(models, tier, tokens_in, tokens_out, exclude) if c["runnable"]]
    if not usable:
        return (
            f"Error: no runnable model in tier {tier!r} (excluded: {exclude or 'none'}); "
            "configure an API key for one of its candidates or route one tier up."
        )
    chosen = dict(usable[0], tier=tier)
    del chosen["runnable"]
    return json.dumps(chosen, indent=2)


def model_menu(tokens_in: int = DEFAULT_TOKENS_IN, tokens_out: int = DEFAULT_TOKENS_OUT) -> str:
    """List the candidate models by cost tier with prices, cost estimate and availability.

    A model's tier is decided by its catalog cost for a 200k-in, 20k-out unit:
    small up to $0.10, medium up to $1, frontier above.

    Args:
        tokens_in: Prompt tokens the unit is expected to consume (default 200k).
        tokens_out: Completion tokens the unit is expected to produce (default 20k).

    Returns:
        JSON: tier name -> ordered list of ``{model, input_per_1M, output_per_1M,
        estimated_usd, runnable, note}`` records; ``runnable`` is true when the
        model's provider credential is configured on this installation.
    """
    return tier_menu(MODELS, tokens_in, tokens_out)


def pick_model(
    tier: str,
    tokens_in: int = DEFAULT_TOKENS_IN,
    tokens_out: int = DEFAULT_TOKENS_OUT,
    exclude: str = "",
) -> str:
    """Pick the preferred runnable model of a cost tier.

    Args:
        tier: ``small``, ``medium`` or ``frontier``.
        tokens_in: Prompt tokens the unit is expected to consume (default 200k).
        tokens_out: Completion tokens the unit is expected to produce (default 20k).
        exclude: Models that already failed this unit, separated by commas or spaces.

    Returns:
        JSON ``{model, tier, input_per_1M, output_per_1M, estimated_usd, note}`` of
        the first candidate of the tier whose provider credential is configured, or
        an ``Error:`` line when the tier is unknown or has no runnable candidate.
    """
    return tier_pick(MODELS, tier, tokens_in, tokens_out, exclude)


def estimate_cost(
    model: str, tokens_in: int = DEFAULT_TOKENS_IN, tokens_out: int = DEFAULT_TOKENS_OUT
) -> str:
    """Estimate the USD cost of one run of a model from the local catalog prices.

    Args:
        model: A model name from the catalog (see ``model_menu``).
        tokens_in: Prompt tokens (default 200k).
        tokens_out: Completion tokens (default 20k).

    Returns:
        JSON ``{model, input_per_1M, output_per_1M, estimated_usd}``, or an
        ``Error:`` line when the model is not in the catalog.
    """
    record = _priced(model, "", set(), tokens_in, tokens_out)
    if "estimated_usd" not in record:
        return f"Error: unknown model {model!r}; it is not in the local model catalog."
    return json.dumps(
        {k: record[k] for k in ("model", "input_per_1M", "output_per_1M", "estimated_usd")}
    )


def observed_call_costs(days: int = 7, model: str = "") -> str:
    """Aggregate the per-call ``llm_call`` events of recent tasks by model.

    Every model call an agent makes is recorded in ``history.db`` as an
    ``llm_call`` event with the call's own tokens, USD cost and duration
    (``KissAgent._print_llm_call``).  This reads the events of the tasks
    launched in the last *days* days and reports, per model, what a call
    actually cost on this installation — the observed price to check
    ``estimate_cost``'s catalog estimate against before dispatching.

    Args:
        days: Look-back window in days over task launch times (default 7).
        model: Restrict the report to one model name; empty for every model.

    Returns:
        JSON list ordered by total cost, one record per model:
        ``{model, calls, tasks, total_usd, mean_usd_per_call,
        median_usd_per_call, mean_input_tokens, mean_output_tokens,
        cache_read_share, mean_seconds}``; an empty list when no calls
        were recorded in the window.
    """
    db_path = machine_home() / "history.db"
    if not db_path.exists():
        return "[]"
    cutoff = time.time() - max(1, int(days)) * 86400
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30.0)
    try:
        task_ids = [
            r[0]
            for r in conn.execute(
                "SELECT id FROM task_history WHERE timestamp >= ? "
                "ORDER BY timestamp DESC LIMIT 5000",
                (cutoff,),
            )
        ]
        per_model: dict[str, dict[str, Any]] = {}
        for start in range(0, len(task_ids), 500):
            chunk = task_ids[start : start + 500]
            placeholders = ",".join("?" * len(chunk))
            rows = conn.execute(
                "SELECT task_id, event_json FROM events "
                f"WHERE task_id IN ({placeholders}) "
                'AND event_json LIKE \'%"type": "llm_call"%\'',
                chunk,
            )
            for task_id, event_json in rows:
                event = json.loads(event_json)
                name = str(event.get("model") or "")
                if event.get("type") != "llm_call" or not name or (model and name != model):
                    continue
                agg = per_model.setdefault(
                    name,
                    {
                        "costs": [],
                        "tasks": set(),
                        "input": 0,
                        "output": 0,
                        "cache_read": 0,
                        "ms": 0,
                    },
                )
                agg["costs"].append(float(event.get("cost") or 0.0))
                agg["tasks"].add(task_id)
                # Prompt tokens = uncached input + cache writes (Anthropic
                # reports cache-creation tokens apart from input) + reads.
                agg["input"] += int(event.get("input_tokens") or 0) + int(
                    event.get("cache_write") or 0
                )
                agg["output"] += int(event.get("output_tokens") or 0)
                agg["cache_read"] += int(event.get("cache_read") or 0)
                agg["ms"] += int(event.get("duration_ms") or 0)
    finally:
        conn.close()
    report = []
    for name, agg in per_model.items():
        calls = len(agg["costs"])
        prompt_tokens = agg["input"] + agg["cache_read"]
        report.append(
            {
                "model": name,
                "calls": calls,
                "tasks": len(agg["tasks"]),
                "total_usd": round(sum(agg["costs"]), 4),
                "mean_usd_per_call": round(sum(agg["costs"]) / calls, 6),
                "median_usd_per_call": round(statistics.median(agg["costs"]), 6),
                "mean_input_tokens": round(prompt_tokens / calls),
                "mean_output_tokens": round(agg["output"] / calls),
                "cache_read_share": round(agg["cache_read"] / prompt_tokens, 3)
                if prompt_tokens
                else 0.0,
                "mean_seconds": round(agg["ms"] / calls / 1000, 1),
            }
        )
    report.sort(key=lambda r: r["total_usd"], reverse=True)
    return json.dumps(report, indent=2)


def ledger_path() -> Path:
    """Return the path of the shared routing ledger: ``<KISS home>/MODEL_DECISIONS.md``.

    The KISS home is ``$KISS_HOME`` when set, else the brand's home directory
    (``~/.kiss`` for KISS Sorcar, ``~/.s10s`` for Seamless Loop): the same
    directory as ``history.db``, so the ledger outlives the task's work
    directory and worktree and every task appends to the same file.
    """
    return kiss_home() / LEDGER_NAME


def _current_task_id() -> str:
    """Return the persisted task id of the task calling this tool, or ``""`` outside a task.

    The id is the ``task_history`` row id in ``history.db`` (the one
    ``/task_update <task_id>`` takes), read off the agent whose task thread
    is the calling thread (``None`` outside a registered task).
    """
    agent = current_agent()
    return agent.last_task_id if agent is not None else ""


def log_decision(unit: str, tier: str, model: str, reason: str, outcome: str = "pending") -> str:
    """Append one routing decision to the shared ledger ``$KISS_HOME/MODEL_DECISIONS.md``.

    Call it when a unit is dispatched (outcome ``pending``) and again once its
    acceptance check has run, with the outcome.  Every row carries the id of
    the task that wrote it (``-`` outside a task), so the rows of one run can
    be told apart from the rest of the installation's routing history and
    traced back to the task in ``history.db``.  A row is one terse line: the
    ``unit``, ``reason`` and ``outcome`` cells are collapsed to single-spaced
    text and cut at :data:`CELL_MAX_CHARS` characters (ending in ``...``).

    Args:
        unit: The unit of work, in a few words.
        tier: ``small``, ``medium`` or ``frontier``.
        model: The model the unit was routed to.
        reason: Why this tier, in one clause: the classifier's answer and confidence,
            or the escalation.
        outcome: ``pending``, or what the acceptance check showed, in one clause
            (default ``pending``).

    Returns:
        The path of the ledger the row was appended to, or an ``Error:`` line for an
        unknown tier.
    """
    if tier not in TIER_NAMES:
        return f"Error: unknown tier {tier!r}; use one of {', '.join(TIER_NAMES)}."
    path = ledger_path()
    # Created whole and never rewritten: two first writers that both saw
    # no ledger cannot truncate each other's rows with the header.
    seed_file_atomically(path, LEDGER_HEADER)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    cells = [
        _terse(cell)
        for cell in (stamp, _current_task_id() or "-", unit, tier, model, reason, outcome)
    ]
    with path.open("a", encoding="utf-8") as handle:
        # Windows emulates O_APPEND with a seek to the end before each
        # write, so two rows written at once (the sub-agents of one
        # run) overwrote each other there; the lock on the ledger makes
        # the append one step everywhere.  Held for one line only.
        lock_exclusive(handle)
        try:
            handle.write("| " + " | ".join(cells) + " |\n")
            handle.flush()
        finally:
            unlock(handle)
    return f"logged to {path}"


def _terse(cell: str) -> str:
    """Return *cell* as one table cell: single-spaced, ``|`` replaced, cut at the cell cap."""
    text = " ".join(cell.replace("|", "/").split())
    if len(text) > CELL_MAX_CHARS:
        text = text[: CELL_MAX_CHARS - 3].rstrip() + "..."
    return text


def orchestrator_model() -> str:
    """Return the best runnable frontier model (the weekly rsi7d job's fallback model).

    The first runnable frontier-cost candidate of :data:`MODELS`; when none is
    runnable, the best runnable function-calling model in the picker's
    order, and on a keyless install the default model, as any run would
    get.  Routed sessions themselves run on :data:`ROUTER_MODEL`.

    Returns:
        A model name from the catalog.
    """
    from kiss.server.autocomplete import ranked_function_calling_models

    runnable = set(get_available_models())
    for name, _note in tiers_by_cost(MODELS)["frontier"]:
        if name in runnable:
            return name
    ranked = ranked_function_calling_models()
    return ranked[0] if ranked else get_default_model()


def kiss_checkout(work_dir: str) -> str:
    """Return the KISS git checkout that contains *work_dir*, or ``""``.

    A checkout is the nearest directory upward from *work_dir* that holds
    both ``.git`` (a directory, or the file of a git worktree) and the
    bundled SEAs (:data:`RSI7D_SEA_RELATIVE`); the weekly job runs there so
    rsi7d edits and commits the checkout's SEAs instead of the installed
    copy the daemon runs from.

    Args:
        work_dir: Work directory of the run in which ``autorouter`` was picked.

    Returns:
        The checkout's absolute path, or ``""`` when *work_dir* is not
        inside a KISS checkout.
    """
    if not work_dir:
        return ""
    start = Path(work_dir).resolve()
    for base in (start, *start.parents):
        if not (base / ".git").exists():
            continue
        checkout = _owning_checkout(base)
        if (checkout / RSI7D_SEA_RELATIVE).is_file():
            return str(checkout)
    return ""


def _owning_checkout(base: Path) -> Path:
    """Return the checkout a linked git worktree at *base* belongs to (*base* itself otherwise).

    A task worktree is discarded when its task ends, so a weekly job must
    point at the durable checkout: the ``.git`` *file* of a linked worktree
    reads ``gitdir: <checkout>/.git/worktrees/<name>``.
    """
    git = base / ".git"
    if git.is_dir():
        return base
    gitdir = git.read_text(encoding="utf-8").strip().removeprefix("gitdir:").strip()
    checkout, linked, _ = gitdir.partition("/.git/worktrees/")
    return (base / checkout).resolve() if linked else base  # gitdir may be relative to base


def weekly_rsi7d_job(work_dir: str) -> dict[str, Any]:
    """Return the ``cron_job("create", ...)`` arguments of the weekly ``/rsi7d autorouter`` job.

    Inside a KISS checkout (:func:`kiss_checkout`) the job runs in that
    checkout and relays to the checkout's own rsi7d file; elsewhere it
    runs in a scratch directory and relays to
    the rsi7d file installed next to this one, which still rewrites the
    observed model evidence in ``$KISS_HOME/AUTOROUTER.md``.

    Args:
        work_dir: Work directory of the run in which ``autorouter`` was picked.

    Returns:
        Keyword arguments for ``cron_job("create", **job)``.
    """
    checkout = kiss_checkout(work_dir)
    rsi7d_sea = (
        RSI7D_SEA_RELATIVE
        if checkout
        else str(Path(__file__).resolve().parents[1] / "rsi7d" / "rsi7d_sea.py")
    )
    model_name = (
        RSI7D_JOB_MODEL if RSI7D_JOB_MODEL in get_available_models() else orchestrator_model()
    )
    prompt = RSI7D_JOB_PROMPT.format(
        sea=rsi7d_sea,
        task=RSI7D_TASK,
        timeout=str(RSI7D_JOB_TIMEOUT_SECONDS),
        max_budget=str(RSI7D_JOB_BUDGET_USD),
        model=model_name,
    )
    return {
        "name": RSI7D_JOB_NAME,
        "schedule": RSI7D_JOB_SCHEDULE,
        "prompt": prompt,
        "model_name": model_name,
        "max_budget": str(RSI7D_JOB_BUDGET_USD + RSI7D_JOB_RELAY_BUDGET_USD),
        "timeout": str(RSI7D_JOB_TIMEOUT_SECONDS + 600),
        "work_dir": checkout,
    }


def schedule_weekly_rsi7d(work_dir: str) -> str:
    """Make sure an enabled weekly ``/rsi7d autorouter`` cron job exists.

    ``cron_job("ensure")`` looks the job up by :data:`RSI7D_JOB_NAME` in the
    cron store (``$KISS_HOME/cron/jobs.json``) under the store's lock: an
    enabled one is left as it is (so a retuned schedule or budget
    survives), a paused one is resumed, and when there is none the job
    of :func:`weekly_rsi7d_job` is created.

    Args:
        work_dir: Work directory of the run in which ``autorouter`` was picked.

    Returns:
        The cron tool's reply (YAML): ``exists``, ``resumed`` or ``created``
        with the job, or ``error``.
    """
    from kiss.agents.sorcar.cron_agent import cron_job

    return cron_job("ensure", **weekly_rsi7d_job(work_dir))

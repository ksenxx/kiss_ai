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
catalog cost band, :func:`~kiss.agents.seas.tier_routing.model_tier`),
dispatches the unit to that model through the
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

This file holds what is the autorouter's own: the candidate list
:data:`MODELS`, the model a routed session runs on (:data:`ROUTER_MODEL`),
the help text and the routing protocol (:data:`SYSTEM_PROMPT`), which the
``system_prompt`` method adds to the default Sorcar system prompt.  The
deterministic parts — the priced candidate menu, the pick, the cost estimate,
the observed call costs and the decision ledger — are the tools of
:data:`ROUTER`; their code is in :mod:`kiss.agents.seas.tier_routing`, the
one copy the autorouter shares with the routers derived from it
(``brautorouter``), which take this file's protocol too
(:func:`~kiss.agents.seas.tier_routing.derived_prompt`).  Candidate order is
:data:`MODELS`, ranked by measured coding
quality per dollar (researched 2026-09-24); prices, availability and so the
tier of every candidate come from :mod:`kiss.core.models.model_info` at call
time, so the menu is always the one this installation can run.  The prompt's "Observed model
evidence" section is read from ``$KISS_HOME/AUTOROUTER.md``
when this file loads: a dated table plus bullets on what this installation's
own task history shows about each model's cost, speed and reliability, at
most ``tier_routing.EVIDENCE_MAX_CHARS`` characters of it
(:func:`~kiss.agents.seas.tier_routing.observed_evidence`
cuts a longer file at a line boundary).
The file is rewritten from ``$KISS_HOME/history.db`` and the ``events.db``
beside it outside this file (so refreshing the evidence never edits this
SEA), and the protocol treats it as the posterior over the tier-order prior.

``settings()`` (a sequential ``worker`` that picks its model per run) and
the methods ``system_prompt()`` / ``register_as_model()`` /
``on_picked_as_model()`` of :class:`AutorouterSea` follow the SEA contract in
:mod:`kiss.agents.seas.base.base_sea`.  Picking ``autorouter`` in the model picker
also keeps the evidence fresh in an installation whose private package
(:mod:`kiss.core.singularity`) refreshes it: the ``on_picked_as_model(work_dir)``
hook hands the pick to it.
"""

from __future__ import annotations

from typing import Any

from kiss.agents.seas.base.base_sea import BaseSea
from kiss.agents.seas.tier_routing import (
    CELL_MAX_CHARS,
    Candidates,
    TierRouter,
    observed_evidence,
)
from kiss.core.brand import HOME_DIR

ROUTER_MODEL = "openrouter/anthropic/claude-opus-5.5-medium"
"""Model every routed session runs on (the ``model`` of :meth:`AutorouterSea.settings`)."""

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
evidence" block of :data:`SYSTEM_PROMPT`).  Edit
the order when models change; no tier is stored here: it follows from the
catalog price (:func:`~kiss.agents.seas.tier_routing.model_tier`), so a price
change moves a model to another tier by itself.
"""

ROUTER = TierRouter("autorouter", MODELS)
"""The routing tools, the frontier pick and the picker hook over :data:`MODELS`."""

EVIDENCE = observed_evidence()
"""The observed evidence spliced into :data:`SYSTEM_PROMPT` when this file loads, which the
daemon does for every task the SEA runs, so a refreshed file reaches the next task's prompt."""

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

A module-level f-string, which a prompt tuner can edit as a constant.  The
routers derived from this one (``brautorouter``) take it through
:func:`~kiss.agents.seas.tier_routing.derived_prompt`, which finds the router's
name and the evidence by the opening (``tier_routing.INTRO``) and by the heading
after the evidence (``tier_routing.AFTER_EVIDENCE``): an edit keeps those two.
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
        """Hand the pick of ``autorouter`` as the model to the private package, where installed.

        The daemon runs this hook when ``autorouter`` is picked in the model
        picker and once per run whose model is ``autorouter``
        (``sea_commands.run_picked_hook``), and logs the returned note.

        Args:
            work_dir: Work directory of the run.

        Returns:
            The note of the private package, which keeps the observed
            model evidence refreshed; ``""`` in a release.
        """
        return ROUTER.picked_as_model(work_dir)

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
        return tools + ROUTER.tools()

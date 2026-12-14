# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bedrock autorouter agent — runs a task on the cheapest Bedrock model tier that will finish it.

The autorouter (:mod:`kiss.agents.seas.autorouter.autorouter_sea`) on Amazon
Bedrock: the candidates (:data:`MODELS`) and :data:`ROUTER_MODEL` are Bedrock
global cross-region inference profiles (``bedrock/global....``), so one set
of AWS credentials runs every tier; Bedrock serves only the Anthropic and
OpenAI families of the catalog.

This file holds what is this router's own: the candidate list, the router
model and the help text.  Everything else is the autorouter's, taken rather
than copied.  The routing protocol (:data:`SYSTEM_PROMPT`) is the
autorouter's under this router's name
(:func:`~kiss.agents.seas.tier_routing.derived_prompt`), and the tools, the
frontier pick and the picker hook are those of
:mod:`kiss.agents.seas.tier_routing` over :data:`MODELS` (:data:`ROUTER`).
What the protocol does with a task (units with an acceptance check, a tier
per unit, escalation on a verified failure, the ledger
``$KISS_HOME/MODEL_DECISIONS.md``) is described in the autorouter's module.

Three ways to run it::

    /brautorouter add a --json flag to the export command and cover it with tests

    run_agent(agent="src/kiss/agents/seas/brautorouter/brautorouter_sea.py", task="...")

    pick ``brautorouter`` in the model picker: every task of the tab runs
    through this SEA (see ``register_as_model()`` below)

``settings()`` (a sequential ``worker`` that picks its model per run) and
the methods ``system_prompt()`` / ``register_as_model()`` /
``on_picked_as_model()`` of :class:`BrautorouterSea` follow the SEA contract in
:mod:`kiss.agents.seas.base.base_sea`.  Picking ``brautorouter`` in the model picker
also keeps the evidence fresh in an installation whose private package
(:mod:`kiss.core.singularity`) refreshes it: the ``on_picked_as_model(work_dir)``
hook hands the pick to it.
"""

from __future__ import annotations

from typing import Any

from kiss.agents.seas.autorouter import autorouter_sea
from kiss.agents.seas.base.base_sea import BaseSea
from kiss.agents.seas.tier_routing import Candidates, TierRouter, derived_prompt
from kiss.core.brand import HOME_DIR

ROUTER_MODEL = "bedrock/global.anthropic.claude-opus-5-5-medium"
"""Model every routed session runs on (the ``model`` of :meth:`BrautorouterSea.settings`)."""

MODELS: Candidates = (
    (
        "bedrock/global.openai.gpt-6-luna-xhigh",
        "OpenAI small model, 1M context; cheapest cost per task",
    ),
    (
        "bedrock/global.anthropic.claude-haiku-5-5-max",
        "Anthropic small; only when Anthropic is required",
    ),
    (
        "bedrock/global.openai.gpt-6.1-sol-xhigh",
        "OpenAI mid model, 400k context;",
    ),
    (
        "bedrock/global.anthropic.claude-sonnet-5-5-max",
        "Anthropic mid model; default when Anthropic is required",
    ),
    (
        "bedrock/global.openai.gpt-6.2-astra",
        "OpenAI frontier; priciest per step measured, reliable reviewer",
    ),
    (
        "bedrock/global.anthropic.claude-fable-5-1-max",
        "Anthropic top model on Bedrock; longest, hardest tasks only",
    ),
    (
        "bedrock/global.anthropic.claude-opus-5-5-max",
        "Anthropic's coding model; best coding model",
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

ROUTER = TierRouter("brautorouter", MODELS)
"""The routing tools, the frontier pick and the picker hook over :data:`MODELS`."""

SYSTEM_PROMPT = derived_prompt(
    autorouter_sea.SYSTEM_PROMPT, autorouter_sea.EVIDENCE, "brautorouter"
)
"""The autorouter's routing protocol under this router's name.

Its "Observed model evidence" section is ``$KISS_HOME/AUTOROUTER.md`` as it is
when this file loads, which the daemon does for every task the SEA runs, so a
refreshed file reaches the next task's prompt.  The protocol text is that of
the imported autorouter module.
"""


class BrautorouterSea(BaseSea):
    """The ``/brautorouter`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/brautorouter help``."""
        return (
            "Splits a task into units, runs each on the cheapest cost tier (small, medium, "
            "frontier) of one Amazon Bedrock candidate list that passes its acceptance "
            "check, escalating on failure and logging every decision to "
            f"~/{HOME_DIR}/MODEL_DECISIONS.md; pick "
            "`brautorouter` in the model picker, use `/brautorouter <task>` in the chat, or "
            'run_agent(agent="brautorouter", task="...").'
        )

    def register_as_model(self) -> bool:
        """List ``brautorouter`` in the model picker.

        A picked ``brautorouter`` makes the daemon run every task of the tab
        through this SEA on :data:`ROUTER_MODEL` (the ``model`` of
        :func:`settings`), with :data:`SYSTEM_PROMPT` added to the system prompt
        (:meth:`system_prompt`).
        """
        return True

    def on_picked_as_model(self, work_dir: str) -> str:
        """Hand the pick of ``brautorouter`` as the model to the private package, where installed.

        The daemon runs this hook when ``brautorouter`` is picked in the model
        picker and once per run whose model is ``brautorouter``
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

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""OpenRouter bestrouter — the ``/bestrouter`` protocol on OpenRouter's Fable 5.2 and Astra.

Same protocol as :mod:`kiss.agents.seas.bestrouter.bestrouter_sea` (one
frontier model does the work, a second one reviews it read-only through
a non-blocking ``run_agent`` on at most 75% of the budget), with every model taken from
the OpenRouter vendor: :data:`SIMPLE_MODEL` is Claude Opus 5.6 (high effort) for
simple questions, :data:`PRIMARY_MODEL` is Claude Fable 5.2 (max effort),
:data:`REVIEW_MODEL` and :data:`ART_MODEL` are GPT-6.3 Astra (max effort) and
:data:`SECURITY_MODEL` is Kimi K3.2 Flash (max effort), all as ``openrouter/...`` catalog
entries, so one OpenRouter key runs the whole session.

Three ways to run it::

    pick ``orbestrouter`` in the model picker: every task of the tab runs
    through this SEA (see ``register_as_model()`` below)

    /orbestrouter add a --json flag to the export command and cover it with tests

    run_agent(agent="src/kiss/agents/seas/orbestrouter/orbestrouter_sea.py", task="...")
"""

from __future__ import annotations

from typing import Any

from kiss.agents.seas.base.base_sea import BaseSea
from kiss.agents.seas.bestrouter.bestrouter_sea import routing_prompt

SIMPLE_MODEL = "openrouter/anthropic/claude-opus-5.6-high"
"""The model a tab starts on: Claude Opus 5.6 at high effort via OpenRouter."""

PRIMARY_MODEL = "openrouter/anthropic/claude-fable-5.2-max"
"""The model for every other task: Claude Fable 5.2 at max effort via OpenRouter."""

REVIEW_MODEL = "openrouter/openai/gpt-6.3-astra-max"
"""The model that reviews and debugs the primary model's work: GPT-6.3 Astra at max effort
via OpenRouter."""

WRITER_MODEL = "openrouter/google/gemini-4-neon-xhigh"
"""The model that writes documents, papers, reports and results: Gemini 4 Neon at xhigh effort
via OpenRouter (the bestrouter writes on ``gemini-4-neon-high``)."""

ART_MODEL = "openrouter/openai/gpt-6.3-astra-max"
"""The model that makes the art of a task: GPT-6.3 Astra at max effort via OpenRouter, this
router's reviewer (the bestrouter makes its art on ``gpt-6.3-astra-high``)."""

SECURITY_MODEL = "openrouter/moonshotai/kimi-k3.2-flash-max"
"""The model used when any model refuses to answer: Kimi K3.2 Flash at max effort via
OpenRouter, the bestrouter's."""

SYSTEM_PROMPT = routing_prompt(
    "orbestrouter",
    SIMPLE_MODEL,
    PRIMARY_MODEL,
    REVIEW_MODEL,
    WRITER_MODEL,
    ART_MODEL,
    SECURITY_MODEL,
)
"""The routing protocol added to the system prompt of every run."""


class OrbestrouterSea(BaseSea):
    """The ``/orbestrouter`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/orbestrouter help``."""
        return (
            f"Answers simple questions on {SIMPLE_MODEL}, writes on {WRITER_MODEL}, "
            f"makes art on {ART_MODEL}, runs every other task on "
            f"{PRIMARY_MODEL} and has {REVIEW_MODEL} review and debug the "
            "result read-only through a non-blocking run_agent on at most 75% of the task "
            f"budget; when any model refuses to answer it uses {SECURITY_MODEL} (the "
            "bestrouter on OpenRouter models only); pick `orbestrouter` in the model picker, "
            "use `/orbestrouter <task>` in the chat, or "
            'run_agent(agent="orbestrouter", task="...").'
        )

    def register_as_model(self) -> bool:
        """List ``orbestrouter`` in the model picker.

        A picked ``orbestrouter`` makes the daemon run every task of the tab
        through this SEA on :data:`SIMPLE_MODEL` (``settings()`` below), with
        :data:`SYSTEM_PROMPT` added to the system prompt (``system_prompt()``).
        """
        return True

    def system_prompt(self, system_prompt: str) -> str:
        """Add the routing protocol to the default Sorcar system prompt."""
        return system_prompt + "\n\n" + SYSTEM_PROMPT

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Start every task of the tab on :data:`SIMPLE_MODEL`."""
        return settings | {"model": SIMPLE_MODEL}

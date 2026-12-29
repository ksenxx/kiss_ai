# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bedrock bestrouter — the ``/bestrouter`` protocol on Amazon Bedrock's models.

Same protocol as :mod:`kiss.agents.seas.bestrouter.bestrouter_sea` (one
frontier model does the work, a second one reviews it read-only through
a non-blocking ``run_agent`` on at most 75% of the budget), with every model but the one
for refusals taken from Amazon Bedrock's global cross-region inference profiles:
:data:`SIMPLE_MODEL` is Claude Opus 5.5 (medium effort) for simple questions,
:data:`PRIMARY_MODEL` is
Claude Fable 5.2, :data:`REVIEW_MODEL` is GPT-6.2 Astra, :data:`WRITER_MODEL` is
Claude Opus 5.5 (these three at their default effort) and :data:`ART_MODEL` is
GPT-6.3 Astra (xhigh effort), all as ``bedrock/global....`` names, so one set of AWS
credentials runs these five.  Bedrock does not list MiniMax M4, so
:data:`SECURITY_MODEL`, the model for what another one refuses to answer, is an
OpenRouter one and needs an OpenRouter key.

Three ways to run it::

    pick ``brbestrouter`` in the model picker: every task of the tab runs
    through this SEA (see ``register_as_model()`` below)

    /brbestrouter add a --json flag to the export command and cover it with tests

    run_agent(agent="src/kiss/agents/seas/brbestrouter/brbestrouter_sea.py", task="...")
"""

from __future__ import annotations

from typing import Any

from kiss.agents.seas.base.base_sea import BaseSea
from kiss.agents.seas.bestrouter.bestrouter_sea import routing_prompt

SIMPLE_MODEL = "bedrock/global.anthropic.claude-opus-5-5-medium"
"""The model a tab starts on: Claude Opus 5.5 at medium effort via Bedrock."""

PRIMARY_MODEL = "bedrock/global.anthropic.claude-fable-5-2"
"""The model for every other task: Claude Fable 5.2 at its default effort via Bedrock."""

REVIEW_MODEL = "bedrock/global.openai.gpt-6.2-astra"
"""The model that reviews and debugs the primary model's work: GPT-6.2 Astra at its
default effort via Bedrock."""

WRITER_MODEL = "bedrock/global.anthropic.claude-opus-5-5"
"""The model that writes documents, papers, reports and results: Claude Opus 5.5 at its
default effort via Bedrock."""

ART_MODEL = "bedrock/global.openai.gpt-6.3-astra-xhigh"
"""The model that makes the art of a task: GPT-6.3 Astra at xhigh effort via Bedrock,
the bestrouter's art model at the highest effort the catalog lists for it there (it has
no ``max``)."""

SECURITY_MODEL = "openrouter/minimax/minimax-m4"
"""The model used when any model refuses to answer: MiniMax M4.

It is in the catalog under its OpenRouter name only, so this one model needs an
OpenRouter key where the others run on AWS credentials.
"""

SYSTEM_PROMPT = routing_prompt(
    "brbestrouter",
    SIMPLE_MODEL,
    PRIMARY_MODEL,
    REVIEW_MODEL,
    WRITER_MODEL,
    ART_MODEL,
    SECURITY_MODEL,
)
"""The routing protocol added to the system prompt of every run."""


class BrbestrouterSea(BaseSea):
    """The ``/brbestrouter`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/brbestrouter help``."""
        return (
            f"Answers simple questions on {SIMPLE_MODEL}, writes on {WRITER_MODEL}, "
            f"makes art on {ART_MODEL}, runs every other task on "
            f"{PRIMARY_MODEL} and has {REVIEW_MODEL} review and debug the "
            "result read-only through a non-blocking run_agent on at most 75% of the task "
            f"budget; when any model refuses to answer it uses {SECURITY_MODEL}, which "
            "needs an OpenRouter key (the bestrouter on Amazon Bedrock models); pick "
            "`brbestrouter` in the model picker, use `/brbestrouter <task>` in the chat, or "
            'run_agent(agent="brbestrouter", task="...").'
        )

    def register_as_model(self) -> bool:
        """List ``brbestrouter`` in the model picker.

        A picked ``brbestrouter`` makes the daemon run every task of the tab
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

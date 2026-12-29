# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Empty agent: an ordinary Sorcar session whose system prompt is empty."""

from __future__ import annotations

from typing import Any

from kiss.agents.seas.base.base_sea import BaseSea


class Sw2Sea(BaseSea):
    """The ``/sw2`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/sw2 help``."""
        return (
            "Runs the task with an empty system prompt and the usual tools except memory; "
            'use it as `/sw2 <task>` or run_agent(agent="sw2", task="<task>").'
        )

    def system_prompt(self, system_prompt: str) -> str:
        """Return the empty system prompt."""
        return ""

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Turn off what would add text after ``system_prompt``.

        ``plain_io`` drops the framework's own trailers and ``use_memory``
        the memory protocol; ``auto_classify`` would only pay for a choice
        between two prompts that are both discarded.
        """
        return settings | {
            "model_config": {"plain_io": True},
            "use_memory": False,
            "auto_classify": False,
        }

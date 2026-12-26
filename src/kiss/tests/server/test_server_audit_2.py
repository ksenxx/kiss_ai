# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for bug fixes, redundancy acknowledgement, and
consistency improvements in ``kiss.server``.

These tests assert the FIXED behavior — each test confirms the bug is
resolved or the inconsistency is eliminated.

Bugs fixed
----------
B6: ``model_vendor`` now correctly classifies ``openai/``-prefixed
    models (e.g. ``openai/gpt-4o``) as ``"OpenAI"``.
B8: ``_run_task`` now broadcasts ``status: running: False`` INSIDE
    the ``_state_lock`` critical section (A2 fix).

(B5/B7 covered the merge-data directory cleanup of the interactive
diff/merge review workflow; that workflow and its on-disk merge
artifacts were removed from the server, so those tests are gone.)

Bugs acknowledged (not fixed — intentional)
--------------------------------------------
B4: ``_active_file_identifier_matches`` ranks the LONGEST matching
    identifier first. This is intentional behavior per user feedback.

Redundancies acknowledged
-------------------------
R2: ``clip_autocomplete_suggestion`` applied to local completions is
    a no-op for clean identifier suffixes. Kept for safety against
    unexpected LLM output.

Inconsistencies fixed
---------------------
I2: ``tab_id`` parameter types are now consistently ``str = ""`` (an
    omitted tab is exercised by ``tests/webapp/test_frontend_server_wiring.py``,
    an explicit one by ``test_worktree_chat_workflow.py``).
I3: ``_broadcast_worktree_done`` now always includes ``tabId``.
"""

from __future__ import annotations

import unittest

from kiss.server.helpers import (
    clip_autocomplete_suggestion,
    model_vendor,
)
from kiss.server.server import AgentServer


class TestActiveFileMatchesLongestFirst(unittest.TestCase):
    """B4: ``_active_file_identifier_matches`` ranks the longest
    matching identifier first.  This is INTENTIONAL behavior — test
    confirms it still works.
    """

    def setUp(self) -> None:
        self.server = AgentServer()
        self.content = (
            "server = start_server()\n"
            "server_config = load_config()\n"
            "server_manager = create_manager()\n"
        )

    def test_returns_longest_match_first(self) -> None:
        """The top match is 'server_manager' (longest) — intentional."""
        matches = self.server._active_file_identifier_matches(
            "use serv", snapshot_content=self.content,
        )
        assert matches and matches[0] == "server_manager", (
            f"B4 intentional: expected longest match 'server_manager' "
            f"first, got {matches!r}"
        )



class TestModelVendorOpenAIClassification(unittest.TestCase):
    """B6 fix: ``model_vendor("openai/gpt-4o")`` now correctly
    returns OpenAI (order 2: after Anthropic and Bedrock).
    """

    def test_openai_gpt4o_classified_as_openai(self) -> None:
        vendor, order = model_vendor("openai/gpt-4o")
        assert vendor == "OpenAI" and order == 2, (
            f"B6 fix: openai/gpt-4o should be OpenAI, got ({vendor}, {order})"
        )

    def test_openai_o1_classified_as_openai(self) -> None:
        vendor, order = model_vendor("openai/o1-preview")
        assert vendor == "OpenAI" and order == 2, (
            f"B6 fix: openai/o1-preview should be OpenAI, got ({vendor}, {order})"
        )

    def test_bare_gpt4o_still_classified_correctly(self) -> None:
        """The bare name without ``openai/`` prefix still works."""
        vendor, order = model_vendor("gpt-4o")
        assert vendor == "OpenAI" and order == 2, (
            f"Bare gpt-4o should be OpenAI, got ({vendor}, {order})"
        )



class TestClipAutocompleteSuggestionRedundant(unittest.TestCase):
    """R2 redundancy: ``clip_autocomplete_suggestion`` is applied to
    identifier suffixes derived from
    ``_active_file_identifier_matches`` but all its transformations
    are no-ops for clean identifier suffixes.
    Kept for safety — these tests document the behavior.
    """

    def test_no_op_for_plain_suffix(self) -> None:
        result = clip_autocomplete_suggestion("serv", "er_manager")
        assert result == "er_manager", f"Expected identity, got {result!r}"

    def test_no_op_for_dotted_suffix(self) -> None:
        result = clip_autocomplete_suggestion("se", "lf.setup")
        assert result == "lf.setup", f"Expected identity, got {result!r}"

    def test_no_op_for_underscore_suffix(self) -> None:
        result = clip_autocomplete_suggestion("server", "_config")
        assert result == "_config", f"Expected identity, got {result!r}"



if __name__ == "__main__":
    unittest.main()

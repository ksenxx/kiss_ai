# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for embedding the task RESULT in auto-commit messages.

The auto-generated commit message must have BOTH the task description
(the user's prompt) AND the task's result summary appended before the
commit is created, so the commit is fully traceable: what was asked,
and what the agent reported it did.

These tests exercise the real
:func:`~kiss.agents.sorcar.commit_message.fallback_commit_message` and
:func:`~kiss.agents.sorcar.commit_message.generate_commit_message_from_diff`
on message text; the commits themselves are covered by the agent-level
suite.  With every provider hidden (:class:`OfflineFastModel`) the
generator has no model to ask and takes its documented fallback, so the
tests assert the *appending* behaviour without any external model and
without replacing any class.
"""

from __future__ import annotations

from kiss.agents.sorcar.commit_message import (
    FALLBACK_SUBJECT,
    fallback_commit_message,
    generate_commit_message_from_diff,
)
from kiss.tests.server.parallel_agent_harness import OfflineFastModel

_DIFF = "diff --git a/f b/f\n@@\n+x\n"


class TestTaskResultTrailer:
    """The ``Result:`` trailer ``fallback_commit_message`` appends."""

    def test_appends_under_result_heading(self) -> None:
        msg = fallback_commit_message(None, "Fixed the bug in foo.py")
        assert msg == f"{FALLBACK_SUBJECT}\n\nResult:\nFixed the bug in foo.py"

    def test_trims_whitespace_around_result(self) -> None:
        msg = fallback_commit_message(None, "   done\n  ")
        assert msg == f"{FALLBACK_SUBJECT}\n\nResult:\ndone"

    def test_empty_result_returns_message_unchanged(self) -> None:
        assert fallback_commit_message(None, "") == FALLBACK_SUBJECT
        assert fallback_commit_message(None, "   \n  ") == FALLBACK_SUBJECT

    def test_multiline_result_preserved(self) -> None:
        result = "did X\n- step 1\n- step 2"
        msg = fallback_commit_message(None, result)
        assert msg == f"{FALLBACK_SUBJECT}\n\nResult:\n{result}"


class TestGenerateCommitMessageIncludesTaskResult:
    """``generate_commit_message_from_diff`` includes the task result
    in its output whenever the result is supplied — across all three
    branches (empty diff, LLM-failure-fallback, and combined with the
    user prompt).
    """

    def test_empty_diff_with_result_appends_result(self) -> None:
        msg = generate_commit_message_from_diff(
            "", task_result="Added CLI flag --foo",
        )
        assert msg == (
            "kiss: auto-commit agent work\n\n"
            "Result:\nAdded CLI flag --foo"
        )

    def test_empty_diff_with_prompt_and_result_appends_both(self) -> None:
        msg = generate_commit_message_from_diff(
            "",
            user_prompt="add a CLI flag",
            task_result="Added CLI flag --foo",
        )
        assert msg == (
            "kiss: auto-commit agent work\n\n"
            "User prompt:\nadd a CLI flag\n\n"
            "Result:\nAdded CLI flag --foo"
        )

    def test_no_model_fallback_appends_the_result_only_when_given(self) -> None:
        with OfflineFastModel():
            with_result = generate_commit_message_from_diff(
                _DIFF, user_prompt="refactor module Y", task_result="Refactored Y into Z",
            )
            without_result = generate_commit_message_from_diff(
                _DIFF, user_prompt="refactor module Y",
            )
        assert with_result == (
            f"{FALLBACK_SUBJECT}\n\n"
            "User prompt:\nrefactor module Y\n\n"
            "Result:\nRefactored Y into Z"
        )
        assert without_result == f"{FALLBACK_SUBJECT}\n\nUser prompt:\nrefactor module Y"

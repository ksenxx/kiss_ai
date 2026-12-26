# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-09-02 (core-base): the text-only implicit finish must consult
the finish vetoes and honor the registered ``finish`` contract.

``KISSAgent._execute_step`` has a "the model is done but never called
``finish``" net: the text-only net (``MAX_CONSECUTIVE_NO_TOOL_CALLS`` turns
without any tool call).  It originally returned the raw response text
unconditionally, which

* bypassed a guard that blocks ``finish`` (Sorcar blocks it while a user
  follow-up is queued, so the follow-up was silently dropped), and
* handed raw text to callers that registered the structured
  :func:`kiss.core.utils.finish` and parse the result as YAML
  (``RelentlessAgent``, ``agents/kiss.py``).

Every test runs a real ``KISSAgent`` against a local OpenAI-compatible
HTTP server; nothing is mocked.  The structured ``finish`` contract of the
text-only net is tested in :mod:`test_audit0902_fix_core_implicit_finish`,
whose server and runner these tests share.
"""

from __future__ import annotations

import json
from typing import Any

from kiss.core.kiss_agent import MAX_CONSECUTIVE_NO_TOOL_CALLS, KISSAgent
from kiss.core.tool_verdict import ALLOW, Verdict, refuse
from kiss.tests.core.test_audit0902_fix_core_implicit_finish import (
    _USAGE,
    _run,
    _serve,
    _text_per_turn,
    _text_response,
)


def _finish_call_response(result: str) -> dict[str, Any]:
    """OpenAI-compatible response calling the built-in ``finish`` tool."""
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "finish",
                                "arguments": json.dumps({"result": result}),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": _USAGE,
    }


def _all_done(turn: int, request: dict[str, Any]) -> dict[str, Any]:
    """Scripted reply: ``All done.`` as plain text on every turn."""
    del turn, request
    return _text_response("All done.")


def _plain_answer(turn: int, request: dict[str, Any]) -> dict[str, Any]:
    """Scripted reply: ``Plain answer.`` as plain text on every turn."""
    del turn, request
    return _text_response("Plain answer.")


class _PendingMessageSimulator:
    """Reproduces Sorcar's pre-step drain + finish guard with a real queue.

    A user follow-up is queued while the first model call is in flight.
    The guard rejects ``finish`` while the queue is non-empty; the
    pre-step hook drains the queue into the conversation, exactly like
    ``SorcarAgent._drain_pending_user_messages`` /
    ``_block_finish_when_user_message_pending``.
    """

    def __init__(self) -> None:
        self.queue: list[str] = []
        self.drained: list[str] = []
        self.guard_calls: list[str] = []

    def pre_step(self, model: Any) -> None:
        """Drain queued follow-ups into *model*'s conversation."""
        while self.queue:
            msg = self.queue.pop(0)
            self.drained.append(msg)
            model.add_message_to_conversation("user", f"User says: {msg}.")

    def guard(self, name: str, args: dict[str, Any]) -> str | None:
        """Reject ``finish`` while a follow-up is still queued."""
        del args
        self.guard_calls.append(name)
        if name == "finish" and self.queue:
            return "Error: finish rejected — a user message is pending."
        return None


class TestTextOnlyImplicitFinishHonoursGuard:
    """The text-only net must never finish past a guard that blocks ``finish``."""

    def test_pending_user_message_is_drained_before_text_only_finish(self) -> None:
        """Model answers with text only on every turn.  A follow-up is queued
        while the model call that trips the text-only net is in flight (after
        that step's pre-step drain); the guard blocks ``finish`` until the
        pre-step hook has drained it.  The agent must take one more step
        (draining the message and letting the model see it) instead of
        returning the text while the follow-up is still queued."""
        sim = _PendingMessageSimulator()
        seen_followup_turn = [-1]

        def respond(turn: int, request: dict[str, Any]) -> dict[str, Any]:
            if turn == MAX_CONSECUTIVE_NO_TOOL_CALLS - 1:
                sim.queue.append("also check the lint")
            if seen_followup_turn[0] < 0 and any(
                "also check the lint" in str(m.get("content", ""))
                for m in request.get("messages", [])
            ):
                seen_followup_turn[0] = turn
            return _text_response(f"Status report turn {turn}.")

        agent = KISSAgent("audit-text-only-guard")
        agent.pre_step_hook = sim.pre_step
        agent.tool_call_guard = sim.guard
        with _serve(respond) as server:
            result = _run(server, agent)
        assert sim.drained == ["also check the lint"], (
            "the queued follow-up was never drained: the text-only implicit "
            "finish returned before the pre-step hook could run"
        )
        assert seen_followup_turn[0] >= 0, "the model never saw the follow-up"
        assert "finish" in sim.guard_calls, "the guard was never consulted"
        assert result.startswith("Status report turn")
        assert agent.step_count > MAX_CONSECUTIVE_NO_TOOL_CALLS

    def test_guard_allows_text_only_finish_when_nothing_pending(self) -> None:
        """With an installed guard but nothing queued, the text-only net
        still finishes after ``MAX_CONSECUTIVE_NO_TOOL_CALLS`` turns."""
        sim = _PendingMessageSimulator()
        agent = KISSAgent("audit-text-only-guard-clear")
        agent.pre_step_hook = sim.pre_step
        agent.tool_call_guard = sim.guard
        with _serve(_all_done) as server:
            result = _run(server, agent)
        assert result == "All done."
        assert agent.step_count == MAX_CONSECUTIVE_NO_TOOL_CALLS
        assert sim.guard_calls == ["finish"]

    def test_tool_call_hook_can_veto_text_only_finish(self) -> None:
        """A ``tool_call_hook`` refusing ``finish`` suppresses the text-only
        implicit finish.  Once it allows (``ALLOW``) the run ends with the
        text."""
        verdicts = iter([refuse("not yet, keep going"), ALLOW])
        hook_calls: list[tuple[str, dict[str, Any]]] = []

        def hook(name: str, args: dict[str, Any]) -> Verdict:
            hook_calls.append((name, args))
            return next(verdicts)

        agent = KISSAgent("audit-text-only-hook")
        with _serve(_text_per_turn) as server:
            result = _run(server, agent, tool_call_hook=hook)
        assert hook_calls == [("finish", {}), ("finish", {})]
        assert result == "Text 2."
        assert agent.step_count == MAX_CONSECUTIVE_NO_TOOL_CALLS + 1

    def test_vetoed_text_only_finish_still_ends_on_real_finish(self) -> None:
        """A blocked text-only net must not swallow a later real ``finish``
        call: the model finishes normally on the next turn."""

        def guard(name: str, args: dict[str, Any]) -> str | None:
            del args
            return "blocked" if name == "finish" and turn_seen[0] < 2 else None

        turn_seen = [0]

        def respond(turn: int, request: dict[str, Any]) -> dict[str, Any]:
            turn_seen[0] = turn
            if turn < 2:
                return _text_response("Working...")
            return _finish_call_response("REAL_FINISH")

        agent = KISSAgent("audit-text-only-then-finish")
        agent.tool_call_guard = guard
        with _serve(respond) as server:
            result = _run(server, agent)
        assert result == "REAL_FINISH"
        assert agent.step_count == 3


class TestTextOnlyImplicitFinishContract:
    """The text-only net must return the registered ``finish`` tool's contract."""

    def test_plain_finish_contract_returns_text(self) -> None:
        """With the built-in plain ``finish(result)`` the text itself is the
        result (unchanged behaviour)."""
        agent = KISSAgent("audit-text-only-plain")
        with _serve(_plain_answer) as server:
            assert _run(server, agent) == "Plain answer."

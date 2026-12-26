# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: the default step budget of ``KISSAgent`` is 10000.

When a caller does not pass ``max_steps``, ``KISSAgent`` must allow 10000
steps per session, and the per-step usage banner handed to the model must
advertise that same number.  The RelentlessAgent / SorcarAgent halves of
this contract live in ``kiss.tests.agents.sorcar.test_default_max_steps``,
which reuses this file's ``_ScriptedServer`` harness.
"""

from __future__ import annotations

import json
import unittest

from kiss.core.kiss_agent import KISSAgent
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer

DEFAULT_MAX_STEPS = 10000



def _tool_call_response(name: str, arguments: dict) -> dict:
    """Build a fake OpenAI chat completion that calls the given tool."""
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 10,
            "total_tokens": 20,
        },
    }



def ping() -> str:
    """Return a fixed string; a harmless tool used to advance one agent step.

    Returns:
        The literal string ``"pong"``.
    """
    return "pong"



class _ScriptedServer(ScriptedOpenAIServer):
    """OpenAI-compatible server replaying a fixed list of tool calls, the last one repeated.

    Each connection is served on its own thread, and :meth:`stop` shuts
    every open connection down and joins its handler, so a stalled client
    can neither block it nor outlive it.
    """

    def __init__(self, calls: list[tuple[str, dict]]) -> None:
        """Start serving *calls* (``(tool name, arguments)`` pairs), one per request."""
        self._bodies = [_tool_call_response(n, a) for n, a in calls]
        super().__init__(self._reply, joined=True)

    def _reply(self, request: Request) -> Reply:
        """Answer *request* with the scripted tool call of its place in :attr:`requests`.

        The place is the one the request was recorded at, so the n-th
        recorded request gets the n-th reply even when two arrive at once.
        """
        ordinal = next(i for i, seen in enumerate(self.requests) if seen is request)
        return Reply(json_body=self._bodies[min(ordinal, len(self._bodies) - 1)])

    @property
    def request_bodies(self) -> list[dict]:
        """Return the decoded JSON bodies of the requests received so far."""
        return [request.body for request in self.requests]

    def model_config(self) -> dict[str, str]:
        """Return the model_config pointing an agent at this server."""
        return {"base_url": self.base_url, "api_key": "sk-test"}



def _all_text(payload: object) -> str:
    """Flatten every string inside a JSON-like payload into one blob."""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        return " ".join(_all_text(v) for v in payload.values())
    if isinstance(payload, list):
        return " ".join(_all_text(v) for v in payload)
    return ""


class TestKISSAgentDefaultMaxSteps(unittest.TestCase):
    """The resolved default of ``max_steps`` is 10000 for ``KISSAgent``."""

    def test_kiss_agent_default_and_banner(self) -> None:
        """``KISSAgent.run`` without ``max_steps`` allows 10000 steps."""
        server = _ScriptedServer(
            [("ping", {}), ("finish", {"result": "done"})]
        )
        try:
            agent = KISSAgent("DefaultStepsKiss")
            agent.run(
                model_name="gpt-4o-mini",
                prompt_template="Call ping, then finish.",
                tools=[ping],
                model_config=server.model_config(),
                verbose=False,
            )
            self.assertEqual(agent.max_steps, DEFAULT_MAX_STEPS)
            self.assertIn(
                f"Steps: 1/{DEFAULT_MAX_STEPS}", _all_text(server.request_bodies)
            )
        finally:
            server.stop()


if __name__ == "__main__":
    unittest.main()

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for ``KISSAgent.run``'s ``llm_call_hook`` / ``tool_call_hook``.

The two hooks are ``run()`` parameters:

* ``llm_call_hook`` is called before every ``generate_and_process_with_tools``
  LLM call with the list of NEW messages (added to the conversation since the
  previous LLM call) and returns a possibly modified list that is sent to the
  LLM instead.
* ``tool_call_hook`` is called before every tool call with the tool name and
  its arguments. A return of ``None`` lets the tool execute as usual; any
  string (``"OK"``, the allow spelling of older hooks, included)
  suppresses execution and becomes the tool's result.

Every test runs the real ``KISSAgent.run`` against a local HTTP server
speaking the OpenAI chat-completions protocol — no mocks or patches.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from kiss.core.kiss_agent import KISSAgent
from kiss.core.tool_verdict import ALLOW, Verdict, refuse
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer

_USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

_PROMPT = "Verify the build is green and report the status."


def _multi_tool_call_response(
    text: str, calls: list[tuple[str, dict[str, Any]]]
) -> dict[str, Any]:
    """OpenAI-compatible response with text plus the given (name, args) tool calls."""
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": text,
                    "tool_calls": [
                        {
                            "id": f"call_{i + 1}",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                        for i, (name, arguments) in enumerate(calls)
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": _USAGE,
    }


def _tool_call_response(
    text: str, name: str, arguments: dict[str, Any] | None = None
) -> dict[str, Any]:
    """OpenAI-compatible response with text plus one tool call."""
    return _multi_tool_call_response(text, [(name, arguments or {})])


class _TurnResponder:
    """Answers the agent's requests by turn number, one request per turn.

    The server is threaded, so a retried request can overlap the one it
    retries; the lock gives each its own turn and log slot (the reply is
    built under it, but written to the network after it is released).
    """

    def __init__(
        self,
        respond: Callable[[int, dict[str, Any]], dict[str, Any]],
        requests_log: list[dict[str, Any]] | None,
    ) -> None:
        self.respond = respond
        self.requests_log = requests_log
        self.turn = 0
        self.lock = threading.Lock()

    def __call__(self, request: Request) -> Reply:
        """Log the request body and build the reply of the current turn."""
        with self.lock:
            if self.requests_log is not None:
                self.requests_log.append(request.body)
            reply = self.respond(self.turn, request.body)
            self.turn += 1
        if reply.get("__status__"):
            error = {"error": {"message": "synthetic failure"}}
            return Reply(status=int(reply["__status__"]), json_body=error)
        return Reply(json_body=reply)


@contextmanager
def _serve(
    respond: Callable[[int, dict[str, Any]], dict[str, Any]],
    requests_log: list[dict[str, Any]] | None = None,
) -> Iterator[str]:
    """Serve chat completions locally; ``respond(turn, request)`` builds each reply.

    Args:
        respond: Builds the JSON reply for the given zero-based turn and request.
        requests_log: When given, every parsed request body is appended to it.

    Yields:
        The server's ``/v1`` base URL; on exit the listener is closed, every
        open connection shut down and every thread of the server joined.
    """
    responder = _TurnResponder(respond, requests_log)
    with ScriptedOpenAIServer(responder, joined=True) as server:
        yield server.base_url


def _run_agent(
    base_url: str,
    tools: list[Callable[..., Any]],
    llm_call_hook: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    tool_call_hook: Callable[[str, dict[str, Any]], Verdict] | None = None,
    tool_call_guard: Callable[[str, dict[str, Any]], str | None] | None = None,
) -> tuple[str, KISSAgent]:
    """Run a real KISSAgent against the local server and return (result, agent)."""
    agent = KISSAgent("test-run-hooks")
    agent.tool_call_guard = tool_call_guard
    result = agent.run(
        model_name="gpt-4o-mini",
        prompt_template=_PROMPT,
        tools=tools,
        max_steps=30,
        max_budget=5.0,
        verbose=False,
        model_config={"base_url": base_url, "api_key": "sk-test"},
        llm_call_hook=llm_call_hook,
        tool_call_hook=tool_call_hook,
    )
    return result, agent


class _CountingTool:
    """A tool whose executions are counted, to prove suppression end to end."""

    def __init__(self) -> None:
        self.executions = 0

    def make(self) -> Callable[[], str]:
        """Return the ``check_build`` tool bound to this counter."""

        def check_build() -> str:
            """Deterministic read-only verification tool: always reports success."""
            self.executions += 1
            return "build: all 42 tests passed"

        return check_build


class TestLLMCallHook:
    """``llm_call_hook`` sees exactly the new messages and its output is sent."""

    def test_hook_receives_only_new_messages_each_call(self) -> None:
        """First call gets the initial prompt; later calls get only messages
        added since the previous LLM call (tool results), never the already
        sent prompt or assistant turns."""
        seen: list[list[dict[str, Any]]] = []

        def llm_call_hook(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
            seen.append([dict(m) for m in messages])
            return messages

        def respond(turn: int, request: dict[str, Any]) -> dict[str, Any]:
            if turn == 0:
                return _tool_call_response("Checking.", "check_build", {})
            return _tool_call_response("Done.", "finish", {"result": "GREEN"})

        counter = _CountingTool()
        with _serve(respond) as base_url:
            result, _ = _run_agent(base_url, [counter.make()], llm_call_hook=llm_call_hook)

        assert result == "GREEN"
        assert len(seen) == 2, f"Hook must run before each LLM call, ran {len(seen)}x"
        first_contents = " ".join(str(m.get("content", "")) for m in seen[0])
        assert _PROMPT in first_contents
        second = seen[1]
        assert second, "Second call must see the new tool-result messages"
        assert all(m.get("role") in ("tool", "user") for m in second), (
            f"Second call must only see messages added after the first LLM "
            f"call, got roles {[m.get('role') for m in second]}"
        )
        second_contents = " ".join(str(m.get("content", "")) for m in second)
        assert _PROMPT not in second_contents
        assert "42 tests passed" in second_contents

    def test_hook_modifications_are_sent_to_llm(self) -> None:
        """The list the hook returns replaces the new messages in the request
        the LLM actually receives — verified on the wire, not in memory."""
        marker = "INJECTED-BY-LLM-CALL-HOOK-7391"

        def llm_call_hook(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
            modified = []
            for m in messages:
                m = dict(m)
                if m.get("role") == "user":
                    m["content"] = marker
                modified.append(m)
            return modified

        requests_log: list[dict[str, Any]] = []

        def respond(turn: int, request: dict[str, Any]) -> dict[str, Any]:
            return _tool_call_response("Done.", "finish", {"result": "OK_DONE"})

        with _serve(respond, requests_log) as base_url:
            result, _ = _run_agent(base_url, [], llm_call_hook=llm_call_hook)

        assert result == "OK_DONE"
        sent = requests_log[0]["messages"]
        sent_contents = [str(m.get("content", "")) for m in sent]
        assert any(marker in c for c in sent_contents), (
            f"The LLM request must carry the hook's replacement, got {sent_contents}"
        )
        assert not any(_PROMPT in c for c in sent_contents), (
            "The original prompt must have been replaced by the hook's output"
        )

    def test_hook_can_append_messages(self) -> None:
        """A hook that appends an extra message grows the request the LLM sees."""
        extra = "EXTRA-CONTEXT-FROM-HOOK-2214"

        def llm_call_hook(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [*messages, {"role": "user", "content": extra}]

        requests_log: list[dict[str, Any]] = []

        def respond(turn: int, request: dict[str, Any]) -> dict[str, Any]:
            return _tool_call_response("Done.", "finish", {"result": "APPENDED"})

        with _serve(respond, requests_log) as base_url:
            result, _ = _run_agent(base_url, [], llm_call_hook=llm_call_hook)

        assert result == "APPENDED"
        sent_contents = [str(m.get("content", "")) for m in requests_log[0]["messages"]]
        assert any(_PROMPT in c for c in sent_contents)
        assert any(extra in c for c in sent_contents)

    def test_hook_not_reapplied_after_retryable_provider_error(self) -> None:
        """When the LLM call itself raises (provider 500) and the agent
        retries, the hook must NOT be re-run over already-hooked messages:
        the next invocation sees only the retry message the loop appended."""
        seen: list[list[dict[str, Any]]] = []

        def llm_call_hook(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
            seen.append([dict(m) for m in messages])
            return messages

        def respond(turn: int, request: dict[str, Any]) -> dict[str, Any]:
            contents = " ".join(
                str(m.get("content", "")) for m in request.get("messages", [])
            )
            if "Please try again" not in contents:
                return {"__status__": 500}
            return _tool_call_response("Done.", "finish", {"result": "RECOVERED"})

        with _serve(respond) as base_url:
            result, _ = _run_agent(base_url, [], llm_call_hook=llm_call_hook)

        assert result == "RECOVERED"
        assert len(seen) == 2, f"Hook must run once per agent LLM step, ran {len(seen)}x"
        first_contents = " ".join(str(m.get("content", "")) for m in seen[0])
        assert _PROMPT in first_contents
        second_contents = " ".join(str(m.get("content", "")) for m in seen[1])
        assert _PROMPT not in second_contents, (
            "Messages already passed to the hook must not be presented again "
            "after a failed LLM call"
        )
        assert "Please try again" in second_contents


class TestToolCallHook:
    """``tool_call_hook`` gates every tool execution on returning ``None``."""

    def test_allow_verdict_executes_tool_as_before(self) -> None:
        """A hook returning ALLOW observes every call but changes nothing."""
        hook_calls: list[tuple[str, dict[str, Any]]] = []

        def tool_call_hook(name: str, args: dict[str, Any]) -> Verdict:
            hook_calls.append((name, dict(args)))
            return ALLOW

        def respond(turn: int, request: dict[str, Any]) -> dict[str, Any]:
            if turn == 0:
                return _tool_call_response("Checking.", "check_build", {})
            return _tool_call_response("Done.", "finish", {"result": "ALL_GREEN"})

        counter = _CountingTool()
        with _serve(respond) as base_url:
            result, _ = _run_agent(base_url, [counter.make()], tool_call_hook=tool_call_hook)

        assert result == "ALL_GREEN"
        assert counter.executions == 1, "A None verdict must let the tool run"
        assert hook_calls == [
            ("check_build", {}),
            ("finish", {"result": "ALL_GREEN"}),
        ]

    def test_refuse_verdict_suppresses_tool_and_becomes_result(self) -> None:
        """Any returned string blocks execution and is fed back to the model
        as the tool's result — verified on the wire in the next request.
        ``"ok"`` and ``"OK"`` (the allow spelling of older hooks, no longer
        special) are such strings: only ``None`` allows."""
        for rejection in ("check_build denied: read-only mode", "ok", "OK"):
            self._check_refusal(rejection)

    def _check_refusal(self, rejection: str) -> None:
        def tool_call_hook(name: str, args: dict[str, Any]) -> Verdict:
            if name == "check_build":
                return refuse(rejection)
            return ALLOW

        requests_log: list[dict[str, Any]] = []

        def respond(turn: int, request: dict[str, Any]) -> dict[str, Any]:
            if turn == 0:
                return _tool_call_response("Checking.", "check_build", {})
            return _tool_call_response("Done.", "finish", {"result": "GAVE_UP"})

        counter = _CountingTool()
        with _serve(respond, requests_log) as base_url:
            result, _ = _run_agent(base_url, [counter.make()], tool_call_hook=tool_call_hook)

        assert result == "GAVE_UP"
        assert counter.executions == 0, "A blocked tool must never execute"
        tool_messages = [
            str(m.get("content", ""))
            for m in requests_log[1]["messages"]
            if m.get("role") == "tool"
        ]
        assert any(rejection in c for c in tool_messages), (
            f"The rejection string {rejection!r} must reach the model as the tool result, "
            f"got tool messages {tool_messages}"
        )

    def test_blocked_finish_does_not_end_run(self) -> None:
        """Blocking ``finish`` keeps the loop alive until the hook allows it."""
        finish_attempts = [0]

        def tool_call_hook(name: str, args: dict[str, Any]) -> Verdict:
            if name == "finish":
                finish_attempts[0] += 1
                if finish_attempts[0] <= 2:
                    return refuse("finish denied: task not yet verified")
            return ALLOW

        def respond(turn: int, request: dict[str, Any]) -> dict[str, Any]:
            return _tool_call_response("Done.", "finish", {"result": "HOOKED_DONE"})

        with _serve(respond) as base_url:
            result, agent = _run_agent(base_url, [], tool_call_hook=tool_call_hook)

        assert result == "HOOKED_DONE"
        assert finish_attempts[0] == 3
        assert agent.step_count == 3

    def test_hook_called_before_every_call_even_when_guard_blocks(self) -> None:
        """The hook runs for every model-emitted tool call — including one the
        pre-existing ``tool_call_guard`` blocks. With a None verdict the
        guard's block still stands (the tool never executes)."""
        hook_calls: list[str] = []

        def tool_call_hook(name: str, args: dict[str, Any]) -> Verdict:
            hook_calls.append(name)
            return ALLOW

        def guard(name: str, args: dict[str, Any]) -> str | None:
            if name == "check_build":
                return "guard: check_build blocked"
            return None

        def respond(turn: int, request: dict[str, Any]) -> dict[str, Any]:
            if turn == 0:
                return _tool_call_response("Checking.", "check_build", {})
            return _tool_call_response("Done.", "finish", {"result": "GUARDED"})

        counter = _CountingTool()
        requests_log: list[dict[str, Any]] = []
        with _serve(respond, requests_log) as base_url:
            result, _ = _run_agent(
                base_url, [counter.make()], tool_call_hook=tool_call_hook, tool_call_guard=guard
            )

        assert result == "GUARDED"
        assert counter.executions == 0, "The guard's block must still suppress the tool"
        assert hook_calls == ["check_build", "finish"], (
            f"The hook must be called before every tool call, got {hook_calls}"
        )
        tool_messages = [
            str(m.get("content", ""))
            for m in requests_log[1]["messages"]
            if m.get("role") == "tool"
        ]
        assert any("guard: check_build blocked" in c for c in tool_messages)

    def test_hook_rejection_takes_precedence_over_guard(self) -> None:
        """A string hook verdict is the tool result the model sees, even
        when the guard would also have blocked the call with its own string."""
        rejection = "hook: check_build denied"
        guard_calls: list[str] = []

        def tool_call_hook(name: str, args: dict[str, Any]) -> Verdict:
            if name == "check_build":
                return refuse(rejection)
            return ALLOW

        def guard(name: str, args: dict[str, Any]) -> str | None:
            guard_calls.append(name)
            if name == "check_build":
                return "guard: check_build blocked"
            return None

        def respond(turn: int, request: dict[str, Any]) -> dict[str, Any]:
            if turn == 0:
                return _tool_call_response("Checking.", "check_build", {})
            return _tool_call_response("Done.", "finish", {"result": "HOOK_WINS"})

        counter = _CountingTool()
        requests_log: list[dict[str, Any]] = []
        with _serve(respond, requests_log) as base_url:
            result, _ = _run_agent(
                base_url, [counter.make()], tool_call_hook=tool_call_hook, tool_call_guard=guard
            )

        assert result == "HOOK_WINS"
        assert counter.executions == 0
        assert "check_build" not in guard_calls, (
            "The guard must not be consulted for a call the hook already rejected"
        )
        tool_messages = [
            str(m.get("content", ""))
            for m in requests_log[1]["messages"]
            if m.get("role") == "tool"
        ]
        assert any(rejection in c for c in tool_messages), (
            f"The hook's rejection must be the tool result, got {tool_messages}"
        )

    def test_multiple_tool_calls_in_one_turn_gated_independently(self) -> None:
        """With two tool calls in one model turn, the hook gates each call on
        its own: the allowed one executes, the rejected one is suppressed."""
        rejection = "second call denied"
        hook_calls: list[tuple[str, dict[str, Any]]] = []

        def tool_call_hook(name: str, args: dict[str, Any]) -> Verdict:
            hook_calls.append((name, dict(args)))
            if args.get("target") == "flaky":
                return refuse(rejection)
            return ALLOW

        def check_build(target: str) -> str:
            """Verification tool taking a target name, to distinguish the two calls."""
            executed.append(target)
            return f"build of {target}: all 42 tests passed"

        executed: list[str] = []

        def respond(turn: int, request: dict[str, Any]) -> dict[str, Any]:
            if turn == 0:
                return _multi_tool_call_response(
                    "Checking both.",
                    [
                        ("check_build", {"target": "stable"}),
                        ("check_build", {"target": "flaky"}),
                    ],
                )
            return _tool_call_response("Done.", "finish", {"result": "MIXED"})

        requests_log: list[dict[str, Any]] = []
        with _serve(respond, requests_log) as base_url:
            result, _ = _run_agent(base_url, [check_build], tool_call_hook=tool_call_hook)

        assert result == "MIXED"
        assert executed == ["stable"], f"Only the allowed call may run, ran {executed}"
        assert ("check_build", {"target": "stable"}) in hook_calls
        assert ("check_build", {"target": "flaky"}) in hook_calls
        tool_messages = [
            str(m.get("content", ""))
            for m in requests_log[1]["messages"]
            if m.get("role") == "tool"
        ]
        assert any("build of stable" in c for c in tool_messages)
        assert any(rejection in c for c in tool_messages)


def _post(port: int, body: bytes, replies: list[bytes]) -> None:
    """POST *body* to the chat-completions path of *port* and append the reply."""
    with socket.create_connection(("127.0.0.1", port), timeout=10) as client:
        client.sendall(_raw_post(body, len(body)))
        replies.append(client.recv(65536))


def _raw_post(body: bytes, length: int) -> bytes:
    """A chat-completions POST announcing *length* body bytes and carrying *body*."""
    head = f"POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Length: {length}\r\n\r\n"
    return head.encode() + body


def _port(base_url: str) -> int:
    """The port of a ``http://127.0.0.1:<port>/v1`` URL."""
    return int(base_url.rsplit(":", 1)[1].split("/")[0])


def _echo_turn(turn: int, request: dict[str, Any]) -> dict[str, Any]:
    """Reply with the turn the request was given."""
    return {"turn": turn}


class TestServeFixture:
    """The local endpoint every hook test runs against."""

    def test_overlapping_requests_get_their_own_turns(self) -> None:
        """A request arriving while an earlier one is being answered gets the
        next turn, not the same one."""
        first_entered = threading.Event()
        turns: list[int] = []
        overlapped: list[bool] = []
        server: ScriptedOpenAIServer

        def respond(turn: int, request: dict[str, Any]) -> dict[str, Any]:
            turns.append(turn)
            if len(turns) == 1:
                first_entered.set()
                # The server records a request before it calls the responder:
                # hold the first answer until the second one has arrived.
                deadline = time.monotonic() + 10
                while len(server.requests) < 2 and time.monotonic() < deadline:
                    time.sleep(0.01)
                overlapped.append(len(server.requests) == 2)
            return {"turn": turn}

        replies: list[bytes] = []
        with ScriptedOpenAIServer(_TurnResponder(respond, None), joined=True) as server:
            port = _port(server.base_url)
            first = threading.Thread(target=_post, args=(port, b"{}", replies))
            first.start()
            assert first_entered.wait(timeout=10)
            _post(port, b"{}", replies)
            first.join(timeout=10)
        assert overlapped == [True], "the second request never arrived during the first"
        assert turns == [0, 1]
        assert len(replies) == 2 and all(r.startswith(b"HTTP/1.1 200") for r in replies)

    def test_teardown_retires_a_handler_parked_on_an_unfinished_request(self) -> None:
        """A handler waiting for the rest of a request body is ended at exit:
        completing the body afterwards is answered by nobody and logs nothing."""
        requests_log: list[dict[str, Any]] = []
        with _serve(_echo_turn, requests_log) as base_url:
            client = socket.create_connection(("127.0.0.1", _port(base_url)), timeout=10)
            client.sendall(_raw_post(b"{}", 2))
            # A whole reply proves a handler serves this connection before the
            # partial POST, and leaves nothing of it unread.
            reply = b""
            while not reply.endswith(b'{"turn": 0}'):
                chunk = client.recv(65536)
                assert chunk, f"connection ended mid-reply: {reply!r}"
                reply += chunk
            assert reply.startswith(b"HTTP/1.1 200")
            client.sendall(_raw_post(b"{", 50))
        with client:
            try:
                client.sendall(b"}" + b" " * 48)
                late = client.recv(65536)
            except OSError:
                late = b""
        assert late == b""
        assert requests_log == [{}]

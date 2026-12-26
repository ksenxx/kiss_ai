# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for :func:`kiss.server.sorcar.run`.

Spin up a real :class:`kiss.server.web_server.RemoteAccessServer` on a
loopback local endpoint and drive the new synchronous
``kiss.server.sorcar.run`` API against it.  The LLM is a loopback
stand-in model server each test scripts (:class:`_ScriptedModel`), so
every case runs the real agent: the daemon's full run pipeline (``run``
command dispatch → worker thread → agent wiring → executor → event
broadcast → status end) without any model API call.  A daemon-side
contract the model's requests do not show (the budget, the compaction
switch, the memory decision) is read where the real agent run is
entered (:func:`_noted_run`, an entry hook that replaces nothing).
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
import textwrap
import threading
import uuid
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import yaml

from kiss.agents.sorcar import persistence as _persistence
from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core import user_config
from kiss.core.base import SYSTEM_PROMPT
from kiss.core.kiss_agent import KISSAgent
from kiss.core.models.model_info import calculate_cost
from kiss.server import agent_state, sorcar
from kiss.tests.conftest import source_pinned_env
from kiss.tests.server.conftest import wait_value
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    LocalDaemonTestCase,
    StandInModelServer,
    finish_response,
    request_text,
    system_text,
    tool_call_response,
    tool_names,
)
from kiss.tests.server.pause import Pause, logged

# A client run from its cwd (the SEA's directory) naming the SEA relatively.
_RELATIVE_SEA_CLIENT = """
import sys
from kiss.server import sorcar
result = sorcar.run(
    "greet bob", work_dir=sys.argv[1], sea_path="rel_tools.py",
    endpoint_file=sys.argv[2], timeout=60,
)
print(result.success)
"""


class _ScriptedModel:
    """A stand-in model script: call the given tools in order, then ``finish``.

    Every request that comes in is recorded in ``received``, whatever it
    is.  One whose text carries *marker* (words of the task's prompt) is
    the task's own: it is recorded in ``requests`` too and answered from
    the script.  Any other is a side call of the daemon (a commit
    message) and is answered with a bare ``finish``.
    """

    def __init__(
        self,
        calls: list[tuple[str, dict[str, Any]]],
        summary: str = "done",
        marker: str = "",
        usage: tuple[int, int] = (10, 5),
    ) -> None:
        """Script one run.

        Args:
            calls: The ``(tool name, arguments)`` calls to make, one per request.
            summary: The summary of the ``finish`` call that follows them.
            marker: Text only the task's own requests carry; empty: every request is its own.
            usage: The prompt and completion tokens every scripted reply reports.
        """
        self.calls = calls
        self.summary = summary
        self.marker = marker
        self.usage = usage
        self.received: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        """Answer one model request (see the class docstring)."""
        self.received.append(request)
        if self.marker not in request_text(request):
            return finish_response()
        self.requests.append(request)
        step = len(self.requests) - 1
        if step < len(self.calls):
            reply = tool_call_response(*self.calls[step])
        else:
            reply = finish_response(self.summary)
        prompt_tokens, completion_tokens = self.usage
        reply["usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        return reply

    def tool_results(self) -> list[str]:
        """Return the tool results the agent sent back to the model, in call order.

        The agent appends its step status line (``Steps: ...``) to every
        tool result; only the tool's own text before it is returned.
        """
        return [
            str(message.get("content")).partition("\n\nSteps: ")[0]
            for message in self.requests[-1]["messages"]
            if message.get("role") == "tool"
        ]

    def expected_metrics(self) -> tuple[int, int, float]:
        """Return the tokens, steps and cost the scripted replies add up to."""
        steps = len(self.requests)
        return (
            steps * sum(self.usage),
            steps,
            steps * calculate_cost(STANDIN_MODEL, *self.usage),
        )


def _finish(request: dict[str, Any]) -> dict[str, Any]:
    """Answer every model request of a run with a ``finish`` call."""
    return finish_response()


def _noted_tools(held: list[dict[str, Any]], frame_locals: dict[str, Any]) -> bool:
    """Note the tools an agent runs a call with and let it go on: a *matching* of ``Pause``.

    Bound with ``partial`` to the entry of :meth:`KISSAgent._tools_for_call`,
    which hands the executor the agent's ``function_map`` for the one
    call: *held* gets a copy of the map as it is then, because the map
    is the next run's once this one has ended.
    """
    held.append(dict(frame_locals["self"].function_map))
    return False


def _noted_run(runs: list[dict[str, Any]], frame_locals: dict[str, Any]) -> bool:
    """Note what a real agent run is entered with and let it go on: a *matching* of ``Pause``.

    Bound with ``partial`` to the entry of :meth:`RelentlessAgent.run`,
    the run every daemon task comes down to: *runs* gets its arguments
    and what the daemon set on the agent before it, read here because
    ``SorcarAgent.run`` clears some of it (the memory tools) on its way
    out.
    """
    agent = frame_locals["self"]
    runs.append(
        frame_locals
        | {
            "web_tools": agent._use_web_tools,
            "is_parallel": agent._is_parallel,
            "use_memory": agent._use_memory_override,
            "memory_tools": agent._memory_tools,
            "base_system_prompt": agent._base_system_prompt,
        }
    )
    return False


def _task_chat_id(task_id: str) -> str:
    """Return the persisted chat_id of *task_id* via ``_load_history``."""
    for row in _persistence._load_history():
        if row["id"] == task_id:
            return str(row["chat_id"] or "")
    return ""


class SorcarRunApiTest(LocalDaemonTestCase):
    """Drive ``kiss.server.sorcar.run`` against a real daemon over its local endpoint."""

    home_prefix = "sorcar_run_api_"

    def setUp(self) -> None:
        # Every task runs the real agent on the daemon's default model: the
        # stand-in model on a loopback endpoint, so no credentials are
        # needed.  Created before ``super().setUp()`` so it outlives the
        # task threads joined at cleanup.
        self.respond = _finish  # a test scripts its model here
        self.model = StandInModelServer(self._respond)
        self.addCleanup(self.model.stop)
        super().setUp()
        self.home.write_config(
            last_model=STANDIN_MODEL, custom_endpoint=self.model.url, custom_api_key="kiss-test"
        )
        self.start_daemon()

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        """Answer one stand-in model request with the test's current ``respond``."""
        return self.respond(request)

    def test_real_run_calls_a_sea_tool_through_the_model(self) -> None:
        """With no stub, the real agent offers the SEA's tool to the model and runs it.

        The stand-in model calls ``magic_number`` as soon as a request
        lists it, then finishes with the value the tool returned, so the
        run's summary proves ``perform_task`` applied the SEA's ``tools``
        hook and executed the tool; its tokens are the stand-in's usage.
        """
        sea_path = self._write_agent_script(
            "real_tools.py",
            '''
            from kiss.agents.seas.base.base_sea import BaseSea


            def magic_number() -> str:
                """Return the magic number."""
                return "4242"


            class Sea(BaseSea):
                def tools(self, tools):
                    """Add the magic number tool."""
                    return tools + [magic_number]
            ''',
        )
        agent_requests: list[dict[str, Any]] = []

        def respond(request: dict[str, Any]) -> dict[str, Any]:
            if "magic_number" not in tool_names(request):
                return finish_response()  # a side call (classifier, commit message)
            agent_requests.append(request)
            if "4242" in request_text(request):
                return finish_response("magic is 4242")
            return tool_call_response("magic_number", {})

        self.respond = respond
        result = sorcar.run(
            "what is the magic number?",
            work_dir=self.repo,
            sea_path=sea_path,
            endpoint_file=self.endpoint_file,
            timeout=120,
        )
        assert result.success is True, result
        assert "magic is 4242" in result.text
        assert len(agent_requests) == 2
        assert result.tokens >= 15 * len(agent_requests)

    def test_success_returns_summary_cost_tokens_steps(self) -> None:
        """A successful task returns the model's summary and the usage its replies reported.

        The real agent runs on the scripted stand-in model, whose every
        reply reports 1200 prompt and 34 completion tokens: the tokens,
        steps and cost of the result are the ones those replies add up to.
        """
        model = _ScriptedModel([], summary="<p>API test done</p>", usage=(1200, 34))
        self.respond = model
        result = sorcar.run(
            "say hi",
            work_dir=self.repo,
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert result.success is True
        assert result.text == "<p>API test done</p>"
        tokens, steps, cost = model.expected_metrics()
        assert (tokens, steps) == (1234, 1) and cost > 0
        assert (result.tokens, result.steps) == (tokens, steps), result
        assert abs(result.cost - cost) < 1e-9, result
        assert result.task_id
        assert result.chat_id
        assert _task_chat_id(result.task_id) == result.chat_id

        # The ``<task>`` blocks of a prompt run one after the other, each
        # with its own counters and row: the run spent what every block
        # did, not what the last one did.
        both = sorcar.run(
            "<task>say hi</task><task>say bye</task>",
            work_dir=self.repo,
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert (both.success, both.text) == (True, "<p>API test done</p>")
        assert len(model.requests) == 3
        assert (both.tokens, both.steps) == (2 * tokens, 2 * steps), both
        assert abs(both.cost - 2 * cost) < 1e-9, both
        assert both.task_id not in ("", result.task_id)

    def test_failure_returns_not_success_with_metrics(self) -> None:
        """A failing agent yields ``success=False`` plus its usage.

        The scripted model ends the real agent's run with a failed
        ``finish``: the terminal ``result`` event carries the failure
        and the usage counters of the model's reply.
        """
        model = _ScriptedModel(
            [("finish", {"success": "false", "summary_in_html": "<p>boom</p>"})], usage=(50, 5)
        )
        self.respond = model
        result = sorcar.run(
            "explode please",
            work_dir=self.repo,
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert result.success is False
        assert result.text == "<p>boom</p>"
        tokens, steps, cost = model.expected_metrics()
        assert (tokens, steps) == (55, 1) and cost > 0
        assert (result.tokens, result.steps) == (tokens, steps), result
        assert abs(result.cost - cost) < 1e-9, result
        assert result.task_id
        assert result.chat_id
        assert _task_chat_id(result.task_id) == result.chat_id

    def test_chat_id_continues_existing_chat(self) -> None:
        """Passing ``chat_id`` runs the task on that chat with context.

        The second run must (a) report the SAME ``chat_id`` it was
        given, (b) persist its task row under that chat, and (c) send
        the model a prompt built from the first task's recorded
        task/result pair — proving the daemon truly continued the chat
        rather than minting a fresh session.
        """
        model = _ScriptedModel([], summary="first answer marker")
        self.respond = model
        first = sorcar.run(
            "remember the magic word xyzzy",
            work_dir=self.repo,
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert first.success is True
        assert first.chat_id
        second = sorcar.run(
            "what was the magic word?",
            work_dir=self.repo,
            chat_id=first.chat_id,
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert second.success is True
        assert second.chat_id == first.chat_id
        assert second.task_id and second.task_id != first.task_id
        assert _task_chat_id(second.task_id) == first.chat_id
        first_prompt, second_prompt = (request_text(request) for request in model.received)
        assert "first answer marker" not in first_prompt  # nothing but the first run says it
        assert "remember the magic word xyzzy" in second_prompt
        assert "first answer marker" in second_prompt

    def _raw_daemon_run(
        self,
        sea_path: Any,
        extra_cmd: dict[str, Any] | None = None,
        events_out: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        """Drive one raw ``run`` command over the local endpoint and wait for the end.

        Bypasses :func:`kiss.server.sorcar.run` so malformed
        ``seaPath`` payloads (or other malformed command fields via
        *extra_cmd*) can be sent exactly as an arbitrary/buggy client
        would.

        Args:
            sea_path: Raw value for the ``run`` command's
                ``seaPath`` field.
            extra_cmd: Additional raw fields merged into the ``run``
                command.
            events_out: Optional list that receives every event the
                daemon broadcast for this run's tab, in order.

        Returns:
            The task's last ``result`` event, or ``None`` when the
            task produced none.
        """
        return self.raw_run({"seaPath": sea_path, **(extra_cmd or {})}, events_out)

    def _write_agent_script(self, name: str, content: str) -> str:
        """Write a SEA under the test tmpdir and return its path.

        Args:
            name: File name (e.g. ``"my_agent.py"``).
            content: Python source for the file.

        Returns:
            The absolute path of the written file.
        """
        path = Path(self.tmpdir) / name
        path.write_text(textwrap.dedent(content))
        return str(path)

    def test_agent_script_tools_become_agent_tools(self) -> None:
        """The tools returned by the SEA's ``tools()`` become agent tools.

        The daemon must import the client-supplied SEA itself
        (no serialization by the client) and the real agent must offer
        every function its ``tools()`` adds to the model AS-IS, after
        the built-in tools and in the SEA's order: the docstring and the
        exact signature (defaults, keyword-only parameters) make the
        schema the model gets, the model's calls run the functions with
        the arguments it sent, in the daemon's task thread, and their
        return values come back as the tool results.

        AS-IS is read off the tools the real agent runs its calls with
        (its ``function_map``, copied where ``_tools_for_call`` hands it
        to the executor, nothing replaced): each is the very function
        the SEA's module defines, with its docstring, its keyword-only
        marker and its return annotation.  ``magic_number`` notes its
        own calls and the value it returns: the executor called it
        once, with the ``int`` the model sent, and the callable the
        agent held gives its native value back (an ``int`` stays an
        ``int``; the string round trip is the executor's alone).
        """
        tools_path = self._write_agent_script(
            "my_tools.py",
            '''
            """Example tools module."""

            import threading
            from kiss.agents.seas.base.base_sea import BaseSea


            def get_temperature(city: str, unit: str = "C", *, note: str = "") -> str:
                """Return the current temperature of a city.

                Args:
                    city: Name of the city to look up.
                    unit: Temperature unit to report.
                    note: Optional note echoed back.
                """
                return f"21{unit} in {city}{note}"


            invocations = []


            def magic_number(seed: int, factor: int = 2) -> int:
                """Multiply a seed.

                Args:
                    seed: The seed.
                    factor: The factor.
                """
                result = seed * factor
                invocations.append((seed, factor, result))
                return result


            def which_thread() -> str:
                """Report the executing thread's name."""
                return threading.current_thread().name


            class Sea(BaseSea):
                def tools(self, tools):
                    """Return the tools the agent may call."""
                    return tools + [get_temperature, magic_number, which_thread]


            ''',
        )
        sea_tools = ["get_temperature", "magic_number", "which_thread"]
        model = _ScriptedModel(
            [
                ("get_temperature", {"city": "Paris"}),
                ("get_temperature", {"city": "Berlin", "unit": "F", "note": "!"}),
                ("magic_number", {"seed": 20}),
                ("which_thread", {}),
            ],
            summary="<p>tools ok</p>",
            marker="use my tools",
        )
        self.respond = model
        held: list[dict[str, Any]] = []
        with Pause(KISSAgent._tools_for_call.__code__, partial(_noted_tools, held)):
            result = sorcar.run(
                "use my tools",
                work_dir=self.repo,
                sea_path=tools_path,
                endpoint_file=self.endpoint_file,
                timeout=60,
            )
        assert result.success is True
        assert result.text == "<p>tools ok</p>"
        # One copy per call the model made, the ``finish`` included, all of the same tools.
        registered = held[0]
        assert len(held) == 5 and all(tools == registered for tools in held), held
        for name in sea_tools:
            # The registered object is the SEA module's own function, not a wrapper.
            assert registered[name].__globals__[name] is registered[name], name
        assert registered["get_temperature"].__code__.co_filename == tools_path
        assert inspect.getdoc(registered["get_temperature"]) == (
            "Return the current temperature of a city.\n"
            "\n"
            "Args:\n"
            "    city: Name of the city to look up.\n"
            "    unit: Temperature unit to report.\n"
            "    note: Optional note echoed back."
        )
        assert str(inspect.signature(registered["get_temperature"])) == (
            "(city: str, unit: str = 'C', *, note: str = '') -> str"
        )
        invocations = registered["magic_number"].__globals__["invocations"]
        (invocation,) = invocations
        assert invocation == (20, 2, 40) and [type(value) for value in invocation] == [int] * 3
        # The callable the agent held returns the native value, the one it notes.
        native = registered["magic_number"](21)
        assert (type(native), native) == (int, 42) and invocations[-1] == (21, 2, 42)
        assert invocations[-1][2] is native
        offered = tool_names(model.requests[0])
        assert "Bash" in offered and "finish" in offered, offered
        assert [name for name in offered if name not in ("Bash", "finish")][-3:] == sea_tools
        (schema,) = [
            tool["function"]
            for tool in model.requests[0]["tools"]
            if tool["function"]["name"] == "get_temperature"
        ]
        assert schema["description"] == "Return the current temperature of a city."
        assert schema["parameters"] == {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "Name of the city to look up."},
                "unit": {"type": "string", "description": "Temperature unit to report."},
                "note": {"type": "string", "description": "Optional note echoed back."},
            },
            "required": ["city"],
        }
        paris, berlin, magic, thread = model.tool_results()
        assert paris == "21C in Paris"
        assert berlin == "21F in Berlin!"
        assert magic == "40"
        assert thread != threading.current_thread().name
        tokens, steps, _cost = model.expected_metrics()
        assert (tokens, steps) == (75, 5)
        assert (result.tokens, result.steps) == (tokens, steps), result

    def test_add_to_tools_selects_exactly_the_returned_functions(self) -> None:
        """The SEA's ``tools()`` alone decides which functions become tools.

        The daemon must not scan the module: functions the file
        defines but ``tools()`` does not return (helpers, private
        functions) never become tools, and the returned list's order
        is preserved.  With ``tool_profile: "none"`` the returned list
        is the whole tool set: the basic toolset is switched off.
        """
        tools_path = self._write_agent_script(
            "selected_tools.py",
            '''
            """Selection tools module."""

            from kiss.agents.seas.base.base_sea import BaseSea


            def good(x: str = "a") -> str:
                """Echo.

                Args:
                    x: Value to echo.
                """
                return x


            def also_good(y: int) -> int:
                """Identity.

                Args:
                    y: Value to return.
                """
                return y


            def helper_not_a_tool(x: str) -> str:
                """Defined at top level but NOT returned by tools()."""
                return x


            class Sea(BaseSea):
                def settings(self, settings):
                    """Switch the basic toolset off."""
                    return settings | {"tool_profile": "none"}

                def tools(self, tools):
                    """Return only the selected tools, in this order."""
                    return tools + [also_good, good]


            ''',
        )
        model = _ScriptedModel([("also_good", {"y": 7}), ("good", {})])
        self.respond = model
        result = sorcar.run(
            "use the selected tools",
            work_dir=self.repo,
            sea_path=tools_path,
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert result.success is True
        # No basic tool (Bash, Read, ...) and no unreturned function is offered.
        assert [tool_names(request) for request in model.requests] == [
            ["finish", "also_good", "good"]
        ] * 3
        assert model.tool_results() == ["7", "a"]

    def test_agent_script_relative_path_resolved_by_client(self) -> None:
        """A relative path is resolved by the CLIENT before sending.

        The daemon may run with a different working directory than the
        caller, so the client must resolve the path against ITS cwd.
        """
        self._write_agent_script(
            "rel_tools.py",
            '''
            """Relative-path tools module."""

            from kiss.agents.seas.base.base_sea import BaseSea


            def greet(name: str) -> str:
                """Greet.

                Args:
                    name: Who to greet.
                """
                return f"hi {name}"


            class Sea(BaseSea):
                def tools(self, tools):
                    """Return the tools the agent may call."""
                    return tools + [greet]


            ''',
        )
        model = _ScriptedModel([("greet", {"name": "bob"})], marker="greet bob")
        self.respond = model
        # Only the client runs in the SEA's directory: the daemon, on this
        # process's thread, keeps a cwd where the relative name is missing.
        assert not Path("rel_tools.py").exists()
        client = subprocess.run(
            [sys.executable, "-c", _RELATIVE_SEA_CLIENT, self.repo, self.endpoint_file],
            cwd=self.tmpdir,
            env=source_pinned_env(),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert client.stdout.strip() == "True", client
        assert model.tool_results() == ["hi bob"]

    def _run_with_agent_script(self, tools_path: str, tool: str) -> str:
        """Run one successful task whose model calls the SEA's *tool*; return the tool's result.

        Args:
            tools_path: Path of the SEA to pass to :func:`kiss.server.sorcar.run`.
            tool: Name of the argument-less SEA tool the scripted model calls.

        Returns:
            The tool result the real agent sent back to the model.
        """
        model = _ScriptedModel([(tool, {})], marker="use the SEA's tools")
        self.respond = model
        result = sorcar.run(
            "use the SEA's tools",
            work_dir=self.repo,
            sea_path=tools_path,
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert result.success is True
        (text,) = model.tool_results()
        return text

    def test_edited_agent_script_reloads_fresh_code(self) -> None:
        """A run always sees the SEA's CURRENT code.

        Regression: loading through ``importlib``'s ``SourceFileLoader``
        cached bytecode in ``__pycache__`` keyed on (mtime, size) — two
        same-length edits within one mtime granule made the second run
        silently execute the FIRST version's code.  The daemon must
        compile the source directly, and must not litter the caller's
        directory with ``__pycache__``.
        """
        source = '''
            from kiss.agents.seas.base.base_sea import BaseSea

            def version() -> str:
                """Report the SEA version."""
                return "VERSION"


            class Sea(BaseSea):
                def tools(self, tools):
                    """Return the tools the agent may call."""
                    return tools + [version]
            '''
        tools_path = self._write_agent_script("editable_tools.py", source.replace("VERSION", "ONE"))
        assert self._run_with_agent_script(tools_path, "version") == "ONE"
        first = os.stat(tools_path)
        self._write_agent_script("editable_tools.py", source.replace("VERSION", "TWO"))
        # The edit lands in the same (mtime, size) a bytecode cache keys on.
        os.utime(tools_path, ns=(first.st_atime_ns, first.st_mtime_ns))
        second = os.stat(tools_path)
        assert (second.st_mtime_ns, second.st_size) == (first.st_mtime_ns, first.st_size)
        assert self._run_with_agent_script(tools_path, "version") == "TWO"
        assert not (Path(self.tmpdir) / "__pycache__").exists()

    def test_misbehaving_tool_getter_fails_task(self) -> None:
        """A SEA with a bad ``tools()`` fails the task loudly.

        The contract requires ``tools()``, when defined, to return a
        list of callables, and ``settings()['tool_profile']`` to be a
        string.  A file that defines no SEA class or names a
        wrong-typed tool profile is rejected when the daemon loads it:
        the task stops with an ``SeaError`` diagnostic and the
        agent never runs.  A ``tools()`` that raises, returns a
        non-list (e.g. a file path) or non-callable entries is caught
        when the real run builds its toolset (the hook the daemon hands
        the run raises the diagnostic), so the run fails before the
        model is sent a single request, of whatever kind.
        """
        no_sea_class = self._write_agent_script(
            "not_callable_add_to_tools.py",
            "add_to_tools = 42\n",
        )
        raising_getter = self._write_agent_script(
            "raising_add_to_tools.py",
            '''
            from kiss.agents.seas.base.base_sea import BaseSea

            class Sea(BaseSea):
                def tools(self, tools):
                    """Raise instead of returning tools."""
                    raise RuntimeError("boom in add_to_tools")


            ''',
        )
        bad_return = self._write_agent_script(
            "bad_return_tools.py",
            '''
            from kiss.agents.seas.base.base_sea import BaseSea

            class Sea(BaseSea):
                def tools(self, tools):
                    """Return a path instead of a list."""
                    return "/some/tools_file.py"


            ''',
        )
        non_callable_entry = self._write_agent_script(
            "non_callable_entry_add_to_tools.py",
            '''
            from kiss.agents.seas.base.base_sea import BaseSea

            class Sea(BaseSea):
                def tools(self, tools):
                    """Return a list with a non-callable entry."""
                    return tools + [42]


            ''',
        )
        bad_profile = self._write_agent_script(
            "bad_tool_profile.py",
            '''
            from kiss.agents.seas.base.base_sea import BaseSea

            class Sea(BaseSea):
                def settings(self, settings):
                    """Name a tool profile of the wrong type."""
                    return settings | {"tool_profile": 7}

                def tools(self, tools):
                    """Additions to the basic toolset."""
                    return tools + []


            ''',
        )
        model = _ScriptedModel([])
        self.respond = model
        for sea_path, diagnostic in (
            (no_sea_class, "must define exactly one subclass of BaseSea"),
            (bad_profile, "settings()['tool_profile'] must be str, got int"),
        ):
            result_event = self._raw_daemon_run(sea_path)
            assert result_event is not None, f"no result for {sea_path!r}"
            assert result_event["success"] is False, f"for {sea_path!r}"
            assert "SeaError" in result_event["text"], f"for {sea_path!r}"
            assert diagnostic in result_event["text"], f"for {sea_path!r}"
        assert model.received == [], "the agent must not run with a broken SEA"
        for sea_path, diagnostics in (
            (raising_getter, ("tools() of SEA", "raised: RuntimeError: boom in add_to_tools")),
            (bad_return, ("must return a list of tool callables (not a file path), got str",)),
            (non_callable_entry, ("must return a list of tool callables",)),
        ):
            events: list[dict[str, Any]] = []
            self._raw_daemon_run(sea_path, events_out=events)
            assert model.received == [], f"the hook must raise for {sea_path!r}"
            # The run ends as a failed task (a ``task_error`` event
            # carrying the diagnostic) whose persisted result carries
            # the diagnostic too.
            (end_event,) = [e for e in events if e.get("type") == "task_error"]
            (task_id,) = {e["taskId"] for e in events if e.get("type") == "task_settings"}
            (row,) = [r for r in _persistence._load_history() if r["id"] == task_id]
            assert "Task failed" in str(row["result"]), f"for {sea_path!r}: {row!r}"
            for diagnostic in diagnostics:
                assert diagnostic in end_event["text"], f"for {sea_path!r}: {end_event!r}"
                assert diagnostic in str(row["result"]), f"for {sea_path!r}: {row!r}"

    def test_sys_exit_in_agent_script_fails_task_with_diagnostic(self) -> None:
        """A SEA calling ``sys.exit()`` fails the task loudly.

        ``SystemExit`` is not an ``Exception`` subclass; the loader
        must convert it into ``SeaError`` (letting it escape
        unwrapped would kill the task thread) so the task stops with a
        diagnostic result instead of silently running without the
        requested tools — and without ever invoking the agent.
        """
        tools_path = self._write_agent_script(
            "exiting_tools.py",
            '''
            import sys

            sys.exit(7)


            def never_loaded() -> str:
                """Unreachable."""
                return ""
            ''',
        )
        model = _ScriptedModel([])
        self.respond = model
        runs: list[dict[str, Any]] = []
        with Pause(RelentlessAgent.run.__code__, partial(logged, runs)):
            result = sorcar.run(
                "use the broken SEA",
                work_dir=self.repo,
                sea_path=tools_path,
                endpoint_file=self.endpoint_file,
                timeout=60,
            )
        assert result.success is False
        assert "SeaError" in result.text
        assert "SystemExit" in result.text
        # The diagnostic quotes the resolved path with repr() (doubled
        # backslashes on Windows, /private/var on macOS).
        assert repr(str(Path(tools_path).resolve())) in result.text
        assert runs == [] and model.received == [], "the agent must not run with a broken SEA"

    def test_broken_agent_script_stops_task_with_diagnostic(self) -> None:
        """A broken ``seaPath`` fails the task with a diagnostic error.

        A hand-crafted client can send anything: a non-string value, a
        missing path, a directory, a non-``.py`` file, a module that
        raises at import time, or one with a syntax error.  The daemon
        must stop the task with a failed result whose text carries the
        loader's diagnostic — never invoke the agent — and stay alive
        for later tasks.  An absent SEA (``None``) still runs
        the task normally with no extra tools: the model is offered
        the tools of a run that names no SEA.
        """
        raising = self._write_agent_script(
            "raising_tools.py",
            'raise RuntimeError("boom at import")\n',
        )
        broken = self._write_agent_script("broken_tools.py", "def broken(:\n")
        not_py = str(Path(self.tmpdir) / "tools.txt")
        Path(not_py).write_text("not python\n")
        model = _ScriptedModel([])
        self.respond = model
        runs: list[dict[str, Any]] = []
        with Pause(RelentlessAgent.run.__code__, partial(logged, runs)):
            for sea_path, diagnostic in (
                (42, "path string"),
                (str(Path(self.tmpdir) / "nowhere.py"), "not an existing"),
                (self.tmpdir, "not an existing"),
                (not_py, "not an existing"),
                (raising, "RuntimeError: boom at import"),
                (broken, "SyntaxError"),
            ):
                result_event = self._raw_daemon_run(sea_path)
                assert result_event is not None, f"no result for {sea_path!r}"
                assert result_event["success"] is False, f"for {sea_path!r}"
                assert "SeaError" in result_event["text"], f"for {sea_path!r}"
                assert diagnostic in result_event["text"], f"for {sea_path!r}"
            assert runs == [] and model.received == []
            result_event = self._raw_daemon_run(None)
        assert result_event is not None
        assert result_event["success"] is True
        assert [run["tools"] or [] for run in runs] == [[]]
        result = sorcar.run(
            "still alive?",
            work_dir=self.repo,
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert result.success is True
        absent, plain = (tool_names(request) for request in model.received)
        assert absent == plain and "finish" in plain

    def test_per_task_overrides_forwarded(self) -> None:
        """``max_budget`` / ``model_config`` / ``use_web_tools`` /
        ``use_memory`` / ``compaction`` / ``is_parallel`` reach the
        daemon-built agent.

        The real run shows them: its one request goes to the endpoint
        ``model_config`` names instead of the daemon's default one, and
        offers no web tool, no memory tool and no ``run_parallel``.  The
        budget, the compaction switch and the memory decision (no
        ``MemoryTools`` built for an explicit False) are read where the
        real agent run is entered.
        """
        default = _ScriptedModel([])
        self.respond = default
        named = _ScriptedModel([], summary="<p>from the named endpoint</p>")
        endpoint = StandInModelServer(named)
        self.addCleanup(endpoint.stop)
        runs: list[dict[str, Any]] = []
        with Pause(RelentlessAgent.run.__code__, partial(_noted_run, runs)):
            result = sorcar.run(
                "apply overrides",
                work_dir=self.repo,
                endpoint_file=self.endpoint_file,
                timeout=60,
                max_budget=2.5,
                model_config={"base_url": endpoint.url},
                use_web_tools=False,
                use_memory=False,
                compaction=False,
                is_parallel=False,
            )
            # The other value of the switch, in a run of its own on the default endpoint.
            parallel = sorcar.run(
                "apply the parallel override",
                work_dir=self.repo,
                endpoint_file=self.endpoint_file,
                timeout=60,
                is_parallel=True,
            )
        assert (result.success, result.text) == (True, "<p>from the named endpoint</p>")
        assert parallel.success is True
        run, parallel_run = runs
        assert parallel_run["is_parallel"] is True
        assert run["max_budget"] == 2.5
        assert run["model_config"] == {"base_url": endpoint.url}
        assert run["web_tools"] is False
        assert run["is_parallel"] is False
        assert run["use_memory"] is False
        assert run["memory_tools"] is None
        assert run["compaction"] is False
        (request,) = named.received
        offered = set(tool_names(request))
        assert "Bash" in offered
        assert not offered & {"go_to_url", "memory_search", "run_parallel"}, offered
        # The first run went to the named endpoint alone: the default one got the second.
        (request,) = default.received
        assert "apply the parallel override" in request_text(request)
        assert "run_parallel" in tool_names(request)

    def test_malformed_override_fields_ignored(self) -> None:
        """Malformed override fields fall back to the daemon config.

        The daemon treats the ``run`` command as untrusted input: a
        boolean ``maxBudget``, a non-dict ``modelConfig``, a
        non-boolean ``useWebTools``, and a non-boolean ``useMemory`` are
        ignored rather than applied or crashing the task thread: the
        real run succeeds on the daemon's default endpoint, with the web
        tools of the config default.
        """
        model = _ScriptedModel([])
        self.respond = model
        runs: list[dict[str, Any]] = []
        with Pause(RelentlessAgent.run.__code__, partial(_noted_run, runs)):
            result_event = self._raw_daemon_run(
                "",
                extra_cmd={
                    "maxBudget": True,
                    "modelConfig": "junk",
                    "useWebTools": "yes",
                    "useMemory": "yes",
                    "compaction": "no",
                },
            )
        assert result_event is not None and result_event["success"] is True, result_event
        (run,) = runs
        assert isinstance(run["max_budget"], float)
        assert run["max_budget"] > 0, "config default budget must apply"
        assert run["model_config"] is None or isinstance(
            run["model_config"], dict,
        ), "malformed modelConfig must not reach the agent"
        assert run["web_tools"] is True, "config default web tools apply"
        assert run["use_memory"] is None, (
            "a malformed useMemory means no per-run override — the agent "
            "falls back to the persisted setting"
        )
        assert run["compaction"] is True, (
            "only an explicit false turns compaction off: a malformed value "
            "leaves the run on its default"
        )
        (request,) = model.received
        assert "go_to_url" in tool_names(request)

    def test_classify_tasks_override_forwarded(self) -> None:
        """The per-run ``classify_tasks`` toggle reaches the classifier.

        ``kiss.server.sorcar.run(auto_classify=...)`` rides the wire
        as ``classifyTasks`` and the task runner must hand it to
        ``classify_task_for_run(enabled=...)`` — the run-side gate of
        the settings panel's "Classify tasks before running" option.
        Absent and malformed values mean "no override" (``None``), the
        same untrusted-input contract as ``useWebTools``.  The suite-wide
        ``KISS_DISABLE_TASK_CLASSIFIER=1`` kill switch keeps the real
        ``classify_task_for_run`` (its calls are logged at their entry)
        from ever calling a model here: the model hears one request a
        task, the agent's own.
        """
        model = _ScriptedModel([])
        self.respond = model
        classified: list[dict[str, Any]] = []
        with Pause(SorcarAgent.classify_task_for_run.__code__, partial(logged, classified)):
            for override in (False, True):
                result = sorcar.run(
                    "task with a classification override",
                    work_dir=self.repo,
                    auto_classify=override,
                    endpoint_file=self.endpoint_file,
                    timeout=60,
                )
                assert result.success is True
            # No parameter passed: the wire carries null → no override.
            result = sorcar.run(
                "task without a classification override",
                work_dir=self.repo,
                endpoint_file=self.endpoint_file,
                timeout=60,
            )
            assert result.success is True
            # A malformed (non-boolean) classifyTasks is ignored.
            self._raw_daemon_run("", extra_cmd={"classifyTasks": "yes"})
        assert [call["enabled"] for call in classified] == [False, True, None, None], (
            "classify_tasks was not forwarded verbatim on the "
            "run → classify_task_for_run path"
        )
        assert len(model.received) == 4

    def test_persisted_use_web_tools_setting_applies(self) -> None:
        """The settings panel's "Use web tools" checkbox binds the run.

        The checkbox persists as config key ``use_web_browser``: a run
        WITHOUT a per-run ``use_web_tools`` override must fall back to
        the persisted ``False``, and an explicit ``use_web_tools=True``
        on the same daemon must beat the persisted setting.
        """
        user_config.save_config({"use_web_browser": False})
        model = _ScriptedModel([])
        self.respond = model
        result = sorcar.run(
            "run under the persisted web-tools setting",
            work_dir=self.repo,
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert result.success is True
        (request,) = model.received
        assert "Bash" in tool_names(request) and "go_to_url" not in tool_names(request), (
            "the persisted use_web_browser=False setting never reached "
            "the agent"
        )

        result = sorcar.run(
            "run with an explicit per-run override",
            work_dir=self.repo,
            use_web_tools=True,
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert result.success is True
        (_, request) = model.received
        assert "go_to_url" in tool_names(request), (
            "the per-run use_web_tools=True override must beat the "
            "persisted setting"
        )

    def test_use_memory_true_beats_persisted_off(self) -> None:
        """An explicit ``use_memory=True`` beats the persisted ``False``.

        With the settings panel's "Use persistent memory" checkbox off
        (config key ``use_memory``), a run WITHOUT an override must stay
        memory-free, and an explicit ``use_memory=True`` on the same
        daemon must build the memory tools anyway (the run hits none of
        the hard gates: basic tools on, no Docker, an API model, no
        caller ``system_instruction``).
        """
        user_config.save_config({"use_memory": False})
        model = _ScriptedModel([])
        self.respond = model
        runs: list[dict[str, Any]] = []
        with Pause(RelentlessAgent.run.__code__, partial(_noted_run, runs)):
            result = sorcar.run(
                "run under the persisted memory-off setting",
                work_dir=self.repo,
                endpoint_file=self.endpoint_file,
                timeout=60,
            )
            assert result.success is True
            result = sorcar.run(
                "run with an explicit per-run memory override",
                work_dir=self.repo,
                use_memory=True,
                endpoint_file=self.endpoint_file,
                timeout=60,
            )
            assert result.success is True
        persisted, overridden = runs
        persisted_tools, overridden_tools = (tool_names(request) for request in model.received)
        assert persisted["use_memory"] is None
        assert persisted["memory_tools"] is None and "memory_search" not in persisted_tools, (
            "the persisted use_memory=False setting never reached the "
            "agent"
        )
        assert "Bash" in persisted_tools
        assert overridden["use_memory"] is True
        assert overridden["memory_tools"] is not None and "memory_search" in overridden_tools, (
            "the per-run use_memory=True override must beat the "
            "persisted setting and build the memory tools"
        )

    def test_custom_system_prompt_replaces_default(self) -> None:
        """A non-empty ``system_prompt`` replaces the SYSTEM.md prompt.

        The custom prompt must become the BASE of the system
        instructions the model gets from the real run (the default
        ``SYSTEM_PROMPT`` must not appear anywhere in them), and it must
        be stored on the agent so the ``run_parallel`` fan-out forwards
        it to sub-agents.
        """
        custom = (
            "You are a terse haiku-only assistant.\n"
            "Answer every request with a single haiku."
        )
        model = _ScriptedModel([])
        self.respond = model
        runs: list[dict[str, Any]] = []
        with Pause(RelentlessAgent.run.__code__, partial(_noted_run, runs)):
            result = sorcar.run(
                "say hi",
                work_dir=self.repo,
                endpoint_file=self.endpoint_file,
                timeout=60,
                system_prompt=custom,
            )
        assert result.success is True
        (run,) = runs
        (request,) = model.received
        composed = system_text(request)
        # The run's own instructions, with the agent's closing rules after them.
        assert composed.startswith(run["system_prompt"])
        assert composed.startswith(custom), (
            "custom system prompt must be the base of the composed "
            "system instructions"
        )
        assert SYSTEM_PROMPT not in composed, (
            "the default SYSTEM.md prompt must be replaced, not kept"
        )
        assert run["base_system_prompt"] == custom, (
            "the override must be stored on the agent for sub-agent "
            "fan-out"
        )

    def test_empty_system_prompt_runs_as_usual(self) -> None:
        """An empty ``system_prompt`` keeps the default SYSTEM.md prompt."""
        model = _ScriptedModel([])
        self.respond = model
        runs: list[dict[str, Any]] = []
        with Pause(RelentlessAgent.run.__code__, partial(_noted_run, runs)):
            result = sorcar.run(
                "say hi",
                work_dir=self.repo,
                endpoint_file=self.endpoint_file,
                timeout=60,
            )
        assert result.success is True
        (run,) = runs
        (request,) = model.received
        assert system_text(request).startswith(SYSTEM_PROMPT)
        assert run["base_system_prompt"] == ""

    def test_malformed_or_blank_system_prompt_uses_default(self) -> None:
        """Non-string or whitespace-only ``systemPrompt`` wire fields
        fall back to the default system prompt instead of crashing."""
        for bad in (42, ["x"], {"a": 1}, None, "   \n\t"):
            model = _ScriptedModel([])
            self.respond = model
            result_event = self._raw_daemon_run(None, extra_cmd={"systemPrompt": bad})
            assert result_event is not None and result_event["success"] is True, (
                f"task must still run for systemPrompt={bad!r}"
            )
            (request,) = model.received
            assert system_text(request).startswith(SYSTEM_PROMPT), (
                f"systemPrompt={bad!r} must fall back to the default"
            )

    def test_custom_system_prompt_shown_in_early_panel(self) -> None:
        """The early ``system_prompt`` UI event shows the override text."""
        custom = "Custom base prompt for the early panel."
        events: list[dict[str, Any]] = []
        self._raw_daemon_run(
            None,
            extra_cmd={"systemPrompt": custom},
            events_out=events,
        )
        early = [
            e for e in events
            if e.get("type") == "system_prompt" and e.get("early")
        ]
        assert early, "an early system_prompt event must be broadcast"
        assert early[0].get("text", "").startswith(custom), (
            "the early panel must show the caller-supplied system prompt"
        )

    def test_custom_system_prompt_reaches_subagents(self) -> None:
        """A parent's custom system prompt reaches its ``run_parallel`` children.

        A parent that ran with the override stores it as
        ``_base_system_prompt``; ``run_parallel`` is N daemon ``run_agent``
        dispatches that inherit it (``agent_dispatch``), so every child
        the daemon builds composes its system prompt on the override:
        the system message the model gets from each real child starts
        with it.  A parent without an override spawns default-prompt
        children.
        """
        from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent

        custom = "You are a security-review sub-agent. Be paranoid."
        model = _ScriptedModel([])
        self.respond = model

        def parent(name: str, base_system_prompt: str) -> ChatSorcarAgent:
            agent = ChatSorcarAgent(name)
            agent.model_name = STANDIN_MODEL
            agent.work_dir = self.repo
            agent._chat_id = ""
            agent._last_task_id = uuid.uuid4().hex
            agent._base_system_prompt = base_system_prompt
            agent._use_web_tools = False
            agent._is_parallel = True
            # Asks for sub-agents: children on its own model family are not refused.
            agent.task_description = "fan out to sub-agents"
            return agent

        def fan_out(agent: ChatSorcarAgent, tasks: str) -> list[str]:
            tool = next(t for t in agent._get_tools() if t.__name__ == "run_parallel")
            return [str(r) for r in yaml.safe_load(tool(tasks))]

        saved_endpoint = os.environ.get("KISS_SORCAR_LOCAL")
        os.environ["KISS_SORCAR_LOCAL"] = self.endpoint_file
        try:
            results = fan_out(
                parent("system-prompt-parent", custom), '["child task one", "child task two"]',
            )
            assert len(results) == 2
            first, second = (system_text(request) for request in model.received)
            for composed in (first, second):
                assert composed.startswith(custom)
                assert SYSTEM_PROMPT not in composed

            results = fan_out(parent("default-prompt-parent", ""), '["plain child task"]')
            assert len(results) == 1
            (_, _, plain) = (system_text(request) for request in model.received)
            assert plain.startswith(SYSTEM_PROMPT)
        finally:
            if saved_endpoint is None:
                os.environ.pop("KISS_SORCAR_LOCAL", None)
            else:
                os.environ["KISS_SORCAR_LOCAL"] = saved_endpoint

    def test_api_tab_state_disposed_after_run(self) -> None:
        """``run()`` explicitly closes its synthetic tab; no state leaks.

        A client disconnect no longer tears tabs down (tabs are global
        state shared by every client), so the API client itself sends
        the daemon a ``closeTab`` for its ``api-…`` tab on exit.
        Without it the ``server_owned`` ``AgentState`` and per-tab chat
        view of every ``run()`` call would accumulate in the daemon
        forever, one leaked entry per fresh ``api-{uuid}`` tab.
        """
        result = sorcar.run(
            "say hi",
            work_dir=self.repo,
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert result.success is True
        # The closeTab is dispatched asynchronously after run() returns.
        wait_value(self._no_api_tab_left, "the api tab's state and chat view to go", timeout=10)

    def _no_api_tab_left(self) -> bool:
        """Whether the daemon holds neither an ``AgentState`` nor a chat view of an ``api-`` tab."""
        states = [state for state in agent_state.snapshot() if state.tab_id.startswith("api-")]
        with self.server._agent_server._state_lock:
            views = [
                tab for tab in self.server._agent_server._tab_chat_views if tab.startswith("api-")
            ]
        return not states and not views

    def _answer_noting_api_tabs(
        self, noted: list[list[dict[str, Any]]], request: dict[str, Any]
    ) -> dict[str, Any]:
        """Answer a model request with ``finish``, noting the ``api-`` tabs open meanwhile.

        The run that sent *request* waits for the answer, so its ``api-``
        tab is still open (``run()`` closes it on exit).
        """
        noted.append(
            [
                dict(entry)
                for entry in self.server._agent_server.tab_registry.snapshot()
                if entry["tabId"].startswith("api-")
            ]
        )
        return finish_response()

    def _api_tab_during_run(self, **run_kwargs: Any) -> dict[str, Any]:
        """Run one successful task and return its ``api-`` tab entry.

        The tab registry is read while the real agent waits for its
        model's answer: the run's ``api-`` tab is open then.

        Args:
            run_kwargs: Keyword arguments for :func:`kiss.server.sorcar.run`.

        Returns:
            The one ``api-`` tab registry entry seen during the run.
        """
        noted: list[list[dict[str, Any]]] = []
        self.respond = partial(self._answer_noting_api_tabs, noted)
        result = sorcar.run(
            "say hi", endpoint_file=self.endpoint_file, timeout=60, **run_kwargs
        )
        assert result.success is True
        ((api_tab,),) = noted  # one request of the run, one api tab open during it
        return api_tab

    def test_scope_work_dir_pins_tab_visibility_scope(self) -> None:
        """``run(scope_work_dir=…)`` records the calling workspace on the tab.

        A ``run_agent`` sub-task executes in a channel/cron scratch
        directory (``work_dir``); ``run()`` forwards ``scope_work_dir``,
        the workspace it was issued from, as the tab's ``scopeWorkDir``
        registry field — distinct from the execution ``workDir``,
        informational (every client shows every tab) — and it is
        broadcast to every client in the ``tabs_state`` snapshot.
        """
        scratch = str(Path(self.tmpdir) / "channel_work")
        workspace = str(Path(self.tmpdir) / "caller_workspace")
        entry = self._api_tab_during_run(work_dir=scratch, scope_work_dir=workspace)
        # The execution dir stays the scratch dir; the caller's
        # workspace is recorded beside it.
        assert entry["workDir"] == scratch
        assert entry["scopeWorkDir"] == workspace

    def test_scope_survives_agent_script_work_dir_override(self) -> None:
        """A ``settings()['work_dir']`` override re-pins ``workDir``, not the scope.

        The SEA overrides the execution directory via
        ``settings()['work_dir']``, and ``_run_task`` re-pins the
        registry tab's ``workDir`` to the overridden value.  The tab's
        ``scopeWorkDir`` must survive that re-pin: it names the
        workspace a ``run_agent``-dispatched cron tab was issued from,
        and a script must not disturb the client-sent value.
        """
        override_dir = str(Path(self.tmpdir) / "script_work")
        agent_script = Path(self.tmpdir) / "scoped_agent.py"
        agent_script.write_text(
            "from kiss.agents.seas.base.base_sea import BaseSea\n"
            "\n"
            "class Sea(BaseSea):\n"
            "    def settings(self, settings):\n"
            f"        return settings | {{'work_dir': {override_dir!r}}}\n"
        )

        workspace = str(Path(self.tmpdir) / "caller_workspace")
        # The registry is read after apply_sea re-pinned workDir: it runs on
        # the task thread before the agent asks its model anything.
        entry = self._api_tab_during_run(
            work_dir=str(Path(self.tmpdir) / "initial_work"),
            scope_work_dir=workspace,
            sea_path=str(agent_script),
        )
        assert entry["workDir"] == override_dir, (
            "work_dir() must re-pin the registry workDir"
        )
        assert entry["scopeWorkDir"] == workspace, (
            "the workDir re-pin must not clobber the visibility scope"
        )

    def test_scope_work_dir_is_not_an_agent_script_getter(self) -> None:
        """A SEA's ``scope_work_dir()`` is a plain method: the client scope stays.

        The calling workspace recorded on the tab is the caller's
        identity, not the script's, so the dispatch handler's pin from
        the client-sent ``tabScopeWorkDir`` must survive a SEA class
        that happens to define ``scope_work_dir()``.
        """
        agent_script = Path(self.tmpdir) / "scope_agent.py"
        agent_script.write_text(
            "from kiss.agents.seas.base.base_sea import BaseSea\n"
            "\n"
            "class Sea(BaseSea):\n"
            "    def scope_work_dir(self) -> str:\n"
            f"        return {str(Path(self.tmpdir) / 'script_workspace')!r}\n"
        )

        client_scope = str(Path(self.tmpdir) / "client_workspace")
        entry = self._api_tab_during_run(
            work_dir=str(Path(self.tmpdir) / "scope_exec_work"),
            scope_work_dir=client_scope,
            sea_path=str(agent_script),
        )
        assert entry["scopeWorkDir"] == client_scope, (
            "the client-sent scope must survive a script-level scope_work_dir()"
        )

    def _dispatch_through_daemon(self, parent: Any) -> tuple[str, _ScriptedModel]:
        """Dispatch a path-mode ``run_agent`` sub-task through the daemon.

        The sub-task is a real run of four steps on the scripted model
        (three ``number_of_cores`` calls, then ``finish``), each reply
        reporting 100 prompt and 25 completion tokens.

        Args:
            parent: The calling agent passed to ``make_run_agent_tool``
                (``None`` exercises the no-attribution path).

        Returns:
            The tool's YAML result string and the model the sub-task ran on.
        """
        from kiss.agents.sorcar import cron_agent
        from kiss.agents.sorcar.agent_dispatch import make_run_agent_tool

        model = _ScriptedModel(
            [("number_of_cores", {})] * 3, summary="dispatched done", usage=(100, 25)
        )
        self.respond = model
        # No model(): the daemon's default model applies, the stand-in one.
        script = Path(self.tmpdir) / "noop_dispatch_agent.py"
        script.write_text(
            "from kiss.agents.seas.base.base_sea import BaseSea\n"
            "\n"
            "class Sea(BaseSea):\n"
            '    """A SEA that changes nothing."""\n'
        )
        saved_endpoint = cron_agent._daemon_endpoint_file
        cron_agent._daemon_endpoint_file = self.endpoint_file
        try:
            tool = make_run_agent_tool(self.repo, parent)
            return tool("do nothing", str(script)), model
        finally:
            cron_agent._daemon_endpoint_file = saved_endpoint

    def test_run_agent_tool_attributes_subtask_cost_to_parent(self) -> None:
        """A dispatched sub-task's spend folds into the calling agent.

        Reproduces the cost-accounting bug where ``run_agent`` sub-task
        cost/tokens/steps (returned by the daemon's terminal ``result``
        event) were discarded, so the calling task's end-of-task cost
        under-reported.  The parent's counters must grow by exactly the
        sub-task's reported spend: what its model's replies add up to.
        """
        parent = SorcarAgent("dispatch-parent")
        parent.budget_used = 0.1
        parent.total_tokens_used = 10
        parent.total_steps = 1

        out, model = self._dispatch_through_daemon(parent)

        assert "dispatched done" in out
        tokens, steps, cost = model.expected_metrics()
        assert (tokens, steps) == (500, 4) and cost > 0
        assert abs(parent.budget_used - (0.1 + cost)) < 1e-9
        assert parent.total_tokens_used == 10 + tokens
        assert parent.total_steps == 1 + steps

    def test_run_agent_tool_without_parent_attributes_nothing(self) -> None:
        """Standalone use (no calling agent) still works.

        ``make_run_agent_tool`` builds the tool with no parent agent;
        the dispatch must succeed without any attribution attempt.
        """
        out, _model = self._dispatch_through_daemon(None)
        assert "dispatched done" in out


# The client-side checks below need no daemon: every call names an endpoint
# file that does not exist, so a check that ran only after connecting would
# raise ``ConnectionError`` instead of the expected ``ValueError``.


def _echo(x: str) -> str:
    """Echo.

    Args:
        x: Value to echo.
    """
    return x


def test_invalid_sea_path_raises_value_error(tmp_path: Path) -> None:
    """Invalid ``sea_path`` values are rejected before connecting."""
    (tmp_path / "tools.txt").write_text("not python\n")
    cases: list[Any] = [
        42,
        [_echo],
        str(tmp_path / "nowhere.py"),
        str(tmp_path),
        str(tmp_path / "tools.txt"),
    ]
    for sea_path in cases:
        with pytest.raises(ValueError):
            sorcar.run(
                "hello",
                sea_path=sea_path,
                endpoint_file=str(tmp_path / "nowhere.json"),
                timeout=5,
            )


def test_no_daemon_raises_connection_error(tmp_path: Path) -> None:
    """A missing daemon endpoint file raises a helpful ConnectionError."""
    with pytest.raises(ConnectionError):
        sorcar.run("hello", endpoint_file=str(tmp_path / "nowhere.json"), timeout=5)


def test_blank_prompt_raises_value_error(tmp_path: Path) -> None:
    """Blank prompts are rejected before any connection is made."""
    with pytest.raises(ValueError):
        sorcar.run("   ", endpoint_file=str(tmp_path / "nowhere.json"), timeout=5)

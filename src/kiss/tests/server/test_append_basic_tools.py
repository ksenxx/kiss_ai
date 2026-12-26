# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the tool set a ``kiss.server.sorcar.run`` agent gets.

Spin up a real :class:`kiss.server.web_server.RemoteAccessServer` on a
loopback local endpoint and drive ``kiss.server.sorcar.run``
against it.  The only stand-in is the LLM itself: a loopback model
server (:class:`RecordingModel`) answers the real per-session executor
(:meth:`kiss.core.kiss_agent.KISSAgent.run`) and records the ``tools``
its requests offer, so the daemon's full run pipeline — ``run`` command
dispatch → worker thread → SEA overrides → ``ChatSorcarAgent.run`` →
``SorcarAgent.perform_task`` tool assembly →
``RelentlessAgent.perform_task``'s ``finish`` prepend → the executor's
model loop — executes for real without any model API calls.

Contract under test: without a SEA, or with one defining
``tools()``, the agent gets the built-in basic toolset (plus the
script's tools); with a script whose ``settings()`` picks the ``none``
tool profile the agent's ONLY tools are ``finish`` and the tools its
``tools()`` returned.  Extra tools reach the agent through the
SEA alone: the ``run`` command has no tools or
append-basic-tools wire field, and a client sending either anyway is
ignored.
"""

from __future__ import annotations

import textwrap
import threading
import unittest
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import persistence as _persistence
from kiss.core.kiss_agent import KISSAgent
from kiss.server import sorcar
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    LocalDaemonTestCase,
    StandInModelServer,
    finish_response,
    request_text,
    tool_call_response,
    tool_names,
)
from kiss.tests.server.pause import Pause

# Text of the failed-session summarizer's prompt, and the summary the stand-in writes for it.
_DIGEST_MARK = "scripted digest of the ended session"
_PROGRESS = "prior progress"


class RecordingModel:
    """The stand-in model of a suite's real runs: records the agent's requests, ends every session.

    Every request is in ``received``, in order of arrival.
    A request that offers tools is a task executor's (``executor_requests``)
    or, when its prompt carries the hand-off digest, the failed-session
    summarizer's (``summarizer_requests``).  Any other request is a side
    call of the daemon (classifier, commit message, follow-up proposer)
    and gets an empty answer.

    The executor's first replies make the tool calls of ``script``, one per
    request, before it finishes.  With ``overflow_call`` set, the first
    executor session makes that tool call twice and the second reply reports
    a prompt past the model's context limit: the session ends there and the
    summarizer hands its progress to a second session, which finishes.  While
    ``release`` is an
    unset event, no request is answered.
    """

    def __init__(self) -> None:
        self.script: list[tuple[str, dict[str, Any]]] = []
        self.overflow_call: tuple[str, dict[str, Any]] | None = None
        self.release: threading.Event | None = None
        self.received: list[dict[str, Any]] = []
        self.executor_requests: list[dict[str, Any]] = []
        self.summarizer_requests: list[dict[str, Any]] = []

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        """Answer one model request (see the class docstring)."""
        self.received.append(request)
        if self.release is not None:
            self.release.wait(timeout=60)
        if not tool_names(request):
            return finish_response()
        text = request_text(request)
        if _DIGEST_MARK in text:
            self.summarizer_requests.append(request)
            return tool_call_response("finish", {"result": _PROGRESS})
        self.executor_requests.append(request)
        if len(self.executor_requests) <= len(self.script):
            return tool_call_response(*self.script[len(self.executor_requests) - 1])
        if self.overflow_call is None or _PROGRESS in text:
            return finish_response("agent ok")
        reply = tool_call_response(*self.overflow_call)
        if len(self.executor_requests) == 2:
            reply["usage"]["prompt_tokens"] = 100_000
        return reply


class DaemonRunApiHarness(LocalDaemonTestCase):
    """Shared real-daemon harness for ``sorcar.run`` end-to-end suites.

    The isolated home and the local daemon's lifecycle are
    :class:`LocalDaemonTestCase`'s (its cleanups join the task threads,
    stop the daemon and only then restore the home); this class adds
    the stand-in model every run's real executor talks to (the daemon's
    default model is a loopback :class:`RecordingModel`), the recorder
    of what the real executor's sessions are entered with and the raw
    local-connection ``run`` driver.  Test suites (this module's ``append_basic_tools``
    tests, the ``append_to_system_prompt``/``append_to_prompt`` tests in
    ``test_append_to_prompts``) subclass it and add only test methods.
    """

    home_prefix = "sorcar_append_basic_"
    #: False for a suite whose runs name a model endpoint of their own: its
    #: daemon keeps the catalog's default model.
    stand_in_default_model = True
    recording_model: RecordingModel
    model_server: StandInModelServer

    def setUp(self) -> None:
        self._calls: list[dict[str, Any]] | None = None
        if self.stand_in_default_model:
            # Started before the daemon, so it outlives the task threads joined at cleanup.
            self.recording_model = RecordingModel()
            self.model_server = StandInModelServer(self.recording_model)
            self.addCleanup(self.model_server.stop)
        super().setUp()
        if self.stand_in_default_model:
            self.home.write_config(
                last_model=STANDIN_MODEL,
                custom_endpoint=self.model_server.url,
                custom_api_key="kiss-test",
            )
        # Resolved: macOS mkdtemp returns a symlinked /var/... path while
        # the worktree machinery canonicalizes the repo, so un-resolved
        # paths break startswith checks.
        self.tmpdir = str(Path(self.tmpdir).resolve())
        self.repo = str(Path(self.repo).resolve())
        self.start_daemon()

    def _write_py(self, name: str, content: str) -> str:
        """Write a Python file under the test tmpdir and return its path.

        Args:
            name: File name (e.g. ``"my_tools.py"``).
            content: Python source for the file.

        Returns:
            The absolute path of the written file.
        """
        path = Path(self.tmpdir) / name
        path.write_text(textwrap.dedent(content))
        return str(path)

    def _record_sessions(self, calls: list[dict[str, Any]]) -> None:
        """Record in *calls* what every agentic session of the real agent is entered with.

        The entry of the real :meth:`KISSAgent.run` is watched for the
        rest of the test (nothing is replaced) and the session then runs
        on the stand-in model.  ``RelentlessAgent.perform_task`` creates a
        fresh :class:`KISSAgent` per sub-session and hands it the fully
        assembled ``tools`` list, the exact list a suite asserts on.  A
        later call only names the list the next sessions are recorded in.

        Args:
            calls: List receiving, per agentic ``KISSAgent.run``
                invocation, a dict with the ``tool_names`` handed to
                the session, the call's ``arguments`` (the
                task-executor calls carry ``task_description``, the
                failure-path trajectory summarizer carries
                ``digest``), the call's ``system_prompt``,
                the ``bash_work_dir`` the built-in ``Bash`` tool is bound
                to (``None`` without one), and the ``llm_call_hook`` / ``tool_call_hook``
                callables handed to the session (``None`` when the
                run carries no SEA hook).
        """
        if self._calls is None:
            self.enterContext(Pause(KISSAgent.run.__code__, self._noted_session))
        self._calls = calls

    def _noted_session(self, frame_locals: dict[str, Any]) -> bool:
        """Note what an agentic session is entered with and let it go on: a *matching* of ``Pause``.

        A one-shot side call of the daemon (not agentic: the follow-up
        proposer after the task's end, say) is not recorded: its thread
        may be a straggler of an earlier test.
        """
        if frame_locals["is_agentic"]:
            tools = frame_locals["tools"] or []
            bash = next((t for t in tools if getattr(t, "__name__", "") == "Bash"), None)
            assert self._calls is not None
            self._calls.append({
                "tool_names": [getattr(t, "__name__", "?") for t in tools],
                "arguments": dict(frame_locals["arguments"] or {}),
                "system_prompt": frame_locals["system_prompt"],
                "bash_work_dir": getattr(getattr(bash, "__self__", None), "work_dir", None),
                "llm_call_hook": frame_locals["llm_call_hook"],
                "tool_call_hook": frame_locals["tool_call_hook"],
            })
        return False

    def _requested_tool_names(self) -> list[str]:
        """Return the tools the single executor request of a real run offered the model."""
        (request,) = self.recording_model.executor_requests
        return tool_names(request)

    def _write_tools_agent(
        self, returns: str = "[client_tool]", only_script_tools: bool = False,
    ) -> str:
        """Write a SEA whose ``tools()`` returns ``tools + <returns>``; return its path.

        Args:
            returns: Python expression (a list) added to the tools the
                run has; the script defines one ``client_tool`` to refer to.
            only_script_tools: When true the SEA's ``settings()`` picks
                the ``none`` tool profile, so the run gets only
                ``finish`` plus the returned tools (no basic toolset).
        """
        settings_method = (
            '''
                def settings(self, settings):
                    """Drop the built-in toolset: only finish + tools()."""
                    return settings | {"tool_profile": "none"}
            '''
            if only_script_tools else ""
        )
        name = "only_tools_agent.py" if only_script_tools else "tools_agent.py"
        return self._write_py(
            name,
            f'''
            """SEA supplying tools through tools()."""

            from kiss.agents.seas.base.base_sea import BaseSea


            def client_tool(x: int) -> int:
                """Double a value.

                Args:
                    x: Value to double.
                """
                return 2 * x


            class Sea(BaseSea):
                {settings_method}
                def tools(self, tools):
                    """Return the tools the agent may call."""
                    return tools + {returns}
            ''',
        )

    def _raw_daemon_run(
        self,
        extra_cmd: dict[str, Any],
        events_out: list[dict[str, Any]] | None = None,
    ) -> None:
        """Drive one raw ``run`` command over the local endpoint and wait for the end.

        Bypasses :func:`kiss.server.sorcar.run` so an absent or
        malformed wire field (``appendBasicTools``,
        ``appendToSystemPrompt``, ``appendToPrompt``) can be sent
        exactly as an arbitrary/buggy client would (the Python client
        always sends the fields).

        Args:
            extra_cmd: Raw fields merged into the ``run`` command.
            events_out: Optional list receiving every event the daemon
                emitted for this run's tab, in order.
        """
        self.raw_run({"useWebTools": False, **extra_cmd}, events_out)


class AppendBasicToolsApiTest(DaemonRunApiHarness):
    """Drive ``sorcar.run`` with ``tools()`` scripts against a real daemon.

    Covers both an additive script (the basic toolset stays) and one
    whose ``settings()`` picks the ``none`` tool profile (only finish
    + the script's tools).  Every run is the real agent on the stand-in
    model: the tool lists are the ones its requests offered the model.
    """

    def test_tools_method_keeps_basic_tools(self) -> None:
        """A ``tools()`` SEA keeps the built-in basic toolset.

        The executor must see the basic tools (Bash/Read/Edit/Write,
        summary, run_agent, ask_user_question, talk, set_model,
        run_parallel, number_of_cores), the script's tool, AND
        ``finish``.
        """
        result = sorcar.run(
            "task with basic tools",
            work_dir=self.repo,
            sea_path=self._write_tools_agent(),
            use_web_tools=False,
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert result.success is True
        names = self._requested_tool_names()
        for basic in (
            "Bash", "Read", "Edit", "Write", "summary", "run_agent",
            "ask_user_question", "talk", "set_model", "run_parallel",
            "number_of_cores",
        ):
            assert basic in names, f"{basic} missing from {names}"
        assert "finish" in names
        assert "client_tool" in names

    def test_none_profile_empty_tools_only_finish(self) -> None:
        """A ``none``-profile script whose ``tools()`` is empty: finish only."""
        result = sorcar.run(
            "task with no tools at all",
            work_dir=self.repo,
            sea_path=self._write_tools_agent("[]", only_script_tools=True),
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert result.success is True
        assert self._requested_tool_names() == ["finish"]

    def test_agent_script_none_profile_is_the_whole_tool_set(self) -> None:
        """The ``none`` tool profile strips the run down to finish + the script's tools.

        The executor sees exactly ``finish`` and the script's tool — no
        basic tool, whatever the script also defines at top level.
        """
        sea_path = self._write_py(
            "own_tools_agent.py",
            '''
            """SEA whose tools() is the whole tool set."""

            from kiss.agents.seas.base.base_sea import BaseSea


            class Sea(BaseSea):
                def settings(self, settings):
                    """Run with no built-in tools."""
                    return settings | {"tool_profile": "none"}

                def tools(self, tools):
                    """Run with only finish and script_tool."""
                    return tools + [script_tool]


            def script_tool() -> str:
                """Return a marker."""
                return "script"


            def helper() -> str:
                """Defined at top level but not returned by tools()."""
                return "helper"


            ''',
        )
        result = sorcar.run(
            "script strips basic tools",
            work_dir=self.repo,
            sea_path=sea_path,
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert result.success is True
        assert self._requested_tool_names() == ["finish", "script_tool"]

    def test_agent_script_tools_path_fails_task(self) -> None:
        """A ``tools()`` returning a file path stops the task loudly."""
        other_script = self._write_tools_agent()
        sea_path = self._write_py(
            "path_tools_agent.py",
            f'''
            """SEA with a path-returning tools()."""

            from kiss.agents.seas.base.base_sea import BaseSea


            class Sea(BaseSea):
                def tools(self, tools) -> str:
                    """Return a path (not accepted)."""
                    return {other_script!r}
            ''',
        )
        calls: list[dict[str, Any]] = []
        self._record_sessions(calls)
        result = sorcar.run(
            "script with broken tools()",
            work_dir=self.repo,
            sea_path=sea_path,
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert result.success is False
        assert calls == [], "no session may start for a broken script"
        # Nor did a request offering tools (an executor's, a summarizer's) reach the model.
        assert not any(tool_names(request) for request in self.recording_model.received)
        # The hook runs lazily inside ``SorcarAgent.perform_task``, so
        # the diagnostics are the task's persisted result (the daemon
        # broadcasts no ``result`` event for an agent that RETURNED a
        # failure summary, so ``result.text`` stays empty here).
        persisted = {
            row["id"]: str(row["result"]) for row in _persistence._load_history()
        }
        assert "tools() of SEA" in persisted[result.task_id]
        assert "list of tool callables" in persisted[result.task_id]

    def test_restricted_failure_uses_the_tool_less_summarizer(self) -> None:
        """A restricted run's failure path gets the summarizer too: it has no tool but ``finish``.

        A ``none``-profile run promises that NO LLM session gets tools
        beyond ``finish`` and the caller's own.  The first session ends
        at the context limit after two calls of the caller's tool; the
        failed-session summarizer writes from the scripted hand-off
        digest in its prompt with ``finish`` as its only tool, so it
        keeps that promise and the second session continues from its
        summary instead of the bare failure text.
        """
        self._restricted_failure("[client_tool]", ["finish", "client_tool"])

    def test_tool_less_failure_uses_the_tool_less_summarizer(self) -> None:
        """A restricted run whose SEA adds no tool at all hands off the same way.

        Every session of it, the two executors' and the summarizer's, is
        offered ``finish`` alone; the call the stand-in makes of a tool
        nobody offered is answered as an unknown tool and the session
        still ends at the context limit.
        """
        self._restricted_failure("[]", ["finish"])

    def _restricted_failure(self, returns: str, offered: list[str]) -> None:
        """Run a ``none``-profile SEA adding *returns*; its first session fails: check the hand-off.

        Args:
            returns: The list expression the SEA's ``tools()`` adds.
            offered: The tools each executor session must be offered, in order.
        """
        self.recording_model.overflow_call = ("client_tool", {"x": 1})
        calls: list[dict[str, Any]] = []
        self._record_sessions(calls)
        result = sorcar.run(
            "restricted task whose first session fails",
            work_dir=self.repo,
            sea_path=self._write_tools_agent(returns, only_script_tools=True),
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert result.success is True
        # Two requests of the first session, one of the second.
        requests = self.recording_model.executor_requests
        assert [tool_names(request) for request in requests] == [offered] * 3
        assert _PROGRESS in request_text(requests[2])
        (summarizer,) = self.recording_model.summarizer_requests
        assert tool_names(summarizer) == ["finish"]
        # The sessions the agent entered: two executors' around the summarizer's one.
        executors = [call for call in calls if "task_description" in call["arguments"]]
        assert [call["tool_names"] for call in executors] == [offered] * 2, calls
        (summarized,) = [call for call in calls if "digest" in call["arguments"]]
        assert summarized["tool_names"] == ["finish"]
        assert len(calls) == 3, calls

    def test_default_failure_uses_summarizer(self) -> None:
        """The default (basic-tools) failure path keeps its summarizer.

        With no SEA restricting the toolset, the failed first
        sub-session is followed by the one-call summarizer (its
        ``finish`` is ``SummarizerFinish.finish``, the structured
        continuation result; the hand-off digest is in its prompt)
        before the second sub-session continues.
        """
        self.recording_model.overflow_call = ("number_of_cores", {})
        result = sorcar.run(
            "default task whose first session fails",
            work_dir=self.repo,
            use_web_tools=False,
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert result.success is True
        assert len(self.recording_model.executor_requests) == 3
        (summarizer,) = self.recording_model.summarizer_requests
        assert tool_names(summarizer) == ["finish"]
        assert "## Task\n" in request_text(summarizer)

    def test_absent_wire_field_defaults_true(self) -> None:
        """A raw command without ``appendBasicTools`` keeps the basics.

        Every client (the chat page's ``submit`` path, the Python client)
        omits the field — their agents must keep the full toolset.
        """
        self._raw_daemon_run({})
        names = self._requested_tool_names()
        assert "Bash" in names
        assert "summary" in names
        assert "finish" in names

    def test_raw_run_fails_at_its_deadline_when_the_run_never_ends(self) -> None:
        """A run that never reports its end fails the raw client at its deadline.

        The model's answer is held, so the daemon keeps the task running;
        the raw client must give up at its one deadline instead of blocking.
        Releasing the answer lets the task end before the daemon stops.
        """
        release = threading.Event()
        self.addCleanup(release.set)  # runs before the daemon's task threads are joined
        self.recording_model.release = release
        with self.assertRaisesRegex(AssertionError, "never ended"):
            self.raw_run({"useWebTools": False}, deadline_seconds=1.0)
        release.set()

    def test_client_sent_wire_fields_are_ignored(self) -> None:
        """``appendBasicTools`` / ``toolsHook`` sent by a client are ignored.

        Both are daemon-side fields staged by the SEA loader,
        never wire input: a raw command carrying ``appendBasicTools``
        (a bool ``False`` or a string ``"false"``) or a ``toolsHook`` JSON
        value keeps the full toolset instead of stripping tools or
        crashing the task thread.
        """
        for extra in (
            {"appendBasicTools": "false"},
            {"appendBasicTools": False},
            {"appendBasicTools": False, "toolsHook": ["/some/tools.py"]},
            {"toolsHook": "/some/tools.py", "systemPromptHook": "x", "tools": "/some/tools.py"},
        ):
            self.recording_model.executor_requests.clear()
            self._raw_daemon_run(extra)
            names = self._requested_tool_names()
            assert "Bash" in names, extra
            assert "summary" in names, extra
            assert "finish" in names, extra
            assert names.count("finish") == 1, extra


if __name__ == "__main__":
    unittest.main()

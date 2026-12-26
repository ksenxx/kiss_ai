# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for ``kiss.server.sorcar.run``'s ``sea_path``.

Spin up a real :class:`kiss.server.web_server.RemoteAccessServer` with a
temporary local endpoint and drive ``kiss.server.sorcar.run`` with
an ``sea_path`` script against it.  The only replaced boundary is the
LLM itself: every run talks to a local stand-in endpoint
(:class:`StandInModelServer`) that records each request (its model,
messages and tools) and answers with scripted tool calls, so the
daemon's full run pipeline (``run`` command dispatch → worker thread →
SEA overrides → agent wiring → executor → event broadcast → status end)
executes for real without any model API call.
"""

from __future__ import annotations

import textwrap
import unittest
from pathlib import Path
from typing import Any, cast

from kiss.agents.sorcar import persistence as _persistence
from kiss.server import sorcar
from kiss.tests.server.conftest import init_repo
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    LocalDaemonTestCase,
    StandInModelServer,
    finish_response,
    request_text,
    tool_call_response,
)

CLIENT_MODEL = "gpt-4o"
"""The model a client passes where the script names :data:`STANDIN_MODEL`."""


def _task_chat_id(task_id: str) -> str:
    """Return the persisted chat_id of *task_id* via ``_load_history``."""
    for row in _persistence._load_history():
        if row["id"] == task_id:
            return str(row["chat_id"] or "")
    return ""


class AgentPathApiTest(LocalDaemonTestCase):
    """Drive ``sorcar.run(sea_path=...)`` against a real local daemon."""

    home_prefix = "sorcar_sea_path_"

    def setUp(self) -> None:
        # Before the daemon, so that it stops after the task threads are joined.
        self.requests: list[dict[str, Any]] = []
        self.replies: list[dict[str, Any]] = []
        self.model = StandInModelServer(self._respond)
        self.addCleanup(self.model.stop)
        super().setUp()
        # Resolved: macOS mkdtemp returns a symlinked /var/... path while
        # the worktree machinery canonicalizes the repo (git_worktree
        # resolves it), so un-resolved paths break startswith checks.
        self.tmpdir = str(Path(self.tmpdir).resolve())
        self.repo = str(Path(self.repo).resolve())
        self.start_daemon()

    def _write_py(self, name: str, content: str) -> str:
        """Write a Python file under the test tmpdir and return its path.

        Args:
            name: File name (e.g. ``"my_agent.py"``).
            content: Python source for the file.

        Returns:
            The absolute path of the written file.
        """
        path = Path(self.tmpdir) / name
        path.write_text(textwrap.dedent(content))
        return str(path)

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        """Record *request*; answer with the next scripted reply, else finish."""
        self.requests.append(request)
        return self.replies.pop(0) if self.replies else finish_response("agent ok")

    def _run(self, prompt: str, **kwargs: Any) -> sorcar.TaskResult:
        """Run *prompt* in ``self.repo`` on the stand-in model unless *kwargs* say otherwise."""
        options: dict[str, Any] = {
            "work_dir": self.repo, "model": STANDIN_MODEL,
            "model_config": self.model.model_config,
            "endpoint_file": self.endpoint_file, "timeout": 60,
        }
        return sorcar.run(prompt, **(options | kwargs))

    def _tool_names(self) -> list[str]:
        """The tools the first request of the last run offered the model."""
        return sorted(t["function"]["name"] for t in self.requests[0].get("tools") or [])

    def _system_text(self) -> str:
        """The system message of the first request."""
        messages = self.requests[0]["messages"]
        return "\n".join(
            str(m.get("content") or "") for m in messages if m.get("role") == "system"
        )

    def test_settings_override_every_supported_parameter(self) -> None:
        """Each ``settings()`` key replaces the value passed for that parameter.

        The client passes explicit values for every overridable
        parameter and the script's ``settings()`` sets each — the
        model requests must carry the SCRIPT's values, proving the
        settings were applied on the daemon and won over the passed
        arguments: the script's model, at the script's endpoint (the
        client's is a closed port), in the script's work dir and
        budget.  ``system_prompt()`` replaces the client's system
        prompt, and ``tools()`` with ``tool_profile: "none"`` makes the
        script's tools the whole tool set, which the model then calls.
        """
        assert CLIENT_MODEL != STANDIN_MODEL
        repo2 = str(Path(self.tmpdir) / "repo2")
        Path(repo2).mkdir(parents=True, exist_ok=True)
        init_repo(repo2)
        sea_path = self._write_py(
            "my_agent.py",
            f'''
            """SEA overriding every supported parameter."""

            from kiss.agents.seas.base.base_sea import BaseSea


            def scripted_tool(x: int) -> int:
                """Double.

                Args:
                    x: Value to double.
                """
                return 2 * x


            class Sea(BaseSea):
                def prompt(self, task):
                    return "scripted prompt marker"

                def settings(self, settings):
                    return settings | {{
                        "work_dir": {repo2!r},
                        "model": {STANDIN_MODEL!r},
                        "max_budget": 1.25,
                        "model_config": {self.model.model_config!r},
                        # The script's False values must win over the
                        # client-passed True values.
                        "use_web_tools": False,
                        "use_memory": False,
                        # ``none`` switches the basic toolset off, so
                        # ``tools()`` becomes the whole tool set.
                        "tool_profile": "none",
                    }}

                def system_prompt(self, system_prompt):
                    return "scripted system prompt"

                def tools(self, tools):
                    return tools + [scripted_tool]
            ''',
        )
        self.replies.append(tool_call_response("scripted_tool", {"x": 21}))
        result = self._run(
            "client prompt",
            model=CLIENT_MODEL,
            system_prompt="client system prompt",
            sea_path=sea_path,
            max_budget=9.5,
            model_config={"base_url": "http://127.0.0.1:9/v1", "api_key": "kiss-test-key"},
            use_web_tools=True,
            use_memory=True,
        )
        assert result.success is True, result
        assert "agent ok" in result.text, result.text
        assert len(self.requests) == 2, self.requests
        assert {r["model"] for r in self.requests} == {STANDIN_MODEL}
        text = request_text(self.requests[0])
        assert "scripted prompt marker" in text
        assert "client prompt" not in text
        # The scripted ``work_dir`` and budget win over the client's.
        assert f"- Work dir: {repo2}\n" in text, text
        assert "Max budget (USD): $1.25" in text, text
        assert self._system_text().startswith("scripted system prompt"), self._system_text()
        # ``tool_profile: "none"`` means ONLY the script's tools (+ finish):
        # no basic toolset, and the script's ``use_web_tools`` /
        # ``use_memory`` False values beat the client's True, so no web
        # or memory tools either.
        assert self._tool_names() == ["finish", "scripted_tool"], self._tool_names()
        # The model's call ran the script's tool: its result is in the next request.
        tool_results = [
            m for m in self.requests[1]["messages"] if m.get("role") == "tool"
        ]
        assert [str(m["content"]).split("\n")[0] for m in tool_results] == ["42"], tool_results

    def test_missing_settings_keep_passed_and_default_values(self) -> None:
        """Parameters absent from ``settings()`` keep the caller's values.

        The script's ``settings()`` sets only ``prompt``; every other
        parameter must arrive exactly as passed to :func:`sorcar.run`
        — and parameters the caller did not pass must keep their
        defaults (``is_parallel=True``, daemon-config budget).
        """
        sea_path = self._write_py(
            "prompt_only_agent.py",
            '''
            """SEA overriding only the prompt."""

            from kiss.agents.seas.base.base_sea import BaseSea


            class Sea(BaseSea):
                def prompt(self, task):
                    return "prompt from script (" + task + ")"


            ''',
        )
        result = self._run(
            "original prompt",
            system_prompt="kept system prompt",
            sea_path=sea_path,
            max_budget=3.5,
        )
        assert result.success is True, result
        text = request_text(self.requests[0])
        assert "prompt from script (original prompt)" in text
        # No worktree is created before the run: the agent starts in
        # the passed repo itself (it calls ``create_worktree`` itself
        # when it needs one).
        assert f"- Work dir: {self.repo}\n" in text, text
        assert "kept system prompt" in self._system_text()
        assert "Max budget (USD): $3.50" in text, text
        assert "Parallel mode: parallel" in text, text
        # No ``tools()`` method: the basic toolset is offered unchanged.
        assert {"Bash", "Read", "finish"} <= set(self._tool_names()), self._tool_names()

    def test_tools_method_keeps_basic_tools(self) -> None:
        """A ``tools()`` SEA adds its tools and keeps the basic toolset.

        The agent's tools hook appends the script's tool to whatever
        toolset it is handed, with the basic toolset kept on.
        """
        sea_path = self._write_py(
            "add_tools_agent.py",
            '''
            """SEA adding a tool to the basic toolset."""

            from kiss.agents.seas.base.base_sea import BaseSea


            def script_tool() -> str:
                """Return a marker."""
                return "script"


            class Sea(BaseSea):
                def tools(self, tools):
                    return tools + [script_tool]


            ''',
        )
        result = self._run("run with added tools", sea_path=sea_path)
        assert result.success is True, result
        assert {"Bash", "Read", "finish", "script_tool"} <= set(self._tool_names()), (
            self._tool_names()
        )

    def test_chat_id_continues_existing_chat(self) -> None:
        """A ``settings()['chat_id']`` override continues that chat's context.

        The client passes NO ``chat_id``; the script's ``settings()``
        names the first run's chat id.  The second run must persist
        under that chat and see the first task in its prompt context —
        proving the override reached ``state.chat_id`` on the daemon.
        """
        self.replies.append(finish_response("chat marker answer"))
        first = self._run("remember the word plugh")
        assert first.success is True, first
        assert first.chat_id
        sea_path = self._write_py(
            "chat_agent.py",
            f'''
            """SEA pinning the chat id."""

            from kiss.agents.seas.base.base_sea import BaseSea


            class Sea(BaseSea):
                def settings(self, settings):
                    return settings | {{"chat_id": {first.chat_id!r}}}
            ''',
        )
        second = self._run("what was the word?", sea_path=sea_path)
        assert second.success is True, second
        assert second.chat_id == first.chat_id
        assert second.task_id and second.task_id != first.task_id
        assert _task_chat_id(second.task_id) == first.chat_id
        assert len(self.requests) == 2, self.requests
        text = request_text(self.requests[1])
        assert "remember the word plugh" in text
        assert "chat marker answer" in text

    def test_broken_agent_scripts_fail_the_task_with_diagnostics(self) -> None:
        """Import errors, missing classes, broken ``settings()``/``prompt()`` stop the task.

        Every error the loader meets while staging the SEA — before
        the agent is built — fails the task with the ``SeaError``
        text as its result.  (The ``system_prompt`` and ``tools``
        methods run later, on the assembled prompt and toolset: see
        :meth:`test_broken_hook_methods_fail_the_run`.)
        """
        cases = [
            (
                "importfail_agent.py",
                'raise RuntimeError("boom at import")\n',
                ["SEA", "failed to import", "boom at import"],
            ),
            (
                "raising_settings_agent.py",
                """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def settings(self, settings):
        raise ValueError('no settings today')
""",
                ["settings()", "raised", "ValueError", "no settings today"],
            ),
            (
                "raising_prompt_agent.py",
                """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def prompt(self, task):
        raise ValueError('no prompt today')
""",
                ["prompt()", "raised", "no prompt today"],
            ),
            (
                "badtype_agent.py",
                """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def settings(self, settings):
        return settings | {'max_budget': 'lots'}
""",
                ["settings()['max_budget']", "must be int or float", "str"],
            ),
            (
                "nondict_settings_agent.py",
                """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def settings(self, settings):
        return 3
""",
                ["settings()", "must return a dict", "int"],
            ),
            (
                "unknown_key_agent.py",
                """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def settings(self, settings):
        return settings | {'prompt_x': 'hi'}
""",
                ["settings()", "unknown key 'prompt_x'"],
            ),
            (
                "getters_only_agent.py",
                "def settings():\n    return {}\n\nadd_to_tools = 'not a function'\n",
                ["must define exactly one subclass of BaseSea", "found none"],
            ),
            (
                "two_classes_agent.py",
                """
from kiss.agents.seas.base.base_sea import BaseSea

class First(BaseSea):
    pass

class Second(BaseSea):
    pass
""",
                ["must define exactly one subclass of BaseSea", "found First, Second"],
            ),
            (
                "raising_init_agent.py",
                """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def __init__(self):
        raise RuntimeError('no instance today')
""",
                ["Sea() raised", "no instance today"],
            ),
            (
                "empty_prompt_agent.py",
                """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def prompt(self, task):
        return '  '
""",
                ["prompt()", "must return a non-empty string"],
            ),
            (
                "prompt_setting_agent.py",
                """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def settings(self, settings):
        return settings | {'prompt': 'x'}
""",
                ["settings() has an unknown key 'prompt'"],
            ),
            (
                "nan_budget_agent.py",
                """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def settings(self, settings):
        return settings | {'max_budget': float('nan')}
""",
                [
                    "settings()['max_budget']",
                    "must return a finite number or None",
                ],
            ),
            (
                "inf_budget_agent.py",
                """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def settings(self, settings):
        return settings | {'max_budget': float('inf')}
""",
                [
                    "settings()['max_budget']",
                    "must return a finite number or None",
                ],
            ),
            (
                "huge_budget_agent.py",
                """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def settings(self, settings):
        return settings | {'max_budget': 10 ** 400}
""",
                [
                    "settings()['max_budget']",
                    "must return a finite number or None",
                ],
            ),
            (
                "evil_value_agent.py",
                """
from kiss.agents.seas.base.base_sea import BaseSea

class _Evil(str):
    def __str__(self):
        raise RuntimeError('evil str')
class Sea(BaseSea):
    def prompt(self, task):
        return _Evil('x')
""",
                ["prompt()", "returned a broken value", "evil str"],
            ),
        ]
        for name, source, expected_parts in cases:
            with self.subTest(script=name):
                sea_path = self._write_py(name, source)
                result = self._run("should not run the agent", sea_path=sea_path)
                assert result.success is False
                assert "SeaError" in result.text
                for part in expected_parts:
                    assert part in result.text, (part, result.text)
        assert self.requests == [], "a broken SEA must stop the task before the agent runs"

    def test_broken_hook_methods_fail_the_run(self) -> None:
        """A raising or mistyped ``system_prompt()`` fails the run before the LLM is called.

        The method is applied by ``SorcarAgent.run`` on the assembled
        prompt, so its error surfaces inside the run: the task fails,
        the LLM (the stand-in endpoint) is never reached, and the
        diagnostic is the task's persisted result.  The ``sorcar.run``
        client sees ``success=False`` with an empty text, as the daemon
        broadcasts no ``result`` event for an agent that RETURNED a
        failure summary.
        """
        cases = [
            (
                "raising_system_prompt_agent.py",
                """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        raise ValueError('no prompt today')
""",
                ["system_prompt() of SEA", "raised", "no prompt today"],
            ),
            (
                "badtype_system_prompt_agent.py",
                """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return 5
""",
                ["system_prompt() of SEA", "must return a string", "int"],
            ),
        ]
        for name, source, expected_parts in cases:
            with self.subTest(script=name):
                sea_path = self._write_py(name, source)
                result = self._run("should not run the agent", sea_path=sea_path)
                assert result.success is False
                persisted = {
                    row["id"]: str(row["result"])
                    for row in _persistence._load_history()
                }
                for part in expected_parts:
                    assert part in persisted[result.task_id], (part, persisted)
        assert self.requests == [], (
            "a broken system_prompt() must stop the run before the LLM is called"
        )

    def test_broken_script_leaves_command_untouched(self) -> None:
        """A later failing method must not apply earlier overrides.

        ``apply_sea`` is the daemon-side loader; drive it
        directly with a real script whose ``settings()`` succeeds (a
        ``chat_id`` and ``max_budget`` override) and whose LATER
        ``prompt()`` raises: the command must come out exactly as it
        went in — a direct ``_run_task`` caller seeds its run state
        from the command, so a partial override surviving the failure
        would leak the broken script's chat id into a later run.
        """
        from kiss.agents.sorcar.sea_apply import (
            SeaError,
            apply_sea,
        )

        sea_path = self._write_py(
            "partial_agent.py",
            '''
            """SEA whose later method fails."""

            from kiss.agents.seas.base.base_sea import BaseSea


            class Sea(BaseSea):
                def settings(self, settings):
                    return settings | {"chat_id": "hijacked-chat", "max_budget": 0.5}

                def prompt(self, task):
                    raise RuntimeError("late failure")
            ''',
        )
        cmd = {
            "type": "run",
            "prompt": "hi",
            "chatId": "original-chat",
            "maxBudget": 9.0,
            "seaPath": sea_path,
        }
        original = dict(cmd)
        with self.assertRaises(SeaError) as ctx:
            apply_sea(cmd)
        assert "prompt() of SEA" in str(ctx.exception)
        assert "late failure" in str(ctx.exception)
        assert cmd == original

    def test_invalid_sea_path_raises_value_error(self) -> None:
        """The client rejects a bad ``sea_path`` before connecting."""
        with self.assertRaises(ValueError):
            sorcar.run(
                "hi", sea_path=str(Path(self.tmpdir) / "missing.py"),
                endpoint_file=self.endpoint_file,
            )
        not_py = Path(self.tmpdir) / "agent.txt"
        not_py.write_text("""
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def settings(self, settings):
        return settings | {'model': 'x'}
""")
        with self.assertRaises(ValueError):
            sorcar.run("hi", sea_path=str(not_py), endpoint_file=self.endpoint_file)
        with self.assertRaises(ValueError):
            sorcar.run(
                "hi", sea_path=cast(Any, 123), endpoint_file=self.endpoint_file,
            )


if __name__ == "__main__":
    unittest.main()

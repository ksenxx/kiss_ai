# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The daemon harness of the Docker run tests, with an executor stub that calls the tools.

:class:`DockerRunHarness` is a :class:`DaemonRunApiHarness`, whose
cleanups stop the daemon even when a later step of a suite's ``setUp``
(a pull, a container start) fails.  For the whole test the local
endpoint variable names this harness's daemon, so a ``run_parallel``
child (a daemon sub-task) reaches it, and a Docker client is open.  Both,
and a suite's containers, live on ``docker_stack``, closed only after
the daemon's task threads were joined: a task still running at the end
of a test never loses them.
"""

from __future__ import annotations

from contextlib import ExitStack, closing
from typing import Any, cast

import docker

from kiss.agents.sorcar import local_endpoint
from kiss.core.kiss_agent import KISSAgent
from kiss.tests.server.conftest import environ
from kiss.tests.server.test_append_basic_tools import DaemonRunApiHarness


class DockerRunHarness(DaemonRunApiHarness):
    """A private daemon whose executor LLM is a stub that runs the session's tools."""

    def setUp(self) -> None:
        # Both registered before the base's cleanups, so they run after their task join: a
        # late worker neither calls a half-restored executor (``install_tool_running_stub``
        # swaps it) nor loses the Docker stack.
        self.addCleanup(setattr, KISSAgent, "run", KISSAgent.run)
        self.docker_stack = ExitStack()
        self.addCleanup(self.docker_stack.close)
        super().setUp()
        self.docker_stack.enter_context(
            environ(**{local_endpoint.LOCAL_ENDPOINT_ENV: self.endpoint_file}),
        )
        self.docker = self.docker_stack.enter_context(closing(docker.from_env()))

    def inspect(self, tools: dict[str, Any], container_id: str | None) -> dict[str, Any]:
        """Run a session's tools; return what the test checks.  Overridden by each suite.

        Args:
            tools: The session's tools by name.
            container_id: The container the tools run in, ``None`` on the host.

        Returns:
            The fields recorded for the session.
        """
        raise NotImplementedError

    def install_tool_running_stub(
        self, calls: list[dict[str, Any]], run_parallel_task: str = "",
    ) -> None:
        """Swap the executor LLM loop for a stub that calls :meth:`inspect`.

        Args:
            calls: Receives, per task-executor session, the task, the tool
                names, the system prompt, the container the
                ``run_commands_parallel`` tool is bound to (``None`` on the
                host), that manager's bind mounts, and what
                :meth:`inspect` returned.
            run_parallel_task: When non-empty, the top-level session calls
                ``run_parallel`` with this one task (its result under
                ``"run_parallel"``), so a child session (also served by
                this stub) is recorded too.
        """
        inspect = self.inspect

        def stub_run(self_agent: Any, **kwargs: Any) -> str:
            if kwargs.get("is_agentic") is False:
                return ""
            arguments = dict(kwargs.get("arguments") or {})
            if "task_description" not in arguments:
                self_agent.step_count = 1
                return "result: prior progress\n"
            tools = {getattr(t, "__name__", "?"): t for t in kwargs.get("tools") or []}
            manager = getattr(tools["run_commands_parallel"], "__self__", None)
            record: dict[str, Any] = {
                "task": arguments["task_description"],
                "tool_names": list(tools),
                "system_prompt": kwargs.get("system_prompt") or "",
                "container_id": getattr(getattr(manager, "container", None), "id", None),
                "volumes": dict(getattr(manager, "volumes", {}) or {}),
            }
            record |= inspect(tools, record["container_id"])
            if run_parallel_task and run_parallel_task not in record["task"]:
                record["run_parallel"] = tools["run_parallel"](f'["{run_parallel_task}"]')
            calls.append(record)
            self_agent.total_tokens_used = 1
            self_agent.budget_used = 0.0001
            self_agent.step_count = 1
            raw = "success: true\nis_continue: false\nsummary: agent ok\n"
            printer = kwargs.get("printer")
            if printer is not None:  # pragma: no branch
                printer.print(raw, type="result", step_count=1, total_tokens=1, cost="$0.0001")
            return raw

        cast(Any, KISSAgent).run = stub_run

    @staticmethod
    def parent_and_child(calls: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
        """The recorded parent session (the one that fanned out) and its one child."""
        parents = [c for c in calls if "run_parallel" in c]
        children = [c for c in calls if "run_parallel" not in c]
        assert len(parents) == 1 and len(children) == 1, calls
        return parents[0], children[0]

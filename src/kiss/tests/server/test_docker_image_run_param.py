# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the ``docker_image`` run parameter on the daemon.

A real :class:`kiss.server.web_server.RemoteAccessServer` with a temporary
local endpoint (the :class:`DaemonRunApiHarness`) runs tasks whose
tools attach to a REAL Docker container started by the test.  The only
replaced boundary is the LLM: the executor's :meth:`KISSAgent.run` is
swapped for a stub that records the tools it was handed and *calls* them,
so the daemon's whole pipeline — wire ``dockerImage`` field →
``apply_sea`` (an SEA's ``settings()["docker_image"]``) →
``task_runner`` → ``SorcarAgent.run(docker_image=...)`` →
``DockerManager("container:<id>")`` → container-backed ``Bash`` /
``run_commands_parallel`` / ``Read`` / ``Write`` — executes for real.

Contract under test: ``container:<name-or-id>`` attaches the run's shell
and file tools to an existing container (commands run in the container's
own working directory, the container is left running afterwards);
``run_parallel`` children act in the parent's container; an SEA's
``docker_image`` setting has the same effect as the parameter; a
malformed wire value runs the tools on the host.

The tests skip when no Docker daemon is reachable.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from kiss.server import sorcar
from kiss.tests.agents.sorcar.docker_test_containers import (
    is_docker_available,
    sleeping_container,
)
from kiss.tests.server.docker_run_harness import DockerRunHarness

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not is_docker_available(), reason="Docker daemon is not running"),
]


class DockerImageRunParamTest(DockerRunHarness):
    """``docker_image`` must put the executor's tools inside the named container."""

    def setUp(self) -> None:
        super().setUp()
        self.container = sleeping_container(
            self.docker_stack, self.docker, working_dir="/srv",
            name=f"kiss-attach-test-{uuid.uuid4().hex[:8]}",
        )
        assert self.container.id is not None
        self.short_id: str = self.container.id[:12]

    def inspect(self, tools: dict[str, Any], container_id: str | None) -> dict[str, Any]:
        """Record ``cat /etc/hostname; pwd`` and the ``Read`` of a file written with ``Write``.

        The file is ``/srv/note.txt`` in a container, ``note.txt`` of the
        repo on the host.
        """
        bash = tools["Bash"]("cat /etc/hostname; pwd", "where am I")
        note = "/srv/note.txt" if container_id else f"{self.repo}/note.txt"
        tools["Write"](note, "written by the stub\n")
        return {"bash": bash, "read": tools["Read"](note)}

    def test_attach_runs_tools_in_the_named_container(self) -> None:
        """``container:<id>`` attaches Bash/Read/Write to the running container.

        The container's hostname is its id prefix and its working
        directory ``/srv`` (set at ``docker run``), so the Bash output
        proves both where the command ran and which directory it ran in.
        ``bash_job`` is offered (container background jobs, ``ContainerJobs``
        since 3f5736249f), the memory tools are absent (no memory in a
        Docker run) and the container survives the task.
        """
        calls: list[dict[str, Any]] = []
        self.install_tool_running_stub(calls)
        result = sorcar.run(
            "attach task",
            work_dir=self.repo,
            use_web_tools=False,
            docker_image=f"container:{self.container.id}",
            endpoint_file=self.endpoint_file,
            timeout=120,
        )
        assert result.success is True, result.text
        assert len(calls) == 1, calls
        call = calls[0]
        assert self.short_id in call["bash"], call["bash"]
        assert "/srv" in call["bash"].splitlines()[1], call["bash"]
        assert "written by the stub" in call["read"], call["read"]
        assert call["container_id"] == self.container.id
        assert "Bash" in call["tool_names"] and "run_parallel" in call["tool_names"]
        assert "bash_job" in call["tool_names"]
        assert not any(name.startswith("memory_") for name in call["tool_names"])
        self.container.reload()
        assert self.container.status == "running"

    def test_run_parallel_children_share_the_parent_container(self) -> None:
        """A ``run_parallel`` child attaches to the parent's container, not the host.

        The parent's task asks for a sub-agent in so many words: since
        2026-10-31 the same-family guard (``fanout_guard``) otherwise
        refuses a single child of the caller's own model family as no
        fan-out.
        """
        calls: list[dict[str, Any]] = []
        self.install_tool_running_stub(calls, run_parallel_task="child task")
        result = sorcar.run(
            "parent task; use a sub-agent",
            work_dir=self.repo,
            use_web_tools=False,
            docker_image=f"container:{self.container.id}",
            endpoint_file=self.endpoint_file,
            timeout=180,
        )
        assert result.success is True, result.text
        parent, child = self.parent_and_child(calls)
        assert "child task" in child["task"], child
        assert "agent ok" in parent["run_parallel"], parent["run_parallel"]
        assert child["container_id"] == self.container.id
        assert self.short_id in child["bash"], child["bash"]

    def test_sea_docker_image_setting_attaches(self) -> None:
        """A SEA's ``settings()["docker_image"]`` selects the container."""
        calls: list[dict[str, Any]] = []
        self.install_tool_running_stub(calls)
        script = self._write_py(
            "attach_sea.py",
            f'''
            """SEA attaching its tools to a test container."""

            from kiss.agents.seas.base.base_sea import BaseSea


            class Sea(BaseSea):
                def settings(self, settings):
                    """The container the run's tools execute in."""
                    return settings | {{"docker_image": "container:{self.container.id}"}}
            ''',
        )
        result = sorcar.run(
            "sea attach task",
            work_dir=self.repo,
            use_web_tools=False,
            sea_path=script,
            endpoint_file=self.endpoint_file,
            timeout=120,
        )
        assert result.success is True, result.text
        assert calls[0]["container_id"] == self.container.id

    def test_sea_docker_image_setting_must_be_a_string(self) -> None:
        """A non-string ``settings()["docker_image"]`` fails the task with the diagnostic."""
        calls: list[dict[str, Any]] = []
        self.install_tool_running_stub(calls)
        script = self._write_py(
            "bad_attach_sea.py",
            '''
            """SEA with a mistyped docker_image setting."""

            from kiss.agents.seas.base.base_sea import BaseSea


            class Sea(BaseSea):
                def settings(self, settings):
                    """Wrong type."""
                    return settings | {"docker_image": 42}


            ''',
        )
        result = sorcar.run(
            "bad sea task",
            work_dir=self.repo,
            use_web_tools=False,
            sea_path=script,
            endpoint_file=self.endpoint_file,
            timeout=120,
        )
        assert result.success is False
        assert (
            f"SEA {script!r}: settings()['docker_image'] must be str, got int"
        ) in result.text, result.text
        assert calls == []

    def test_malformed_wire_value_runs_on_the_host(self) -> None:
        """A non-string ``dockerImage`` wire field means "host": no container, host Bash."""
        calls: list[dict[str, Any]] = []
        self.install_tool_running_stub(calls)
        self._raw_daemon_run({"dockerImage": 123})
        assert len(calls) == 1, calls
        assert "bash_job" in calls[0]["tool_names"]
        assert calls[0]["container_id"] is None
        assert self.short_id not in calls[0]["bash"]

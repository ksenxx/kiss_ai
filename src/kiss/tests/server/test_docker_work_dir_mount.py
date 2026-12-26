# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: a ``dockerImage`` run bind-mounts the work dir into its container.

A real :class:`kiss.server.web_server.RemoteAccessServer` on a temporary
loopback local endpoint (the :class:`DaemonRunApiHarness`) runs a task whose
``docker_image`` names an IMAGE, so ``RelentlessAgent.run`` starts a
REAL container through :class:`DockerManager`.  The only replaced
boundary is the LLM: the executor's :meth:`KISSAgent.run` is swapped for
a stub that records the prompt it was handed and *calls* the tools.

Contract under test: the run's ``work_dir`` (here a checkout-like tree the
test writes on the host, standing in for Agensea's index checkout) is
visible inside the container at its host path and is the container's
working directory, so a RELATIVE ``Read`` and a RELATIVE ``Bash`` inside
the container inspect the host checkout; a ``Write`` inside the container
lands on the host (a bind mount, not a copy); the system prompt names the
work dir; a ``run_parallel`` child attached to the parent's container sees
the same mount; the mounted directory survives the container's removal.

The tests skip when no Docker daemon is reachable.
"""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Any

import pytest

from kiss.server import sorcar
from kiss.tests.agents.sorcar.docker_test_containers import IMAGE, is_docker_available
from kiss.tests.server.docker_run_harness import DockerRunHarness

NOTE = "index/notes/hello.md"
NOTE_TEXT = "# hello from the host checkout\n"


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not is_docker_available(), reason="Docker daemon is not running"),
]


class DockerWorkDirMountTest(DockerRunHarness):
    """An image run must see the host work dir inside its container."""

    def setUp(self) -> None:
        super().setUp()
        self.checkout = Path(self.repo).resolve()
        (self.checkout / NOTE).parent.mkdir(parents=True)
        (self.checkout / NOTE).write_text(NOTE_TEXT)

    def inspect(self, tools: dict[str, Any], container_id: str | None) -> dict[str, Any]:
        """Inspect the checkout with a relative ``Bash`` and ``Read``, then ``Write`` next to it.

        The ``Bash`` prints ``pwd``, the hostname and the note; the
        session writes ``from_container.txt`` next to the note.
        """
        record = {
            "bash": tools["Bash"](f"pwd; cat /etc/hostname; cat {NOTE}", "inspect"),
            "read": tools["Read"](NOTE),
        }
        tools["Write"]("index/notes/from_container.txt", "written in the container\n")
        return record

    def _run(self, task: str, timeout: int) -> Any:
        return sorcar.run(
            task,
            work_dir=self.repo,
            use_web_tools=False,
            docker_image=IMAGE,
            endpoint_file=self.endpoint_file,
            timeout=timeout,
        )

    def _assert_inspects_the_checkout(self, call: dict[str, Any]) -> None:
        """The session's relative Bash and Read ran in the container, on the host checkout."""
        assert call["container_id"], call
        cwd, hostname, *note = call["bash"].splitlines()
        assert cwd == str(self.checkout), call["bash"]
        assert hostname == call["container_id"][:12], call["bash"]
        assert hostname != socket.gethostname()[:12]
        assert "\n".join(note).strip() == NOTE_TEXT.strip(), call["bash"]
        assert NOTE_TEXT.strip() in call["read"], call["read"]
        assert call["volumes"].get(str(self.checkout)) == str(self.checkout), call["volumes"]

    def test_relative_read_and_bash_inspect_the_mounted_checkout(self) -> None:
        """Inside the image's container, ``Read(NOTE)`` and ``cat NOTE`` show the host file.

        The container starts in the work dir (``pwd`` prints the host path),
        the hostname proves the command ran in the container, the prompt
        names the work dir, and a container ``Write`` reaches the host.
        The container is gone after the task but the checkout is intact.
        """
        calls: list[dict[str, Any]] = []
        self.install_tool_running_stub(calls)
        result = self._run("inspect the checkout", timeout=180)
        assert result.success is True, result.text
        assert len(calls) == 1, calls
        call = calls[0]
        self._assert_inspects_the_checkout(call)
        assert f"- Work dir: {self.checkout}\n" in call["system_prompt"]
        written = self.checkout / "index/notes/from_container.txt"
        assert written.read_text() == "written in the container\n"
        assert (self.checkout / NOTE).read_text() == NOTE_TEXT
        # Sparse: a plain ``list()`` inspects every listed container, and the
        # daemon is shared, so a foreign ``--rm`` container exiting between
        # the list and its inspect raises ``NotFound`` here (see
        # ``kiss.tests.agents.sorcar.docker_test_containers``).
        containers = self.docker.containers.list(all=True, sparse=True)
        assert call["container_id"] not in {c.id for c in containers}

    def test_run_parallel_child_sees_the_same_mount(self) -> None:
        """A child attached to the parent's container inspects the checkout the same way.

        The child's ``DockerManager`` attaches with ``container:<id>``;
        it inherits the container's working directory (so relative paths
        still resolve in the checkout) and reports the parent's bind mount
        in ``volumes``, which keeps the work dir named in its prompt.

        Neither task reads as a review: ``fanout_guard`` gives a child
        whose task does ("inspects") the read-only tools, which have no
        ``Write``.  The parent's asks for a sub-agent in so many words,
        without which the same guard refuses a single child of the
        caller's own model as no fan-out.
        """
        calls: list[dict[str, Any]] = []
        self.install_tool_running_stub(calls, run_parallel_task="child task")
        result = self._run("parent task; use a sub-agent", timeout=240)
        assert result.success is True, result.text
        parent, child = self.parent_and_child(calls)
        assert "child task" in child["task"], child
        assert "agent ok" in parent["run_parallel"], parent["run_parallel"]
        assert child["container_id"] == parent["container_id"]
        self._assert_inspects_the_checkout(child)
        assert f"- Work dir: {self.checkout}\n" in child["system_prompt"]

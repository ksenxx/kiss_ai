# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``DockerManager("container:<id>")`` attaches to a caller-owned container.

Against a real Docker daemon (skipped when none runs): ``open()`` looks the
container up instead of starting one, commands run in the container's own
working directory (``/`` when the image declares none), no shared volume is
created, and ``close()`` drops the handle without stopping or removing the
container.  Attaching by name works like attaching by id.
"""

from __future__ import annotations

import contextlib
import uuid
from collections.abc import Iterator

import docker
import docker.errors
import docker.models.containers
import pytest

from kiss.agents.sorcar.docker_manager import ATTACH_PREFIX, DockerManager
from kiss.agents.sorcar.relentless_agent import container_limits_line
from kiss.tests.agents.sorcar.docker_test_containers import is_docker_available, sleeping_container

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not is_docker_available(), reason="Docker daemon is not running"),
]


def _docker_client(stack: contextlib.ExitStack) -> docker.DockerClient:
    """Return a Docker client that *stack* closes once its containers are removed."""
    client = docker.from_env()
    stack.callback(client.close)
    return client


@pytest.fixture
def containers() -> Iterator[
    tuple[docker.models.containers.Container, docker.models.containers.Container]
]:
    """A running container (no declared working directory) and one with ``/opt``."""
    with contextlib.ExitStack() as stack:
        client = _docker_client(stack)
        plain = sleeping_container(stack, client, name=f"kiss-attach-{uuid.uuid4().hex[:8]}")
        with_workdir = sleeping_container(stack, client, working_dir="/opt")
        yield plain, with_workdir


def test_attach_by_id_uses_root_when_image_declares_no_workdir(containers) -> None:
    plain, _ = containers
    manager = DockerManager(ATTACH_PREFIX + plain.id)
    assert manager.attached_container == plain.id
    with manager as mgr:
        assert mgr.container is not None and mgr.container.id == plain.id
        assert mgr.workdir == "/"
        assert mgr.host_shared_path is None
        assert "hello" in mgr.Bash("echo hello", "greet")
        assert mgr.Bash("pwd", "cwd").splitlines()[0] == "/"
    assert manager.container is None
    plain.reload()
    assert plain.status == "running"


def test_attach_by_name_uses_the_containers_workdir(containers) -> None:
    plain, with_workdir = containers
    with DockerManager(f"{ATTACH_PREFIX}{plain.name}") as by_name:
        assert by_name.container is not None and by_name.container.id == plain.id
    with DockerManager(ATTACH_PREFIX + with_workdir.id) as mgr:
        assert mgr.workdir == "/opt"
        assert mgr.Bash("pwd", "cwd").splitlines()[0] == "/opt"
    with_workdir.reload()
    assert with_workdir.status == "running"


def test_resource_limits_report_the_containers_cpu_and_memory_caps(containers) -> None:
    """``nproc`` in a capped container shows the host; the limits come from its config."""
    plain, _ = containers
    with contextlib.ExitStack() as stack:
        client = _docker_client(stack)
        nano = sleeping_container(stack, client, nano_cpus=10**9, mem_limit="2g")
        quota = sleeping_container(stack, client, cpu_quota=150000)  # default period
        with DockerManager(f"{ATTACH_PREFIX}{nano.id}") as mgr:
            assert mgr.resource_limits() == (1.0, 2 * 2**30)
            line = container_limits_line(*mgr.resource_limits())
        assert line.startswith("- Container limits: 1 CPU and 2 GiB of memory. `nproc`")
        with DockerManager(f"{ATTACH_PREFIX}{quota.id}") as mgr:
            assert mgr.resource_limits() == (1.5, None)
            assert container_limits_line(*mgr.resource_limits()).startswith(
                "- Container limits: 1.5 CPUs. "
            )
        with DockerManager(ATTACH_PREFIX + plain.id) as mgr:
            assert mgr.resource_limits() == (None, None)
            assert container_limits_line(*mgr.resource_limits()) == ""
        assert DockerManager(ATTACH_PREFIX + plain.id).resource_limits() == (None, None)


def test_attach_to_unknown_container_fails_loudly() -> None:
    manager = DockerManager(ATTACH_PREFIX + "no-such-container-" + uuid.uuid4().hex)
    with pytest.raises(docker.errors.NotFound):
        manager.open()
    assert manager.container is None
    manager.close()  # nothing to close, nothing to remove


def test_streaming_bash_timeout_returns_output_so_far(containers) -> None:
    """A timed-out streamed command reports the output it produced before the deadline."""
    plain, _ = containers
    streamed: list[str] = []
    with DockerManager(ATTACH_PREFIX + plain.id) as mgr:
        mgr.stream_callback = streamed.append
        # Ten seconds leave a loaded machine's exec time to start and print; the
        # command itself blocks for good.
        result = mgr.Bash("echo started; tail -f /dev/null; echo never", "slow",
                          timeout_seconds=10)
        silent = mgr.Bash("sleep 5", "silent", timeout_seconds=1)
    assert result.startswith(
        "Error: command timed out after 10s and was killed. Output before the timeout:"
    )
    assert "started" in result and "never" not in result
    assert silent == "Error: command timed out after 1s"
    assert "started\n" in "".join(streamed)

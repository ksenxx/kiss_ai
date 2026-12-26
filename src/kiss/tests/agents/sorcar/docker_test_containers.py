# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Container bookkeeping for Docker tests that share the daemon with other work.

The Docker daemon on a developer or CI machine is not exclusive to the test
run: benchmarks, other tasks and concurrently running pytest processes start
and remove their own containers at the same time.  A test that snapshots
``client.containers.list(all=True)`` before and after its own
``DockerManager.open()`` therefore sees foreign containers in the
difference, and a teardown that force-removes "anything new" kills work it
does not own.  ``containers.list()`` also inspects each listed container,
so a foreign container removed between the two calls raises
``docker.errors.NotFound`` in the middle of the test's teardown.

``DockerManager.open()`` stamps every container it starts with the
:data:`~kiss.agents.sorcar.docker_manager.OWNER_LABEL` label valued
``host:pid`` of the starting process, so every helper here restricts itself
to the containers this pytest process started and lists them sparsely (no
per-container inspect).  Docker tests in concurrent pytest processes thus
never count or remove each other's containers.
"""

from __future__ import annotations

import math
import time
from contextlib import ExitStack, closing
from typing import Any

import docker
import docker.errors
import docker.models.containers

from kiss.agents.sorcar.docker_manager import OWNER_LABEL, DockerManager, owner_label_value

IMAGE = "python:3.11-slim"


def is_docker_available() -> bool:
    """Return True when a Docker daemon answers a ping within 5 s, for skip markers."""
    try:
        with closing(docker.from_env(timeout=5)) as client:
            client.ping()
        return True
    except Exception:
        return False


def image_container_ids(client: docker.DockerClient) -> set[str]:
    """Return the ids of every container, running or not, this process started.

    Args:
        client: The Docker client to query.

    Returns:
        The container ids, filtered by the owner label so containers of
        other processes on the same daemon are never counted.
    """
    containers = client.containers.list(
        all=True, sparse=True, filters={"label": f"{OWNER_LABEL}={owner_label_value()}"},
    )
    return {container.id for container in containers if container.id}


def sha256_in(env: DockerManager, path: str) -> str:
    """Return the SHA-256 hex digest the container of *env* computes for *path*."""
    return env.Bash(f"sha256sum {path}", "hash").split()[0]


def count_processes_script(needle_head: str, needle_tail: str) -> str:
    """Return a shell script counting container processes by command line.

    Reads /proc directly because the slim image ships no ``ps``.  The
    needle is passed in two pieces and spliced inside the script so the
    script's own command line (which is itself a container process)
    never matches.

    Args:
        needle_head: First half of the command-line needle.
        needle_tail: Second half of the command-line needle.

    Returns:
        A script printing the number of matching processes.
    """
    return (
        "count=0\n"
        "for d in /proc/[0-9]*; do\n"
        # ``2>`` before ``<``: a process gone since the glob listed it prints no error
        # line that could land after the count.
        '  args=$(tr "\\0" " " 2>/dev/null < "$d/cmdline")\n'
        f'  case "$args" in *"{needle_head}""{needle_tail}"*) count=$((count + 1));; esac\n'
        "done\n"
        "echo $count"
    )


def wait_until_no_process(
    env: DockerManager, needle_head: str, needle_tail: str, seconds: float = 20.0,
) -> str:
    """Poll the container of *env* until no process matches the needle, *seconds* at most.

    A probe gets what is left of *seconds*, in the whole seconds ``Bash``
    takes, not its default of 30.

    Args:
        env: The manager whose container is asked.
        needle_head: First half of the command-line needle.
        needle_tail: Second half of the command-line needle.
        seconds: How long to poll.

    Returns:
        The last line of the last probe: ``"0"`` once no process matches,
        otherwise the count (or the error text) seen last, for the
        failure message of the caller.
    """
    script = count_processes_script(needle_head, needle_tail)
    deadline = time.monotonic() + seconds
    count = ""
    while (remaining := deadline - time.monotonic()) > 0:
        output = env.Bash(script, "count leftover processes", timeout_seconds=math.ceil(remaining))
        count = output.strip().rpartition("\n")[2]
        if count == "0":
            break
        time.sleep(0.5)
    return count


def remove_new_image_containers(client: docker.DockerClient, before: set[str]) -> None:
    """Force-remove every container of this process that is not in ``before``.

    Args:
        client: The Docker client to act through.
        before: The ids returned by :func:`image_container_ids` before the
            test started; those containers are left alone.
    """
    for container_id in image_container_ids(client) - before:
        try:
            client.api.remove_container(container_id, force=True)
        except Exception:
            pass


def sleeping_container(
    stack: ExitStack, client: docker.DockerClient, **options: Any,
) -> docker.models.containers.Container:
    """Start a labelled ``sleep infinity`` container of :data:`IMAGE` that *stack* removes.

    The image is pulled when missing.  The removal of every container this
    process creates from here on is registered before the container is created,
    so a failed start, a lost create response or a later failed setup leaks
    nothing: the owner label finds a container whose handle never arrived.

    Args:
        stack: The exit stack that removes the container.
        client: The Docker client to act through.
        **options: Further ``containers.create`` options (``name``, ``working_dir``).

    Returns:
        The started container.
    """
    try:
        client.images.get(IMAGE)
    except docker.errors.ImageNotFound:
        client.images.pull(IMAGE)
    stack.callback(remove_new_image_containers, client, image_container_ids(client))
    container = client.containers.create(
        IMAGE, command="sleep infinity", labels={OWNER_LABEL: owner_label_value()}, **options,
    )
    container.start()
    return container

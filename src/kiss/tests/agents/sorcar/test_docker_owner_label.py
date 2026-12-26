# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``DockerManager.open()`` labels its containers with the starting process.

Regression for the 2026-09-23 full-suite run: the Docker tests of the main
pytest set and of the ``slow`` set ran in concurrent pytest processes, and
the test helpers identified "their" containers by image alone.  One
process's teardown force-removed another process's running container
(``test_docker_run_commands_parallel``: ``No such container`` on exec) and
the lifecycle tests counted the other process's containers as leaks
(``extra containers started``).

The manager now stamps every container it starts with ``kiss.owner=host:pid``
and the helpers filter by that label, so this test checks the contract end
to end across two real processes: a container started by a child Python
process is invisible to this process's bookkeeping, while this process's
own container is counted and removed.
"""

from __future__ import annotations

import select
import subprocess
import sys
from collections.abc import Iterator
from contextlib import closing, suppress

import docker
import docker.errors
import pytest

from kiss.agents.sorcar.docker_manager import OWNER_LABEL, DockerManager, owner_label_value
from kiss.tests.agents.sorcar.docker_test_containers import (
    IMAGE,
    image_container_ids,
    is_docker_available,
    remove_new_image_containers,
)
from kiss.tests.conftest import source_pinned_env

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not is_docker_available(), reason="Docker daemon is not running"),
]

#: Starts a container from a second process once a line arrives on its
#: standard input, prints its id as the only line of its standard output
#: (anything else it prints goes to standard error), and stays alive until
#: its standard input ends; the container is left running so the parent can
#: inspect it.
_CHILD_SCRIPT = f"""
import os
import sys
from kiss.agents.sorcar.docker_manager import DockerManager
out = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)
sys.stdin.readline()
mgr = DockerManager({IMAGE!r}, mount_shared_volume=False)
mgr.open()
out.write(mgr.container.id + "\\n")
out.flush()
sys.stdin.read()
"""


@pytest.fixture
def foreign_container_id() -> Iterator[str]:
    """The id of a container that another Python process started and owns.

    The cleanup removes the container whose id the child printed.  When
    the child timed out, failed or printed no id, it removes the containers
    carrying the child's owner label (the label is on a container from its
    creation on) that did not carry it before the child was let open its
    own: those were left by an earlier process with the same pid and are
    not the test's.  The child is neither let exit nor reaped before the
    cleanup, so no other process can take its pid, and with it the label,
    in between.
    """
    with closing(docker.from_env()) as client, subprocess.Popen(
        [sys.executable, "-c", _CHILD_SCRIPT], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, env=source_pinned_env(),
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None
        filters: dict[str, str | list[str] | bool] = {
            "label": f"{OWNER_LABEL}={owner_label_value().rsplit(':', 1)[0]}:{proc.pid}",
            "ancestor": IMAGE,
        }
        try:
            stale = {c.id for c in client.containers.list(all=True, sparse=True, filters=filters)}
            container_id = ""
            try:
                proc.stdin.write("\n")
                proc.stdin.flush()
                if select.select([proc.stdout], [], [], 300)[0]:
                    container_id = proc.stdout.readline().strip()
                assert container_id, "the child printed no container id"
                yield container_id
            finally:
                if container_id:
                    doomed = [container_id]
                else:
                    listed = client.containers.list(all=True, sparse=True, filters=filters)
                    doomed = [c.id for c in listed if c.id and c.id not in stale]
                for doomed_id in doomed:
                    with suppress(docker.errors.NotFound):
                        client.api.remove_container(doomed_id, force=True)
        finally:
            proc.kill()  # the Popen's exit then reaps it


def test_open_labels_container_with_this_process(
    foreign_container_id: str, request: pytest.FixtureRequest,
) -> None:
    """A container this process opens carries ``kiss.owner=host:pid``; a
    container another process opened carries that process's value."""
    client = docker.from_env()
    request.addfinalizer(client.close)
    before = image_container_ids(client)
    mgr = DockerManager(IMAGE, mount_shared_volume=False)
    try:
        mgr.open()
        assert mgr.container is not None
        own = client.containers.get(mgr.container.id or "")
        assert own.labels[OWNER_LABEL] == owner_label_value()
        foreign = client.containers.get(foreign_container_id)
        foreign_owner = foreign.labels[OWNER_LABEL]
        assert foreign_owner != owner_label_value()
        assert foreign_owner.rsplit(":", 1)[0] == owner_label_value().rsplit(":", 1)[0]
        assert foreign_owner.rsplit(":", 1)[1].isdigit()
    finally:
        mgr.close()
        remove_new_image_containers(client, before)


def test_helpers_ignore_containers_of_other_processes(
    foreign_container_id: str, request: pytest.FixtureRequest,
) -> None:
    """``image_container_ids`` counts only this process's containers and
    ``remove_new_image_containers`` leaves the foreign container running."""
    client = docker.from_env()
    request.addfinalizer(client.close)
    before = image_container_ids(client)
    assert foreign_container_id not in before
    mgr = DockerManager(IMAGE, mount_shared_volume=False)
    try:
        mgr.open()
        assert mgr.container is not None and mgr.container.id
        own_id = mgr.container.id
        started = image_container_ids(client) - before
        assert started == {own_id}
        # The helper, not mgr.close(), must remove the container this
        # process started and nothing else.
        remove_new_image_containers(client, before)
        assert own_id not in image_container_ids(client)
        with pytest.raises(docker.errors.NotFound):
            client.containers.get(own_id)
        assert client.containers.get(foreign_container_id).status == "running"
    finally:
        # Failure-safe cleanup that does not depend on the helper under
        # test; a no-op after the helper already removed the container.
        mgr.close()

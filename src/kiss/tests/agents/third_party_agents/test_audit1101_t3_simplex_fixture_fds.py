"""The SimpleX test server fixture releases every descriptor it opened.

``websockets.sync.server.Server`` (15.x) allocates a POSIX shutdown pipe in
its constructor and ``shutdown()`` only writes to it, so a fixture that
merely shuts the server down and joins its thread leaked two pipe fds per
test.  Three fixture lifecycles here must leave the process's descriptor
table as it was.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

import pytest

from kiss.tests.agents.third_party_agents.test_simplex_agent import simplex_server

_FD_DIR = Path("/proc/self/fd")


def _open_fds() -> dict[int, str]:
    """Return ``{fd: target}`` for the descriptors of this process, the kernel's own files left out.

    A thread that an earlier test of the process left reads those now
    and then: the sampler of the machine's load (``machine_load``) has
    ``/proc/stat``, ``/proc/meminfo`` or ``/proc/diskstats`` open for a
    moment every few seconds.  The fixture opens pipes and sockets.
    """
    found: dict[int, str] = {}
    for entry in _FD_DIR.iterdir():
        try:
            target = os.readlink(entry)
        except FileNotFoundError:
            continue
        if not target.startswith(("/proc/", "/sys/")):
            found[int(entry.name)] = target
    return found


@pytest.mark.skipif(not _FD_DIR.is_dir(), reason="needs /proc/self/fd accounting")
def test_fixture_lifecycle_leaves_no_descriptor_behind() -> None:
    """Starting and stopping the fixture three times adds no fd, pipe or otherwise."""
    start_server = simplex_server.__wrapped__  # type: ignore[attr-defined]
    gc.collect()
    before = _open_fds()
    for _ in range(3):
        lifecycle = start_server()
        try:
            assert next(lifecycle).startswith("ws://127.0.0.1:")
        finally:
            lifecycle.close()
    gc.collect()
    # A kernel file that is open at this listing, as the load sampler's are, is not the fixture's.
    with open("/proc/self/stat", "rb"):
        # By target too: a leaked pipe or socket may reuse a number closed meanwhile.
        leaked = {fd: target for fd, target in _open_fds().items() if before.get(fd) != target}
    assert leaked == {}

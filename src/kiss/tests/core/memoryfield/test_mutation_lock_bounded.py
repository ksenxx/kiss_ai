# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A memory write or delete waits a bounded time for ``<root>.lock``.

``MemoryDir._mutation_lock`` took the memory's cross-process lock with
no timeout: a ``flock`` blocking in C that a wedged holder (a sync
script stuck on a network filesystem, a daemon paused in a debugger)
kept forever, and that the task's Stop could not interrupt.  The wait
is now bounded by ``pages.MUTATION_LOCK_TIMEOUT`` and the tools turn
the ``TimeoutError`` into an ``Error:`` reply for the agent.

The tests hold the lock themselves through a second open file
description, which excludes the tool exactly as another process would,
with the bound lowered so the suite stays fast.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from kiss.core.file_lock import exclusive_file_lock
from kiss.core.memoryfield import pages
from kiss.core.memoryfield.index import hashed_embedding
from kiss.core.memoryfield.tools import MemoryTools
from kiss.tests.core.memoryfield.support import Worker


def _call_while_locked(tools: MemoryTools, fn: Callable[..., Any], *args: str) -> Any:
    """Call *fn* on a thread while the memory lock is held; return what it returned.

    It must end within 5 s of the lock taken; what it raised is raised here.
    """
    with exclusive_file_lock(Path(f"{tools.memory.root}.lock")):
        worker = Worker(fn, *args)
        worker.join(5)
        finished = not worker.is_alive()
    worker.join(30)  # with the lock let go, a call that waited without a bound ends too
    assert finished, "the call was still waiting for the lock"
    return worker.result(0)


@pytest.fixture
def tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MemoryTools:
    monkeypatch.setattr(pages, "MUTATION_LOCK_TIMEOUT", 1.0)
    return MemoryTools(tmp_path / "memory", embed=hashed_embedding)


def test_memory_write_reports_a_lock_it_could_not_get(tools: MemoryTools) -> None:
    reply = _call_while_locked(tools, tools.memory_write, "p", "body")
    assert reply.startswith("Error:") and "still locked by another process" in reply
    assert not tools.memory.page_path("p").exists()


def test_memory_delete_reports_a_lock_it_could_not_get(tools: MemoryTools) -> None:
    tools.memory_write("p", "body")
    reply = _call_while_locked(tools, tools.memory_delete, "p")
    assert reply.startswith("Error:") and "still locked by another process" in reply
    assert tools.memory.page_path("p").exists()
    assert tools.memory_delete("p") == "Deleted p."


def test_index_sync_reports_a_lock_it_could_not_get(tools: MemoryTools) -> None:
    """A sync writes its rows under the same lock, and waits no longer for it."""
    tools.memory.write("p", "body")  # a page the index does not hold yet
    with pytest.raises(TimeoutError, match="still locked by another process"):
        _call_while_locked(tools, tools.index.sync)
    assert tools.index.count() == 0
    assert tools.index.sync().added == 1

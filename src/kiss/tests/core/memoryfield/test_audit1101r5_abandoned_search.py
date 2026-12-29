# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""A memory search abandoned by a Stop leaves no ``import numpy`` running behind it.

``MemoryTools.search`` leaves its sync-and-search worker running when
the task thread is stopped (``cancel`` set, pool shut down without a
join).  The worker used to import numpy itself, lazily, seconds later on
a pool thread, in the background of whatever the process did next.  In
the test suite that half-initialised ``numpy`` module was found by
``pytest.approx`` (which reads ``sys.modules`` without the import lock)
and failed an unrelated pricing test with ``partially initialized module
'numpy' has no attribute 'isscalar'``.

The index now needs numpy as soon as it writes a row (the 1-bit codes),
so the task thread imports it, whole, before it starts a worker; and a
worker whose search was cancelled still returns when its sync ends.

The scenario runs in a fresh interpreter so that the import is
observable: nothing has imported numpy before the search (an agent that
never searches does not pay for it), and it is complete by the time the
worker embeds its first page.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from kiss.core.memoryfield.index import hashed_embedding
from kiss.core.memoryfield.tools import MemoryTools
from kiss.tests.lock_injection import ignore_thread_interrupt, inject

EMBEDDING = threading.Event()
RELEASE = threading.Event()


def held_embedding(text: str) -> list[float]:
    """The offline hashed embedding: signals :data:`EMBEDDING`, then waits for :data:`RELEASE`."""
    EMBEDDING.set()
    RELEASE.wait(60)
    return hashed_embedding(text)


def _pool_threads() -> list[str]:
    return [
        t.name for t in threading.enumerate()
        if t.name.startswith("ThreadPoolExecutor") and t.is_alive()
    ]


def _numpy_is_whole() -> bool:
    """Whether numpy is in ``sys.modules`` and its import has finished."""
    module = sys.modules.get("numpy")
    # ``_initializing`` is how the import system marks a module still being executed.
    return module is not None and not getattr(module.__spec__, "_initializing", False)


def run_child(root: str) -> None:
    """Stop a first search inside its sync's embedding, wait out the abandoned worker, report."""
    threading.excepthook = ignore_thread_interrupt
    tools = MemoryTools(Path(root) / "memory", embed=held_embedding)
    tools.memory.write("page", "a page the first search has to embed")
    before_search = "numpy" in sys.modules
    outcome: list[object] = []

    def call() -> None:
        try:
            outcome.append(tools.memory_search("a page"))
        except BaseException as e:  # noqa: BLE001 - the injected interrupt is the point
            outcome.append(e)

    worker = threading.Thread(target=call, daemon=True)
    worker.start()
    try:
        assert EMBEDDING.wait(30), "the search never started embedding"
        whole = _numpy_is_whole()
        assert inject(worker) == 1
        worker.join(5.0)
        assert not worker.is_alive(), "the stop did not land while the sync ran"
    finally:
        RELEASE.set()
    assert isinstance(outcome[0], KeyboardInterrupt), outcome
    # The abandoned pool workers finish their embedding and exit.
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline and _pool_threads():
        time.sleep(0.05)
    print(json.dumps({
        "pool_threads": _pool_threads(),
        "numpy_before_search": before_search,
        "numpy_whole_when_embedding": whole,
    }))


def test_a_stopped_search_leaves_no_import_running(tmp_path: Path) -> None:
    # Imported here: the child imports this module, and the conftest imports numpy.
    from kiss.tests.conftest import source_pinned_env

    completed = subprocess.run(
        [
            sys.executable, "-c", f"import sys, {__name__} as m; m.run_child(sys.argv[1])",
            str(tmp_path),
        ],
        capture_output=True, text=True, timeout=120, check=False, env=source_pinned_env(),
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report == {
        "pool_threads": [],
        "numpy_before_search": False,
        "numpy_whole_when_embedding": True,
    }

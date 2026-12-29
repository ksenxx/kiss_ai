# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""How ``MemoryTools.search`` waits for its sync-and-search workers.

* A Stop lands while the index sync runs.  ``search`` ran each memory's
  sync-and-search on a ``ThreadPoolExecutor`` and waited with
  ``future.result()`` and ``shutdown(wait=True)``, unbounded waits in C
  where the runner's injected ``KeyboardInterrupt`` cannot land, so a
  first-time index build made ``memory_search``, ``memory_pull`` and
  ``recall`` deaf to Stop.  The task thread now waits in short polled
  slices and leaves the pool without joining it.
* A stopped search's abandoned worker starts no further embedding batch
  (``VectorIndex.sync`` had no stop check between batches, and interpreter
  exit joins pool threads), and does not search again once it has indexed
  the pages its first search found changed.
* A tool panel Stop is honoured at the next wait slice
  (``tool_interrupt.result_interruptible``), without the watchdog's forced
  injection.
* A worker whose own failure is a ``TimeoutError`` (``socket.timeout`` is
  that class) does not turn the polled wait into an endless busy loop.

:class:`GatedEmbedding` holds the first sync batch until the test releases
it, so every Stop is delivered while a sync is known to be running.
"""

from __future__ import annotations

import socket
import threading
from pathlib import Path

import pytest

from kiss.core import tool_interrupt
from kiss.core.memoryfield import index as index_module
from kiss.core.memoryfield.index import (
    EMBED_BATCH_INPUTS,
    Embedder,
    VectorIndex,
    hashed_embedding,
)
from kiss.core.memoryfield.tools import MemoryTools
from kiss.tests.core.memoryfield.support import CallCount
from kiss.tests.lock_injection import ignore_thread_interrupt, inject

QUERY = "note about the build"
SAFETY_SECONDS = 30.0


class GatedEmbedding:
    """Hashed embeddings whose first sync batch waits for :attr:`release`."""

    def __init__(self) -> None:
        self.batches: list[int] = []
        self.batch_started = threading.Event()
        self.release = threading.Event()
        self.expired = False
        self.worker: threading.Thread | None = None

    def __call__(self, text: str) -> list[float]:
        """Embed one text (the search query) at once."""
        return hashed_embedding(text)

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Embed one sync batch, recording its size; the first one waits for the release."""
        self.batches.append(len(texts))
        if not self.batch_started.is_set():
            self.worker = threading.current_thread()
            self.batch_started.set()
            # finish() fails the test on expiry: a caller that waited for this batch
            # instead of leaving while it was held must not pass.
            self.expired = not self.release.wait(SAFETY_SECONDS)
        return [hashed_embedding(text) for text in texts]

    def finish(self, task: threading.Thread) -> None:
        """Release the held batch, join the caller and the sync worker (and its query one).

        Fails if the worker outlived its join or the held batch's gate expired
        before the test released it.
        """
        self.release.set()
        task.join(SAFETY_SECONDS)
        if self.worker is not None:
            self.worker.join(SAFETY_SECONDS)
            assert not self.worker.is_alive(), "the sync worker never ended"
        assert not self.expired, "the held batch's gate expired before the test released it"


def _tools(root: Path, embed: Embedder, pages: int) -> MemoryTools:
    tools = MemoryTools(root, embed=embed)
    for i in range(pages):
        tools.memory.write(f"page-{i}", f"note number {i} about the build")
    return tools


def _call_into(tools: MemoryTools, tool: str, outcome: list[object]) -> None:
    try:
        outcome.append(getattr(tools, tool)(QUERY))
    except BaseException as e:  # noqa: BLE001 - the stop or the worker's error is the point
        outcome.append(e)


def _start(tools: MemoryTools, tool: str, outcome: list[object]) -> threading.Thread:
    task = threading.Thread(target=_call_into, args=(tools, tool, outcome), daemon=True)
    task.start()
    return task


@pytest.mark.parametrize("tool", ["memory_search", "memory_pull", "recall"])
def test_stop_lands_while_the_sync_runs(
    tmp_path: Path, tool: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(threading, "excepthook", ignore_thread_interrupt)
    embedding = GatedEmbedding()
    tools = _tools(tmp_path / "memory", embedding, 1)
    outcome: list[object] = []
    task = _start(tools, tool, outcome)
    try:
        assert embedding.batch_started.wait(SAFETY_SECONDS), "the sync never started"
        assert inject(task) == 1
        task.join(SAFETY_SECONDS)
        assert not embedding.release.is_set()
        assert not task.is_alive(), "the stop did not land while the sync ran"
        assert isinstance(outcome[0], KeyboardInterrupt)
    finally:
        embedding.finish(task)


def test_a_stopped_search_starts_no_further_embedding_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(threading, "excepthook", ignore_thread_interrupt)
    embedding = GatedEmbedding()
    # Each page sends two inputs (its own text and its one statement): one full batch and 20.
    tools = _tools(tmp_path / "memory", embedding, EMBED_BATCH_INPUTS // 2 + 10)
    outcome: list[object] = []
    task = _start(tools, "memory_search", outcome)
    try:
        assert embedding.batch_started.wait(SAFETY_SECONDS), "the first batch never started"
        assert inject(task) == 1
        task.join(SAFETY_SECONDS)
        assert not task.is_alive() and isinstance(outcome[0], KeyboardInterrupt)
    finally:
        embedding.finish(task)
    assert embedding.worker is not None
    assert not embedding.worker.is_alive(), "the abandoned worker kept building the index"
    assert embedding.batches == [EMBED_BATCH_INPUTS]
    # The batch in flight was kept; the next search embeds only the rest.
    assert "page-" in tools.memory_search(QUERY)
    assert embedding.batches == [EMBED_BATCH_INPUTS, 20]


def test_a_search_stopped_while_it_indexes_a_changed_page_does_not_search_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(threading, "excepthook", ignore_thread_interrupt)
    monkeypatch.setattr(index_module, "FULL_PASS_FREE_SECONDS", 0.0)  # no pass is free
    monkeypatch.setattr(index_module, "FULL_PASS_INTERVAL", 1e9)
    embedding = GatedEmbedding()
    embedding.batch_started.set()  # no batch is held while the index is built
    tools = _tools(tmp_path / "memory", embedding, 1)
    assert "page-0" in tools.memory_search(QUERY) and not tools.index.full_pass_due()
    # Saved by an editor: the next search finds the page by its old row and indexes it again.
    tools.memory.page_path("page-0").write_text("the build note, edited", encoding="utf-8")
    embedding.batch_started.clear()
    searches = CallCount(VectorIndex.search.__code__)
    outcome: list[object] = []
    previous_profile = threading.getprofile()
    threading.setprofile(searches)  # of the threads started from here on: the search's worker
    task = _start(tools, "memory_search", outcome)
    try:
        assert embedding.batch_started.wait(SAFETY_SECONDS), "the changed page was never embedded"
        assert inject(task) == 1
        task.join(SAFETY_SECONDS)
        assert not task.is_alive() and isinstance(outcome[0], KeyboardInterrupt)
    finally:
        threading.setprofile(previous_profile)
        embedding.finish(task)
    assert embedding.worker is not None and not embedding.worker.is_alive()
    # The worker searched once, before it found the page changed, and not again once stopped.
    assert searches.count == 1 and len(embedding.batches) == 2
    # The batch in flight was kept: the next search embeds nothing and finds the page as edited.
    assert "page-0" in tools.memory_search(QUERY) and len(embedding.batches) == 2


def _tool_call_into(tools: MemoryTools, box: dict[str, object]) -> None:
    """Run ``memory_search`` as a registered tool call, the way the agent does."""
    token = tool_interrupt.new_tool_call("memory_search")
    box["token"] = token
    tool_interrupt.register_tool_call(token)
    try:
        box["result"] = tools.memory_search(QUERY)
    except BaseException as e:  # noqa: BLE001 - the interrupt is the point
        box["result"] = e
    finally:
        tool_interrupt.end_tool_call(token)
        tool_interrupt.unregister_tool_call(token)


def test_a_tool_panel_stop_is_honoured_without_forced_injection(tmp_path: Path) -> None:
    embedding = GatedEmbedding()
    tools = _tools(tmp_path / "memory", embedding, 1)
    box: dict[str, object] = {}
    task = threading.Thread(target=_tool_call_into, args=(tools, box), daemon=True)
    task.start()
    try:
        assert embedding.batch_started.wait(SAFETY_SECONDS), "the embedding batch never started"
        assert task.ident is not None
        assert tool_interrupt.interrupt_tool_call(task.ident, "memory_search")
        task.join(SAFETY_SECONDS)
        assert not embedding.release.is_set()
        assert not task.is_alive()
        assert isinstance(box["result"], tool_interrupt.ToolCallInterrupted)
        token = box["token"]
        assert isinstance(token, tool_interrupt.ToolCallToken)
        assert not token.injected, "the Stop needed the watchdog's forced injection"
    finally:
        embedding.finish(task)


def embedding_over_a_silent_socket(text: str) -> list[float]:
    """An embedding request to a server that never answers: times out on the read."""
    ours, theirs = socket.socketpair()
    try:
        ours.settimeout(0.01)
        ours.recv(1)  # raises TimeoutError (socket.timeout) after 10 ms
    finally:
        ours.close()
        theirs.close()
    raise AssertionError("the silent socket answered")


@pytest.mark.parametrize("tool", ["memory_search", "memory_pull", "recall"])
def test_a_workers_own_timeout_error_ends_the_wait(tmp_path: Path, tool: str) -> None:
    tools = _tools(tmp_path / "memory", embedding_over_a_silent_socket, 1)
    outcome: list[object] = []
    task = _start(tools, tool, outcome)
    task.join(SAFETY_SECONDS)
    assert not task.is_alive(), f"{tool} never returned after its worker timed out"
    if tool == "recall":
        assert outcome == [""], "recall did not fall back to empty"
    else:
        assert isinstance(outcome[0], TimeoutError)

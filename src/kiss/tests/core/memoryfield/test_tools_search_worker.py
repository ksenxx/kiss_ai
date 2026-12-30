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
* A search waits for the sync of a memory ``SYNC_SECONDS`` at most.  On
  2026-12-29 a memory that had received 9,231 pages without their index
  rows was embedded for 8 minutes before the first model call of a task,
  which looked stuck.  The sync now goes on in the background, the search
  finds what is indexed by then and says that pages are missing, a search
  made meanwhile does not wait, and only a Stop of a search that still
  waits for the sync it started ends it.

:class:`GatedEmbedding` holds the first sync batch until the test releases
it, so every Stop is delivered while a sync is known to be running.
"""

from __future__ import annotations

import functools
import socket
import threading
import time
from pathlib import Path

import pytest

from kiss.core import tool_interrupt
from kiss.core.memoryfield import index as index_module
from kiss.core.memoryfield import tools as tools_module
from kiss.core.memoryfield.index import (
    EMBED_BATCH_INPUTS,
    Embedder,
    VectorIndex,
    hashed_embedding,
)
from kiss.core.memoryfield.tools import RECALL_HEADING, MemoryTools
from kiss.tests.conftest import wait_for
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


def _while_the_sync_is_held(
    tools: MemoryTools, tool: str, embedding: GatedEmbedding
) -> list[object]:
    """What *tool*, and a ``memory_search`` made after it, return while a sync batch is held.

    The gate is armed first, so the next sync batch is held; it is released, and the
    sync joined, before this returns.
    """
    embedding.release.clear()
    embedding.batch_started.clear()
    outcome: list[object] = []
    task = _start(tools, tool, outcome)
    try:
        task.join(SAFETY_SECONDS / 3)
        assert not task.is_alive(), f"{tool} waited for the whole sync"
        assert embedding.batch_started.wait(SAFETY_SECONDS) and not embedding.release.is_set()
        # A search made while the sync goes on neither waits for it nor starts another.
        batches = list(embedding.batches)
        outcome.append(tools.memory_search(""))
        assert embedding.batches == batches
    finally:
        embedding.finish(task)
    return outcome


@pytest.mark.parametrize("tool", ["memory_search", "memory_pull", "recall"])
def test_a_search_leaves_a_long_sync_to_the_background(
    tmp_path: Path, tool: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools_module, "SYNC_SECONDS", 0.2)
    indexing = tools_module.INDEXING_NOTE.format(memories="general")
    embedding = GatedEmbedding()
    tools = _tools(tmp_path / "memory", embedding, 1)
    # No page is indexed yet: the search does not wait for the index to be built.
    nothing = RECALL_HEADING if tool == "recall" else "No matches."
    assert _while_the_sync_is_held(tools, tool, embedding) == [
        f"{nothing}\n\n{indexing}", f"No matches.\n\n{indexing}",
    ]
    # The sync went on without the search: its page is found, and none is said to be missing.
    assert "page-0" in tools.memory_search(QUERY) and embedding.batches == [2]
    # A page written since is held in turn: the search finds the page that is indexed.
    tools.memory.write("page-1", "another note about the build")
    found, no_match = _while_the_sync_is_held(tools, tool, embedding)
    assert isinstance(found, str) and "page-0" in found and "page-1" not in found
    assert found.endswith(f"\n{indexing}") and no_match == f"No matches.\n\n{indexing}"
    whole = getattr(tools, tool)(QUERY)
    assert "page-1" in whole and indexing not in whole and embedding.batches == [2, 2]


class GatedQuery(GatedEmbedding):
    """Gated embeddings whose first query waits for :attr:`query_release` as well."""

    def __init__(self) -> None:
        super().__init__()
        self.query_started = threading.Event()
        self.query_release = threading.Event()
        self.query_expired = False

    def __call__(self, text: str) -> list[float]:
        """Embed one text; the first one, the first search's query, waits for its release."""
        if not self.query_started.is_set():
            self.query_started.set()
            self.query_expired = not self.query_release.wait(SAFETY_SECONDS)
        return hashed_embedding(text)


def _synced_once(tools: MemoryTools, embedding: GatedEmbedding) -> bool:
    """Whether the one sync of the general memory of *tools* so far embedded its batch and ended."""
    return embedding.batches == [2] and tools.index.path not in tools_module._SYNCS


@pytest.mark.parametrize("tool", ["memory_search", "memory_pull", "recall"])
def test_a_sync_that_another_search_still_waits_for_is_not_reported(
    tmp_path: Path, tool: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A search that waited for its sync says no page is missing, whatever starts after it.

    Three sub-agents started together each searched the memory for their
    task; the one whose search ended while the sync of the next one's ran
    was told that the index was still being built (of an empty memory).
    """
    monkeypatch.setattr(tools_module, "SYNC_SECONDS", SAFETY_SECONDS)
    indexing = tools_module.INDEXING_NOTE.format(memories="general")
    embedding = GatedQuery()
    embedding.batch_started.set()  # the first search's sync is not held
    tools = _tools(tmp_path / "memory", embedding, 1)
    first: list[object] = []
    second: list[object] = []
    task = _start(tools, tool, first)
    other = None
    try:
        # The first search's sync is over; the search itself waits for its query's vector.
        assert embedding.query_started.wait(SAFETY_SECONDS), "the first search never asked"
        assert wait_for(functools.partial(_synced_once, tools, embedding)), "its sync never ended"
        # A second search starts a sync of its own, for a page written since, which is held.
        tools.memory.write("page-1", "another note about the build")
        embedding.batch_started.clear()
        other = _start(tools, "memory_search", second)
        assert embedding.batch_started.wait(SAFETY_SECONDS), "the second search did not sync"
        embedding.query_release.set()
        task.join(SAFETY_SECONDS)
        assert not task.is_alive() and not embedding.release.is_set()
        assert not embedding.query_expired, "the first search went on before the second one synced"
        assert "page-0" in str(first[0]) and indexing not in str(first[0])
    finally:
        embedding.query_release.set()
        embedding.release.set()
        if other is not None:
            other.join(SAFETY_SECONDS)
        embedding.finish(task)
    # The second search waited for its sync: it finds both pages, and none is said to be missing.
    assert "page-1" in str(second[0]) and indexing not in str(second[0])


class FailingFirstBatch(GatedEmbedding):
    """Gated embeddings whose held batch fails when it is released."""

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Embed one sync batch; the first one, held until the release, raises instead."""
        vectors = super().embed_many(texts)
        if len(self.batches) == 1:
            raise OSError("the embedding model is down")
        return vectors


def test_a_background_sync_that_fails_is_logged_and_the_next_search_syncs_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(tools_module, "SYNC_SECONDS", 0.2)
    embedding = FailingFirstBatch()
    tools = _tools(tmp_path / "memory", embedding, 1)
    _while_the_sync_is_held(tools, "memory_search", embedding)
    warnings = [r for r in caplog.records if r.name == tools_module.logger.name]
    assert len(warnings) == 1 and "was not brought up to date" in warnings[0].getMessage()
    assert "OSError: the embedding model is down" in caplog.text  # the owner's log: a traceback
    # No search was told of the failure: the next one syncs again, waits and finds the page.
    monkeypatch.setattr(tools_module, "SYNC_SECONDS", SAFETY_SECONDS)
    assert "page-0" in tools.memory_search(QUERY) and embedding.batches == [2, 2]


def test_a_failure_that_only_a_stopped_search_waits_for_is_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(threading, "excepthook", ignore_thread_interrupt)
    monkeypatch.setattr(tools_module, "SYNC_SECONDS", SAFETY_SECONDS)
    embedding = FailingFirstBatch()
    tools = _tools(tmp_path / "memory", embedding, 1)
    outcome: list[object] = []
    task = _start(tools, "memory_search", outcome)
    try:
        assert embedding.batch_started.wait(SAFETY_SECONDS), "the sync never started"
        assert inject(task) == 1
        task.join(SAFETY_SECONDS)
        assert not task.is_alive() and isinstance(outcome[0], KeyboardInterrupt)
    finally:
        embedding.finish(task)
    # The worker of the stopped search still waited for the sync, but nobody reads its result.
    warnings = [r for r in caplog.records if r.name == tools_module.logger.name]
    assert len(warnings) == 1 and "was not brought up to date" in warnings[0].getMessage()


def test_a_search_does_not_wait_for_a_sync_that_a_stop_is_ending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(threading, "excepthook", ignore_thread_interrupt)
    embedding = GatedEmbedding()
    tools = _tools(tmp_path / "memory", embedding, 1)
    outcome: list[object] = []
    task = _start(tools, "memory_search", outcome)
    try:
        assert embedding.batch_started.wait(SAFETY_SECONDS), "the sync never started"
        assert inject(task) == 1
        task.join(SAFETY_SECONDS)
        assert not task.is_alive() and isinstance(outcome[0], KeyboardInterrupt)
        # The stopped search's sync is still in its held batch: the next search runs its own.
        assert "page-0" in tools.memory_search(QUERY)
        assert not embedding.release.is_set() and embedding.batches == [2, 2]
    finally:
        embedding.finish(task)


class FailingSecondBatch(GatedEmbedding):
    """Gated embeddings whose second sync batch is held as well, and fails when it is released."""

    def __init__(self) -> None:
        super().__init__()
        self.second_started = threading.Event()
        self.second_release = threading.Event()
        self.second_worker: threading.Thread | None = None

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Embed one sync batch; the second one waits for its own release and then raises."""
        if len(self.batches) != 1:
            return super().embed_many(texts)
        self.batches.append(len(texts))
        self.second_worker = threading.current_thread()
        self.second_started.set()
        self.second_release.wait(SAFETY_SECONDS)
        raise OSError("the embedding model is down")


def _two_searches_wait(tools: MemoryTools) -> bool:
    """Whether two searches wait now for the sync of the general memory of *tools*."""
    sync = tools_module._SYNCS.get(tools.index.path)
    return sync is not None and len(sync.waiters) == 2


def test_a_search_syncs_again_when_a_stop_of_another_search_ended_the_sync_it_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(threading, "excepthook", ignore_thread_interrupt)
    monkeypatch.setattr(tools_module, "SYNC_SECONDS", 3.0)
    embedding = FailingSecondBatch()
    pages = EMBED_BATCH_INPUTS // 2 + 10  # two batches, as above: the first one is held
    tools = _tools(tmp_path / "memory", embedding, pages)
    stopped: list[object] = []
    went_on: list[object] = []
    first = _start(tools, "memory_search", stopped)
    try:
        assert embedding.batch_started.wait(SAFETY_SECONDS), "the first batch never started"
        second = _start(tools, "memory_search", went_on)
        assert wait_for(functools.partial(_two_searches_wait, tools)), "the second never waited"
        time.sleep(0.3)  # the part of its wait that the second search spends on this sync
        assert inject(first) == 1
        first.join(SAFETY_SECONDS)
        assert not first.is_alive() and isinstance(stopped[0], KeyboardInterrupt)
    finally:
        embedding.finish(first)
    # The stopped sync wrote its batch and no more: the search that went on started its own,
    # and left that one to the background once its wait, begun before, was over.
    assert embedding.second_started.wait(SAFETY_SECONDS), "the second search did not sync again"
    assert embedding.second_worker is not None and embedding.second_worker is not embedding.worker
    second.join(SAFETY_SECONDS)
    indexing = tools_module.INDEXING_NOTE.format(memories="general")
    assert not second.is_alive() and str(went_on[0]).endswith(indexing)
    # That sync fails younger than SYNC_SECONDS, with no search waiting for it: it is logged.
    embedding.second_release.set()
    embedding.second_worker.join(SAFETY_SECONDS)
    warnings = [r for r in caplog.records if r.name == tools_module.logger.name]
    assert len(warnings) == 1 and "was not brought up to date" in warnings[0].getMessage()
    # The next search indexes the rest.
    monkeypatch.setattr(tools_module, "SYNC_SECONDS", SAFETY_SECONDS)
    assert "page-" in tools.memory_search(QUERY) and tools.index.count() == pages

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The memory pages relevant to a task are listed in its first message, not searched by the model.

``MemoryTools.recall`` runs the search the memory protocol used to ask
the model to make as its first turn; ``SorcarAgent.run`` appends the
block to the task prompt.  The tests use the offline hashed embedder
(no ``OPENAI_API_KEY``) and the scripted local model, and read the
block off the first request's user message.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core.memoryfield.index import VectorIndex, hashed_embedding
from kiss.core.memoryfield.pages import KNOWLEDGE, MemoryDir
from kiss.core.memoryfield.tools import (
    MEMORY_PROTOCOL,
    RECALL_GENERATED_HEADING,
    RECALL_HEADING,
    MemoryTools,
)
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve

PAGE = """---
title: Postgres pool exhaustion root cause
summary: The pool ran dry because sessions were never returned on timeout.
updated: '2026-10-20T10:00:00+00:00'
---
The pool exhaustion came from timeouts not releasing sessions.
"""


def _memory_root(tmp_path: Path) -> Path:
    root = tmp_path / "memories"
    root.mkdir()
    (root / "postgres-pool-exhaustion.md").write_text(PAGE, encoding="utf-8")
    return root


def test_recall_lists_matching_pages_with_date_and_summary(tmp_path: Path) -> None:
    tools = MemoryTools(_memory_root(tmp_path), embed=hashed_embedding)
    block = tools.recall("Why did the postgres pool exhaustion happen? sessions timeout")
    assert block.startswith(RECALL_HEADING)
    assert "- `postgres-pool-exhaustion` (2026-10-20): Postgres pool exhaustion root cause" in block
    assert "— The pool ran dry because sessions were never returned on timeout." in block
    assert block.endswith("memory_pull(query).")


def test_generated_pages_are_listed_apart_and_take_no_place(tmp_path: Path) -> None:
    """The pages of a recall are the best of those an agent wrote, whatever generated pages
    match the task better; the best three generated pages follow under their own heading,
    one line each: a line break in a title (a file's path may hold one) is a space there,
    and one that would end the line is dropped.
    A search that the model asks for ranks all the pages together."""
    root = _memory_root(tmp_path)
    task = "Why did the postgres pool exhaustion happen? sessions timeout"
    alone = MemoryTools(root, embed=hashed_embedding).recall(task).splitlines()
    memory = MemoryDir(root)
    for number in range(1, 6):
        memory.write(
            f"kb-file-pool-{number}",
            task + " Once more." * number,
            title=f"src/pool\n{number}.py",
            extra={"writer": KNOWLEDGE},
        )
    tools = MemoryTools(root, embed=hashed_embedding)
    generated = [
        f"- `kb-file-pool-{number}`: src/pool {number}.py [written by a knowledge job]"
        for number in (1, 2, 3)
    ]
    assert tools.recall(task).splitlines() == [
        *alone[:-1], RECALL_GENERATED_HEADING, *generated, alone[-1],
    ]
    assert len(alone) == 3 and "`postgres-pool-exhaustion`" in alone[1]
    assert [hit.name for hit in tools.search(task, 3)] == [
        "kb-file-pool-1", "kb-file-pool-2", "kb-file-pool-3",
    ]
    assert tools.recall(task, k=0) == ""  # no place asked for: no block, generated or not
    # With no other page that matches, the generated ones are listed alone.
    memory.delete("postgres-pool-exhaustion")
    assert tools.recall(task).splitlines() == [
        RECALL_HEADING, RECALL_GENERATED_HEADING, *generated, alone[-1],
    ]
    memory.write("pool-notes", task, title="Pool\nnotes", summary="why it\r\nran out\n")
    block = tools.recall(task).split("\n")  # a page an agent wrote is one line too
    assert block[1].endswith(": Pool notes — why it ran out") and len(block) == 7


class _TakeOver:
    """A reranker during whose call a knowledge job rewrites a page, and indexes it or not yet."""

    def __init__(self, root: Path, name: str, body: str, indexed: bool = True) -> None:
        self.index = VectorIndex(MemoryDir(root), embed=hashed_embedding)
        self.name = name
        self.body = body
        self.indexed = indexed

    def __call__(self, query: str, documents: list[str]) -> list[float]:
        self.index.memory.write(self.name, self.body, extra={"writer": KNOWLEDGE})
        if self.indexed:
            self.index.sync()
        return [1.0] * len(documents)


class _BreaksIndex:
    """A reranker during whose call the index file is overwritten: no search reads it after."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __call__(self, query: str, documents: list[str]) -> list[float]:
        self.path.write_bytes(b"no index any more")
        return [1.0] * len(documents)


def test_a_page_taken_over_by_a_knowledge_job_during_a_recall_is_listed_once(
    tmp_path: Path,
) -> None:
    """A page rewritten as a generated one between the two searches of a recall (here while
    the first is reranked) is found by both; it is listed once, where it was first, and
    takes no place of the three generated pages listed."""
    root = _memory_root(tmp_path)
    task = "Why did the postgres pool exhaustion happen? sessions timeout"
    memory = MemoryDir(root)
    # A second page: one hit alone is not reranked.
    memory.write("pool-sizing", "Size the postgres pool for the sessions it serves.")
    for number in (1, 2, 3):
        memory.write(
            f"kb-file-pool-{number}",
            task + " Once more." * number,
            title=f"src/pool{number}.py",
            extra={"writer": KNOWLEDGE},
        )
    take_over = _TakeOver(root, "postgres-pool-exhaustion", task)
    tools = MemoryTools(root, embed=hashed_embedding, rerank=take_over)
    lines = tools.recall(task).splitlines()
    assert [line for line in lines if "`postgres-pool-exhaustion`" in line] == [lines[1]]
    apart = lines.index(RECALL_GENERATED_HEADING)
    assert [line.split("`")[1] for line in lines[apart + 1:-1]] == [
        "kb-file-pool-1", "kb-file-pool-2", "kb-file-pool-3",
    ]
    # The next recall finds it as what it is now: the best of the generated pages.
    after = tools.recall(task).splitlines()
    assert after[2] == RECALL_GENERATED_HEADING
    assert after[3].startswith("- `postgres-pool-exhaustion`")
    assert after[3].endswith("[written by a knowledge job]")


def test_what_happens_between_the_searches_of_a_recall_costs_no_page_that_can_be_listed(
    tmp_path: Path,
) -> None:
    """A generated page that its job writes again between the two searches of a recall, and
    has not indexed, is indexed by the search that finds it, as a hit of any search is: three
    generated pages are listed.  When that search fails, the pages of the first are listed."""
    root = _memory_root(tmp_path)
    task = "Why did the postgres pool exhaustion happen? sessions timeout"
    memory = MemoryDir(root)
    memory.write("pool-sizing", "Size the postgres pool for the sessions it serves.")
    alone = MemoryTools(root, embed=hashed_embedding).recall(task)
    for number in (1, 2, 3):
        memory.write(
            f"kb-file-pool-{number}", task + " Once more." * number, extra={"writer": KNOWLEDGE}
        )
    again = _TakeOver(root, "kb-file-pool-2", task + " Once more, written again.", indexed=False)
    lines = MemoryTools(root, embed=hashed_embedding, rerank=again).recall(task).splitlines()
    assert [line.split("`")[1] for line in lines[1:-1] if "`" in line] == [
        "postgres-pool-exhaustion", "pool-sizing",
        "kb-file-pool-1", "kb-file-pool-2", "kb-file-pool-3",
    ]
    index = VectorIndex(memory, embed=hashed_embedding)
    assert index.stale(index.search(task, generated=True)) == []
    breaks = _BreaksIndex(index.path)
    assert MemoryTools(root, embed=hashed_embedding, rerank=breaks).recall(task) == alone
    assert len(alone.splitlines()) == 4


class _WritesAgain:
    """A reranker during whose call a knowledge job writes pages again and indexes none, and
    a page of the domain memory is indexed whose statement vectors are still to come."""

    def __init__(self, root: Path, names: list[str], body: str) -> None:
        self.root = root
        self.names = names
        self.body = body

    def __call__(self, query: str, documents: list[str]) -> list[float]:
        for name in self.names:
            MemoryDir(self.root).write(name, self.body, extra={"writer": KNOWLEDGE})
        domain = MemoryDir(self.root / "kiss")
        domain.write("kb-file-only", query, extra={"writer": KNOWLEDGE})
        VectorIndex(domain, embed=hashed_embedding, statements=False).sync()
        return [1.0] * len(documents)


def test_memories_that_rank_differently_lose_no_generated_page_written_again(
    tmp_path: Path,
) -> None:
    """A memory without statement vectors ranks by page embedding, so every memory is searched
    again that way.  The generated pages that lead there, written again between the two
    searches of the recall, are indexed by the search that finds them, as in the first."""
    root = _memory_root(tmp_path)
    task = "Why did the postgres pool exhaustion happen? sessions timeout"
    memory = MemoryDir(root)
    memory.write("pool-sizing", "Size the postgres pool for the sessions it serves.")
    spread = "\n\n".join(task.split())  # the task as a page, a word of it as a statement
    for number in range(1, 6):
        fact = task + "\n\nCarbon fibre woks conduct heat unevenly." * 3 * number
        memory.write(f"kb-file-fact-{number}", fact, extra={"writer": KNOWLEDGE})
        once = spread + "\n\nOnce more." * number
        memory.write(f"kb-file-spread-{number}", once, extra={"writer": KNOWLEDGE})
    index = VectorIndex(memory, embed=hashed_embedding)
    index.sync()
    by_page, by_statement = (
        [hit.name for hit in index.search(task, by_page=by_page, generated=True)]
        for by_page in (True, False)
    )
    assert by_page == [f"kb-file-spread-{number}" for number in range(1, 6)]
    assert by_statement == [f"kb-file-fact-{number}" for number in range(1, 6)]
    again = _WritesAgain(root, by_page, spread + "\n\nWritten again.")
    tools = MemoryTools(root, embed=hashed_embedding, domains={"kiss": ""}, rerank=again)
    lines = tools.recall(task).splitlines()
    assert [line.split("`")[1] for line in lines[1:-1] if "`" in line] == [
        "postgres-pool-exhaustion", "pool-sizing",
        "kiss/kb-file-only", "kb-file-spread-1", "kb-file-spread-2",
    ]


def test_recall_is_empty_without_pages(tmp_path: Path) -> None:
    tools = MemoryTools(tmp_path / "empty", embed=hashed_embedding)
    assert tools.recall("anything") == ""


def test_protocol_no_longer_asks_for_a_search_first() -> None:
    assert "Before starting work, call `memory_search`" not in MEMORY_PROTOCOL
    assert "Memory pages relevant to this task" in MEMORY_PROTOCOL
    assert "at most three sites" in MEMORY_PROTOCOL


def test_first_message_of_a_run_carries_the_recall_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run with memory on gets the block in its prompt; the system prompt has the protocol."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("KISS_HOME", str(home))
    monkeypatch.setenv("KISS_USE_MEMORY", "1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    _memory_root(home)
    work = tmp_path / "work"
    work.mkdir()
    agent = ChatSorcarAgent("recall-test")
    with serve([finish_body("<p>done</p>")]) as (url, requests):
        agent.run(
            prompt_template="Explain the postgres pool exhaustion and the sessions timeout",
            model_name=MODEL,
            work_dir=str(work),
            model_config={"base_url": url, "api_key": "local"},
            use_memory=True,
            verbose=False,
        )
    messages = requests[0]["messages"]
    user = [m for m in messages if m["role"] == "user"]
    assert user, messages
    first = str(user[0]["content"])
    assert RECALL_HEADING in first
    assert "`postgres-pool-exhaustion` (2026-10-20)" in first
    assert first.index("postgres pool exhaustion and the sessions timeout") < first.index(
        RECALL_HEADING
    )


PLACEHOLDER_PAGE = """---
title: Prompt templates fill the {task} placeholder
summary: The task argument replaces {task} in the prompt template.
updated: '2026-10-21T10:00:00+00:00'
---
A prompt template names its task argument as the {task} placeholder.
"""


def test_recalled_pages_are_not_filled_with_the_run_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A page that quotes ``{task}`` reaches the model as written: only the template is filled."""
    home = tmp_path / "home"
    (home / "memories").mkdir(parents=True)
    (home / "memories" / "prompt-template-placeholder.md").write_text(
        PLACEHOLDER_PAGE, encoding="utf-8"
    )
    monkeypatch.setenv("KISS_HOME", str(home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    work = tmp_path / "work"
    work.mkdir()
    task = "Explain how prompt templates fill the task placeholder with the task argument"
    with serve([finish_body("<p>done</p>")]) as (url, requests):
        SorcarAgent("recall-arguments").run(
            prompt_template="Task: {task}",
            arguments={"task": task},
            model_name=MODEL,
            work_dir=str(work),
            model_config={"base_url": url, "api_key": "local"},
            use_memory=True,
            verbose=False,
        )
    first = str(next(m for m in requests[0]["messages"] if m["role"] == "user")["content"])
    assert first.index(f"Task: {task}\n") < first.index(RECALL_HEADING)
    assert "Prompt templates fill the {task} placeholder" in first
    assert "The task argument replaces {task} in the prompt template." in first

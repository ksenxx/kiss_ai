# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: every user of a machine has a memory of their own.

One daemon serves the owner of the machine and its guests
(:mod:`kiss.core.user_context`) as threads of one process.  Here the
owner and the guests A and B each keep a page of the same name, in the
general memory and in a repository's, through the tools a run registers
(:class:`~kiss.core.memoryfield.tools.MemoryTools` over the folder
``_memory_settings`` names): one after the other and then on three
threads at once.  What a user reads, finds, pulls, lists and is
reminded of is their own page; the pages and the search indexes are
files of that user's memory folder and of no other; and a guest's
memory cannot be a folder outside the guest's store, whether it is
named or reached through a link.

The search is the offline one (the suite hides ``OPENAI_API_KEY``), so
nothing leaves the machine.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from kiss.agents.sorcar.sorcar_agent import _memory_settings
from kiss.core import guest, user_context
from kiss.core.memoryfield.tools import MemoryTools
from kiss.core.user_context import UserContext

PAGE = "favourite-editor"
QUERY = "Which editor does the user write with?"
ROUNDS = 4
NOT_INSIDE = "is not inside the store of a@example.com"


@pytest.fixture
def users(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, UserContext | None]:
    """The owner and the guests A and B of the test's machine home, by the word each writes."""
    machine = tmp_path.resolve() / "machine"
    monkeypatch.setenv("KISS_HOME", str(machine))
    guest.install()  # as in the daemon: the worker threads of a guest's tools run for the guest
    found: dict[str, UserContext | None] = {"olive": None}
    for word, name in (("amber", "a"), ("birch", "b")):
        folder = machine / "users" / name
        found[word] = UserContext(f"{name}@example.com", folder / "store", folder / "home")
        (folder / "store").mkdir(parents=True)
        (folder / "home").mkdir()
    return found


def _remember(word: str, rounds: int) -> list[str]:
    """Write the page as whoever is current, *rounds* times; return what the tools show then."""
    tools = MemoryTools(_memory_settings()[1], domains={"repo": "memory of a repository"})
    shown = []
    for n in range(rounds):
        for name in (PAGE, f"repo/{PAGE}"):
            written = tools.memory_write(
                name, f"The user writes with the editor {word}.",
                title=f"Editor {word}", summary=f"Round {n} of {word}",
            )
            assert written.startswith("Wrote"), written
        shown += [
            tools.memory_read(PAGE), tools.memory_read(f"repo/{PAGE}"), tools.memory_search(QUERY),
            tools.memory_pull(QUERY), tools.memory_list(), tools.recall(QUERY),
        ]
    return shown


def test_each_user_reads_and_finds_only_their_own_pages(
    users: dict[str, UserContext | None],
) -> None:
    shown: dict[str, list[str]] = {word: [] for word in users}
    # One after the other, twice: the second time the pages of the others exist.
    for _ in range(2):
        for word, ctx in users.items():
            shown[word] += user_context.run_in(ctx, _remember, word, 1)
    # At once, every user on a thread of their own.
    with ThreadPoolExecutor(max_workers=len(users)) as pool:
        jobs = {
            word: pool.submit(user_context.run_in, ctx, _remember, word, ROUNDS)
            for word, ctx in users.items()
        }
        for word, job in jobs.items():
            shown[word] += job.result(timeout=120)
    for word, texts in shown.items():
        others = set(users) - {word}
        assert len(texts) == 6 * (2 + ROUNDS)
        for text in texts:
            assert word in text and not any(other in text for other in others), (word, text)
    # The pages and the indexes are files of each user's own memory folder, and of no other.
    machine = Path(os.environ["KISS_HOME"])
    for word, ctx in users.items():
        root = (machine if ctx is None else ctx.store) / "memories"
        holders = {
            path for path in machine.rglob("*")
            if path.is_file() and word.encode() in path.read_bytes()
        }
        assert {root / f"{PAGE}.md", root / "repo" / f"{PAGE}.md"} <= holders
        assert any(path.suffix == ".sqlite3" for path in holders)
        assert all(root in path.parents for path in holders), (word, holders)


def test_a_guests_memory_is_a_folder_of_their_own_store(
    users: dict[str, UserContext | None], tmp_path: Path
) -> None:
    a, b = users["amber"], users["birch"]
    assert a is not None and b is not None
    # The owner keeps the memory in a folder of their choice, as before.
    owners = tmp_path.resolve() / "owners-memory"
    config = Path(os.environ["KISS_HOME"]) / "config.json"
    config.write_text(json.dumps({"memory_dir": str(owners)}))
    assert MemoryTools(_memory_settings()[1]).memory_write("plan", "The owner's plan.", "Plan")
    assert (owners / "plan.md").is_file()
    with user_context.use(b):
        theirs = _memory_settings()[1]
        assert MemoryTools(theirs).memory_write("plan", "The plan of B.", "Plan")
    with user_context.use(a):
        own = _memory_settings()[1]
        tools = MemoryTools(own)
        own.mkdir()
        (own / "linked").symlink_to(owners)
        (a.store / "linked").symlink_to(theirs)
        outside: tuple[tuple[Path, dict[str, str]], ...] = (
            (owners, {}), (theirs, {}), (a.store / "linked", {}), (a.store, {}),
            (own, {"linked": "a link to the owner's memory"}),
        )
        for root, domains in outside:
            with pytest.raises(ValueError, match=NOT_INSIDE):
                MemoryTools(root, domains=domains)
        listed, read = tools.memory_list(), tools.memory_read("plan")
    assert own == a.store / "memories" and theirs == b.store / "memories"
    assert listed == "No memory pages yet." and read == "Error: no memory page named 'plan'."

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the sync of named pages and of a directory in blocks, and what uses it."""

import hashlib
import math
import os
import sqlite3
import threading
import time
import tracemalloc
from contextlib import closing
from functools import partial
from pathlib import Path

import pytest

from kiss.core.memoryfield import codes, consolidate
from kiss.core.memoryfield import index as index_module
from kiss.core.memoryfield import tools as tools_module
from kiss.core.memoryfield.index import SyncReport, VectorIndex, hashed_embedding
from kiss.core.memoryfield.pages import MemoryDir
from kiss.core.memoryfield.tools import MemoryTools
from kiss.tests.core.memoryfield.support import CallCount, make_tools, profiled
from kiss.tests.core.memoryfield.test_derived import AtCall, as_schema_4, holding, slots_in_step
from kiss.tests.core.memoryfield.test_fast_paths import CountingEmbedder
from kiss.tests.core.memoryfield.test_hybrid_search import names

TREES = {
    "alder": "- Alders fix nitrogen in wet soil.\n",
    "birch": "- Birch bark peels in white sheets.\n",
    "cedar": "- Cedar chests keep moths away.\n",
    "elm": "- Dutch elm disease is spread by beetles.\n",
    "fir": "- Fir needles are flat and soft.\n",
    "hazel": "- Hazel rods were used for dowsing.\n",
    "larch": "- Larch drops its needles in autumn.\n",
    "maple": "- Maple sap runs in early spring.\n",
    "oak": "- Oak galls were ground for ink.\n",
    "yew": "- Yew wood made the longbow.\n",
}


def grove(root: Path) -> MemoryDir:
    """Ten pages, each about another tree."""
    memory = MemoryDir(root)
    for name, body in TREES.items():
        memory.write(name, body)
    return memory


def empty(memory: MemoryDir) -> None:
    """Delete every page of *memory*."""
    for name in memory.page_names():
        memory.delete(name)


def test_sync_of_named_pages_reads_and_writes_no_other_page(tmp_path: Path) -> None:
    memory = grove(tmp_path)
    embedder = CountingEmbedder()
    index = VectorIndex(memory, embed=embedder, model_code="m")
    assert index.sync().added == 10
    embedder.batches.clear()
    # Two pages rewritten, two new, two deleted: the sync is told of one of each, of a page
    # that never was and of two names that are no pages.
    memory.write("alder", "- The alder was felled for timber.\n")
    memory.write("birch", "- The birch was struck by lightning.\n")
    memory.write("rowan", "- Rowan berries feed the thrushes.\n")
    memory.write("willow", "- Willow bark eases a headache.\n")
    memory.delete("cedar")
    memory.delete("elm")
    (tmp_path / "folder.md").mkdir()
    named = ["birch", "willow", "elm", "no-such-page", "Not A Page", "folder"]
    assert index.sync(names=named) == SyncReport(added=1, updated=1, removed=1, unchanged=0)
    assert embedder.batches == [4]  # one request: the two pages and the statement of each
    assert sorted(index.frontmatters()) == sorted({*TREES, "willow"} - {"elm"})
    assert holding(index, "lightning") == (["birch"], 1)
    assert holding(index, "headache") == (["willow"], 1)
    # The other pages are as the index last saw them: an old text, a row without a file, no row.
    assert holding(index, "nitrogen") == (["alder"], 1) and holding(index, "timber") == ([], 0)
    assert holding(index, "moths") == (["cedar"], 1) and holding(index, "thrushes") == ([], 0)
    assert index.sync(names=()) == SyncReport(added=0, updated=0, removed=0, unchanged=0)
    # A sync of the directory catches up.
    assert index.sync() == SyncReport(added=1, updated=1, removed=1, unchanged=8)
    assert holding(index, "timber") == (["alder"], 1) and holding(index, "moths") == ([], 0)
    assert holding(index, "thrushes") == (["rowan"], 1) and len(slots_in_step(index)) == 10
    # A sync of named pages holds nothing per row of the index.  Here the newest row is the
    # twenty millionth, as in a memory that has held that many pages.
    with closing(sqlite3.connect(index.path)) as conn, conn:
        conn.execute("UPDATE pages SET rowid = 20000000 WHERE filename = 'yew.md'")
    tracemalloc.start()
    report = index.sync(names=["birch", "yew"])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert report == SyncReport(added=0, updated=0, removed=0, unchanged=2) and peak < 1_000_000
    # A sync of the directory marks the rows whose page it finds, that one too.
    assert index.sync() == SyncReport(added=0, updated=0, removed=0, unchanged=10)


def three_syncs(root: Path, embedder: CountingEmbedder) -> tuple[VectorIndex, list[SyncReport]]:
    """Index a new grove, sync it after six of its pages changed, and once more."""
    memory = grove(root)
    index = VectorIndex(memory, embed=embedder, model_code="m")
    reports = [index.sync()]
    memory.write("alder", "- The alder was felled for timber.\n")
    memory.write("maple", "- The maple was tapped twice.\n")
    memory.write("rowan", "- Rowan berries feed the thrushes.\n")
    for name in ("birch", "hazel", "yew"):
        memory.delete(name)
    reports += [index.sync(), index.sync()]
    return index, reports


def test_a_sync_in_blocks_reports_and_writes_what_a_sync_in_one_block_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    at_once = CountingEmbedder()
    whole, reports = three_syncs(tmp_path / "whole", at_once)
    assert reports == [SyncReport(10, 0, 0, 0), SyncReport(1, 2, 3, 5), SyncReport(0, 0, 0, 8)]
    assert at_once.batches == [20, 6]
    monkeypatch.setattr(index_module, "SYNC_BLOCK_PAGES", 3)
    embedder = CountingEmbedder()
    blocks, in_blocks = three_syncs(tmp_path / "blocks", embedder)
    assert in_blocks == reports
    # Four blocks, each embedded and written by itself: three of three pages and one of one.
    assert embedder.batches[:4] == [6, 6, 6, 2] and sum(embedder.batches[4:]) == 6
    left = sorted({*TREES, "rowan"} - {"birch", "hazel", "yew"})
    assert sorted(blocks.frontmatters()) == sorted(whole.frontmatters()) == left
    assert sorted(slots_in_step(blocks)) == left
    assert holding(blocks, "dowsing") == ([], 0) and holding(blocks, "timber") == (["alder"], 1)
    assert names(blocks.search("thrushes", k=1)) == ["rowan"]


def test_a_sync_cancelled_in_its_first_block_is_finished_by_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(index_module, "SYNC_BLOCK_PAGES", 3)
    monkeypatch.setattr(index_module, "FULL_PASS_FREE_SECONDS", 0.0)  # no pass is free
    monkeypatch.setattr(index_module, "FULL_PASS_INTERVAL", 1e9)
    cancel = threading.Event()
    embedder = CountingEmbedder()
    memory = grove(tmp_path)
    index = VectorIndex(memory, embed=embedder, model_code="m")
    # A Stop arrives during the first request: it is written, and no later block is embedded.
    with profiled(AtCall(index_module._embed_all.__code__, 1, cancel.set)):
        report = index.sync(cancel=cancel)
    assert report == SyncReport(added=3, updated=0, removed=0, unchanged=0)
    assert embedder.batches == [6] and index.count() == 3 and index.full_pass_due()
    assert index.sync() == SyncReport(added=7, updated=0, removed=0, unchanged=3)
    assert sum(embedder.batches) == 20 and sorted(slots_in_step(index)) == sorted(TREES)
    # A pass cancelled before its first block lists none, one cancelled in its first block
    # no second, and one is cancelled as its listing comes to the end of the directory: none
    # removes the row of a deleted page, and none counts as a pass.
    memory.delete("yew")
    noted = full_pass_note(index)
    blocks = CallCount(VectorIndex._sync_block.__code__)
    with profiled(blocks):
        assert index.sync(cancel=cancel) == SyncReport(added=0, updated=0, removed=0, unchanged=0)
    cancel.clear()
    with profiled(AtCall(VectorIndex._sync_block.__code__, 1, cancel.set)):
        report = index.sync(cancel=cancel)
    assert report == SyncReport(added=0, updated=0, removed=0, unchanged=3)
    cancel.clear()
    # The listing is resumed for each page: the tenth time it finds none left of the nine.
    with profiled(AtCall(MemoryDir.iter_page_stats.__code__, 10, cancel.set)):
        report = index.sync(cancel=cancel)
    assert report == SyncReport(added=0, updated=0, removed=0, unchanged=9) and cancel.is_set()
    assert blocks.count == 0 and index.count() == 10
    assert noted == full_pass_note(index) and not index.full_pass_due()
    assert index.sync() == SyncReport(added=0, updated=0, removed=1, unchanged=9)


def test_rows_another_process_writes_during_a_sync_are_counted_and_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(index_module, "SYNC_BLOCK_PAGES", 4)
    index = VectorIndex(grove(tmp_path), embed=hashed_embedding, model_code="m")
    other = VectorIndex(MemoryDir(tmp_path), embed=hashed_embedding, model_code="m")
    # Another process indexes the directory as this sync comes to its second block.
    with profiled(AtCall(VectorIndex._sync_block.__code__, 2, other.sync)):
        report = index.sync()
    assert report == SyncReport(added=4, updated=0, removed=0, unchanged=6)
    assert sorted(slots_in_step(index)) == sorted(TREES)


def test_pages_deleted_while_a_sync_goes_through_the_directory_are_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(index_module, "SYNC_BLOCK_PAGES", 1)
    memory = grove(tmp_path)
    index = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    # Every page is deleted while the page of the second block is embedded: that page gets
    # no row, and the pages still to be listed are no longer there.
    with profiled(AtCall(index_module._embed_all.__code__, 2, partial(empty, memory))):
        report = index.sync()
    assert report == SyncReport(added=1, updated=0, removed=0, unchanged=0)
    assert index.sync() == SyncReport(added=0, updated=0, removed=1, unchanged=0)
    assert slots_in_step(index) == {}


def written_again_and_deleted(index: VectorIndex, name: str) -> None:
    """Write page *name* again, index it and delete it, as another process does."""
    index.memory.write(name, "- Written again.\n")
    index.sync(names=[name])
    index.memory.delete(name)


def test_a_row_written_again_since_a_sync_read_it_is_left_to_the_next_sync(tmp_path: Path) -> None:
    memory = grove(tmp_path)
    index = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    other = VectorIndex(MemoryDir(tmp_path), embed=hashed_embedding, model_code="m")
    index.sync()
    memory.delete("alder")
    # The sync is about to remove the row it read: it is no longer the row that is there.
    rewrite = partial(written_again_and_deleted, other, "alder")
    with profiled(AtCall(VectorIndex._remove.__code__, 1, rewrite)):
        assert index.sync() == SyncReport(added=0, updated=0, removed=0, unchanged=9)
    assert holding(index, "written") == (["alder"], 1)
    assert index.sync() == SyncReport(added=0, updated=0, removed=1, unchanged=9)
    assert sorted(slots_in_step(index)) == sorted(set(TREES) - {"alder"})


def test_a_row_repaired_while_its_page_was_away_is_written_again_once_the_page_is_back(
    tmp_path: Path,
) -> None:
    memory = grove(tmp_path)
    built = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    built.sync()
    as_schema_4(built)
    # Since the release before the derived tables indexed them, one page was deleted and the
    # file of another gave way to a directory.
    texts = {name: memory.page_path(name).read_bytes() for name in ("oak", "yew")}
    for name in texts:
        memory.page_path(name).unlink()
    (tmp_path / "oak.md").mkdir()
    embedder = CountingEmbedder()
    index = VectorIndex(memory, embed=embedder, model_code="m")  # as a new process has it
    # A search repairs first: the two rows get their codes, by which they are found, and no
    # keywords.
    assert names(index.search("longbow", k=1)) == ["yew"]
    assert holding(index, "longbow") == ([], 0) and holding(index, "galls") == ([], 0)
    # The pages are back, byte for byte: the sync that finds them embeds them once more and
    # writes their rows, keywords included.
    (tmp_path / "oak.md").rmdir()
    for name, text in texts.items():
        (tmp_path / f"{name}.md").write_bytes(text)
    assert index.sync() == SyncReport(added=0, updated=2, removed=0, unchanged=8)
    assert embedder.batches == [4] and sorted(slots_in_step(index)) == sorted(TREES)
    assert holding(index, "longbow") == (["yew"], 1) and holding(index, "galls") == (["oak"], 1)
    assert index.sync() == SyncReport(added=0, updated=0, removed=0, unchanged=10)


def full_pass_note(index: VectorIndex) -> list[float]:
    """When the last pass over the whole memory ended and what it cost; empty when none is noted."""
    with closing(sqlite3.connect(index.path)) as conn:
        row = conn.execute("SELECT value FROM meta WHERE key = 'full_pass'").fetchone()
    return [] if row is None else list(map(float, row[0].split(":")))


def test_a_full_pass_is_due_again_once_its_interval_has_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = VectorIndex(grove(tmp_path), embed=hashed_embedding, model_code="m")
    assert index.full_pass_due()  # a new index
    monkeypatch.setattr(index_module, "FULL_PASS_FREE_SECONDS", 1e9)
    index.sync()
    assert index.full_pass_due() and full_pass_note(index) == []  # a free pass notes nothing
    monkeypatch.setattr(index_module, "FULL_PASS_FREE_SECONDS", 0.0)  # no pass is free
    monkeypatch.setattr(index_module, "FULL_PASS_INTERVAL", 1e9)
    # A sync of named pages, one that verifies and one that is cancelled are no such pass.
    cancel = threading.Event()
    cancel.set()
    index.sync(names=["alder"])
    index.sync(verify=True)
    index.sync(cancel=cancel)
    assert index.full_pass_due() and full_pass_note(index) == []
    index.sync()
    assert not index.full_pass_due()
    # An emptied index holds no page, whatever the last pass cost: a pass is due at once.  So
    # it is when the index is emptied under a pass, which is about to note itself.
    index.clear()
    assert index.full_pass_due() and full_pass_note(index) == []
    with profiled(AtCall(VectorIndex._record_full_pass.__code__, 1, index.clear)):
        assert index.sync().added == 10
    assert index.full_pass_due() and index.count() == 0
    assert index.sync() == SyncReport(added=10, updated=0, removed=0, unchanged=0)
    assert not index.full_pass_due()
    finished, seconds = full_pass_note(index)
    assert seconds > 0 and 0 <= time.time() - finished < 60
    # The interval is FULL_PASS_INTERVAL times the cost of the pass: it now ends in half a second.
    ends_soon = (time.time() - finished + 0.5) / seconds
    monkeypatch.setattr(index_module, "FULL_PASS_INTERVAL", ends_soon)
    time.sleep(0.6)
    assert index.full_pass_due()
    # The note of a slow pass goes with the next pass that is free.
    monkeypatch.setattr(index_module, "FULL_PASS_FREE_SECONDS", 1e9)
    index.sync()
    assert index.full_pass_due() and full_pass_note(index) == []


def test_near_duplicates_of_a_large_index_compare_the_pages_written_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    memory = grove(tmp_path)
    memory.write("oak-copy", TREES["oak"], title="oak")
    index = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    index.sync()
    memory.write("birch-copy", TREES["birch"], title="birch")
    memory.write("cedar-near", TREES["cedar"] + "- Usually.\n", title="cedar")
    memory.write("willow", "- Willow bark eases a headache.\n")
    index.sync()
    # Every pair is compared while the index holds no more than _PAIR_PAGES pages.
    exact = index.near_duplicates(0.6)
    assert [pair[:2] for pair in exact] == [
        ("birch", "birch-copy"),
        ("oak", "oak-copy"),
        ("cedar", "cedar-near"),
    ]
    near = exact[2][2]
    texts = [index.embedding_input(memory.read(name).raw) for name in ("cedar", "cedar-near")]
    assert near == pytest.approx(math.sumprod(*map(hashed_embedding, texts)))
    assert [pair[2] for pair in exact[:2]] == pytest.approx([1.0, 1.0]) and 0.6 < near < 0.99
    assert index.near_duplicates(near) == exact
    assert index.near_duplicates(math.nextafter(near, 1.0)) == exact[:2]
    # Above that, the three pages written last are compared with all: the old pair is left out.
    monkeypatch.setattr(index_module, "_PAIR_PAGES", 3)
    assert index.near_duplicates(0.6) == [exact[0], exact[2]]
    assert index.near_duplicates(math.nextafter(near, 1.0)) == [exact[0]]


def between_passes(root: Path, monkeypatch: pytest.MonkeyPatch) -> MemoryTools:
    """Tools of a memory that holds the page ``alder`` and whose next full pass is far off."""
    monkeypatch.setattr(index_module, "FULL_PASS_FREE_SECONDS", 0.0)  # no pass is free
    monkeypatch.setattr(index_module, "FULL_PASS_INTERVAL", 1e9)
    tools = make_tools(root)
    tools.memory_write("alder", TREES["alder"])
    assert "  alder  —  alder" in tools.memory_search("nitrogen in wet soil")
    assert not tools.index.full_pass_due()  # that search went through the directory
    return tools


def test_memory_search_between_two_full_passes_lists_no_page_memory_delete_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools = between_passes(tmp_path, monkeypatch)
    tools.memory_write("birch", TREES["birch"])
    # The row goes with the page, however the page is named.
    assert tools.memory_delete("alder") == "Deleted alder." and tools.index.count() == 1
    assert tools.memory_delete("birch.md") == "Deleted birch.md." and tools.index.count() == 0
    assert "alder" not in tools.memory_search("nitrogen in wet soil")
    assert "alder" not in tools.recall("nitrogen in wet soil")


def test_memory_search_between_two_full_passes_finds_the_page_a_merge_wrote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools = between_passes(tmp_path, monkeypatch)
    tools.memory_write("alder-copy", TREES["alder"], title="alder")
    (family,) = consolidate.families(tools.index)
    body = TREES["alder"] + "- Their cones stay on all winter.\n"
    consolidate.commit(tools.memory, family, body, "alder", "What alders do.")
    # What the consolidation job does once it has merged a family.
    tools.index.try_sync([page.name for page in family.pages])
    assert tools.index.count() == 1
    assert "> - Their cones stay on all winter." in tools.memory_search("cones stay on all winter")


def test_memory_search_between_two_full_passes_indexes_again_the_pages_it_finds_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools = between_passes(tmp_path, monkeypatch)
    tools.memory_write("bog", "- Bog soil is wet and acid.\n")
    page, query = tmp_path / "alder.md", "nitrogen in wet soil"
    assert names(tools.search(query, 5)) == ["alder", "bog"]
    # Saved by an editor: the search finds the page by its old row, indexes it and ranks it
    # by what it says now.
    page.write_text("- Alders shed their catkins on wet days.\n", encoding="utf-8")
    hits = tools.search(query, 5)
    assert names(hits) == ["bog", "alder"]
    assert hits[1].digest == hashlib.sha256(page.read_bytes()).digest()
    page.write_text("- Alders shed their catkins every March.\n", encoding="utf-8")
    assert names(tools.search(query, 5)) == ["bog"]
    assert names(tools.search("catkins every March", 5)) == ["alder"]
    # Deleted by hand: the row goes with the search that finds it.
    page.unlink()
    assert tools.search("catkins every March", 5) == [] and tools.index.count() == 1


class Restless(CountingEmbedder):
    """The page at *path* is saved again during every request for page vectors."""

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        with self.path.open("a", encoding="utf-8") as page:
            page.write("- More.\n")
        return super().embed_many(texts)


def test_memory_search_leaves_out_a_page_it_cannot_bring_in_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = between_passes(tmp_path, monkeypatch)
    plain.memory_write("bog", "- Bog soil is wet and acid.\n")
    page, query, code = tmp_path / "alder.md", "nitrogen in wet soil", plain.index.model_code
    page.write_text("- Alders fix nitrogen in wet soil, year after year.\n", encoding="utf-8")
    # The page is saved again during each request for its vectors: after STALE_ROUNDS of them
    # the search leaves it out ...
    restless = Restless(page)
    tools = MemoryTools(tmp_path, embed=restless, model_code=code, domains={"garden": ""})
    assert names(tools.search(query, 5, memory="general")) == ["bog"]
    assert len(restless.batches) == tools_module.STALE_ROUNDS
    # ... and so does the search that ranks every memory by page embedding again, here
    # because the index of the garden holds no statement vectors.
    garden = tools.indexes["garden"].memory
    garden.write("compost", "- Compost returns nitrogen to wet soil.\n")
    VectorIndex(garden, embed=hashed_embedding, model_code=code, statements=False).sync()
    hits = tools.search(query, 5)
    assert sorted(names(hits)) == ["bog", "garden/compost"] and all(hit.by_page for hit in hits)
    # An embedding model that is down is asked once, and the search goes on without the page.
    down = CountingEmbedder(fail_on_batch=1)
    assert names(MemoryTools(tmp_path, embed=down, model_code=code).search(query, 5)) == ["bog"]
    assert len(down.batches) == 1
    assert sorted(names(plain.search(query, 5))) == ["alder", "bog"]


def test_stale_names_the_hits_whose_page_is_no_longer_the_text_that_was_indexed(
    tmp_path: Path,
) -> None:
    index = VectorIndex(grove(tmp_path), embed=hashed_embedding, model_code="m")
    index.sync()
    hits = index.search("bark, needles and wood", k=10, min_score=-1.0)
    assert len(hits) == 10 and index.stale(hits) == []
    # Rewritten, deleted, and replaced by a link to another page, by a directory and by a
    # pipe: named in the order of the hits.
    (tmp_path / "birch.md").write_text("- Birch sap is tapped in March.\n", encoding="utf-8")
    (tmp_path / "cedar.md").unlink()
    (tmp_path / "elm.md").unlink()
    (tmp_path / "elm.md").symlink_to(tmp_path / "oak.md")
    (tmp_path / "fir.md").unlink()
    (tmp_path / "fir.md").mkdir()
    gone = {"birch", "cedar", "elm", "fir"}
    if hasattr(os, "mkfifo"):
        (tmp_path / "hazel.md").unlink()
        os.mkfifo(tmp_path / "hazel.md")
        gone.add("hazel")
    assert index.stale(hits) == [name for name in names(hits) if name in gone]
    # A sync of those names drops the rows of what is no page any more.
    index.sync(names=gone)
    assert set(index.frontmatters()) == set(TREES) - gone | {"birch"}


def test_memory_search_between_two_full_passes_finds_what_memory_write_wrote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools = between_passes(tmp_path, monkeypatch)
    # Until the next pass is due a search lists nothing: it finds the page a memory_write
    # indexed and not the one an editor saved.
    (tmp_path / "birch.md").write_text(TREES["birch"], encoding="utf-8")
    tools.memory_write("cedar", TREES["cedar"])
    assert "  cedar  —  cedar" in tools.memory_search("cedar chests and moths")
    assert "  birch  —  birch" not in tools.memory_search("birch bark in white sheets")
    monkeypatch.setattr(index_module, "FULL_PASS_INTERVAL", 0.0)
    assert "  birch  —  birch" in tools.memory_search("birch bark in white sheets")


def test_memory_list_reads_no_page_past_its_budget(tmp_path: Path) -> None:
    tools = MemoryTools(tmp_path, embed=hashed_embedding, domains={"garden": "the garden"})
    grove(tmp_path)
    tools.indexes["garden"].memory.write("compost", "- Turn the heap monthly.\n")
    reads = CallCount(MemoryDir.read.__code__)
    with profiled(reads):
        listing = tools.memory_list(max_output_chars=40)
    # The third page takes the listing past 40 characters: none after it is read, in either
    # memory, and all are counted.
    assert listing.startswith("alder  —  alder\nbirch  —  birch\n... [9 more pages not shown")
    assert reads.count == 3
    # A page deleted since the directory was listed is neither shown nor counted.
    with profiled(AtCall(MemoryDir.read.__code__, 1, partial(tools.memory.delete, "birch"))):
        listing = tools.memory_list(max_output_chars=40)
    assert listing.startswith("alder  —  alder\ncedar  —  cedar\n... [8 more pages not shown")


def test_memory_write_compares_the_page_it_wrote_and_lists_no_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(codes, "SHORTLIST", 2)  # the index is larger than a shortlist
    tools = make_tools(tmp_path)
    for name, body in TREES.items():
        assert "Similar pages" not in tools.memory_write(name, body)
    for crop in ("beans", "chard", "leeks", "kale", "peas", "sorrel"):
        tools.memory_write(f"bed-{crop}", f"- This bed grows {crop} under fleece.\n")
    (tmp_path / "oak-twin.md").write_text(TREES["oak"], encoding="utf-8")  # saved by an editor
    written = tools.memory_write("oak-copy", TREES["oak"], title="oak")
    assert "Similar pages: oak (1.00). If this page" in written
    # The twin is compared once a pass over the directory has indexed it.
    tools.index.sync()
    written = tools.memory_write("oak-copy", TREES["oak"], title="oak")
    assert "Similar pages: oak (1.00), oak-twin (" in written

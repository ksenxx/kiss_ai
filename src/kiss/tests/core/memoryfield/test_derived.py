# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the tables an index derives from its page rows, and for their repair."""

import logging
import sqlite3
import threading
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from functools import partial
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

import numpy as np
import pytest

from kiss.core.memoryfield import codes, derived, lexical
from kiss.core.memoryfield import index as index_module
from kiss.core.memoryfield.index import SyncReport, VectorIndex, embedding_text, hashed_embedding
from kiss.core.memoryfield.pages import MemoryDir
from kiss.core.memoryfield.statements import page_statements
from kiss.tests.core.memoryfield.support import profiled
from kiss.tests.core.memoryfield.test_fast_paths import CountingEmbedder
from kiss.tests.core.memoryfield.test_hybrid_search import names


def workshop_memory(root: Path) -> MemoryDir:
    """Four pages, which a sync gives the slots 1 to 4 in this order; three name the bench."""
    memory = MemoryDir(root)
    memory.write("anvil", "- The anvil by the bench rings when struck.\n")
    memory.write("kiln", "- The kiln fires stoneware at cone six.\n")
    memory.write("lathe", "- The lathe on the bench turns brass.\n- Oil its ways monthly.\n")
    memory.write("vise", "- The vise on the bench has smooth jaws.\n")
    return memory


def workshop_index(root: Path) -> VectorIndex:
    """The synced index of :func:`workshop_memory`."""
    index = VectorIndex(workshop_memory(root), embed=hashed_embedding, model_code="m")
    assert index.sync().added == 4
    return index


def derived_tables(index: VectorIndex) -> list[list[Any]]:
    """The rows of the derived tables of *index*: codes, keyword rows, terms and term counts."""
    queries = (
        "SELECT chunk, dims, codes, revisions FROM chunks ORDER BY chunk, dims",
        "SELECT rowid FROM lexical ORDER BY rowid",
        "SELECT slot, blob FROM terms ORDER BY slot",
        "SELECT term, pages FROM df ORDER BY term",
    )
    with closing(sqlite3.connect(index.path)) as conn:
        return [conn.execute(query).fetchall() for query in queries]


def note_is_current(index: VectorIndex) -> bool:
    """Whether the index says that its derived data is in step with every write so far."""
    with closing(sqlite3.connect(index.path)) as conn:
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
    return bool(meta["derived"] == f"{meta['generation']}:{meta['revision']}")


def slots_in_step(index: VectorIndex) -> dict[str, int]:
    """Assert that every derived table of *index* holds exactly what its page rows derive to.

    Returns:
        The slot (``rowid``) of each page row, by page name.
    """
    with closing(sqlite3.connect(index.path)) as conn:
        rows = conn.execute("SELECT rowid, filename, revision FROM pages").fetchall()
    chunks, keyworded, terms, counted = derived_tables(index)
    coded = {}
    for chunk, _dims, _codes, blob in chunks:
        revisions = np.frombuffer(blob, dtype="<i8")
        for position in np.flatnonzero(revisions).tolist():
            coded[chunk * codes.CHUNK_SLOTS + position] = int(revisions[position])
    assert coded == {slot: revision for slot, _filename, revision in rows}
    assert [slot for (slot,) in keyworded] == [slot for slot, _blob in terms] == sorted(coded)
    held = Counter(term for _slot, blob in terms for term in lexical.page_term_ids(blob).tolist())
    assert dict(counted) == dict(held)
    assert note_is_current(index)
    return {filename[:-3]: slot for slot, filename, _revision in rows}


def holding(index: VectorIndex, word: str) -> tuple[list[str], int]:
    """The pages whose keyword rows hold *word*, by name, and how many ``df`` counts for it."""
    (term,) = lexical.term_ids([word])
    with closing(sqlite3.connect(index.path)) as conn:
        found = conn.execute(
            "SELECT filename FROM pages WHERE rowid IN"
            " (SELECT rowid FROM lexical WHERE lexical MATCH ?) ORDER BY filename",
            (word,),
        ).fetchall()
        counted = conn.execute("SELECT pages FROM df WHERE term = ?", (term,)).fetchone()
    return [filename[:-3] for (filename,) in found], counted[0] if counted else 0


def statement_files(index: VectorIndex) -> list[str]:
    """The filenames of the pages that *index* holds statement vectors for."""
    with closing(sqlite3.connect(index.path)) as conn:
        rows = conn.execute("SELECT filename FROM statements ORDER BY filename").fetchall()
    return [filename for (filename,) in rows]


def as_schema_4(index: VectorIndex) -> None:
    """Make the file of *index* what the release before the derived tables left behind."""
    with closing(sqlite3.connect(index.path)) as conn, conn:
        for table in ("chunks", "lexical", "terms", "df"):
            conn.execute(f"DROP TABLE {table}")
        conn.execute("DROP INDEX pages_revision")
        conn.execute("UPDATE meta SET value = '4' WHERE key = 'schema_version'")
        conn.execute("DELETE FROM meta WHERE key = 'derived'")


def old_release_sync(index: VectorIndex) -> None:
    """Sync the page rows of *index* as a release without derived tables did.

    The rows are those of a second index of the directory, each under a new ``revision``;
    those of deleted pages go first, so that a new row can take a freed ``rowid``.  The
    derived tables are left alone, and the note on them falls behind.
    """
    donor = VectorIndex(index.memory, embed=hashed_embedding, model_code="donor")
    donor.sync()
    columns = "frontmatter, last_modified, sha256, embedding, input_format, stat_key"
    with closing(sqlite3.connect(index.path)) as conn, conn:
        conn.execute("ATTACH ? AS donor", (str(donor.path),))
        base = int(conn.execute("SELECT value FROM meta WHERE key = 'revision'").fetchone()[0])
        conn.execute("DELETE FROM pages WHERE filename NOT IN (SELECT filename FROM donor.pages)")
        conn.execute(
            f"INSERT OR REPLACE INTO pages (rowid, filename, revision, {columns})"
            " SELECT (SELECT rowid FROM pages WHERE filename = d.filename), filename,"
            f" revision + ?, {columns} FROM donor.pages d WHERE NOT EXISTS"
            " (SELECT 1 FROM pages p WHERE p.filename = d.filename AND p.sha256 = d.sha256)",
            (base,),
        )
        conn.execute("DELETE FROM statements")
        conn.execute(
            "INSERT INTO statements (filename, revision, format, embeddings)"
            " SELECT s.filename, p.revision, s.format, s.embeddings"
            " FROM donor.statements s JOIN pages p ON p.filename = s.filename"
        )
        conn.execute(
            "UPDATE meta SET value = ? + 1 + (SELECT max(revision) FROM donor.pages)"
            " WHERE key = 'revision'",
            (base,),
        )


def unrepaired_index(root: Path) -> VectorIndex:
    """The workshop index plus the rows of "forge" and "press", written by an old release."""
    index = workshop_index(root)
    index.memory.write("forge", "- The forge burns charcoal.\n")
    index.memory.write("press", "- The press stamps copper tokens.\n")
    old_release_sync(index)
    assert not note_is_current(index)
    return index


class AtCall:
    """Profile hook: makes *call* as *code* is called for the *n*-th time under it.

    This places what another process does at one point of an operation, on the
    thread that has reached it.
    """

    def __init__(self, code: CodeType, n: int, call: Callable[[], object]) -> None:
        self.code = code
        self.left = n
        self.call = call

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is self.code:
            self.left -= 1
            if not self.left:
                self.call()


# A search and a repair open the index file once per transaction: the n-th opening is
# where another process gets between two of them.
OPENING = VectorIndex._connect.__code__


class Instructions:
    """Progress handler of a connection: counts the VM instructions SQLite runs on it."""

    def __init__(self) -> None:
        self.count = 0

    def __call__(self) -> int:
        self.count += 1
        return 0


def write_work(index: VectorIndex, removed: list[int]) -> int:
    """The VM instructions of a write that drops *removed*, on a new connection; rolled back."""
    steps = Instructions()
    with closing(sqlite3.connect(index.path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.set_progress_handler(steps, 1)
        derived.write(conn, 6, removed, [])
        conn.set_progress_handler(None, 1)
        conn.rollback()
    return steps.count


def test_derived_tables_follow_the_pages_added_updated_and_deleted(tmp_path: Path) -> None:
    index = workshop_index(tmp_path)
    memory = index.memory
    assert slots_in_step(index) == {"anvil": 1, "kiln": 2, "lathe": 3, "vise": 4}
    assert holding(index, "bench") == (["anvil", "lathe", "vise"], 3)
    assert holding(index, "brass") == (["lathe"], 1)
    assert holding(index, "stoneware") == (["kiln"], 1)
    assert names(index.search("stoneware")) == ["kiln"]
    memory.write("lathe", "- The lathe moved to the shed.\n")
    memory.write("forge", "- The forge burns charcoal near the bench.\n")
    memory.delete("kiln")
    assert index.sync() == SyncReport(added=1, updated=1, removed=1, unchanged=2)
    assert slots_in_step(index) == {"anvil": 1, "lathe": 3, "vise": 4, "forge": 5}
    assert holding(index, "bench") == (["anvil", "forge", "vise"], 3)
    assert holding(index, "shed") == (["lathe"], 1) and holding(index, "brass") == ([], 0)
    # Nothing of the deleted page is left to be found.
    assert holding(index, "stoneware") == ([], 0) and index.search("stoneware") == []
    for name in memory.page_names():
        memory.delete(name)
    assert index.sync() == SyncReport(added=0, updated=0, removed=4, unchanged=0)
    assert slots_in_step(index) == {} and derived_tables(index)[1:] == [[], [], []]


def test_the_work_of_a_one_slot_write_does_not_grow_with_the_chunk_rows(tmp_path: Path) -> None:
    index = workshop_index(tmp_path)
    vector = np.ones(64, dtype="<f4").tobytes()
    more = [derived.Derived(chunk * codes.CHUNK_SLOTS, 1, vector, None) for chunk in range(1, 201)]
    work = []
    for written in (more[:1], more[1:]):  # the index has one chunk row: beside 2, then beside 201
        with closing(sqlite3.connect(index.path)) as conn, conn:
            derived.write(conn, 5, [], written)
        work.append(write_work(index, [2]))
    assert 0 < work[1] <= work[0]
    assert write_work(index, []) == 0  # a write of no slot runs nothing


def test_every_word_cut_from_a_page_finds_it_and_is_counted(tmp_path: Path) -> None:
    texts = {
        "accent": "a mug of cafe\u0301ine tea",  # e and a combining accent: é
        "marks": "vector x\u0304s and q\u0301uiz",  # accents that compose with no letter
        "dotted": "İstanbul ve IĞDIR",
        "cjk": "東京タワー の高さ 333m",
        "private": "glyph ab\ue000cd",  # a private-use character
        "emoji": "deploy🤔done",  # a character that the Unicode 6.1 of FTS5 does not define
        "pepper": "black pepper",
    }
    memory = MemoryDir(tmp_path)
    for name, text in texts.items():
        memory.write(name, f"- {text}.\n")
    index = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    assert index.sync().added == 7
    slots = slots_in_step(index)
    with closing(sqlite3.connect(index.path)) as conn:
        for name, text in texts.items():
            for word in lexical.query_words(text):
                assert list(derived.page_scores(conn, [word], [])) == [slots[name]], word
                assert holding(index, word) == ([name], 1), word
        # The accent composed in the query, decomposed in the page: both words are searched.
        words = lexical.query_words("caféine pepper")
        both = sorted([slots["accent"], slots["pepper"]])
        assert sorted(derived.page_scores(conn, words, [])) == both
        scores = derived.statement_scores(conn, words, both)
        assert sorted(scores) == both and min(scores.values()) > 0


def test_words_in_more_pages_than_the_gate_budget_gate_only_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = workshop_index(tmp_path)
    index.memory.write("shed", "- The shed is on the hill.\n")
    assert index.sync().added == 1  # "on" is in the slots 3, 4 and 5 now, "bench" in 1, 3 and 4
    monkeypatch.setattr(lexical, "GATE_BUDGET", 2)
    with closing(sqlite3.connect(index.path)) as conn:
        every = dict(
            conn.execute(
                "SELECT rowid, -bm25(lexical) FROM lexical WHERE lexical MATCH ?",
                ('"on" OR "bench"',),
            ).fetchall()
        )
        assert derived.page_scores(conn, [], [1, 2]) == {}  # a query without words
        # One word in more pages than the budget is no gate: only the listed slots are scored.
        assert derived.page_scores(conn, ["bench"], []) == {}
        assert sorted(derived.page_scores(conn, ["bench"], [2, 3])) == [3]
        # Two such words gate together while few enough pages hold both, and both are scored ...
        assert derived.page_scores(conn, ["on", "bench"], []) == {3: every[3], 4: every[4]}
        assert derived.page_scores(conn, ["on", "bench"], [5]) == {
            slot: every[slot] for slot in (3, 4, 5)
        }
        # ... and not when more pages than the budget do: three hold "the" and "bench".
        assert derived.page_scores(conn, ["the", "bench"], []) == {}
        assert sorted(derived.page_scores(conn, ["the", "bench"], [2])) == [2]


def test_a_sync_repairs_an_index_of_schema_4_without_an_embedding_request(tmp_path: Path) -> None:
    built = workshop_index(tmp_path)
    tables = derived_tables(built)
    hits = built.search("smooth brass bench", k=10, min_score=-1.0)
    assert len(hits) == 4
    as_schema_4(built)
    embedder = CountingEmbedder()
    index = VectorIndex(built.memory, embed=embedder, model_code="m")  # as a new process has it
    assert index.sync() == SyncReport(added=0, updated=0, removed=0, unchanged=4)
    assert embedder.calls == [] and embedder.batches == []
    # Derived from the stored vectors and the page files: the tables of a fresh index.
    slots_in_step(index)
    assert derived_tables(index) == tables
    assert index.search("smooth brass bench", k=10, min_score=-1.0) == hits
    assert embedder.calls == ["smooth brass bench"] and embedder.batches == []


def test_rows_of_a_release_without_derived_tables_are_found_once_repaired(tmp_path: Path) -> None:
    memory = workshop_memory(tmp_path)
    embedder = CountingEmbedder()
    index = VectorIndex(memory, embed=embedder, model_code="m")
    index.sync()
    embedder.batches.clear()
    # The old release deletes two pages, writes a new one, whose row takes the rowid freed
    # last, and rewrites a third: after a search has checked the derived data, before it reads.
    memory.delete("kiln")
    memory.delete("vise")
    memory.write("forge", "- The forge burns charcoal.\n")
    memory.write("lathe", "- The lathe moved to the shed.\n")
    query = "jaws charcoal shed bench"
    with profiled(AtCall(OPENING, 2, partial(old_release_sync, index))):
        hits = index.search(query, k=10, min_score=-1.0)
    # Slot 4 holds the keywords of "vise" and slot 3 the code of the page "lathe" was: the
    # search takes neither for the row that is there now, and returns the row in step.
    assert holding(index, "jaws") == (["forge"], 1) and not note_is_current(index)
    assert names(hits) == ["anvil"]
    # A cancelled sync lists no page and leaves the repair to the next one, which derives the
    # three slots again from the rows and the page files: the one request is for the page it adds.
    cancel = threading.Event()
    cancel.set()
    assert index.sync(cancel=cancel) == SyncReport(added=0, updated=0, removed=0, unchanged=0)
    assert holding(index, "jaws") == (["forge"], 1) and not note_is_current(index)
    memory.write("shelf", "- The shelf holds tins of rivets.\n")
    assert index.sync() == SyncReport(added=1, updated=0, removed=0, unchanged=3)
    assert embedder.batches == [2] and embedder.calls == [query]
    assert slots_in_step(index) == {"anvil": 1, "lathe": 3, "forge": 4, "shelf": 5}
    assert holding(index, "jaws") == ([], 0) and holding(index, "stoneware") == ([], 0)
    assert holding(index, "charcoal") == (["forge"], 1)
    assert names(index.search("charcoal", k=1)) == ["forge"]
    assert names(index.search("shed", k=1)) == ["lathe"] and index.search("jaws") == []


def test_a_row_repaired_after_its_page_changed_has_no_keywords_until_a_sync(tmp_path: Path) -> None:
    index = unrepaired_index(tmp_path / "memory")
    memory = index.memory
    # Since the old release indexed them, one page was deleted and the other swapped for a
    # link out of the memory; a third it indexed was rewritten.
    memory.write("shelf", "- The shelf holds tins of rivets.\n")
    old_release_sync(index)
    memory.delete("forge")
    (tmp_path / "elsewhere.md").write_text("- The press stamps copper tokens.\n", encoding="utf-8")
    memory.page_path("press").unlink()
    (tmp_path / "memory" / "press.md").symlink_to(tmp_path / "elsewhere.md")
    memory.write("shelf", "- The shelf was cleared.\n")
    # The search repairs first: the rows get their codes, and are found by their vectors.
    assert names(index.search("charcoal", k=1)) == ["forge"]
    assert names(index.search("copper tokens", k=1)) == ["press"]
    assert names(index.search("rivets", k=1)) == ["shelf"]
    assert note_is_current(index)
    for word in ("charcoal", "copper", "rivets", "cleared"):
        assert holding(index, word) == ([], 0)
    assert [slot for (slot,) in derived_tables(index)[1]] == [1, 2, 3, 4]
    # The sync writes the rows as the directory is now.
    assert index.sync() == SyncReport(added=0, updated=1, removed=2, unchanged=4)
    assert slots_in_step(index) == {"anvil": 1, "kiln": 2, "lathe": 3, "vise": 4, "shelf": 7}
    assert holding(index, "cleared") == (["shelf"], 1) and holding(index, "rivets") == ([], 0)


def test_a_repair_stops_when_the_index_is_cleared_under_it(tmp_path: Path) -> None:
    index = unrepaired_index(tmp_path)
    other = VectorIndex(MemoryDir(tmp_path), embed=hashed_embedding, model_code="m")
    # Another process clears the index after the repair has looked at it, before it writes.
    with profiled(AtCall(OPENING, 2, other.clear)):
        assert index.search("charcoal", min_score=-1.0) == []
    assert slots_in_step(index) == {} and derived_tables(index) == [[], [], [], []]
    assert index.sync().added == 6
    assert slots_in_step(index)["forge"] == 2 and names(index.search("charcoal", k=1)) == ["forge"]


def test_a_repair_disturbed_by_another_writer_is_checked_by_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(index_module, "_ROWS_PER_TRANSACTION", 1)  # a transaction per row
    index = unrepaired_index(tmp_path)
    other = VectorIndex(MemoryDir(tmp_path), embed=hashed_embedding, model_code="m")
    index.memory.write("shelf", "- The shelf holds tins of rivets.\n")
    # Another process indexes a page between the two transactions of the repair.
    with profiled(AtCall(OPENING, 3, partial(other.sync, names=["shelf"]))):
        assert names(index.search("charcoal", k=1)) == ["forge"]
    # What the other process wrote is not the repair's to vouch for: the note stays behind,
    # and the next call, which finds every slot in step, brings it up to date.
    assert not note_is_current(index)
    assert names(index.search("rivets", k=1)) == ["shelf"]
    assert slots_in_step(index) == {
        "anvil": 1,
        "kiln": 2,
        "lathe": 3,
        "vise": 4,
        "forge": 5,
        "press": 6,
        "shelf": 7,
    }


def test_statement_vectors_without_a_page_row_go_with_the_repair(tmp_path: Path) -> None:
    index = workshop_index(tmp_path)
    # A process that predates statement vectors and the derived tables removes the row of a
    # deleted page: the page's statement vectors and what slot 2 derived to stay behind.
    index.memory.delete("kiln")
    with closing(sqlite3.connect(index.path)) as conn, conn:
        conn.execute("DELETE FROM pages WHERE filename = 'kiln.md'")
        conn.execute("UPDATE meta SET value = value + 1 WHERE key = 'revision'")
    assert statement_files(index) == ["anvil.md", "kiln.md", "lathe.md", "vise.md"]
    assert holding(index, "stoneware") == ([], 1) and not note_is_current(index)
    assert index.sync() == SyncReport(added=0, updated=0, removed=0, unchanged=3)
    assert statement_files(index) == ["anvil.md", "lathe.md", "vise.md"]
    assert slots_in_step(index) == {"anvil": 1, "lathe": 3, "vise": 4}
    assert holding(index, "stoneware") == ([], 0)


class CutVectors:
    """The hashed embedder, which cuts the vector of a text of *lengths* to the length given."""

    def __init__(self, lengths: dict[str, int]) -> None:
        self.lengths = lengths

    def __call__(self, text: str) -> list[float]:
        return hashed_embedding(text)[: self.lengths.get(text)]


def test_a_page_embedded_to_no_vector_or_to_ragged_ones_is_left_to_the_next_sync(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    memory = workshop_memory(tmp_path)
    memory.write("ghost", "- The ghost page names the bench too.\n")
    memory.write("ragged", "- The ragged page names the bench.\n- Its second line is cut short.\n")
    cut = {  # no vector for the page "ghost"; half a vector for the second statement of "ragged"
        embedding_text(memory.read("ghost").raw): 0,
        page_statements("ragged", memory.read("ragged").raw)[1]: 512,
    }
    index = VectorIndex(memory, embed=CutVectors(cut), model_code="m")
    # One batch holds the six pages: the four that come back whole are written.
    with caplog.at_level(logging.WARNING, logger=index_module.logger.name):
        assert index.sync() == SyncReport(added=4, updated=0, removed=0, unchanged=0)
    assert [(record.levelname, record.args) for record in caplog.records] == [
        ("WARNING", ("ghost.md",)),
        ("WARNING", ("ragged.md",)),
    ]
    assert sorted(slots_in_step(index)) == ["anvil", "kiln", "lathe", "vise"]
    assert holding(index, "bench") == (["anvil", "lathe", "vise"], 3)
    assert statement_files(index) == ["anvil.md", "kiln.md", "lathe.md", "vise.md"]
    # The two have no row, and each sync asks for them again: one whose embedder answers
    # in full indexes them.
    assert index.sync() == SyncReport(added=0, updated=0, removed=0, unchanged=4)
    assert len(caplog.records) == 4
    whole = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    assert whole.sync() == SyncReport(added=2, updated=0, removed=0, unchanged=4)
    assert names(whole.search("ghost", k=1)) == ["ghost"]
    assert [(hit.name, hit.statement) for hit in whole.search("cut short", k=1)] == [("ragged", 1)]


def test_a_row_without_a_vector_is_never_a_hit_and_breaks_no_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = workshop_index(tmp_path)
    built.memory.write("ghost", "- The ghost page names the bench too.\n")
    assert built.sync().added == 1
    # The release before the derived tables stored a page that its embedder returned no
    # vector for, with an embedding of no bytes.
    with closing(sqlite3.connect(built.path)) as conn, conn:
        conn.execute("UPDATE pages SET embedding = x'' WHERE filename = 'ghost.md'")
    as_schema_4(built)
    index = VectorIndex(built.memory, embed=hashed_embedding, model_code="m")
    assert index.sync() == SyncReport(added=0, updated=0, removed=0, unchanged=5)
    # Its row has keywords and no code: its words match, and it is no candidate.
    assert holding(index, "bench") == (["anvil", "ghost", "lathe", "vise"], 4)
    hits = index.search("bench", k=10, min_score=-1.0)
    assert sorted(names(hits)) == ["anvil", "kiln", "lathe", "vise"]
    assert index.similar_pages("ghost") == [] and index.near_duplicates() == []
    monkeypatch.setattr(index_module, "_PAIR_PAGES", 4)  # compared as a page written last
    assert index.near_duplicates() == []


def test_clear_empties_the_derived_tables_and_a_sync_derives_them_again(tmp_path: Path) -> None:
    index = workshop_index(tmp_path)
    memory = index.memory
    memory.write("vise-copy", memory.read("vise").body, title="vise")
    index.sync()
    hits = index.search("smooth jaws", k=10, min_score=-1.0)
    tables = derived_tables(index)
    assert index.similar_pages("vise") == [("vise-copy", pytest.approx(1.0))]
    listed = index.frontmatters()
    assert list(listed) == ["anvil", "kiln", "lathe", "vise", "vise-copy"]
    assert listed == {name: memory.read(name).frontmatter for name in memory.page_names()}
    index.clear()
    assert derived_tables(index) == [[], [], [], []] and slots_in_step(index) == {}
    assert index.search("smooth jaws", min_score=-1.0) == [] and index.frontmatters() == {}
    assert index.similar_pages("vise") == [] and index.near_duplicates() == []
    assert index.sync() == SyncReport(added=5, updated=0, removed=0, unchanged=0)
    slots_in_step(index)
    assert derived_tables(index)[1:] == tables[1:]  # the keywords; the codes have new revisions
    assert index.search("smooth jaws", k=10, min_score=-1.0) == hits
    assert index.similar_pages("vise") == [("vise-copy", pytest.approx(1.0))]

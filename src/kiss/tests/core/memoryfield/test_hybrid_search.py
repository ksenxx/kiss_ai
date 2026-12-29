# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the hybrid search: page and statement vectors fused with keyword scores."""

import logging
import sqlite3
import threading
from contextlib import closing
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from kiss.core.memoryfield import codes
from kiss.core.memoryfield.index import SearchHit, SyncReport, VectorIndex, hashed_embedding
from kiss.core.memoryfield.pages import MemoryDir
from kiss.core.memoryfield.statements import page_statements, statement_text
from kiss.tests.core.memoryfield.support import Worker

QUERY = "kx9000 feeder schedule"
HARDWARE = (
    "- A power brick, four rubber feet and a bag of screws are in the drawer.\n"
    "- Spare parts on the shelf: a KX9000 motor, two belts and a hopper lid.\n"
)
SEASONS = ["feeder-autumn", "feeder-spring", "feeder-summer"]
# The pages of feeder_memory() by page embedding, nearest to QUERY first, and as the hybrid
# search ranks them: the words of "hardware" lift it.
BY_COSINE = ["feeder-schedule", "feeder-winter", *SEASONS, "hardware"]
FUSED = ["feeder-schedule", "feeder-winter", "hardware", *SEASONS]
narrow_embedding = partial(hashed_embedding, dims=64)


def feeder_memory(root: Path) -> MemoryDir:
    """Five pages about a feeder schedule and a parts list, the only page that names the KX9000."""
    memory = MemoryDir(root)
    for season in ("autumn", "spring", "summer", "winter"):
        memory.write(
            f"feeder-{season}",
            f"- Refill the hopper before the {season} holidays.\n"
            f"- The {season} feeder schedule lists every meal of the {season}.\n",
        )
    memory.write("feeder-schedule", "- Feeder schedule.\n- Meals are at dawn and at dusk.\n")
    memory.write("hardware", HARDWARE)
    return memory


def feeder_index(root: Path) -> VectorIndex:
    """The synced index of :func:`feeder_memory`."""
    index = VectorIndex(feeder_memory(root), embed=hashed_embedding, model_code="m")
    assert index.sync().added == 6
    return index


def names(hits: list[SearchHit]) -> list[str]:
    return [hit.name for hit in hits]


def similarity(index: VectorIndex, name: str) -> float:
    """A quarter of the cosine of page *name* to QUERY and three quarters of its best statement's.

    From the texts the index embeds, not from what it stores.
    """
    query = np.array(hashed_embedding(QUERY))
    raw = index.memory.read(name).raw
    page = query @ np.array(hashed_embedding(index.embedding_input(raw)))
    statements = [query @ np.array(hashed_embedding(text)) for text in page_statements(name, raw)]
    return float(0.25 * page + 0.75 * max(statements))


def standardized(values: np.ndarray) -> np.ndarray:
    """*values* as z-scores over the candidates of one search."""
    result: np.ndarray = (values - values.mean()) / (values.std() + 1e-9)
    return result


def statement_cosines(blob: bytes, vector: np.ndarray) -> np.ndarray:
    """The cosines of *vector* to a page's statement vectors: count, factors, then int8 codes."""
    count = int.from_bytes(blob[:4], "little")
    quantized = np.frombuffer(blob, dtype=np.int8, offset=4 + 4 * count).reshape(-1, len(vector))
    result: np.ndarray = np.frombuffer(blob, dtype="<f4", count=count, offset=4) * (
        quantized @ vector
    )
    return result


def expected_scores(index: VectorIndex, query: str) -> dict[str, float]:
    """The score of each page of a small *index* for *query*, from what its file stores.

    The page cosines come from the float32 page vectors, the statement cosines from
    the int8 statement vectors, the BM25 of the pages from the index's FTS5 table
    and that of the statements from an FTS5 table made here, a row per statement.
    """
    vector = np.asarray(hashed_embedding(query), dtype=np.float32)
    match = " OR ".join(query.split())
    with closing(sqlite3.connect(index.path)) as conn:
        rows = conn.execute("SELECT rowid, filename, embedding FROM pages").fetchall()
        coded = dict(conn.execute("SELECT filename, embeddings FROM statements").fetchall())
        page_bm25 = dict(
            conn.execute(
                "SELECT rowid, -bm25(lexical) FROM lexical WHERE lexical MATCH ?", (match,)
            ).fetchall()
        )
    statement_bm25 = dict.fromkeys(page_bm25, 0.0)
    with closing(sqlite3.connect(":memory:")) as fts:
        fts.execute("CREATE VIRTUAL TABLE s USING fts5(title, text, tokenize='porter unicode61')")
        for slot, filename, _blob in rows:
            page = index.memory.read(filename[:-3])
            for ordinal in range(len(page_statements(page.name, page.raw))):
                fts.execute(
                    "INSERT INTO s (rowid, title, text) VALUES (?, ?, ?)",
                    (slot * 1000 + ordinal, page.title, statement_text(page.raw, ordinal)),
                )
        for rowid, score in fts.execute("SELECT rowid, -bm25(s) FROM s WHERE s MATCH ?", (match,)):
            statement_bm25[rowid // 1000] = max(score, statement_bm25.get(rowid // 1000, 0.0))
    pages = np.array([np.frombuffer(blob, dtype="<f4") @ vector for _slot, _name, blob in rows])
    best = [statement_cosines(coded[filename], vector) for _slot, filename, _blob in rows]
    similarity = 0.25 * pages + 0.75 * np.array([cosines.max() for cosines in best])
    keywords = 0.3 * standardized(np.array([page_bm25.get(row[0], 0.0) for row in rows]))
    keywords += 0.3 * standardized(np.array([statement_bm25.get(row[0], 0.0) for row in rows]))
    scores = (similarity + similarity.std() * keywords).tolist()
    return {row[1][:-3]: score for row, score in zip(rows, scores, strict=True)}


def test_a_page_that_holds_a_rare_query_word_is_lifted_above_nearer_pages(tmp_path: Path) -> None:
    index = feeder_index(tmp_path)
    hybrid = index.search(QUERY, k=10, min_score=-1.0)
    assert names(hybrid) == FUSED and not any(hit.by_page for hit in hybrid)
    # The statement that answers: the one line of each page that is about the query.
    assert [hit.statement for hit in hybrid] == [0, 1, 1, 1, 1, 1]
    # Asked to rank by page embedding, and on an index without statements, the words do not count.
    by_page = index.search(QUERY, k=10, min_score=-1.0, by_page=True)
    assert names(by_page) == BY_COSINE and all(hit.by_page for hit in by_page)
    plain = VectorIndex(index.memory, embed=hashed_embedding, model_code="m", statements=False)
    assert plain.search(QUERY, k=10, min_score=-1.0) == by_page


def test_a_keyword_match_outside_the_vector_shortlist_is_a_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = feeder_index(tmp_path)
    whole = index.search(QUERY, k=3, min_score=-1.0)
    assert names(whole) == FUSED[:3]
    # Only three pages are read for their vectors: "hardware", the farthest, is not one.
    monkeypatch.setattr(codes, "SHORTLIST", 1)
    by_page = index.search(QUERY, k=3, min_score=-1.0, by_page=True)
    assert len(by_page) == 3 and "hardware" not in names(by_page)
    # It holds a query word, as every page here does: the candidates are all six again.
    narrowed = index.search(QUERY, k=3, min_score=-1.0)
    assert names(narrowed) == FUSED[:3]
    assert [hit.score for hit in narrowed] == pytest.approx([hit.score for hit in whole])


def test_a_score_is_similarity_plus_standardized_bm25_and_min_score_cuts_it(tmp_path: Path) -> None:
    index = feeder_index(tmp_path / "six")
    hits = index.search(QUERY, k=10, min_score=-1.0)
    fused = {hit.name: hit.score for hit in hits}
    assert len(hits) == 6 and fused == pytest.approx(expected_scores(index, QUERY), abs=1e-6)
    # The words count: no page scores the similarity of its vectors alone.
    assert all(abs(score - similarity(index, name)) > 0.01 for name, score in fused.items())
    # min_score cuts that score only: "hardware" is under 0.27 by its vectors and over it with
    # its words, "feeder-autumn" the other way round.
    assert similarity(index, "hardware") < 0.27 < fused["hardware"]
    assert fused["feeder-autumn"] < 0.27 < similarity(index, "feeder-autumn")
    assert names(index.search(QUERY, k=10, min_score=0.27)) == FUSED[:3]
    assert names(index.search(QUERY, k=10, min_score=0.27, by_page=True)) == BY_COSINE[:2]
    # One candidate has nothing to be compared with: its score is its similarity.
    memory = MemoryDir(tmp_path / "one")
    memory.write("hardware", HARDWARE)
    alone = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    alone.sync()
    (hit,) = alone.search(QUERY, min_score=-1.0)
    assert hit.score == pytest.approx(similarity(alone, "hardware"), abs=1e-3)
    assert hit.score == pytest.approx(expected_scores(alone, QUERY)["hardware"], abs=1e-6)


def test_one_page_without_statement_vectors_ranks_the_whole_search_by_page(tmp_path: Path) -> None:
    index = feeder_index(tmp_path)
    memory = index.memory
    # A page indexed by an index without statements: its row only lacks them, and a sync
    # with no time for the backfill leaves it so.
    memory.write("feeder-notes", "- The feeder jams when the hopper is damp.\n")
    plain = VectorIndex(memory, embed=hashed_embedding, model_code="m", statements=False)
    assert plain.sync() == SyncReport(added=1, updated=0, removed=0, unchanged=6)
    assert index.sync(backfill_seconds=0) == SyncReport(added=0, updated=0, removed=0, unchanged=6)
    hits = index.search(QUERY, k=10, min_score=-1.0)
    assert len(hits) == 7 and all(hit.by_page and hit.statement is None for hit in hits)
    assert hits == plain.search(QUERY, k=10, min_score=-1.0) and hits[-1].name == "hardware"
    # Once the backfill has embedded its statements the search fuses again.
    assert index.sync() == SyncReport(added=0, updated=1, removed=0, unchanged=6)
    hits = index.search(QUERY, k=10, min_score=-1.0)
    assert len(hits) == 7 and not any(hit.by_page for hit in hits)
    assert names(hits).index("hardware") < names(hits).index("feeder-autumn")


def test_each_embedder_of_a_shared_index_file_searches_the_rows_of_its_dimension(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    memory = MemoryDir(tmp_path)
    memory.write("pump", "- The pump hums at night.\n")
    wide = VectorIndex(memory, embed=hashed_embedding, model_code="shared")
    wide.sync()
    memory.write("valve", "- The valve hums at noon.\n")
    narrow = VectorIndex(memory, embed=narrow_embedding, model_code="shared")
    assert narrow.sync() == SyncReport(added=1, updated=0, removed=0, unchanged=1)
    # Both pages hold the query's word; each index returns the one embedded at its dimension.
    with caplog.at_level(logging.WARNING):
        assert names(wide.search("hums", min_score=-1.0)) == ["pump"]
        assert names(narrow.search("hums", min_score=-1.0)) == ["valve"]
    assert "Skipping 1 row(s): stored dimension 64 != query dimension 1024" in caplog.text
    assert "Skipping 1 row(s): stored dimension 1024 != query dimension 64" in caplog.text
    # A page embedded again at the other dimension leaves the first one's rows.
    memory.write("pump", "- The pump hums at dawn.\n")
    assert narrow.sync() == SyncReport(added=0, updated=1, removed=0, unchanged=1)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert wide.search("hums", min_score=-1.0) == []
        assert sorted(names(narrow.search("hums", min_score=-1.0))) == ["pump", "valve"]
    assert caplog.text.count("Skipping") == 1 and "Skipping 2 row(s)" in caplog.text


def churn(index: VectorIndex, rounds: int, gone: list[str]) -> None:
    """Each round writes a page, deletes the page of the round before and syncs *index*.

    A name is in *gone* once the sync that removed its row has returned.
    """
    for i in range(rounds):
        index.memory.write(f"note-{i:02d}", f"- Entry {i} of the shared tank log.\n")
        if i:
            index.memory.delete(f"note-{i - 1:02d}")
        index.sync()
        if i:
            gone.append(f"note-{i - 1:02d}")


def search_until(index: VectorIndex, stop: threading.Event, gone: list[str]) -> int:
    """Search *index* until *stop* is set; return the number of searches made.

    No hit is a page that was in *gone* when its search began.
    """
    searches = 0
    while not stop.is_set():
        removed = set(gone)
        found = set(names(index.search("shared tank log", k=50, min_score=-1.0)))
        assert not removed & found, f"search {searches} returned removed pages"
        searches += 1
    return searches


def test_a_search_beside_a_writer_returns_no_page_whose_removal_was_synced(tmp_path: Path) -> None:
    writer = VectorIndex(MemoryDir(tmp_path), embed=hashed_embedding, model_code="m")
    reader = VectorIndex(MemoryDir(tmp_path), embed=hashed_embedding, model_code="m")
    gone: list[str] = []
    stop = threading.Event()
    searching = Worker(search_until, reader, stop, gone)
    try:
        Worker(churn, writer, 40, gone).result(120)
    finally:
        stop.set()
    assert searching.result(60) > 0  # it searched, and no search raised
    assert names(reader.search("shared tank log", k=50, min_score=-1.0)) == ["note-39"]

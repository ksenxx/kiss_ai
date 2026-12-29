# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for statement vectors: the page split, their storage and two-stage search.

The search ranks a page by its similarity, a quarter its own cosine and three
quarters its best statement's, and by the keyword scores of the two (the
keyword side has its own tests in ``test_hybrid_search.py``).

Everything runs through ``MemoryDir`` and ``VectorIndex`` on real page files
and a real index file, with the offline hashed embedder.
"""

import math
import sqlite3
import struct
import threading
import time
import zlib
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from kiss.core.memoryfield import index as index_module
from kiss.core.memoryfield.index import (
    HASHED_EMBEDDING_DIMS,
    INT8_TOLERANCE,
    PAGE_COSINE_SHARE,
    SCHEMA_VERSION,
    SyncReport,
    VectorIndex,
    hashed_embedding,
    normalize,
    serialize_float32,
    serialize_statements,
)
from kiss.core.memoryfield.pages import MemoryDir
from kiss.core.memoryfield.statements import (
    MAX_CODE_BYTES,
    MAX_PAGE_STATEMENTS,
    MAX_PREFIX_BYTES,
    MAX_STATEMENT_BYTES,
    page_statements,
    statement_text,
    statement_texts,
)
from kiss.tests.core.memoryfield.test_fast_paths import CountingEmbedder

PAGE = """\
---
title: Daemon notes
---
Intro paragraph that runs
over two lines.

# Ports
- the daemon listens on port 8787
  unless KISS_WEB_PORT is set
1. numbered items are bullets too
* so are stars

| name | value |
|------|-------|
| port | 8787 |

## Restart
```bash
systemctl --user restart kiss-web

```
```
```
Text right after a fence.
```
an open fence runs to the end
"""


def stored(index: VectorIndex) -> dict[str, tuple[int, int, int]]:
    """``{filename: (page revision, statements revision, number of vectors)}`` per stored row."""
    with closing(sqlite3.connect(index.path)) as conn:
        rows = conn.execute(
            "SELECT p.filename, p.revision, s.revision, LENGTH(s.embeddings)"
            " FROM pages p JOIN statements s ON s.filename = p.filename"
        ).fetchall()
    # An int8 row: a count of four bytes, then a float32 factor and a code of one byte per
    # component for each vector.
    return {row[0]: (row[1], row[2], row[3] // (HASHED_EMBEDDING_DIMS + 4)) for row in rows}


def statement_rows(index: VectorIndex) -> dict[str, tuple[int, str, bytes]]:
    """``{filename: (revision, format, vectors)}`` per row of the statements table."""
    with closing(sqlite3.connect(index.path)) as conn:
        rows = conn.execute("SELECT filename, revision, format, embeddings FROM statements")
        return {filename: (revision, layout, blob) for filename, revision, layout, blob in rows}


def as_float16_row(index: VectorIndex, name: str) -> None:
    """Store the statement vectors of page *name* as the releases before the int8 codes did.

    Format ``"1"``: the unit vector of each statement as little-endian float16, one after
    the other.  The row keeps its revision.
    """
    vectors = [index.embed(text) for text in page_statements(name, index.memory.read(name).raw)]
    blob = b"".join(struct.pack(f"<{len(vector)}e", *normalize(vector)) for vector in vectors)
    with closing(sqlite3.connect(index.path)) as conn, conn:
        conn.execute(
            "UPDATE statements SET format = '1', embeddings = ? WHERE filename = ?",
            (blob, f"{name}.md"),
        )


def ranking(index: VectorIndex) -> list[tuple[str, float]]:
    """Names and scores of the pages *index* returns for the saffron query."""
    return [(hit.name, hit.score) for hit in index.search("saffron threads", k=3)]


def cooking_memory(root: Path) -> MemoryDir:
    """Three pages; only one statement of the long ``kitchen`` page is about saffron."""
    memory = MemoryDir(root)
    filler = "\n".join(f"- shelf {i} holds flour sugar salt pepper rice beans" for i in range(40))
    memory.write("kitchen", f"# Shelves\n{filler}\n\n# Spices\n- saffron threads cost a fortune\n")
    memory.write("saffron-shop", "# Shop\n- the spice shop sells paprika and saffron powder\n")
    memory.write("garage", "# Tools\n- the garage holds a hammer and a saw\n")
    return memory


def test_a_page_is_cut_into_bullets_paragraphs_table_rows_and_code_blocks() -> None:
    assert page_statements("daemon", PAGE) == [
        "Daemon notes\nIntro paragraph that runs over two lines.",
        "Daemon notes - Ports\n- the daemon listens on port 8787 unless KISS_WEB_PORT is set",
        "Daemon notes - Ports\n1. numbered items are bullets too",
        "Daemon notes - Ports\n* so are stars",
        "Daemon notes - Ports\n| name | value |",
        "Daemon notes - Ports\n| port | 8787 |",
        "Daemon notes - Restart\nsystemctl --user restart kiss-web\n",
        "Daemon notes - Restart\nText right after a fence.",
        "Daemon notes - Restart\nan open fence runs to the end",
    ]
    # The statement as written in the page, without the prefix it is embedded with.
    assert statement_text(PAGE, 1) == (
        "- the daemon listens on port 8787 unless KISS_WEB_PORT is set"
    )
    assert statement_text(PAGE, 9) == "" and statement_text(PAGE, -1) == ""
    # Several at once, in the order asked, each as statement_text gives it.
    assert statement_texts(PAGE, (7, 1, 9, -1)) == [
        "Text right after a fence.",
        "- the daemon listens on port 8787 unless KISS_WEB_PORT is set",
        "",
        "",
    ]
    assert statement_texts(PAGE, ()) == []
    # A page without a title is titled by its name; headings alone are no statement.
    assert page_statements("bare-name", "one line") == ["bare-name\none line"]
    assert page_statements("empty", "# Only\n## Headings\n\n") == []
    # A fence closes on a line of its own character and at least its length; a line
    # that starts with a hashtag is text: a heading has a space after its marks.
    nested = (
        "````markdown\n```python\n# not a heading\n```\n````\n"
        "~~~\ntilde `fence`\n~~~\n#incident-123 reopens\n"
    )
    assert page_statements("p", nested) == [
        "p\n```python\n# not a heading\n```",
        "p\ntilde `fence`",
        "p\n#incident-123 reopens",
    ]


def test_statements_are_cut_to_their_byte_limits_and_counted_per_page() -> None:
    long_page = "é" * 3000 + "\n\n```\n" + "x" * 3000 + "\n```\n"
    paragraph, code = page_statements("pg", long_page)
    assert len(paragraph.encode()) == MAX_STATEMENT_BYTES - 1  # never half a character
    assert len(code.encode()) == MAX_CODE_BYTES
    many = "\n".join(f"- item {i}" for i in range(MAX_PAGE_STATEMENTS + 5))
    assert len(page_statements("p", many)) == MAX_PAGE_STATEMENTS
    assert statement_text(many, MAX_PAGE_STATEMENTS) == ""
    # A long title and heading are cut, never the statement they introduce.
    crowded = f"---\ntitle: {'T' * 3000}\n---\n# {'H' * 3000}\nThe fact.\n"
    assert page_statements("p", crowded) == ["T" * MAX_PREFIX_BYTES + "\nThe fact."]


def test_int8_blob_holds_a_count_then_a_factor_and_the_codes_of_each_vector() -> None:
    layout, blob = serialize_statements([[3.0, 4.0], [0.0, 0.0], [0.0, -2.0]])
    # The count and three float32 factors, little-endian, then the codes: each vector scaled
    # so that its largest component is 127.  The factor is 1 over their length, 0 for a
    # zero vector.
    assert (layout, len(blob)) == ("1b", 4 + 3 * 4 + 3 * 2) and blob[:4] == b"\x03\0\0\0"
    assert np.frombuffer(blob, dtype=np.int8, offset=16).tolist() == [95, 127, 0, 0, 0, -127]
    factors = np.frombuffer(blob, dtype="<f4", count=3, offset=4).tolist()
    assert factors == pytest.approx([1 / math.hypot(95, 127), 0.0, 1 / 127]) and factors[1] == 0.0
    assert serialize_statements([]) == ("1b", b"")
    # Dense vectors as long as those of text-embedding-3-small, of any length: the codes
    # of each, scaled to unit length, lie within the tolerance of the unit vector, and
    # their cosine to any unit vector is no further than that from the vector's own.
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((20, 1536)) + rng.standard_normal(1536)
    units = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    layout, blob = serialize_statements(vectors.tolist())
    codes = np.frombuffer(blob, dtype=np.int8, offset=4 + 4 * 20).reshape(20, 1536)
    images = np.frombuffer(blob, dtype="<f4", count=20, offset=4)[:, None] * codes
    distance = np.linalg.norm(images - units, axis=1).max()
    assert layout == "1b" and 0.005 < distance < 0.015 < INT8_TOLERANCE
    exact = units @ units.T
    assert exact.min() > 0.4 and 1e-4 < np.abs(images @ units.T - exact).max() < distance
    # One vector whose codes lie further, and the page's vectors are stored as float16:
    # the unit vectors, each to within 5e-4.
    vectors[7] = [1.0] + [0.0038] * 1535
    units[7] = vectors[7] / np.linalg.norm(vectors[7])
    layout, blob = serialize_statements(vectors.tolist())
    halves = np.frombuffer(blob, dtype="<f2").reshape(20, 1536)
    assert layout == "1" and 1e-5 < np.linalg.norm(halves - units, axis=1).max() < 5e-4


def test_a_search_reads_int8_and_float16_rows_and_no_other_format(tmp_path: Path) -> None:
    memory = cooking_memory(tmp_path)
    memory.write("headings", "# Saffron\n## Saffron threads\n", title="Saffron threads")
    index = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    index.sync()
    ranked = [  # name, best statement, the nearest statements (equal ones in page order)
        ("headings", None, (), False),  # a page without a statement, ranked among those with
        ("kitchen", 40, (40, 0, 1, 2), False),
        ("saffron-shop", 0, (0,), False),
        ("garage", 0, (0,), False),
    ]
    int8_hits = index.search("saffron threads", k=4, min_score=-1.0)
    assert [(hit.name, hit.statement, hit.statements, hit.by_page) for hit in int8_hits] == ranked
    # The long page and the page without a statement as an earlier release stored them: 41
    # float16 vectors and none.  The two other rows keep their int8 codes.
    as_float16_row(index, "kitchen")
    as_float16_row(index, "headings")
    rows = statement_rows(index)
    assert [rows[name][1] for name in sorted(rows)] == ["1b", "1", "1", "1b"]
    assert [len(rows[name][2]) for name in sorted(rows)] == [1032, 0, 41 * 2048, 1032]
    # One search ranks the four pages with their statements, whichever way they are stored.
    hits = index.search("saffron threads", k=4, min_score=-1.0)
    assert [(hit.name, hit.statement, hit.statements, hit.by_page) for hit in hits] == ranked
    assert [hit.score for hit in hits] == pytest.approx([hit.score for hit in int8_hits], abs=1e-3)
    # A float16 row has the page's statements: a sync embeds nothing and leaves it as it is.
    assert index.sync() == SyncReport(added=0, updated=0, removed=0, unchanged=4)
    assert statement_rows(index) == rows
    # A row of a format this code does not read is no statement vector: the search ranks by
    # page embedding until a sync has embedded the page's statements again, as int8 codes.
    with closing(sqlite3.connect(index.path)) as conn, conn:
        conn.execute("UPDATE statements SET format = '2' WHERE filename = 'garage.md'")
    assert all(hit.by_page for hit in index.search("saffron threads", k=4, min_score=-1.0))
    assert index.sync() == SyncReport(added=0, updated=1, removed=0, unchanged=3)
    assert statement_rows(index) == rows | {"garage.md": (5, "1b", rows["garage.md"][2])}


def wide_embedding(text: str) -> list[float]:
    """A vector of 8,192 dimensions that only *text* decides."""
    rng = np.random.RandomState(zlib.crc32(text.encode()))
    vector: list[float] = rng.standard_normal(8192).tolist()
    return vector


def test_scoring_statements_runs_on_the_calling_thread(tmp_path: Path) -> None:
    """Searching pages of 100 wide statement vectors takes no CPU time on other threads.

    OpenBLAS runs the product of 100 vectors of 8,192 dimensions with a query on all
    its threads, which then spin (2.3 s of CPU for one product, measured with 64 threads):
    with such a product in the scoring of a page's statements, the process uses many times
    the CPU time of the searching thread on a machine with four cores or more.  Where the
    library has one thread, or puts idle threads to sleep at once (Accelerate), the test
    cannot tell.
    """
    memory = MemoryDir(tmp_path)
    for page in range(4):
        memory.write(f"page-{page}", "".join(f"- Note {i} of page {page}.\n" for i in range(100)))
    index = VectorIndex(memory, embed=wide_embedding, model_code="m")
    assert index.sync().added == 4
    queries = [
        page_statements(f"page-{page}", memory.read(f"page-{page}").raw)[7] for page in range(4)
    ]
    for layout in ("1b", "1"):  # int8 codes as the sync stored them, then float16 vectors
        assert {row[1] for row in statement_rows(index).values()} == {layout}
        process, own = time.process_time(), time.thread_time()
        for _ in range(10):
            for page, query in enumerate(queries):
                hit = index.search(query, k=1)[0]
                assert (hit.name, hit.statement) == (f"page-{page}", 7)
        process, own = time.process_time() - process, time.thread_time() - own
        assert process < 2 * own
        for page in range(4):
            as_float16_row(index, f"page-{page}")


def spiky_embedding(text: str) -> list[float]:
    """1,536 dimensions: nearly all of a text with "spike" in the first, none of one with "tail"."""
    if "spike" in text:
        return [1.0] + [0.0038] * 1535
    if "tail" in text:
        return [0.0] + [1.0] * 1535
    rng = np.random.RandomState(zlib.crc32(text.encode()))
    vector: list[float] = rng.standard_normal(1536).tolist()
    return vector


def test_vectors_that_int8_codes_would_distort_are_stored_as_float16(tmp_path: Path) -> None:
    memory = MemoryDir(tmp_path)
    memory.write("spike", "- one spike\n")
    memory.write("dense", "- a dense note\n- another dense note\n")
    index = VectorIndex(memory, embed=spiky_embedding, model_code="m")
    index.sync()
    # Scaled to a largest component of 127, the 1,535 small components of the spike all
    # round to zero, a seventh of its length: that page's row holds float16 vectors.
    rows = statement_rows(index)
    assert [(rows[name][1], len(rows[name][2])) for name in sorted(rows)] == [
        ("1b", 4 + 2 * 1540),
        ("1", 2 * 1536),
    ]
    # Alone in the memory the page scores its similarity: the cosine of the spike to the
    # tail, for the page and for its statement.
    memory.delete("dense")
    index.sync()
    (hit,) = index.search("tail", k=2)
    cosine = math.sumprod(normalize(spiky_embedding("spike")), normalize(spiky_embedding("tail")))
    assert cosine == pytest.approx(0.1472574) and hit.score == pytest.approx(cosine, abs=1e-4)


def test_search_ranks_a_page_by_itself_and_its_best_statement(tmp_path: Path) -> None:
    memory = cooking_memory(tmp_path)
    index = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    assert index.sync() == SyncReport(added=3, updated=0, removed=0, unchanged=0)
    assert {name: row[2] for name, row in stored(index).items()} == {
        "garage.md": 1,
        "kitchen.md": 41,
        "saffron-shop.md": 1,
    }
    hits = index.search("saffron threads", k=3)
    assert [hit.name for hit in hits] == ["kitchen", "saffron-shop"]
    # The hit names the statement that matched: the last of the page's 41.
    assert hits[0].statement == 40
    assert statement_text(memory.read("kitchen").raw, 40) == "- saffron threads cost a fortune"
    assert hits[0].score > hits[1].score > 0
    # One vector per page dilutes the saffron line among forty shelves.
    by_page = VectorIndex(memory, embed=hashed_embedding, model_code="m", statements=False)
    assert by_page.sync() == SyncReport(added=0, updated=0, removed=0, unchanged=3)
    page_hits = by_page.search("saffron threads", k=3)
    assert [hit.name for hit in page_hits] == ["saffron-shop", "kitchen"]
    assert all(hit.statement is None for hit in page_hits)
    # Asked to, an index with statements ranks by page embedding alone.
    assert ranking(by_page) == [
        (hit.name, hit.score) for hit in index.search("saffron threads", k=3, by_page=True)
    ]
    # Alone in its memory a page is compared with nothing, and its score is its
    # similarity: a quarter its own cosine and three quarters its best statement's.
    statement = page_statements("kitchen", memory.read("kitchen").raw)[40]
    cosine = math.sumprod(hashed_embedding(statement), hashed_embedding("saffron threads"))
    memory.delete("saffron-shop")
    memory.delete("garage")
    assert index.sync().removed == 2
    (alone,) = index.search("saffron threads", k=3)
    similarity = PAGE_COSINE_SHARE * page_hits[1].score + (1 - PAGE_COSINE_SHARE) * cosine
    assert (alone.name, alone.statement) == ("kitchen", 40)
    assert alone.score == pytest.approx(similarity, abs=1e-3)


def test_only_the_shortlists_of_the_two_sides_are_ranked_by_statement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    memory = cooking_memory(tmp_path)
    index = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    index.sync()
    monkeypatch.setattr(index_module, "SHORTLIST_PAGES", 1)
    # One page from each side: saffron-shop is the nearest by page embedding, and
    # kitchen, far from the query as a page, is the best by its words.
    hits = index.search("saffron threads", k=1, min_score=-1.0)
    assert [(hit.name, hit.statement) for hit in hits] == [("kitchen", 40)]
    # The shortlists are exactly that long: a page that ties with saffron-shop on
    # both sides (a copy, here without statement vectors) is not read and causes
    # no fallback.
    memory.write("zz-copy", memory.read("saffron-shop").body, title="saffron shop")
    index.sync()
    with closing(sqlite3.connect(index.path)) as conn, conn:
        conn.execute("DELETE FROM statements WHERE filename = 'zz-copy.md'")
    (hit,) = index.search("saffron threads", k=1)
    assert (hit.name, hit.statement, hit.by_page) == ("kitchen", 40, False)
    # A larger k widens them, and the copy is among the pages to rank.
    assert all(hit.by_page for hit in index.search("saffron threads", k=2))


def test_search_ranks_by_page_until_the_whole_shortlist_has_statements(tmp_path: Path) -> None:
    memory = cooking_memory(tmp_path)
    by_page = VectorIndex(memory, embed=hashed_embedding, model_code="m", statements=False)
    assert by_page.sync().added == 3
    assert stored(by_page) == {}  # an index without statements stores none
    index = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    # No time for the backfill: nothing is embedded and the ranking is the page ranking.
    assert index.sync(backfill_seconds=0) == SyncReport(0, 0, 0, 0)
    assert stored(index) == {} and ranking(index) == ranking(by_page)
    # A modified page is embedded whatever the backfill is allowed, statements included;
    # the two other pages still lack theirs, so the ranking stays the page ranking.
    memory.write("garage", "# Tools\n- the garage holds a hammer and a saffron grinder\n")
    assert index.sync(backfill_seconds=0) == SyncReport(0, 1, 0, 0)
    assert list(stored(index)) == ["garage.md"]
    assert len(ranking(by_page)) == 3 and ranking(index) == ranking(by_page)
    assert all(hit.statement is None for hit in index.search("saffron threads", k=3))
    # The backfill embeds the rest; each row and its statements share one revision.
    assert index.sync() == SyncReport(added=0, updated=2, removed=0, unchanged=1)
    assert all(page == statements for page, statements, _ in stored(index).values())
    assert [name for name, _ in ranking(index)] == ["kitchen", "saffron-shop", "garage"]
    assert [name for name, _ in ranking(by_page)] == ["saffron-shop", "garage", "kitchen"]
    assert index.sync() == SyncReport(added=0, updated=0, removed=0, unchanged=3)


def test_a_row_rewritten_without_statements_outdates_them(tmp_path: Path) -> None:
    """A process that predates statement vectors rewrites a page row and leaves the statements."""
    memory = cooking_memory(tmp_path)
    index = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    index.sync()
    before = stored(index)["kitchen.md"]
    memory.write("kitchen", "# Spices\n- saffron threads cost a fortune\n- so does vanilla\n")
    old_process = VectorIndex(memory, embed=hashed_embedding, model_code="m", statements=False)
    assert old_process.sync().updated == 1
    page_revision, statements_revision, vectors = stored(index)["kitchen.md"]
    assert (statements_revision, vectors) == before[1:] and page_revision > statements_revision
    # The 41 stale vectors are not used: the shortlist falls back to the page ranking.
    assert all(hit.statement is None for hit in index.search("saffron threads", k=3))
    assert index.sync() == SyncReport(added=0, updated=1, removed=0, unchanged=2)
    assert stored(index)["kitchen.md"][2] == 2
    assert index.search("vanilla", k=1)[0].statement == 1


def test_a_removed_page_takes_its_statement_vectors_and_a_clear_takes_all(tmp_path: Path) -> None:
    memory = cooking_memory(tmp_path)
    index = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    index.sync()
    rows = statement_rows(index)
    # Removed by a sync of its name and by one of the whole memory: the statement vectors
    # of the deleted page go with its row, and the other pages' stay as they were.
    memory.delete("garage")
    assert index.sync(names=["garage"]) == SyncReport(added=0, updated=0, removed=1, unchanged=0)
    del rows["garage.md"]
    assert statement_rows(index) == rows
    memory.delete("saffron-shop")
    assert index.sync() == SyncReport(added=0, updated=0, removed=1, unchanged=1)
    del rows["saffron-shop.md"]
    assert statement_rows(index) == rows and sorted(stored(index)) == ["kitchen.md"]
    index.clear()
    assert statement_rows(index) == {}


def test_a_page_without_statements_keeps_its_page_score(tmp_path: Path) -> None:
    memory = MemoryDir(tmp_path)
    memory.write("headings", "# Saffron\n## Saffron threads\n", title="Saffron threads")
    memory.write("whole", "- saffron threads are dried stigmas\n")
    index = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    index.sync()
    assert stored(index)["headings.md"][2] == 0
    hits = {hit.name: hit for hit in index.search("saffron threads", k=3)}
    assert hits["whole"].statement == 0 and hits["headings"].statement is None
    # The search did rank with statements: this page just has none to offer.
    assert not any(hit.by_page for hit in hits.values())
    by_page = VectorIndex(memory, embed=hashed_embedding, model_code="m", statements=False)
    page_hits = by_page.search("saffron threads", k=3)
    assert all(hit.by_page for hit in page_hits)
    # Its own cosine stands in for a best statement's: alone in the memory, where a
    # score is the similarity, the page scores what it does as a page.
    memory.delete("whole")
    index.sync()
    (hit,) = index.search("saffron threads", k=3)
    assert (hit.name, hit.statement, hit.by_page) == ("headings", None, False)
    assert hit.score == pytest.approx(page_hits[0].score, abs=1e-6)


@pytest.mark.parametrize(
    "damage",
    [
        "embeddings = substr(embeddings, 1, LENGTH(embeddings) - 1028)",
        "embeddings = zeroblob(4)",
        "format = '1', embeddings = zeroblob(2049)",
    ],
    ids=["int8-cut", "int8-of-none", "float16"],
)
def test_statement_vectors_that_cannot_be_read_count_as_missing(
    tmp_path: Path, damage: str
) -> None:
    memory = cooking_memory(tmp_path)
    index = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    index.sync()
    assert not any(hit.by_page for hit in index.search("saffron threads", k=3))
    # The 41 vectors of the long page less the bytes of one, a count of none, and float16
    # vectors with one byte more than a vector.
    with closing(sqlite3.connect(index.path)) as conn, conn:
        conn.execute(f"UPDATE statements SET {damage} WHERE filename = 'kitchen.md'")
    damaged = index.search("saffron threads", k=3)
    with closing(sqlite3.connect(index.path)) as conn, conn:
        conn.execute("DELETE FROM statements WHERE filename = 'kitchen.md'")
    # The search ranks by page embedding, as it does for a page whose row is missing.
    assert damaged == index.search("saffron threads", k=3)
    assert len(damaged) == 2 and all(hit.by_page for hit in damaged)


def test_an_index_from_before_statement_vectors_is_migrated(tmp_path: Path) -> None:
    memory = cooking_memory(tmp_path)
    VectorIndex(memory, embed=hashed_embedding, model_code="m").sync()
    path = tmp_path / "m.sqlite3"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DROP TABLE statements")
        conn.execute("UPDATE meta SET value = '3' WHERE key = 'schema_version'")
    index = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    assert [hit.name for hit in index.search("saffron threads", k=1)] == ["saffron-shop"]
    assert index.sync() == SyncReport(added=0, updated=3, removed=0, unchanged=0)
    assert [hit.name for hit in index.search("saffron threads", k=1)] == ["kitchen"]
    with closing(sqlite3.connect(path)) as conn:
        version = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
    assert version[0] == SCHEMA_VERSION == "7"


def as_last_release(index: VectorIndex, embedder: CountingEmbedder) -> None:
    """Leave *index* as release 2026.11.4 wrote it and forget the requests *embedder* answered.

    That release embedded under input format 2, in which a blank page was
    the empty text, and knew no statement vectors (schema 3).
    """
    with closing(sqlite3.connect(index.path)) as conn, conn:
        conn.execute("DROP TABLE statements")
        conn.execute("UPDATE meta SET value = '3' WHERE key = 'schema_version'")
        conn.execute("UPDATE pages SET input_format = '2'")
        conn.execute(
            "UPDATE pages SET embedding = ? WHERE filename = 'blank.md'",
            (serialize_float32(hashed_embedding("")),),
        )
    embedder.batches.clear()


def input_formats(index: VectorIndex) -> list[str]:
    """The input formats of the rows of *index*, each once."""
    with closing(sqlite3.connect(index.path)) as conn:
        return [row[0] for row in conn.execute("SELECT DISTINCT input_format FROM pages")]


def test_a_format_two_index_keeps_its_page_vectors_and_backfills_statements(
    tmp_path: Path,
) -> None:
    memory = cooking_memory(tmp_path)
    (tmp_path / "blank.md").write_bytes(b"")
    embedder = CountingEmbedder()
    by_page = VectorIndex(memory, embed=embedder, model_code="m", statements=False)
    by_page.sync()
    page_ranking = ranking(by_page)
    as_last_release(by_page, embedder)
    index = VectorIndex(memory, embed=embedder, model_code="m")
    # No time for the backfill: one request with one input, the blank page, which format 3
    # embeds as its name.  The other rows keep their vectors, and the search ranks by them.
    assert index.sync(backfill_seconds=0) == SyncReport(0, 1, 0, 0)
    assert embedder.batches == [1] and input_formats(index) == ["3"]
    assert ranking(index) == page_ranking and index.search("blank", k=1)[0].name == "blank"
    # Their statements are left to the backfill, as for any row that only lacks them.
    assert index.sync() == SyncReport(added=0, updated=3, removed=0, unchanged=1)
    assert [name for name, _ in ranking(index)] == ["kitchen", "saffron-shop"]
    # An index without statements has nothing to add to such a row: it is unchanged.
    # A page modified since that release is embedded again, as under any format.
    as_last_release(index, embedder)
    memory.write("garage", "# Tools\n- the garage holds a hammer and a saffron grinder\n")
    assert by_page.sync() == SyncReport(added=0, updated=2, removed=0, unchanged=2)
    assert embedder.batches == [2] and input_formats(by_page) == ["3"]
    assert [name for name, _ in ranking(by_page)] == ["saffron-shop", "garage", "kitchen"]


def test_sync_of_named_pages_leaves_the_others_alone(tmp_path: Path) -> None:
    memory = cooking_memory(tmp_path)
    index = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    assert index.sync(names={"garage"}) == SyncReport(added=1, updated=0, removed=0, unchanged=0)
    assert index.count() == 1
    assert index.sync() == SyncReport(added=2, updated=0, removed=0, unchanged=1)
    memory.delete("garage")
    memory.delete("kitchen")
    assert index.sync(names={"garage", "no-such-page"}) == SyncReport(0, 0, 1, 0)
    assert sorted(stored(index)) == ["kitchen.md", "saffron-shop.md"]


def test_similar_pages_lists_near_duplicates_of_one_page(tmp_path: Path) -> None:
    memory = MemoryDir(tmp_path)
    body = "The daemon listens on port 8787 by default."
    for name in ("ports", "ports-copy", "ports-again"):
        memory.write(name, body, title="Ports")
    memory.write("ports-near", body + " Usually it does.", title="Ports")
    memory.write("garage", "The garage holds a hammer and a saw.")
    index = VectorIndex(memory, embed=hashed_embedding, model_code="m")
    index.sync()
    similar = index.similar_pages("ports", threshold=0.6, k=10)
    # Best first, equal scores in name order, the page itself left out.
    assert [name for name, _ in similar] == ["ports-again", "ports-copy", "ports-near"]
    assert similar[0][1] == similar[1][1] == pytest.approx(1.0)
    assert 0.6 <= similar[2][1] < 0.999
    assert index.similar_pages("ports", threshold=0.6, k=1) == similar[:1]
    assert index.similar_pages("ports", threshold=0.999) == similar[:2]
    assert index.similar_pages("garage") == [] and index.similar_pages("no-such-page") == []


class ShortBatches:
    """An embedding service that answers a batch with one vector too few."""

    def __call__(self, text: str) -> list[float]:
        return hashed_embedding(text)

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Embed all but the last of *texts*."""
        return [hashed_embedding(text) for text in texts[:-1]]


def test_a_batch_answered_with_too_few_vectors_stores_nothing(tmp_path: Path) -> None:
    index = VectorIndex(cooking_memory(tmp_path), embed=ShortBatches(), model_code="m")
    with pytest.raises(ValueError, match="returned 45 vectors for 46 inputs"):
        index.sync()
    assert index.count() == 0 and stored(index) == {}


class StopAfterOneBatch:
    """An embedder that sets *cancel* while it answers its first batch."""

    def __init__(self, cancel: threading.Event) -> None:
        self.cancel = cancel
        self.batches: list[int] = []

    def __call__(self, text: str) -> list[float]:
        return hashed_embedding(text)

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Embed *texts* and ask the sync to stop."""
        self.cancel.set()
        self.batches.append(len(texts))
        return [hashed_embedding(text) for text in texts]


def test_a_page_and_its_statements_travel_in_one_request(tmp_path: Path) -> None:
    memory = MemoryDir(tmp_path)
    for i in range(4):
        memory.write(f"page-{i}", "\n".join(f"- page {i} fact {j}" for j in range(99)))
    cancel = threading.Event()
    embedder = StopAfterOneBatch(cancel)
    index = VectorIndex(memory, embed=embedder, model_code="m")
    # 100 inputs a page: two pages fill a request of at most 256 inputs, and the
    # stop that arrives during it keeps both pages whole.
    assert index.sync(cancel=cancel) == SyncReport(added=2, updated=0, removed=0, unchanged=0)
    assert embedder.batches == [200]
    assert {name: row[2] for name, row in stored(index).items()} == {
        "page-0.md": 99,
        "page-1.md": 99,
    }
    cancel.clear()
    assert index.sync().added == 2 and embedder.batches == [200, 200]

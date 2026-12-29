"""End-to-end tests for the SQLite vector index (offline embedder + live model)."""

import errno
import hashlib
import logging
import math
import os
import sqlite3
import sys
import threading
from array import array
from collections.abc import Callable
from contextlib import closing
from itertools import combinations
from pathlib import Path
from types import FrameType

import pytest

from kiss.core import file_lock
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.memoryfield.index import (
    DEFAULT_EMBEDDING_MODEL,
    HASHED_EMBEDDING_MODEL_CODE,
    ModelEmbedder,
    SyncReport,
    VectorIndex,
    default_embedder,
    hashed_embedding,
    model_code_for_filename,
    normalize,
    serialize_float32,
)
from kiss.core.memoryfield.pages import (
    AGENT,
    KNOWLEDGE,
    MAX_PAGE_BYTES,
    MemoryDir,
    read_page_bytes,
)
from kiss.tests.conftest import requires_openai_api_key
from kiss.tests.core.memoryfield.support import Worker, assert_not_waited_on, profiled
from kiss.tests.server.pause import Pause, any_call

live_api = pytest.mark.live_api


def small_embedding(text: str) -> list[float]:
    """A 64-dimensional offline embedding, used to provoke dimension mismatches."""
    return hashed_embedding(text, dims=64)


# --- vector helpers ------------------------------------------------------


def test_hashed_embedding_properties() -> None:
    vector = hashed_embedding("Carbon fibre woks conduct heat unevenly")
    assert len(vector) == 1024
    assert math.isclose(math.sumprod(vector, vector), 1.0, rel_tol=1e-6)
    assert hashed_embedding("same text") == hashed_embedding("same text")
    assert hashed_embedding("") == [0.0] * 1024
    # Lexically similar texts are closer than unrelated ones.
    a, b, c = (
        hashed_embedding("carbon fibre wok heat"),
        hashed_embedding("heat of a carbon fibre wok"),
        hashed_embedding("finnish bureaucracy id number"),
    )
    assert math.sumprod(a, b) > math.sumprod(a, c)


def test_normalize_and_float32_roundtrip() -> None:
    assert normalize([0.0, 0.0]) == [0.0, 0.0]
    unit = normalize([3.0, 4.0])
    assert unit == pytest.approx([0.6, 0.8])
    blob = serialize_float32(unit)
    assert len(blob) == 8
    unpacked = array("f")
    unpacked.frombytes(blob)
    assert unpacked.tolist() == pytest.approx(unit, abs=1e-7)


def test_model_code_for_filename() -> None:
    assert model_code_for_filename("text-embedding-3-small") == "text-embedding-3-small"
    assert model_code_for_filename("BAAI/bge-base-en-v1.5") == "BAAI-bge-base-en-v1.5"
    assert model_code_for_filename("../x") == "x"


# --- VectorIndex ---------------------------------------------------------


def test_index_sync_is_incremental_and_search_ranks(tmp_path: Path) -> None:
    memory = MemoryDir(tmp_path)
    memory.write(
        "woks",
        "Carbon fibre woks conduct heat unevenly but heat up quickly.",
        title="Carbon Fibre Woks",
    )
    memory.write(
        "dvv", "Getting a Finnish personal identity code requires visiting DVV.", title="Finnish ID"
    )
    index = VectorIndex(memory, embed=hashed_embedding)
    assert index.path == tmp_path / f"{HASHED_EMBEDDING_MODEL_CODE}.sqlite3"

    report = index.sync()
    assert (report.added, report.updated, report.removed, report.unchanged) == (2, 0, 0, 0)
    assert index.count() == 2
    with closing(sqlite3.connect(index.path)) as conn:
        assert conn.execute("SELECT value FROM meta WHERE key='model_code'").fetchone() == (
            HASHED_EMBEDDING_MODEL_CODE,
        )
        filenames = {row[0] for row in conn.execute("SELECT filename FROM pages")}
    assert filenames == {"woks.md", "dvv.md"}

    # Nothing changed: no re-embedding.
    assert index.sync().unchanged == 2

    hits = index.search("carbon fibre woks conduct heat", k=5)
    assert hits[0].name == "woks" and hits[0].title == "Carbon Fibre Woks" and hits[0].summary == ""
    assert hits[0].score > 0
    # Only title, summary and body are embedded (volatile frontmatter such as
    # the uuid and timestamps is excluded), so scores are deterministic: the
    # true match scores ~0.8 while the unrelated page's residual
    # hash-collision score is ~0.07, so min_score=0.1 separates them.
    assert [
        h.name for h in index.search("carbon fibre woks conduct heat", k=5, min_score=-1.0)
    ] == ["woks", "dvv"]
    assert [h.name for h in index.search("carbon fibre woks conduct heat", k=5, min_score=0.1)] == [
        "woks"
    ]
    assert index.search("woks", k=0) == []
    assert index.search("woks", k=1)[0].name == "woks"

    # Modify one page, delete the other, add a third.
    memory.write("woks", "Now about induction hobs and copper pans.")
    memory.delete("dvv")
    memory.write("git", "Rebase before merging a worktree branch.")
    report = index.sync()
    assert (report.added, report.updated, report.removed, report.unchanged) == (1, 1, 1, 0)
    assert index.count() == 2
    assert index.search("copper pans induction")[0].name == "woks"
    assert index.search("Finnish DVV", min_score=0.05) == []

    index.clear()
    assert index.count() == 0
    index.clear()  # idempotent
    assert index.count() == 0
    assert index.sync().added == 2


WOKS_QUERY = "carbon fibre woks conduct heat"


DEEP = "\n".join(["k0: &k0 [x]"] + [f"k{n}: &k{n} [*k{n - 1}]" for n in range(1, 1100)])
# Frontmatter that SQLite reads otherwise than Python: of a generated page, of a written one.
ODD = {
    "nan": (f"writer: {KNOWLEDGE}\nmeasure: .nan", "writer: agent"),
    "inf": (f"writer: {KNOWLEDGE}\nmeasure: -.inf", "writer: agent"),
    "deep": (f"writer: {KNOWLEDGE}\n{DEEP}", "writer: agent"),
    "nul": (
        f'"writer\\0x": agent\nwriter: {KNOWLEDGE}',
        f'"writer\\0x": {KNOWLEDGE}\nwriter: agent',
    ),
}


@pytest.mark.parametrize("odd", ODD)
def test_a_page_whose_frontmatter_sqlite_reads_otherwise_than_python_is_told_as_any_other(
    tmp_path: Path, odd: str
) -> None:
    """A ``NaN``, an ``Infinity`` and a nesting of more than 1000 levels are no JSON to SQLite,
    and a key ends for it at a NUL: by its reading the generated page here is none, and in
    the last case the written one is.  Each is found as what its frontmatter says, and the
    generated page takes no place among the others though it matches best."""
    generated, written = ODD[odd]
    memory = MemoryDir(tmp_path)
    # As an editor leaves them: the memory itself writes none of these.
    memory.page_path("pans").write_text(
        f"---\n{written}\n---\n\nCast iron pans hold their heat; woks of carbon fibre conduct it.\n"
    )
    memory.page_path("kb-file-odd").write_text(
        f"---\ntitle: Carbon fibre woks\n{generated}\n---\n\nCarbon fibre woks conduct heat.\n"
    )
    index = VectorIndex(memory, embed=hashed_embedding)
    index.sync()
    with closing(sqlite3.connect(index.path)) as conn:
        by_sqlite = conn.execute(
            "SELECT filename FROM pages WHERE json_valid(frontmatter)"
            f" AND json_extract(frontmatter, '$.writer') = '{KNOWLEDGE}'"
        ).fetchall()
    assert by_sqlite == ([("pans.md",)] if odd == "nul" else [])
    for by_page in (False, True):
        assert found_names(index, by_page, None, k=1) == ["kb-file-odd"]
        assert found_names(index, by_page, False, k=1) == ["pans"]
        assert found_names(index, by_page, True) == ["kb-file-odd"]


def found_names(
    index: VectorIndex,
    by_page: bool,
    generated: bool | None,
    k: int = 5,
    min_score: float = -1.0,
) -> list[str]:
    """The names of the pages that a search of *index* for the woks query finds, best first."""
    hits = index.search(
        WOKS_QUERY, k=k, min_score=min_score, by_page=by_page, generated=generated
    )
    assert {hit.by_page for hit in hits} <= {by_page}
    return [hit.name for hit in hits]


@pytest.mark.parametrize("by_page", [False, True])
def test_search_leaves_generated_pages_out_or_takes_them_alone(
    tmp_path: Path, by_page: bool
) -> None:
    """A generated page (frontmatter ``writer: knowledge``) is found by a search of every
    page and by one of the generated pages, and not by one without them.  Each of the two
    leaves the other pages out whatever *k* and *min_score*, ranked by statement or by page
    embedding, gives fewer hits than *k* when that is all there is, and follows a page that
    changes its kind."""
    memory = MemoryDir(tmp_path)
    text = "Carbon fibre woks conduct heat unevenly but heat up quickly."
    memory.write("woks", text)
    memory.write("pans", "Cast iron pans hold their heat.")
    made_names = [f"kb-file-woks-{number}" for number in (1, 2, 3)]
    for number, name in enumerate(made_names, 1):
        memory.write(name, text + " Once more." * number, extra={"writer": KNOWLEDGE})
    index = VectorIndex(memory, embed=hashed_embedding)
    index.sync()
    assert found_names(index, by_page, False) == ["woks", "pans"]
    assert found_names(index, by_page, True) == made_names
    assert sorted(found_names(index, by_page, None)) == sorted(["woks", "pans", *made_names])
    if by_page:  # scored alone, a page has the score it has among every page
        every = index.search(WOKS_QUERY, k=5, min_score=-1.0, by_page=True)
        halves = [
            hit
            for generated in (False, True)
            for hit in index.search(
                WOKS_QUERY, k=5, min_score=-1.0, by_page=True, generated=generated
            )
        ]
        assert sorted(halves, key=lambda hit: (-hit.score, hit.name)) == every
    # No floor, however low, lets in a page of the other kind; nor does a small k.
    assert found_names(index, by_page, False, min_score=-math.inf) == ["woks", "pans"]
    assert found_names(index, by_page, True, min_score=-math.inf) == made_names
    assert found_names(index, by_page, False, k=1) == ["woks"]
    assert found_names(index, by_page, True, k=1) == made_names[:1]
    # A page that is written over as a generated one changes sides, and back.
    memory.write("pans", "Cast iron pans hold their heat.", extra={"writer": KNOWLEDGE})
    index.sync()
    assert found_names(index, by_page, False) == ["woks"]
    assert sorted(found_names(index, by_page, True)) == sorted([*made_names, "pans"])
    memory.write("pans", "Cast iron pans hold their heat.", extra={"writer": AGENT})
    index.sync()
    assert found_names(index, by_page, False) == ["woks", "pans"]
    assert found_names(index, by_page, True) == made_names
    # An index of an earlier schema lacks the indexes that tell its generated pages: it gets them.
    has_index = (
        "SELECT count(*) FROM sqlite_master WHERE name IN ('pages_generated', 'pages_unsure')"
    )
    with closing(sqlite3.connect(index.path)) as conn, conn:
        conn.execute("DROP INDEX pages_generated")
        conn.execute("DROP INDEX pages_unsure")
        conn.execute("UPDATE meta SET value = '6' WHERE key = 'schema_version'")
        assert conn.execute(has_index).fetchone() == (0,)
    upgraded = VectorIndex(memory, embed=hashed_embedding)
    assert found_names(upgraded, by_page, False) == ["woks", "pans"]
    assert found_names(upgraded, by_page, True) == made_names
    with closing(sqlite3.connect(index.path)) as conn:
        assert conn.execute(has_index).fetchone() == (2,)
    # Nothing is left of an index whose pages are all of the other kind.
    memory.delete("woks")
    memory.delete("pans")
    upgraded.sync()
    assert found_names(upgraded, by_page, False) == []
    assert found_names(upgraded, by_page, True) == made_names


def test_generated_pages_take_no_place_among_the_candidates_of_a_search_without_them(
    tmp_path: Path,
) -> None:
    """A written page that only its words propose (100 written pages and more are nearer
    to the query) is found by the search without the generated pages, though more than 100
    generated pages match the words better: the best pages by BM25 are taken from the
    kind of page searched, and so are the nearest."""
    memory = MemoryDir(tmp_path)
    common = "alpha beta gamma delta"
    for number in range(150):
        filler = " ".join(f"w{number}x{word}" for word in range(5 * (number % 4)))
        memory.write(f"v-{number:03d}", f"{common} {filler}".strip() + ".")
    memory.write("notes", "Zanzibar " + " ".join(f"filler{word}" for word in range(30)) + ".")
    for number in range(120):
        memory.write(
            f"kb-file-{number:03d}", f"{common} zanzibar g{number}.", extra={"writer": KNOWLEDGE}
        )
    index = VectorIndex(memory, embed=hashed_embedding)
    index.sync()
    query = "alpha beta gamma delta zanzibar"
    every = [hit.name for hit in index.search(query, k=5, min_score=-1.0)]
    # What the search guards against: generated pages take places, the page is not found.
    assert "notes" not in every and any(name.startswith("kb-file-") for name in every)
    written = [hit.name for hit in index.search(query, k=5, min_score=-1.0, generated=False)]
    assert written[0] == "notes" and all(name.startswith("v-") for name in written[1:])
    made = [hit.name for hit in index.search(query, k=150, min_score=-1.0, generated=True)]
    assert len(made) == 120 and all(name.startswith("kb-file-") for name in made)


@pytest.mark.parametrize("statements", [True, False])
def test_equal_scores_come_in_page_name_order(tmp_path: Path, statements: bool) -> None:
    # "foo" sorts before "foo-bar", though "foo-bar.md" sorts before "foo.md".
    names = ["foo", "foo-bar", "foo-bar-baz", "foo-x"]
    memory = MemoryDir(tmp_path)
    for name in names:
        memory.write(name, "same", title="Same")
    index = VectorIndex(memory, embed=hashed_embedding, statements=statements)
    index.sync()
    assert [hit.name for hit in index.search("same", k=4)] == names
    assert [hit.name for hit in index.search("same", k=1)] == ["foo"]
    assert [pair[:2] for pair in index.near_duplicates()] == list(combinations(names, 2))


def test_embedding_ignores_volatile_frontmatter(tmp_path: Path) -> None:
    """Rewriting identical content must reproduce the exact same vector.

    ``MemoryDir.write`` generates a fresh ``uuid`` and timestamps for every
    new page, and the second write here carries provenance, so this only
    holds because ``embedding_input`` embeds nothing but the title, the
    summary and the body.
    """
    memory = MemoryDir(tmp_path)
    index = VectorIndex(memory, embed=hashed_embedding)
    memory.write("woks", "Carbon fibre woks conduct heat.", title="Woks", summary="wok care")
    index.sync()
    with closing(sqlite3.connect(index.path)) as conn:
        first = conn.execute("SELECT embedding FROM pages WHERE filename='woks.md'").fetchone()[0]

    memory.delete("woks")
    assert index.sync().removed == 1
    provenance = {
        "task": "t-9",
        "writer": "agent",
        "verified": "2026-11-18T00:00:00+00:00",
        "sources": "src/woks.py",
        "review_after": "2027-01-01",
    }
    memory.write(
        "woks",
        "Carbon fibre woks conduct heat.",
        title="Woks",
        summary="wok care",
        extra=provenance,
    )
    assert provenance.items() <= memory.read("woks").frontmatter.items()
    assert index.sync().added == 1
    with closing(sqlite3.connect(index.path)) as conn:
        second = conn.execute("SELECT embedding FROM pages WHERE filename='woks.md'").fetchone()[0]
    assert bytes(first) == bytes(second)

    raw = memory.read("woks").raw
    assert index.embedding_input(raw) == "Woks\nwok care\nCarbon fibre woks conduct heat.\n"


def test_old_input_format_rows_are_reembedded(tmp_path: Path) -> None:
    """Rows embedded under an older input format are re-embedded exactly once.

    Each row records the input-format version it was embedded under, so a
    row marked with the pre-frontmatter-exclusion format ``'1'`` (what a
    still-running old process writes, even AFTER a current-format sync) is
    picked up and healed by the next sync.  The ``sha256`` column stays the
    plain content hash, which is what keeps that old process from seeing
    current rows as changed and rebuilding the index right back (the
    mixed-version ping-pong found in review).
    """
    memory = MemoryDir(tmp_path)
    memory.write("woks", "Carbon fibre woks conduct heat.")
    memory.write("dvv", "Getting a Finnish personal identity code requires visiting DVV.")
    index = VectorIndex(memory, embed=hashed_embedding)
    assert index.sync().added == 2
    raw_bytes = memory.page_path("dvv").read_bytes()
    with closing(sqlite3.connect(index.path)) as conn:
        good, sha = conn.execute(
            "SELECT embedding, sha256 FROM pages WHERE filename='dvv.md'"
        ).fetchone()
    # Old-reader compatibility: current code stores the PLAIN content hash,
    # so pre-format code (which compares plain sha256) sees rows unchanged.
    assert bytes(sha) == hashlib.sha256(raw_bytes).digest()

    # Overwrite one row the way pre-format code did: same plain sha256, a
    # vector of the whole raw file (frontmatter included), and — via the
    # column default — input_format '1'.
    legacy_vector = normalize(hashed_embedding(raw_bytes.decode("utf-8")))
    with closing(sqlite3.connect(index.path)) as conn, conn:
        conn.execute(
            "UPDATE pages SET embedding = ?, input_format = '1' WHERE filename = 'dvv.md'",
            (serialize_float32(legacy_vector),),
        )

    report = index.sync()
    assert (report.added, report.updated, report.removed, report.unchanged) == (0, 1, 0, 1)
    with closing(sqlite3.connect(index.path)) as conn:
        healed, fmt = conn.execute(
            "SELECT embedding, input_format FROM pages WHERE filename='dvv.md'"
        ).fetchone()
    assert bytes(healed) == bytes(good) and fmt == "3"
    assert index.sync().unchanged == 2  # healing converges: no rebuild loop
    assert index.search("Finnish DVV", k=1)[0].name == "dvv"


def test_pre_column_index_schema_is_migrated_and_reembedded(tmp_path: Path) -> None:
    """An index file created before the input_format/revision columns is upgraded.

    Connecting adds the missing columns.  ``input_format`` defaults to
    ``'1'``, which marks every existing row as embedded under the old
    whole-raw-file mapping, so the next sync re-embeds all pages;
    ``revision`` defaults to ``0`` and is replaced by the next values of
    the index-wide counter (which the baseline sync left at 2) on that
    first rewrite.
    """
    memory = MemoryDir(tmp_path)
    memory.write("woks", "Carbon fibre woks conduct heat.")
    memory.write("dvv", "Getting a Finnish personal identity code requires visiting DVV.")
    index = VectorIndex(memory, embed=hashed_embedding)
    assert index.sync().added == 2
    with closing(sqlite3.connect(index.path)) as conn, conn:
        conn.execute("DROP INDEX pages_sync")  # old files predate the covering indexes too
        conn.execute("DROP INDEX pages_revision")
        conn.execute("ALTER TABLE pages DROP COLUMN input_format")  # simulate the old schema
        conn.execute("ALTER TABLE pages DROP COLUMN revision")
        # Files from before these columns also predate the schema_version key.
        conn.execute("DELETE FROM meta WHERE key IN ('schema_version', 'generation')")

    report = index.sync()
    assert (report.added, report.updated, report.removed, report.unchanged) == (0, 2, 0, 0)
    with closing(sqlite3.connect(index.path)) as conn:
        revisions = [row[0] for row in conn.execute("SELECT revision FROM pages ORDER BY revision")]
        counter = conn.execute("SELECT value FROM meta WHERE key = 'revision'").fetchone()[0]
    assert revisions == [3, 4] and counter == "4"
    assert index.sync().unchanged == 2
    with closing(sqlite3.connect(index.path)) as conn:  # a no-op sync does not burn revisions
        assert conn.execute("SELECT value FROM meta WHERE key = 'revision'").fetchone()[0] == "4"
    assert index.search("Finnish DVV", k=1)[0].name == "dvv"


def test_empty_pages_from_format_two_are_reembedded(tmp_path: Path) -> None:
    """An unchanged blank file's old zero vector must acquire the filename fallback."""
    memory = MemoryDir(tmp_path)
    (tmp_path / "postgres-auth-flow.md").write_bytes(b"")
    index = VectorIndex(memory, embed=hashed_embedding)
    assert index.sync().added == 1
    with closing(sqlite3.connect(index.path)) as conn, conn:
        conn.execute(
            "UPDATE pages SET embedding = ?, input_format = '2'",
            (serialize_float32(hashed_embedding("")),),
        )
    # A new process must heal persisted rows, even when digest and stat match.
    index = VectorIndex(memory, embed=hashed_embedding)
    assert index.search("postgres auth flow") == []
    assert index.sync().updated == 1
    assert [hit.name for hit in index.search("postgres auth flow")] == ["postgres-auth-flow"]
    assert index.sync().unchanged == 1


def test_index_embedding_input_truncates_to_page_limit(tmp_path: Path) -> None:
    memory = MemoryDir(tmp_path)
    index = VectorIndex(memory, embed=hashed_embedding)
    short = "x" * 100
    assert index.embedding_input(short) == short
    long_text = "é" * MAX_PAGE_BYTES  # 2 bytes per character
    truncated = index.embedding_input(long_text)
    assert len(truncated.encode("utf-8")) <= MAX_PAGE_BYTES
    assert truncated == "é" * (MAX_PAGE_BYTES // 2)


def test_index_skips_rows_with_foreign_dimension(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    memory = MemoryDir(tmp_path)
    memory.write("one", "Alpha beta gamma.")
    VectorIndex(memory, embed=hashed_embedding, model_code="shared").sync()
    # A differently sized embedder pointed at the same index file must not crash.
    other = VectorIndex(memory, embed=small_embedding, model_code="shared")
    with caplog.at_level(logging.WARNING):
        assert other.search("alpha") == []
    assert "stored dimension 1024 != query dimension 64" in caplog.text


def test_index_default_model_code_comes_from_embedder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    memory = MemoryDir(tmp_path)
    index = VectorIndex(memory, embed=ModelEmbedder("text-embedding-3-small"))
    assert index.model_code == "text-embedding-3-small"
    assert index.path.name == "text-embedding-3-small.sqlite3"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    default = VectorIndex(memory)
    assert default.model_code == "text-embedding-3-small"
    monkeypatch.delenv("OPENAI_API_KEY")
    offline = VectorIndex(memory)
    assert offline.model_code == HASHED_EMBEDDING_MODEL_CODE
    assert offline.path.name == "hashed-bow-v1.sqlite3"


def test_default_embedder_uses_model_when_key_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    embed = default_embedder()
    assert isinstance(embed, ModelEmbedder)
    assert embed.model_name == DEFAULT_EMBEDDING_MODEL


def test_default_embedder_falls_back_offline_without_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert default_embedder() is hashed_embedding
    monkeypatch.setenv("OPENAI_API_KEY", "   ")  # blank counts as absent
    assert default_embedder() is hashed_embedding


def test_index_rejects_foreign_model_code_and_symlinked_path(tmp_path: Path) -> None:
    memory = MemoryDir(tmp_path)
    memory.write("one", "Alpha beta gamma.")
    VectorIndex(memory, embed=hashed_embedding, model_code="provider/a:b").sync()
    # A different model code that sanitises to the same filename must not reuse the index.
    other = VectorIndex(memory, embed=hashed_embedding, model_code="provider/a/b")
    assert other.path == tmp_path / "provider-a-b.sqlite3"
    with pytest.raises(ValueError, match="was built with embedding model 'provider/a:b'"):
        other.sync()
    with pytest.raises(ValueError, match="was built with embedding model"):
        other.search("alpha")

    external = tmp_path / "elsewhere.sqlite3"
    linked = VectorIndex(memory, embed=hashed_embedding, model_code="linked")
    linked.path.symlink_to(external)
    with pytest.raises(ValueError, match="is a symlink"):
        linked.sync()
    assert not external.exists()


def test_index_connections_are_closed_and_hold_no_transaction(tmp_path: Path) -> None:
    import gc
    import warnings

    memory = MemoryDir(tmp_path)
    memory.write("one", "Alpha beta gamma.")
    index = VectorIndex(memory, embed=hashed_embedding)
    gc.collect()  # a connection an earlier test of the process left unclosed warns here
    # An unclosed connection warns from its finalizer, where a warning turned
    # into an error is only printed: the warnings are recorded and read.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        for _ in range(50):
            index.sync()
            index.search("alpha")
            index.count()
        gc.collect()  # an unclosed connection warns when it is collected
    assert [str(w.message) for w in caught if "sqlite3.Connection" in str(w.message)] == []
    # A concurrent writer is not blocked by a reader-style search having run.
    with closing(sqlite3.connect(index.path, timeout=0.1)) as conn, conn:
        conn.execute("INSERT INTO meta (key, value) VALUES ('probe', '1')")
    index.clear()


def test_index_skips_page_modified_during_embedding(tmp_path: Path) -> None:
    memory = MemoryDir(tmp_path)
    memory.write("volatile", "first version")
    path = memory.page_path("volatile")

    def embed_and_modify(text: str) -> list[float]:
        # Simulates another process rewriting the page while its embedding is computed.
        if "first version" in text:
            path.write_text(path.read_text().replace("first version", "second version"))
        return hashed_embedding(text)

    index = VectorIndex(memory, embed=embed_and_modify, model_code="volatile-test")
    report = index.sync()
    assert (report.added, report.updated, report.unchanged) == (0, 0, 0)
    assert index.count() == 0
    report = index.sync()
    assert report.added == 1
    assert index.search("second version")[0].name == "volatile"


class _PipesPageWhileEmbedding:
    """The hashed embedder; its request puts a named pipe nobody writes to in place of *page*."""

    def __init__(self, page: Path) -> None:
        self.page = page

    def __call__(self, text: str) -> list[float]:
        self.page.unlink(missing_ok=True)
        os.mkfifo(self.page)
        return hashed_embedding(text)


def _sync_into(index: VectorIndex, seen: list[object]) -> None:
    """Record the report of a sync of *index*, or the ``errno`` of what it raised."""
    try:
        seen.append(index.sync())
    except OSError as e:
        seen.append(e.errno)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="a named pipe is made with os.mkfifo")
def test_sync_refuses_a_page_made_a_pipe_while_it_was_embedded(tmp_path: Path) -> None:
    """Read again under the memory's lock, a pipe nobody writes to held the sync in
    ``open`` for good, and behind it every write and delete of that memory.  (The
    sync's first read of a page follows its scan, which lists regular files only:
    no test can put a pipe between the two.)"""
    memory = MemoryDir(tmp_path)
    memory.write("volatile", "first version")
    pipe = memory.page_path("volatile")
    index = VectorIndex(memory, embed=_PipesPageWhileEmbedding(pipe), model_code="pipe-test")
    seen: list[object] = []
    caller = threading.Thread(target=_sync_into, args=(index, seen), daemon=True)
    caller.start()
    assert_not_waited_on(caller, pipe)
    assert seen == [errno.EINVAL]
    assert memory.write("other", "body").body == "body"  # the lock was let go


def test_sync_takes_a_page_deleted_since_its_listing_for_a_deleted_one(tmp_path: Path) -> None:
    memory = MemoryDir(tmp_path)
    memory.write("volatile", "first version")
    index = VectorIndex(memory, embed=hashed_embedding, model_code="scan-test")
    assert index.sync().added == 1
    # Held where its scan is about to read the page (verify: a page of any age is read again).
    with Pause(read_page_bytes.__code__, any_call) as pause:
        sync = Worker(index.sync, True)
        assert pause.paused.wait(30), "the scan read no page"
        memory.page_path("volatile").unlink()  # as another process deletes it
    assert sync.result(30) == SyncReport(added=0, updated=0, removed=1, unchanged=0)
    assert not pause.expired
    assert index.count() == 0


def test_index_handles_undecodable_bytes(tmp_path: Path) -> None:
    (tmp_path / "bin.md").write_bytes(b"---\ntitle: B\n---\n\xff\xfe raw bytes")
    index = VectorIndex(MemoryDir(tmp_path), embed=hashed_embedding)
    assert index.sync().added == 1
    assert index.search("raw bytes")[0].title == "B"


def test_a_page_with_nothing_to_embed_is_indexed_by_its_name(tmp_path: Path) -> None:
    """An embeddings API rejects an empty input and, with it, the whole batch
    (the live test below): such a page is embedded as its name, its title."""
    (tmp_path / "postgres-auth-flow.md").write_bytes(b"")
    (tmp_path / "blank.md").write_text("---\nuuid: x\n---\n \n")
    index = VectorIndex(MemoryDir(tmp_path), embed=hashed_embedding)
    assert index.sync().added == 2
    assert [hit.name for hit in index.search("postgres auth flow")] == ["postgres-auth-flow"]


@live_api
@requires_openai_api_key
def test_model_embedder_live_search(tmp_path: Path) -> None:
    """Real embeddings rank a paraphrase above a lexically overlapping distractor."""
    memory = MemoryDir(tmp_path)
    memory.write(
        "cookware",
        "Carbon fibre woks heat up very fast but distribute heat unevenly; "
        "season them like cast iron.",
    )
    memory.write(
        "carbon-tax",
        "The carbon tax on fibre-optic cable imports was raised; heat pumps are exempt.",
    )
    # An empty page file (a `touch`, an editor's new file): the API answers a
    # batch holding an empty input with 400, which failed every sync.
    (tmp_path / "empty-note.md").write_bytes(b"")
    embedder = ModelEmbedder()
    index = VectorIndex(memory, embed=embedder)
    assert index.path.name == "text-embedding-3-small.sqlite3"
    assert index.sync().added == 3
    hits = index.search("how should I look after a new wok made of carbon fiber?", k=2)
    assert hits[0].name == "cookware"
    assert len(embedder("hello")) == 1536


# --- concurrent syncs (optimistic compare-and-swap) ------------------------


def _row_state(index: VectorIndex, filename: str) -> tuple[bytes, bytes] | None:
    with closing(sqlite3.connect(index.path)) as conn:
        row = conn.execute(
            "SELECT sha256, embedding FROM pages WHERE filename = ?", (filename,)
        ).fetchone()
    return None if row is None else (bytes(row[0]), bytes(row[1]))


def test_concurrent_sync_does_not_overwrite_fresher_rows(tmp_path: Path) -> None:
    """A slow sync must not clobber rows a faster concurrent sync refreshed.

    Sync A snapshots the index, embeds page ``a`` (v1) and passes the
    post-embed re-read check, then keeps embedding page ``c``.  Meanwhile
    page ``a`` is rewritten to v2 and a second sync B indexes ``a`` (v2)
    and inserts the new page ``c``.  When A finally writes, its stale
    ``a`` (v1) row and duplicate ``c`` row must be dropped in favour of B's.
    """
    memory = MemoryDir(tmp_path)
    memory.write("a", "alpha v0")
    memory.write("b", "beta v0")
    VectorIndex(memory, embed=hashed_embedding, model_code="cas").sync()
    memory.write("a", "alpha v1")
    memory.write("c", "gamma new")
    path_a = memory.page_path("a")
    raced: list[str] = []  # two of A's inputs hold the text: page c and its statement

    def embed_and_race(text: str) -> list[float]:
        if "gamma new" in text and not raced:  # page a's v1 row is already built and verified
            raced.append(text)
            path_a.write_text(path_a.read_text().replace("alpha v1", "alpha v2"))
            assert VectorIndex(memory, embed=hashed_embedding, model_code="cas").sync() == (
                SyncReport(added=1, updated=1, removed=0, unchanged=1)
            )
        return hashed_embedding(text)

    slow = VectorIndex(memory, embed=embed_and_race, model_code="cas")
    v0_row = _row_state(slow, "a.md")
    report = slow.sync()
    assert (report.added, report.updated, report.removed, report.unchanged) == (0, 0, 0, 1)
    assert _row_state(slow, "a.md") != v0_row  # B's v2 row is in place ...
    assert _row_state(slow, "a.md")[0] == hashlib.sha256(path_a.read_bytes()).digest()  # type: ignore[index]
    assert slow.count() == 3
    # ... and the index has converged: nothing left to heal.
    assert VectorIndex(memory, embed=hashed_embedding, model_code="cas").sync().unchanged == 3
    assert slow.search("alpha v2", min_score=0.1)[0].name == "a"


def test_concurrent_sync_does_not_delete_recreated_page_row(tmp_path: Path) -> None:
    """A stale-row delete computed before a page was recreated must not fire.

    Sync A lists the pages after ``a`` was deleted, so it plans to drop
    ``a``'s row.  While A embeds ``b``, page ``a`` is recreated and a
    concurrent sync B refreshes its row.  A's delete must leave B's row.
    """
    memory = MemoryDir(tmp_path)
    memory.write("a", "alpha v0")
    memory.write("b", "beta v0")
    VectorIndex(memory, embed=hashed_embedding, model_code="cas").sync()
    memory.delete("a")
    memory.write("b", "beta v1")

    def embed_and_recreate(text: str) -> list[float]:
        if "beta v1" in text:
            memory.write("a", "alpha reborn")
            VectorIndex(memory, embed=hashed_embedding, model_code="cas").sync()
        return hashed_embedding(text)

    slow = VectorIndex(memory, embed=embed_and_recreate, model_code="cas")
    report = slow.sync()
    assert (report.added, report.updated, report.removed, report.unchanged) == (0, 0, 0, 0)
    assert slow.count() == 2
    assert slow.search("alpha reborn", min_score=0.1)[0].name == "a"
    assert VectorIndex(memory, embed=hashed_embedding, model_code="cas").sync().unchanged == 2


def test_concurrent_sync_cas_survives_byte_identical_rewrite(tmp_path: Path) -> None:
    """The CAS token must not repeat when a page cycles back to identical bytes.

    Sync A snapshots ``a`` (v0), embeds v1 and pauses on page ``c``.  Sync B
    then indexes v2, the exact v0 bytes are restored, and sync C indexes v0
    again.  A's snapshot ``(sha256, input_format)`` now matches C's fresh
    row byte for byte, so a content-keyed CAS would let A overwrite it with
    stale v1; the per-write ``revision`` token must reject the write.
    The v1 bytes A embedded are then back on disk (nobody syncs them), so A's
    re-read of the page passes and the write reaches the CAS.
    """
    memory = MemoryDir(tmp_path)
    memory.write("a", "alpha v0")
    memory.write("b", "beta v0")
    VectorIndex(memory, embed=hashed_embedding, model_code="cas").sync()
    path_a = memory.page_path("a")
    v0_bytes = path_a.read_bytes()
    v1_bytes = v0_bytes.replace(b"alpha v0", b"alpha v1")
    path_a.write_bytes(v1_bytes)
    memory.write("c", "gamma new")
    cycled: list[str] = []  # two of A's inputs hold the text: page c and its statement

    def embed_and_cycle(text: str) -> list[float]:
        if "gamma new" in text and not cycled:  # A's stale v1 row for `a` is already built
            cycled.append(text)
            path_a.write_bytes(v0_bytes.replace(b"alpha v0", b"alpha v2"))
            assert VectorIndex(memory, embed=hashed_embedding, model_code="cas").sync().updated == 1
            path_a.write_bytes(v0_bytes)
            assert VectorIndex(memory, embed=hashed_embedding, model_code="cas").sync().updated == 1
            path_a.write_bytes(v1_bytes)  # what A embedded: its re-read of the page passes
        return hashed_embedding(text)

    slow = VectorIndex(memory, embed=embed_and_cycle, model_code="cas")
    report = slow.sync()
    assert (report.added, report.updated, report.removed, report.unchanged) == (0, 0, 0, 1)
    assert _row_state(slow, "a.md")[0] == hashlib.sha256(v0_bytes).digest()  # type: ignore[index]
    assert VectorIndex(memory, embed=hashed_embedding, model_code="cas").sync().updated == 1
    assert _row_state(slow, "a.md")[0] == hashlib.sha256(v1_bytes).digest()  # type: ignore[index]


@pytest.mark.parametrize("dropped_meanwhile", [True, False])
def test_concurrent_sync_cas_survives_byte_identical_recreation(
    tmp_path: Path, dropped_meanwhile: bool
) -> None:
    """A planned stale delete must not fire on a byte-identical re-inserted row.

    Sync A snapshots ``a`` and finds it gone from disk, so it plans to drop
    the row.  While A embeds ``b``, sync B drops the row, the exact original
    bytes of ``a`` are restored, and sync C inserts a fresh row for it whose
    ``(sha256, input_format)`` equals A's snapshot.  A's conditional delete
    must miss because C's row carries a new ``revision``.

    The page is then gone again (nobody syncs that), so A's check of the
    disk finds it absent and the delete reaches the CAS.

    When no sync runs while the page is gone, C finds the row A snapshotted
    unchanged, ``revision`` included: A must find the page back on disk.
    """
    memory = MemoryDir(tmp_path)
    memory.write("a", "alpha v0")
    memory.write("b", "beta v0")
    VectorIndex(memory, embed=hashed_embedding, model_code="cas").sync()
    path_a = memory.page_path("a")
    v0_bytes = path_a.read_bytes()
    path_a.unlink()
    memory.write("b", "beta v1")
    recreated: list[str] = []  # two of A's inputs hold the text: page b and its statement

    def embed_and_recreate(text: str) -> list[float]:
        if "beta v1" in text and not recreated:
            recreated.append(text)
            fast = VectorIndex(memory, embed=hashed_embedding, model_code="cas")
            if dropped_meanwhile:
                assert fast.sync().removed == 1
            path_a.write_bytes(v0_bytes)
            assert fast.sync().added == dropped_meanwhile
            if dropped_meanwhile:
                path_a.unlink()  # A's check of the disk finds it gone: its delete reaches the CAS
        return hashed_embedding(text)

    slow = VectorIndex(memory, embed=embed_and_recreate, model_code="cas")
    report = slow.sync()
    assert (report.added, report.updated, report.removed, report.unchanged) == (0, 0, 0, 0)
    assert slow.count() == 2
    assert _row_state(slow, "a.md")[0] == hashlib.sha256(v0_bytes).digest()  # type: ignore[index]
    healed = VectorIndex(memory, embed=hashed_embedding, model_code="cas").sync()
    assert (healed.removed, healed.unchanged) == ((1, 1) if dropped_meanwhile else (0, 2))


class _OtherTaskAtWrite:
    """Profile hook: another task acts as a sync is about to write the rows of the pages it checked.

    The other task runs on a thread of its own, once.  The write goes on when that task has
    found the memory's lock taken (``blocked``: a probe of the lock that failed), so what it
    does under the lock waits for the write instead.
    """

    def __init__(self, act: Callable[[], None]) -> None:
        self.act = act
        self.task: Worker | None = None
        self.blocked = threading.Event()

    def _run(self) -> None:
        sys.setprofile(self._probe)  # this thread's own: the task's probes of the lock
        self.act()

    def _probe(self, frame: FrameType, event: str, arg: object) -> None:
        if event == "return" and frame.f_code is file_lock._try_lock.__code__ and arg is False:
            self.blocked.set()

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if (
            self.task is None
            and event == "call"
            and frame.f_code is VectorIndex._write.__code__
            and frame.f_locals["rows"]
        ):
            self.task = Worker(self._run)
            self.blocked.wait(30)


@pytest.mark.parametrize("change", ["deleted", "restored"])
def test_sync_writes_no_row_for_a_page_changed_after_its_check(tmp_path: Path, change: str) -> None:
    """A page's check and the write of its row are one step for whoever takes the memory's lock.

    Sync A has embedded page ``a`` and found it still holds the bytes it embedded.  Before
    A's row is written another task deletes the page, or puts back the bytes the index
    holds, and syncs: it finds nothing to do.  Written all the same, A's row would be one
    for a page that is gone, or for bytes the page no longer holds.
    """
    memory = MemoryDir(tmp_path)
    fast = VectorIndex(memory, embed=hashed_embedding, model_code="cas")
    path_a = memory.page_path("a")
    memory.write("a", "alpha v0")
    v0_bytes = path_a.read_bytes()
    if change == "restored":
        fast.sync()
        memory.write("a", "alpha v1")

    def other_task() -> None:
        if change == "deleted":
            memory.delete("a")
        else:
            with exclusive_file_lock(Path(f"{memory.root}.lock")):  # as the sync script's merge
                path_a.write_bytes(v0_bytes)
        fast.sync(names={"a"})

    hook = _OtherTaskAtWrite(other_task)
    try:
        with profiled(hook):
            VectorIndex(memory, embed=hashed_embedding, model_code="cas").sync()
    finally:
        if hook.task is not None:
            hook.task.result(30)  # what the other task raised fails the test
    assert hook.blocked.is_set(), "the other task never waited for the sync's write"
    row = _row_state(fast, "a.md")
    if change == "deleted":
        assert not path_a.exists() and row is None
    else:
        assert path_a.read_bytes() == v0_bytes
        assert row is not None and row[0] == hashlib.sha256(v0_bytes).digest()

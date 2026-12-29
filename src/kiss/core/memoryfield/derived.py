# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The tables an index derives from its page rows: 1-bit codes, keyword rows and term counts.

A page row of :class:`~kiss.core.memoryfield.index.VectorIndex` has a
*slot*, its ``rowid`` in the ``pages`` table, which an update of the row
keeps.  Four tables are keyed by it and hold nothing that the page rows
and the page files do not determine:

``chunks``
    The 1-bit codes of the page vectors (:mod:`kiss.core.memoryfield.codes`),
    :data:`~kiss.core.memoryfield.codes.CHUNK_SLOTS` slots to a row, with
    the ``revision`` of the page row each code was made from (0: no
    code).  One set of chunks per vector dimension.  A chunk carries the
    value of the index's revision counter at its last write, so a process
    reloads only the chunks written since it last looked (:func:`load`).
``lexical``
    An FTS5 table with one row per page, for the BM25 score of a page: the
    words of its title and of its text as
    :func:`kiss.core.memoryfield.lexical.folded` cuts them, which are the
    words that ``terms`` and ``df`` count.  Contentless: it stores the
    inverted index only.
``terms``
    Per page, the term ids of the page and of each of its statements
    (:func:`kiss.core.memoryfield.lexical.encode_terms`), for the BM25
    score of a page's best statement.
``df``
    Per term id, the number of pages that hold it: what
    :func:`kiss.core.memoryfield.lexical.plan` needs to keep a keyword
    query cheap in an index of millions of pages.

:func:`write` changes all four inside the transaction that writes the page
rows, so a reader sees a slot's code, keyword row and term counts in step
with its page row or not at all.  A search checks the revision a code
carries against the page row it fetches, so derived data left behind by a
process that predates these tables is never taken for the row's.
"""

import json
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from kiss.core.memoryfield import codes, lexical

SCHEMA = (
    # Narrow covering index for scans of every row's slot and revision.
    "CREATE INDEX IF NOT EXISTS pages_revision ON pages (revision)",
    "CREATE TABLE IF NOT EXISTS chunks ("
    " dims INTEGER NOT NULL,"
    " chunk INTEGER NOT NULL,"
    " version INTEGER NOT NULL,"
    " codes BLOB NOT NULL,"
    " revisions BLOB NOT NULL,"
    # The chunk first: a write looks up the rows of one chunk, of every dimension.
    " PRIMARY KEY (chunk, dims))",
    "CREATE INDEX IF NOT EXISTS chunks_version ON chunks (version)",
    "CREATE VIRTUAL TABLE IF NOT EXISTS lexical USING fts5("
    "title, body, tokenize='porter unicode61', content='', contentless_delete=1)",
    "CREATE TABLE IF NOT EXISTS terms (slot INTEGER PRIMARY KEY, blob BLOB NOT NULL)",
    "CREATE TABLE IF NOT EXISTS df (term INTEGER PRIMARY KEY, pages INTEGER NOT NULL)",
)
"""DDL of the derived tables, idempotent; run after the ``pages`` table exists."""

_IN = "IN (SELECT value FROM json_each(?))"
"""An SQL ``IN`` over one JSON array parameter: no limit on the number of values."""

_REVISION_BYTES = codes.CHUNK_SLOTS * 8

_KEYWORD_SCORES = (
    "SELECT rowid, -bm25(lexical) FROM lexical WHERE lexical MATCH ? AND +rowid IN"
    " (SELECT rowid FROM lexical WHERE lexical MATCH ?"
    " UNION ALL SELECT value FROM json_each(?))"
)
"""BM25, by the scoring words, of the rows that match the gate and of the listed rows.

The unary ``+`` keeps SQLite from running the query once per listed row:
it walks the posting lists of the scoring words once and computes
``bm25()`` only for rows in the set (measured on 8.8 million passages: 42 ms
against 444 ms for scoring every match).
"""

_LISTED_SCORES = f"SELECT rowid, -bm25(lexical) FROM lexical WHERE lexical MATCH ? AND +rowid {_IN}"
"""BM25, by the scoring words, of the listed rows alone: for a query without a bounded gate."""


@dataclass(frozen=True)
class Derived:
    """What one page row derives to.

    Attributes:
        slot: The row's ``rowid``.
        revision: The row's ``revision``.
        embedding: The row's unit vector as a float32 BLOB.
        keywords: The page's title, its text and its terms blob, or
            ``None`` when the page's text is not at hand (the file changed
            since the row was written): the page is then found by its
            vector only until the next sync writes its row again.
    """

    slot: int
    revision: int
    embedding: bytes
    keywords: tuple[str, str, bytes] | None


def write(
    conn: sqlite3.Connection, version: int, removed: Iterable[int], written: Sequence[Derived]
) -> None:
    """Replace the derived data of some slots, inside the caller's write transaction.

    Args:
        conn: A connection with a write transaction open.
        version: The value the index's revision counter has when this
            transaction commits; every chunk touched gets it.
        removed: Slots whose derived data is dropped (their page row is gone).
        written: What the page rows written in this transaction derive
            to; whatever their slots held before is dropped first.
    """
    slots = sorted({*removed, *(item.slot for item in written)})
    if not slots:
        return
    listed = json.dumps(slots)
    dropped = [
        row[0] for row in conn.execute(f"SELECT blob FROM terms WHERE slot {_IN}", (listed,))
    ]
    conn.execute(f"DELETE FROM terms WHERE slot {_IN}", (listed,))
    conn.execute(f"DELETE FROM lexical WHERE rowid {_IN}", (listed,))
    keyworded = [(item.slot, *item.keywords) for item in written if item.keywords is not None]
    conn.executemany(
        "INSERT INTO lexical (rowid, title, body) VALUES (?, ?, ?)",
        [
            (slot, lexical.folded(title), lexical.folded(body))
            for slot, title, body, _blob in keyworded
        ],
    )
    conn.executemany(
        "INSERT INTO terms (slot, blob) VALUES (?, ?)",
        [(slot, blob) for slot, _title, _body, blob in keyworded],
    )
    _count_terms(conn, [blob for _slot, _title, _body, blob in keyworded], dropped)
    _write_codes(conn, version, slots, written)


def _count_terms(
    conn: sqlite3.Connection, added: Sequence[bytes], dropped: Sequence[bytes]
) -> None:
    """Add the pages of the *added* terms blobs to ``df`` and take those of *dropped* off."""
    more = [lexical.page_term_ids(blob) for blob in added]
    less = [lexical.page_term_ids(blob) for blob in dropped]
    terms = np.concatenate([np.zeros(0, dtype=np.uint32), *more, *less])
    if not len(terms):
        return
    signs = np.ones(len(terms), dtype=np.int64)
    signs[sum(len(ids) for ids in more) :] = -1
    distinct, inverse = np.unique(terms, return_inverse=True)
    deltas = np.zeros(len(distinct), dtype=np.int64)
    np.add.at(deltas, inverse, signs)
    changed = np.flatnonzero(deltas)
    conn.executemany(
        "INSERT INTO df (term, pages) VALUES (?, ?)"
        " ON CONFLICT (term) DO UPDATE SET pages = pages + excluded.pages",
        zip(distinct[changed].tolist(), deltas[changed].tolist(), strict=True),
    )
    conn.executemany(
        "DELETE FROM df WHERE term = ? AND pages <= 0",
        [(term,) for term in distinct[deltas < 0].tolist()],
    )


def _write_codes(
    conn: sqlite3.Connection, version: int, slots: Sequence[int], written: Sequence[Derived]
) -> None:
    """Take the codes of *slots* out of their chunks and put those of *written* in."""
    fresh: dict[tuple[int, int], list[tuple[int, int, bytes]]] = {}
    by_dims: dict[int, list[Derived]] = {}
    for item in written:
        if item.embedding and len(item.embedding) % 4 == 0:
            by_dims.setdefault(len(item.embedding) // 4, []).append(item)
    for dims, items in by_dims.items():
        vectors = np.frombuffer(b"".join(item.embedding for item in items), dtype="<f4")
        encoded = codes.encode(vectors.reshape(len(items), dims))
        for item, code in zip(items, encoded, strict=True):
            key = (dims, item.slot // codes.CHUNK_SLOTS)
            fresh.setdefault(key, []).append((item.slot, item.revision, code.tobytes()))
    cleared: dict[int, list[int]] = {}
    for slot in slots:
        cleared.setdefault(slot // codes.CHUNK_SLOTS, []).append(slot % codes.CHUNK_SLOTS)
    for chunk, positions in cleared.items():
        rows = {
            dims: rowid
            for rowid, dims in conn.execute(
                "SELECT rowid, dims FROM chunks WHERE chunk = ?", (chunk,)
            ).fetchall()
        }
        for dims in sorted({key[0] for key in fresh if key[1] == chunk} - rows.keys()):
            rows[dims] = conn.execute(
                "INSERT INTO chunks (dims, chunk, version, codes, revisions)"
                " VALUES (?, ?, ?, zeroblob(?), zeroblob(?))",
                (dims, chunk, version, _REVISION_BYTES * codes.words(dims), _REVISION_BYTES),
            ).lastrowid
        for dims, rowid in rows.items():
            stored = conn.execute("SELECT revisions FROM chunks WHERE rowid = ?", (rowid,))
            revisions = np.frombuffer(stored.fetchone()[0], dtype="<i8").copy()
            revisions[positions] = 0
            width = codes.words(dims) * 8
            # In place: a chunk's codes are 200 KB, a page's code 200 bytes.
            with conn.blobopen("chunks", "codes", rowid) as blob:
                for slot, revision, code in fresh.get((dims, chunk), ()):
                    position = slot % codes.CHUNK_SLOTS
                    start = position * width
                    blob[start : start + width] = code  # type: ignore[assignment]
                    revisions[position] = revision
            conn.execute(
                "UPDATE chunks SET version = ?, revisions = ? WHERE rowid = ?",
                (version, revisions.tobytes(), rowid),
            )


def clear(conn: sqlite3.Connection) -> None:
    """Empty the derived tables, inside the caller's write transaction."""
    conn.execute("DELETE FROM chunks")
    conn.execute("INSERT INTO lexical (lexical) VALUES ('delete-all')")
    conn.execute("DELETE FROM terms")
    conn.execute("DELETE FROM df")


def load(conn: sqlite3.Connection, tables: dict[int, codes.CodeTable], since: int) -> None:
    """Bring *tables* up to date with the chunks written after revision *since*.

    Args:
        conn: A connection to the index.
        tables: The code tables held in memory, by vector dimension;
            tables of dimensions met for the first time are added.
        since: The revision counter's value when *tables* was last
            loaded, ``-1`` for an empty *tables*.
    """
    changed = conn.execute(
        "SELECT dims, chunk, codes, revisions FROM chunks WHERE version > ?", (since,)
    )
    for dims, chunk, stored, revisions in changed:
        if dims not in tables:
            tables[dims] = codes.CodeTable(dims)
        tables[dims].put_chunk(chunk, stored, revisions)


def page_scores(
    conn: sqlite3.Connection, words: Sequence[str], slots: Sequence[int]
) -> dict[int, float]:
    """BM25 of pages for the query's words, by slot.

    Scored are the pages that hold one of the query's rarer words (the
    gate of :func:`kiss.core.memoryfield.lexical.plan`) and the pages of
    *slots* that hold any scoring word; a page that is not returned
    scores 0.  In an index small enough for every word to fit the
    budgets this is every page that holds a query word.

    The gate is never more than
    :data:`~kiss.core.memoryfield.lexical.GATE_BUDGET` pages.  When every
    word of the query is in more pages than that, the pages that hold the
    two rarest together are the gate if they are within the budget.  If
    they are not, and for a query of one such word, there is no gate: only
    the pages of *slots* are scored, so the query adds no page by its
    words, and the vector side of a search alone proposes pages.  The
    lists walked for the scores hold at most
    :data:`~kiss.core.memoryfield.lexical.SCORING_BUDGET` entries beyond
    those of the gate words: a query whose rarest word alone is in more
    pages than that gets no page scores here.  :func:`statement_scores`
    is not bounded this way and needs no bound: it reads the terms of
    the pages it is given, not the lists of the words.

    Args:
        conn: A connection to the index.
        words: The query's words (:func:`kiss.core.memoryfield.lexical.query_words`).
        slots: Slots to score whether or not they pass the gate.
    """
    ids = lexical.term_ids(words)
    counts = dict(
        conn.execute(f"SELECT term, pages FROM df WHERE term {_IN}", (json.dumps(ids),)).fetchall()
    )
    scoring, gate, bounded = lexical.plan(words, [counts.get(term, 0) for term in ids])
    if not scoring:
        return {}
    listed = list(slots)
    if bounded:
        return dict(conn.execute(_KEYWORD_SCORES, (scoring, gate, json.dumps(listed))).fetchall())
    if gate:  # the two rarest words together: how many pages hold both is not known
        both = conn.execute(
            "SELECT rowid FROM lexical WHERE lexical MATCH ? LIMIT ?",
            (gate, lexical.GATE_BUDGET + 1),
        ).fetchall()
        if len(both) <= lexical.GATE_BUDGET:
            listed += [slot for (slot,) in both]
    if not listed:  # no page to score: the lists of the scoring words are not walked for it
        return {}
    return dict(conn.execute(_LISTED_SCORES, (scoring, json.dumps(listed))).fetchall())


def statement_scores(
    conn: sqlite3.Connection, words: Sequence[str], slots: Sequence[int]
) -> dict[int, float]:
    """BM25 of the best statement of each page of *slots* for the query's words, by slot.

    The statistics (statement count, lengths, how many hold a word) are
    those of the statements of these pages only: the pages one search
    compares.  A page without keyword data is left out.

    Args:
        conn: A connection to the index.
        words: The query's words.
        slots: The pages to score.
    """
    stored = conn.execute(
        f"SELECT slot, blob FROM terms WHERE slot {_IN}", (json.dumps(list(slots)),)
    ).fetchall()
    scores = lexical.best_statement_bm25([blob for _slot, blob in stored], lexical.term_ids(words))
    return {slot: float(score) for (slot, _blob), score in zip(stored, scores, strict=True)}

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""SQLite vector index over a directory of memory pages.

The index is a single SQLite file inside the memory directory, named after
the embedding model (``text-embedding-3-small.sqlite3``). It stores one row
per page: the page's frontmatter, its sha256, its unit-length embedding
as a float32 BLOB and a ``revision`` number that is unique to each write
of the index. Rows are refreshed incrementally: a page whose stat data is
unchanged is not even read, a page is re-embedded only when its sha256
changes, changed pages are embedded in batched requests, and rows for
deleted pages are dropped. Every agent process syncs the same index file,
so writes are compare-and-swaps on the ``revision`` token (see
:meth:`VectorIndex.sync`).

Beside each page row the ``statements`` table holds the unit embeddings of
the page's statements (:mod:`kiss.core.memoryfield.statements`: its bullets,
paragraphs, table rows and code blocks) in one BLOB, as int8 codes where
those hold every vector closely and as float16 otherwise
(:func:`serialize_statements`), written in the same transaction as the
page row and valid only while it carries that row's ``revision``.

Three more tables are derived from the page rows and written in the
transaction of the rows (:mod:`kiss.core.memoryfield.derived`): a 1-bit
code of every page vector, an FTS5 keyword index of the pages, and the
words of each page's statements.  They are what lets one index hold
millions of pages: a process keeps only the codes in memory (192 bytes a
page for 1536 dimensions, against 6 KB for the vector) and reads page
rows from the file for a few hundred candidates per search.

Search is a funnel (:meth:`VectorIndex.search`).  The codes shortlist the
pages nearest to the query (:mod:`kiss.core.memoryfield.codes`); their
vectors are read and scored exactly; the keyword index adds the pages
that match the query's words best (BM25).  These candidates are then
ranked by three kinds of evidence together: the similarity of the page
and of its best statement to the query, the BM25 score of the page, and
the BM25 score of its best statement.  While statement vectors are
missing for some candidate the ranking is by page embedding alone,
rescored exactly with :func:`math.sumprod`.  No SQLite extension is
needed (``sqlite-vec`` cannot be loaded by the macOS system Python).  The
index is a cache: deleting the ``.sqlite3`` file loses nothing.
"""

import functools
import hashlib
import itertools
import json
import logging
import math
import operator
import os
import re
import sqlite3
import threading
import time
import uuid
from array import array
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kiss.core import guest, model_access, user_context
from kiss.core.locked import locked_call
from kiss.core.memoryfield.pages import (
    KNOWLEDGE,
    MAX_PAGE_BYTES,
    MemoryDir,
    is_generated,
    page_summary,
    page_title,
    read_page_bytes,
    split_frontmatter,
)
from kiss.core.memoryfield.rerank import RERANK_STATEMENTS
from kiss.core.memoryfield.statements import STATEMENT_FORMAT, body_statements
from kiss.core.tool_interrupt import call_without_injection

if TYPE_CHECKING:
    import numpy as np

    from kiss.core.memoryfield.codes import CodeTable
    from kiss.core.memoryfield.derived import Derived

logger = logging.getLogger(__name__)

Embedder = Callable[[str], list[float]]

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"

HASHED_EMBEDDING_MODEL_CODE = "hashed-bow-v1"
HASHED_EMBEDDING_DIMS = 1024

# Version of the page-to-embedding-input mapping (see
# :func:`embedding_text`), stored per row in the ``input_format`` column.
# :meth:`VectorIndex.sync` re-embeds any row carrying a different value —
# including rows that a still-running older process writes AFTER an
# upgraded process has synced (rows written before this column existed
# read as the column's default, ``'1'``).  The ``sha256`` column keeps the
# plain content hash, so a pre-format process sees rows written by current
# code as unchanged and the two versions never rebuild the index back and
# forth.  Bump this whenever the mapping changes.
EMBEDDING_INPUT_FORMAT = "3"  # empty inputs now embed the filename instead

# The exception: the format before it (that of every row the releases up to
# 2026.11.4 wrote) embedded the same input for every page but a blank one.
# A row of that format whose page is unchanged and not blank keeps its
# vector, and :meth:`VectorIndex.sync` only brings its format up to date.
# A bump that changes what a non-blank input embeds must set this to ``""``,
# a format no row carries.
_SAME_NON_BLANK_FORMAT = "2"

# The ``input_format`` of a row whose derived data lacks the keywords of
# its page, whose text :meth:`VectorIndex._repair` did not have at hand:
# that of no mapping, so the sync that next finds the page embeds it and
# writes the row, keywords included, whatever the file then holds.
_WITHOUT_KEYWORDS_FORMAT = "0"

# ``statements.format``: the mapping of a page to its statements
# (STATEMENT_FORMAT), and "b" for vectors stored as int8 codes.  Without
# it, as in every row of the releases before, they are float16 unit
# vectors (:func:`serialize_statements` tells which a page gets).
_INT8_STATEMENTS = STATEMENT_FORMAT + "b"
_STATEMENT_FORMATS = (STATEMENT_FORMAT, _INT8_STATEMENTS)

# The furthest the int8 codes of a statement vector may lie from it, both
# scaled to unit length, for its page to be stored as codes: the most that
# the cosine of a stored statement to a unit query can then be off.
INT8_TOLERANCE = 0.05

# Columns added to the ``pages`` table after its first release, with the
# definition used both in CREATE TABLE and in the ALTER TABLE migration
# that :meth:`VectorIndex._connect` runs on older index files.
_ADDED_COLUMNS = (
    ("input_format", "TEXT NOT NULL DEFAULT '1'"),
    ("revision", "INTEGER NOT NULL DEFAULT 0"),
    ("stat_key", "TEXT NOT NULL DEFAULT ''"),
)

# Stored in ``meta`` once :meth:`VectorIndex._connect` has created the
# tables and added every column in :data:`_ADDED_COLUMNS`.  A connection
# that finds it (and the model code and generation) skips all DDL and
# writes, so opening the index for a search takes no write lock.  An index
# file created by an older process lacks the key and gets migrated.
SCHEMA_VERSION = "7"  # "7" has the two indexes that tell the generated pages (_GENERATED)

# SQL for "this ``pages`` row is of a generated page", as
# :func:`kiss.core.memoryfield.pages.is_generated` says it of the page, for
# the rows whose frontmatter SQLite reads as Python does.  It does not read
# all that Python wrote: not a ``NaN`` or an ``Infinity`` (a YAML ``.nan``,
# ``.inf``), nor a nesting deeper than its 1000 levels, and a key ends for
# it at a NUL (``"writer\u0000x"`` is its ``writer``).  Those rows are the
# ones of _UNSURE, of which :meth:`VectorIndex._among` asks Python instead.
# No row fails to be written for either expression.
_GENERATED = (
    "CASE WHEN json_valid(frontmatter)"
    f" THEN json_extract(frontmatter, '$.writer') = '{KNOWLEDGE}' END"
)
_UNSURE = "NOT json_valid(frontmatter) OR instr(frontmatter, '\\u0000') > 0"

# Pages that each side of a search hands to the ranking (at least the *k*
# asked for): this many of the pages nearest to the query by page embedding
# and this many of the best by BM25.  Statement vectors and statement words
# are read from the index file for these pages only.
SHORTLIST_PAGES = 100

# The ranking of a search with statements (see :meth:`VectorIndex.search`):
# the share of the page's own cosine in the similarity of a page, and the
# weights of the page's and of its best statement's BM25 beside that
# similarity, each as a z-score over the candidates of the search.  Chosen
# on the development half of four public retrieval benchmarks.
PAGE_COSINE_SHARE = 0.25
PAGE_BM25_WEIGHT = 0.3
STATEMENT_BM25_WEIGHT = 0.3

# Rows per block of the pairwise similarity matrix in
# :meth:`VectorIndex.near_duplicates` (bounds its memory to
# ``_PAIR_BLOCK_ROWS * rows * 4`` bytes), and the number of pages up to
# which it compares every pair.  A larger index compares its most recently
# written _PAIR_PAGES pages with all pages, _PAIR_NEIGHBOURS candidates each.
_PAIR_BLOCK_ROWS = 1024
_PAIR_PAGES = 5000
_PAIR_NEIGHBOURS = 16

# Directory entries :meth:`VectorIndex.sync` takes at a time (a memory with
# fewer pages is synced in one block, in name order), and page rows per
# transaction when it removes rows or repairs derived data.
SYNC_BLOCK_PAGES = 20_000
_ROWS_PER_TRANSACTION = 256

# A full pass of :meth:`VectorIndex.sync` lists the whole directory.  One
# that took longer than FULL_PASS_FREE_SECONDS to find what changed is
# recorded in the index, and :meth:`VectorIndex.full_pass_due` then asks
# for the next only after FULL_PASS_INTERVAL times that long.
FULL_PASS_FREE_SECONDS = 0.05
FULL_PASS_INTERVAL = 100

_IN = "IN (SELECT value FROM json_each(?))"
"""An SQL ``IN`` over one JSON array parameter: no limit on the number of values."""

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    """Lowercase alphanumeric word tokens of *text*."""
    return _WORD_RE.findall(text.lower())


def hashed_embedding(text: str, dims: int = HASHED_EMBEDDING_DIMS) -> list[float]:
    """Offline feature-hashing embedding (unigrams + bigrams, log-scaled counts).

    A real, deterministic bag-of-words embedding that needs no network or
    API key. It captures lexical overlap only, so it is the fallback when no
    embedding model is configured and the reference point that a neural
    embedding must beat.

    Args:
        text: Text to embed.
        dims: Vector length.

    Returns:
        A unit-length vector of *dims* floats (all zeros for empty text).
    """
    vector = [0.0] * dims
    words = _tokens(text)
    features = words + [f"{a} {b}" for a, b in itertools.pairwise(words)]
    counts: dict[str, int] = {}
    for feature in features:
        counts[feature] = counts.get(feature, 0) + 1
    for feature, count in counts.items():
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        sign = 1.0 if value & 1 else -1.0
        vector[(value >> 1) % dims] += sign * (1.0 + math.log(count))
    return normalize(vector)


def embedding_text(raw: str) -> str:
    """The searchable text of a page: title, summary and Markdown body.

    Volatile frontmatter — the ``uuid`` and the ``created``/``updated``
    timestamps — is excluded: embedding it made two writes of identical
    content produce different vectors, and its random tokens leaked into
    similarity scores as noise.

    Args:
        raw: Complete page text including frontmatter.
    """
    return _searchable(*split_frontmatter(raw))


def _searchable(frontmatter: dict[str, Any], body: str) -> str:
    """:func:`embedding_text` of a page that is split already."""
    parts = [str(frontmatter[key]) for key in ("title", "summary") if frontmatter.get(key)]
    return "\n".join([*parts, body])


def _capped(text: str) -> str:
    """*text* cut to :data:`MAX_PAGE_BYTES` of UTF-8."""
    data = text.encode("utf-8")
    if len(data) <= MAX_PAGE_BYTES:
        return text
    return data[:MAX_PAGE_BYTES].decode("utf-8", errors="ignore")


def normalize(vector: list[float]) -> list[float]:
    """Scale *vector* to unit length (zero vectors are returned unchanged)."""
    norm = math.sqrt(math.sumprod(vector, vector))
    if norm == 0.0:
        return list(vector)
    return [x / norm for x in vector]


def serialize_float32(vector: list[float]) -> bytes:
    """Pack *vector* as little-endian float32 bytes (the sqlite-vec BLOB layout)."""
    packed = array("f", vector)
    if packed.itemsize != 4:  # pragma: no cover - platform without 4-byte floats
        raise RuntimeError("array('f') is not 32-bit on this platform")
    return packed.tobytes()


def serialize_statements(vectors: list[list[float]]) -> tuple[str, bytes]:
    """Pack the statement *vectors* of one page: the ``format`` and ``embeddings`` of its row.

    As int8 codes where those hold every vector closely.  The codes of a
    vector are the vector scaled so that its largest component is 127, and
    rounded; its factor is 1 over the length of the codes (0 for a zero
    vector), so the factor times the sum of the products of the codes
    with a unit query is the cosine of the codes to the query.  Whatever
    the query, that cosine differs from the vector's own by at most the
    distance between the vector and its codes, both scaled to unit length
    (Cauchy-Schwarz; a score summed in float32 adds its rounding,
    :func:`float32_dot_error`), and the page is stored as codes only when
    that distance is at most :data:`INT8_TOLERANCE` for each of its vectors.
    Dense embeddings are far within it: the distance is 0.008 for random
    Gaussian directions of 1,536 dimensions and 0.010 on average (0.015
    at most) for 8,411 statements of real pages embedded with
    ``text-embedding-3-small``, whose cosines the codes change by 2e-4 on
    average.  A vector that lies nearly all in a few components loses the
    others to the rounding; a page with such a vector is stored as the
    releases before stored every page, as float16.  That holds each
    component of at least 6.1e-5 to one part in 2,048 and a smaller one
    to 3e-8: the stored vector is within 5e-4 of the unit vector, and so
    is its cosine to a unit query, before the rounding of a sum in
    float32.

    The layout with codes: a little-endian uint32 count ``n``, then ``n``
    little-endian float32 factors, then the codes of the ``n`` vectors,
    one int8 per component.  The float16 layout: the unit vectors, little
    endian, one after the other.  A page without statements has an empty
    BLOB.

    Args:
        vectors: Embeddings of one length.

    Returns:
        ``(format, embeddings)``: ``STATEMENT_FORMAT + "b"`` with the codes,
        or ``STATEMENT_FORMAT`` with the float16 vectors.
    """
    import numpy as np

    if not vectors:
        return _INT8_STATEMENTS, b""
    matrix = np.asarray(vectors, dtype=np.float64)
    peaks = np.abs(matrix).max(axis=1, keepdims=True)
    codes = np.rint(matrix * (127.0 / np.where(peaks > 0.0, peaks, 1.0))).astype(np.int8)
    # Sums of squares, element by element: no call into the BLAS library,
    # whose threads would spin on other cores after it (see _best_statement).
    lengths = np.sqrt(np.square(codes, dtype=np.float64).sum(axis=1, keepdims=True))
    factors = np.divide(1.0, lengths, out=np.zeros_like(lengths), where=lengths > 0.0)
    norms = np.sqrt(np.square(matrix).sum(axis=1, keepdims=True))
    units = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0.0)
    distances = np.sqrt(np.square(units - codes * factors).sum(axis=1))
    if distances.max() > INT8_TOLERANCE:
        return STATEMENT_FORMAT, units.astype("<f2").tobytes()
    count = len(codes).to_bytes(4, "little")
    return _INT8_STATEMENTS, count + factors.astype("<f4").tobytes() + codes.tobytes()


class ModelEmbedder:
    """Embedder backed by a KISS framework embedding model.

    Thread-safe: the model client is created once, under a lock, and then
    shared, so its HTTP connection pool is reused across calls.  It is
    created with the key of whoever the creating thread runs for
    (:mod:`kiss.core.user_context`).  A guest's key is read in the
    guest's store, which is held open meanwhile
    (:func:`kiss.core.guest.store_open`); in a store that is closed no
    client is made, and the embedding that asked for it raises
    ``FileNotFoundError``.  A request holds nothing.

    Args:
        model_name: Embedding model name from the model catalog, e.g.
            ``text-embedding-3-small`` or ``gemini-embedding-001``.
    """

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model: Any = None
        # Reentrant for ``locked_call``: the memory tools run on a task
        # thread, where a Stop injection landing right after a plain
        # ``with``'s ``__enter__`` would leak the lock to the agent's
        # next run.
        self._lock = threading.RLock()

    def _client(self) -> Any:
        """The initialised model, created on first use."""
        return locked_call(self._lock, self._client_locked)

    def _client_locked(self) -> Any:
        """The body of :meth:`_client`; the caller holds ``_lock``.

        The model takes the key of whoever the calling thread runs for.
        A guest's is read in the guest's store, so the model is made with
        that store held open (:func:`kiss.core.guest.store_open`), also
        on a worker thread that a task left behind.

        Raises:
            FileNotFoundError: The model is still to be made, and the
                store of the guest is closed: no key is looked for, the
                machine's included.
        """
        if self._model is None:
            from kiss.core.models.model_info import model as create_model

            ctx = user_context.current()
            with guest.store_open(None if ctx is None else ctx.store):
                model = create_model(self.model_name)
                model.initialize("")
            self._model = model
        return self._model

    def __call__(self, text: str) -> list[float]:
        """Embed *text* with the configured model (lazily initialised).

        Raises:
            FileNotFoundError: The client is still to be made, for a
                guest whose store is closed (see the class).
        """
        vector: list[float] = self._client().get_embedding(text, embedding_model=self.model_name)
        return vector

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Embed *texts* in one request when the model supports batching.

        Args:
            texts: Texts to embed.

        Returns:
            One vector per text, in order.

        Raises:
            FileNotFoundError: The client is still to be made, for a
                guest whose store is closed (see the class).
        """
        vectors: list[list[float]] = self._client().get_embeddings(
            texts, embedding_model=self.model_name
        )
        return vectors


# Query embeddings kept by each VectorIndex (an agent typically runs
# memory_search and then memory_pull with the same query).
QUERY_CACHE_SIZE = 64


def default_embedder() -> Embedder:
    """The best embedder the current process can actually run.

    :class:`ModelEmbedder` with :data:`DEFAULT_EMBEDDING_MODEL` when an
    ``OPENAI_API_KEY`` is present in the environment (the daemon loads the
    key store into the environment at startup) and is the caller's to use
    (:func:`kiss.core.model_access.environment_key`), else the fully offline
    :func:`hashed_embedding`.  Each embedder names its own index file
    (``text-embedding-3-small.sqlite3`` vs ``hashed-bow-v1.sqlite3``), so a
    store used first without a key and later with one never mixes vectors:
    the second embedder simply builds its own index beside the first.

    Returns:
        An :data:`Embedder` callable safe to invoke in this process.
    """
    if model_access.environment_key("OPENAI_API_KEY").strip():
        return ModelEmbedder()
    return hashed_embedding


def model_code_for_filename(model_name: str) -> str:
    """Map a model name to the filename-safe prefix of its index file.

    Args:
        model_name: Embedding model name, possibly with a provider prefix
            such as ``BAAI/bge-base-en-v1.5``.
    """
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model_name).strip("-.")


# A page's stat key is recorded only when its mtime and ctime are at least
# this much older than the scan (covers 2-second FAT timestamps and small
# clock differences); younger pages are hashed on every sync.
RACY_WINDOW_NS = 3_000_000_000

# Limits of one embedding request made by VectorIndex.sync (OpenAI accepts
# 2048 inputs and 300k tokens per request; a token is at least one byte).
EMBED_BATCH_INPUTS = 256
EMBED_BATCH_BYTES = 250_000


def stat_key(st: os.stat_result, scan_ns: int, digest: bytes) -> str:
    """Identify a page file's version by its stat data, as git's index does.

    The key ends with the sha256 *digest* of the content it was verified
    against, so it vouches for a row only while the row still holds that
    digest: a still-running older process that rewrites a row's content
    without knowing about the ``stat_key`` column leaves a key that no
    longer matches.

    Any content write changes the size or mtime, and on POSIX also the
    ctime (which user space cannot set); an atomic replace changes the
    inode.  On Windows ``st_ctime`` is the creation time (deprecated since
    Python 3.12) and ``os.scandir`` reports ``st_ino`` as 0, so the key
    there is size and mtime — NTFS stamps mtime in 100 ns ticks.  Returns
    ``''`` — "must hash" — while the timestamps fall within
    :data:`RACY_WINDOW_NS` of *scan_ns*, when a same-size rewrite in the
    same timestamp tick (1 s on HFS+, 2 s on FAT) would be invisible.

    Args:
        st: The page's ``lstat`` result, taken before its content is read.
        scan_ns: :func:`time.time_ns` taken before the directory scan.
        digest: sha256 of the page content read after *st* was taken.
    """
    changed_ns = st.st_mtime_ns if os.name == "nt" else max(st.st_mtime_ns, st.st_ctime_ns)
    if changed_ns >= scan_ns - RACY_WINDOW_NS:
        return ""
    if os.name == "nt":
        # No inode: ``os.scandir`` entries report 0 while ``os.stat`` reports
        # the real file index, so the same file would get two keys.
        return f"{st.st_size}:{st.st_mtime_ns}#{digest.hex()}"
    return f"{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}:{st.st_ino}#{digest.hex()}"


def float32_dot_error(dims: int) -> float:
    """Upper bound on the error of a float32 dot product of two unit vectors.

    Rounding the query to float32 and accumulating *dims* products in
    float32 (any summation order, with or without FMA) each contribute at
    most one unit roundoff, 2**-24, per term.

    Args:
        dims: Vector length.
    """
    return (dims + 2) * 2.0**-24


@dataclass(frozen=True)
class _PageText:
    """What the index takes from the text of one page, split once (:func:`_page_text`).

    Attributes:
        text: The page's embedding input (:meth:`VectorIndex.embedding_input`).
        statements: The embedding input of each of its statements
            (:func:`~kiss.core.memoryfield.statements.page_statements`).
        frontmatter: Its frontmatter as JSON, for its ``pages`` row.
        keywords: For the keyword side of the index: its title, its text
            (the summary and the Markdown body) and its terms blob, which
            counts the words of the page and of each of its statements
            (:func:`kiss.core.memoryfield.lexical.encode_terms`).
    """

    text: str
    statements: list[str]
    frontmatter: str
    keywords: tuple[str, str, bytes]


_Pending = tuple[str, bytes, _PageText, str, list[str]]
"""A page awaiting embedding: filename, sha256, what its text gives, stat key
and its embedding inputs (the page's own, then one per statement)."""

_Row = tuple[
    str, str, float, bytes, bytes, str, str, tuple[str, bytes] | None, tuple[str, str, bytes]
]
"""An embedded page for :meth:`VectorIndex._write`: the columns of its ``pages``
row (filename, frontmatter, last_modified, sha256, embedding, input_format,
stat_key), its statement vectors as :func:`serialize_statements` packs them
(``None`` on an index without statements) and its keywords (:class:`_PageText`)."""


def _batches(pending: list[_Pending]) -> list[list[_Pending]]:
    """Split pending pages into embedding requests within the batch limits.

    A page's inputs travel in one request, so that its row and its
    statement vectors are written together.
    """
    batches: list[list[_Pending]] = []
    inputs = size = 0
    for item in pending:
        length = sum(len(text.encode("utf-8")) for text in item[4])
        if (
            not batches
            or inputs + len(item[4]) > EMBED_BATCH_INPUTS
            or size + length > EMBED_BATCH_BYTES
        ):
            batches.append([])
            inputs = size = 0
        batches[-1].append(item)
        inputs += len(item[4])
        size += length
    return batches


def _embed_all(embed: Embedder, texts: list[str]) -> list[list[float]]:
    """Embed *texts* with one ``embed_many`` call when *embed* has one, else one by one.

    Raises:
        ValueError: If the embedder returns another number of vectors.
    """
    embed_many = getattr(embed, "embed_many", None)
    vectors: list[list[float]] = (
        embed_many(texts) if embed_many is not None else [embed(text) for text in texts]
    )
    if len(vectors) != len(texts):
        raise ValueError(f"The embedder returned {len(vectors)} vectors for {len(texts)} inputs.")
    return vectors


def _open(path: Path, opened: list[sqlite3.Connection]) -> None:
    """Open the database file *path* and put its connection into *opened*.

    Called as one step that a Stop of the thread does not split
    (:func:`~kiss.core.tool_interrupt.call_without_injection`).  A Stop
    raised as ``sqlite3.connect`` returns would leave a connection that
    nobody has, and such a one stays open until the garbage collector
    finds it: each is in a reference cycle with its statement cache.

    One thread at a time uses the connection, the one that runs the
    block of :meth:`VectorIndex._database`.  It does not insist on the
    thread that opened it (``check_same_thread``): a block that a Stop
    left waiting is ended where the Stop is dropped, which may be
    another thread, and closes the connection there.
    """
    opened.append(sqlite3.connect(path, timeout=30.0, check_same_thread=False))


def _frontmatter_json(frontmatter: dict[str, Any]) -> str:
    """*frontmatter* as the JSON text stored in a page's row.

    ``default=str`` covers values JSON has no type for (a date), but
    not a nested mapping's non-string key (``counts: {2026-11-01: 3}``
    in a hand-edited page) nor a YAML alias cycle.  A value JSON still
    rejects is stored as its ``str``, as :func:`render_page` would
    write it, so one odd field never fails the whole memory's sync.
    """
    safe = {}
    for key, value in frontmatter.items():
        try:
            json.dumps(value, default=str)
        except (TypeError, ValueError):
            value = str(value)
        safe[key] = value
    return json.dumps(safe, default=str)


@dataclass(frozen=True)
class SearchHit:
    """One search result.

    Attributes:
        name: Page name (without ``.md``).
        score: How well the page answers the query; higher is better.
            For a hit ranked by page embedding alone (*by_page*), the
            cosine of the page embedding, in ``[-1, 1]``.  Otherwise that
            cosine mixed with the cosine of the page's best statement,
            raised or lowered by how the page's keyword scores stand
            among the candidates of the search (see
            :meth:`VectorIndex.search`): about a cosine, but not bounded
            by 1.
        frontmatter: The page's frontmatter as stored in the index.
        statement: Position of the best statement in
            :func:`~kiss.core.memoryfield.statements.page_statements`, or
            ``None`` for a page scored by its page embedding alone.
        statements: Positions of the statements nearest to the query, best
            first, at most
            :data:`~kiss.core.memoryfield.rerank.RERANK_STATEMENTS` of
            them: *statement* is the first; empty where it is ``None``.
        by_page: Whether the search ranked by page embedding alone (asked
            to, or for want of statement vectors): its scores are lower
            than, and do not compare with, those of a search that ranked
            with statements.
        digest: SHA-256 of the page file as indexed: *statement* and
            *statements* are positions in that text, and in no later one.
    """

    name: str
    score: float
    frontmatter: dict[str, Any]
    statement: int | None = None
    by_page: bool = False
    digest: bytes = b""
    statements: tuple[int, ...] = ()

    @property
    def title(self) -> str:
        """Title from frontmatter, or the page name."""
        return page_title(self.frontmatter, self.name)

    @property
    def summary(self) -> str:
        """Summary from frontmatter, or an empty string."""
        return page_summary(self.frontmatter)


@dataclass(frozen=True)
class SyncReport:
    """Counts from one :meth:`VectorIndex.sync` run."""

    added: int
    updated: int
    removed: int
    unchanged: int


@dataclass
class _SyncRun:
    """The state of one :meth:`VectorIndex.sync` call.

    Attributes:
        generation: The ``generation`` of the index when the sync began;
            nothing is written to an index with another one.
        verify: Hash every page even when its stat key matches.
        cancel: Once set, no further embedding batch starts.
        backfill_until: The :func:`time.monotonic` time after which no
            batch of pages that only lack statement vectors starts;
            ``None`` for no limit.
        found: In a sync of the whole memory, by ``rowid`` for the rows
            there when it began: whether the row's page file was found.
            Empty in a sync of named pages.
        report: The counts so far.
        seconds: Time spent listing the directory and reading the rows:
            what a sync that finds nothing changed costs.
    """

    generation: str
    verify: bool
    cancel: threading.Event | None
    backfill_until: float | None
    found: bytearray
    report: SyncReport
    seconds: float = 0.0

    def cancelled(self) -> bool:
        """Whether the caller has asked this sync to stop."""
        return self.cancel is not None and self.cancel.is_set()


@dataclass(frozen=True)
class _Candidate:
    """A page row read for one search.

    Attributes:
        slot: The row's ``rowid``, the key of its derived data.
        name: Page name (without ``.md``).
        frontmatter: The row's frontmatter as stored (JSON text).
        revision: The row's ``revision``, which its statement vectors
            must carry to count (see :meth:`VectorIndex._write`).
        digest: The row's ``sha256``: of the page file it was made from.
        vector: The row's unit embedding as float32.
        cosine: Its float32 product with the query, or with the page a
            comparison is made for.
    """

    slot: int
    name: str
    frontmatter: str
    revision: int
    digest: bytes
    vector: "np.ndarray"
    cosine: float


def _by_cosine(candidate: _Candidate) -> tuple[float, str]:
    """Sort key: highest float32 cosine first, equal ones in page-name order."""
    return -candidate.cosine, candidate.name


def _page_text(name: str, raw: str) -> _PageText:
    """Split the text of a page into what the index embeds, stores and counts words in.

    Args:
        name: Page name, the title of a page without one.
        raw: Complete page text including frontmatter.
    """
    from kiss.core.memoryfield import lexical

    frontmatter, body = split_frontmatter(raw)
    title = page_title(frontmatter, name)
    summary = page_summary(frontmatter)
    inputs, texts = body_statements(title, body)
    text = f"{summary}\n{body}" if summary else body
    return _PageText(
        _capped(_searchable(frontmatter, body)),
        inputs,
        _frontmatter_json(frontmatter),
        (title, text, lexical.encode_terms(title, text, texts)),
    )


@functools.cache
def _half_floats() -> "np.ndarray":
    """The float32 value of each of the 65,536 float16 bit patterns.

    Looking the bits of stored statement vectors up here gives the values
    a cast gives, in about half the time.
    """
    import numpy as np

    return np.arange(1 << 16, dtype="<u2").view("<f2").astype(np.float32)


def _best_statement(
    layout: str, blob: bytes, query: "np.ndarray"
) -> tuple[float, tuple[int, ...]] | None:
    """The statements of one page that are nearest to *query*.

    The scores are sums of products in NumPy's own loops (``einsum``), on
    the calling thread: OpenBLAS runs ``@`` on 100 vectors of 8,192
    dimensions on all its threads, which then spin (2.3 s of CPU for one
    such product, measured where it has 64 threads).

    Args:
        layout: The ``format`` of the page's ``statements`` row.
        blob: Its statement vectors as :func:`serialize_statements` packs
            them, not empty.
        query: The unit query embedding as float32.

    Returns:
        The cosine of the nearest statement and the ordinals of the
        :data:`RERANK_STATEMENTS` nearest (all of fewer), best first;
        ``None`` for a BLOB that is not the vectors of a page in the
        query's dimension.  With int8 codes that is one whose length is
        not that of the number of vectors it starts with.  The float16
        layout of the releases before has no count: there any whole
        number of vectors of the query's dimension is read as that.
    """
    import numpy as np

    dims = len(query)
    if layout == _INT8_STATEMENTS:
        count = int.from_bytes(blob[:4], "little")
        if not count or len(blob) != 4 + count * (dims + 4):
            return None
        factors = np.frombuffer(blob, dtype="<f4", count=count, offset=4)
        codes = np.frombuffer(blob, dtype=np.int8, offset=4 + 4 * count).reshape(count, dims)
        scores = np.einsum("ij,j->i", codes, query) * factors
    else:
        if len(blob) % (2 * dims):
            return None
        bits = np.frombuffer(blob, dtype="<u2")
        # mode: the bits are all valid positions, and "clip" skips the check of each.
        vectors = np.take(_half_floats(), bits, mode="clip").reshape(-1, dims)
        scores = np.einsum("ij,j->i", vectors, query)
    # Equal ones in page order, so the first is the one argmax gives.
    ordinals = np.argsort(-scores, kind="stable")[:RERANK_STATEMENTS]
    return float(scores[ordinals[0]]), tuple(ordinals.tolist())


def _standardized(values: "np.ndarray") -> "np.ndarray":
    """*values* as z-scores: zero mean and unit deviation over the candidates of one search."""
    scores: np.ndarray = (values - values.mean()) / (values.std() + 1e-9)
    return scores


def _fused(
    pages: "np.ndarray",
    statements: "np.ndarray",
    page_bm25: "np.ndarray",
    statement_bm25: "np.ndarray",
) -> "np.ndarray":
    """Score the candidates of one search by their vectors and their keywords together.

    The similarity of a candidate is :data:`PAGE_COSINE_SHARE` of its
    page cosine and the rest its best statement's.  Its z-score, plus
    :data:`PAGE_BM25_WEIGHT` and :data:`STATEMENT_BM25_WEIGHT` times the
    z-scores of the two BM25 scores, orders the candidates; the result is
    put back on the scale of the similarity (its mean and deviation over
    the candidates), so that a score still reads as a cosine and scores
    of different memories can be merged.

    Args:
        pages: Cosine of each candidate's page embedding to the query.
        statements: Cosine of its best statement (the page's own for a
            page without statements).
        page_bm25: BM25 of the page for the query's words, 0 without a match.
        statement_bm25: BM25 of its best statement.

    Returns:
        The score of each candidate, as float64.
    """
    import numpy as np

    similarity = np.asarray(
        PAGE_COSINE_SHARE * pages + (1 - PAGE_COSINE_SHARE) * statements, dtype=np.float64
    )
    keywords = PAGE_BM25_WEIGHT * _standardized(page_bm25)
    keywords += STATEMENT_BM25_WEIGHT * _standardized(statement_bm25)
    # The order of z(similarity) + keywords, on the scale of the similarity.
    scores: np.ndarray = similarity + (similarity.std() + 1e-9) * keywords
    return scores


class VectorIndex:
    """Incrementally maintained cosine-similarity index over a :class:`MemoryDir`.

    Args:
        memory: The page directory to index.
        embed: Function mapping text to an embedding vector. Defaults to
            :func:`default_embedder`.
        model_code: Identifier of the embedding model, used to name the index
            file so indexes from different models never mix. Defaults to the
            embedder's ``model_name`` when it has one, else
            :data:`HASHED_EMBEDDING_MODEL_CODE`.
        statements: Embed each page's statements beside the page and rank
            a page by both.  ``False`` keeps one vector per
            page and ranks by it (the baseline of the search evaluations);
            such an index never writes statement vectors and ignores
            stored ones.
    """

    def __init__(
        self,
        memory: MemoryDir,
        embed: Embedder | None = None,
        model_code: str | None = None,
        statements: bool = True,
    ) -> None:
        self.memory = memory
        self.statements = statements
        if embed is None:
            embed = default_embedder()
        self.embed = embed
        if model_code is None:
            model_code = str(getattr(embed, "model_name", "") or HASHED_EMBEDDING_MODEL_CODE)
        self.model_code: str = model_code
        self.path = memory.root / f"{model_code_for_filename(self.model_code)}.sqlite3"
        # (generation, revision counter, code tables by dimension) as of the
        # last _code_tables() load; replaced as one tuple, under the lock.
        self._codes: tuple[str, int, dict[int, CodeTable]] | None = None
        self._codes_lock = threading.RLock()  # reentrant for ``locked_call``
        # (generation, revision counter, slots of the generated pages) as of
        # the last _among() read; replaced as one tuple.
        self._generated: tuple[str, int, np.ndarray] | None = None
        self._query_vectors: OrderedDict[str, list[float]] = OrderedDict()
        self._query_lock = threading.RLock()  # reentrant for ``locked_call``

    def embed_query(self, query: str) -> list[float]:
        """Return the unit embedding of *query*, from a small LRU cache when possible.

        Args:
            query: Natural-language query.
        """
        vector = locked_call(self._query_lock, self._cached_query_vector, query)
        if vector is not None:
            return vector
        vector = normalize(self.embed(query))
        locked_call(self._query_lock, self._remember_query_vector, query, vector)
        return vector

    def _cached_query_vector(self, query: str) -> list[float] | None:
        """The cached embedding of *query*, freshened; the caller holds ``_query_lock``."""
        vector = self._query_vectors.get(query)
        if vector is not None:
            self._query_vectors.move_to_end(query)
        return vector

    def _remember_query_vector(self, query: str, vector: list[float]) -> None:
        """Cache *vector* for *query*, evicting the oldest; the caller holds ``_query_lock``."""
        self._query_vectors[query] = vector
        if len(self._query_vectors) > QUERY_CACHE_SIZE:
            self._query_vectors.popitem(last=False)

    def _connect(self, opened: list[sqlite3.Connection]) -> sqlite3.Connection:
        """Open the index database, creating or migrating the schema when needed.

        An index already at :data:`SCHEMA_VERSION` is opened with reads
        only; otherwise the tables, missing columns and ``meta`` keys are
        created first.  The returned connection holds no open transaction,
        so readers never block writers.  It is in *opened* from the step
        that opens it, which a Stop of the thread does not split, so the
        caller closes what *opened* holds whatever ends this call or
        comes after it (:meth:`_database` does).

        Args:
            opened: An empty list of the caller's, which gets the connection.

        Raises:
            ValueError: If the index path is a symlink (it would be followed
                to a file outside the memory directory) or if the file was
                built by a different embedding model.
        """
        self.memory.root.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise ValueError(f"Index path {self.path} is a symlink; refusing to use it.")
        call_without_injection(_open, self.path, opened)
        conn = opened[0]
        try:
            meta = dict(
                conn.execute(
                    "SELECT key, value FROM meta"
                    " WHERE key IN ('model_code', 'schema_version', 'generation')"
                ).fetchall()
            )
        except sqlite3.OperationalError:
            meta = {}  # new file: no meta table yet
        if meta.get("schema_version") != SCHEMA_VERSION or "generation" not in meta:
            self._create_schema(conn)
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        if meta.get("model_code") != self.model_code:
            raise ValueError(
                f"Index {self.path} was built with embedding model {meta.get('model_code')!r}, "
                f"not {self.model_code!r}; delete it or use a distinct model_code."
            )
        return conn

    @contextmanager
    def _database(self) -> Iterator[sqlite3.Connection]:
        """Open the index database for the block and close it after, in a store that is held open.

        The index of a guest's memory is a file of the guest's store, and
        opening it makes the file, its schema and the folder it is in.
        It is read and written on worker threads that go on when their
        task is stopped (:meth:`MemoryTools.search
        <kiss.core.memoryfield.tools.MemoryTools.search>`), after which
        the store may be sealed.  So the store is held for as long as
        the connection is open (:func:`kiss.core.guest.store_open`), and
        one that is closed is left as it is: the block does not run.
        The connection is closed here, before the store is let go,
        whatever ends the block: a context manager around it would be
        skipped by a Stop that arrives as it is entered or left, with
        the file open and the store free to be sealed.  One case is
        left: a Stop that arrives just as the ``with`` of this very
        block is entered or left ends nothing of it.  The connection
        stays open and the store held until the Stop is dropped; one
        that is kept for longer than its thread lives leaves the
        connection open after the store was let go.  Nothing is read
        or written through it then, and a seal of the store meanwhile
        deletes the file it is on.
        For the owner's memory there is no store to hold.

        Raises:
            ValueError: As :meth:`_connect`.
            OSError: The memory is a guest's whose store is closed (a
                ``FileNotFoundError``) or cannot be held.
        """
        with guest.store_open(self.memory.store):
            opened: list[sqlite3.Connection] = []
            try:
                yield self._connect(opened)
            finally:
                for conn in opened:  # none when the index could not be opened
                    conn.close()

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        """Create the tables, add missing columns and seed the ``meta`` keys.

        Idempotent and safe to race with other processes doing the same.
        The random ``generation`` identifies this build of the index
        (:meth:`clear` assigns a new one too), so a cleared or a deleted
        and rebuilt index never matches the codes a process loaded from
        the old rows (see :meth:`_code_tables`) nor the snapshot of a
        sync started on them (see :meth:`_write`).  The derived tables
        of an index made before they existed are filled by the next
        :meth:`sync` (see :meth:`_repair`); an index without rows is
        noted as in step.
        """
        from kiss.core.memoryfield import derived

        conn.execute(
            "CREATE TABLE IF NOT EXISTS pages ("
            " filename TEXT PRIMARY KEY,"
            " frontmatter TEXT NOT NULL,"
            " last_modified REAL NOT NULL,"
            " sha256 BLOB NOT NULL,"
            " embedding BLOB NOT NULL,"
            " input_format TEXT NOT NULL DEFAULT '1',"
            " revision INTEGER NOT NULL DEFAULT 0,"
            " stat_key TEXT NOT NULL DEFAULT '')"
        )
        columns = {row[1] for row in conn.execute("PRAGMA table_info(pages)")}
        for column, definition in _ADDED_COLUMNS:
            if column in columns:
                continue
            # Index created before this column existed.  input_format's
            # default '1' marks old rows for re-embedding (they were
            # embedded from the whole raw file, frontmatter included);
            # revision's default 0 is just a valid CAS token.
            try:
                conn.execute(f"ALTER TABLE pages ADD COLUMN {column} {definition}")
            except sqlite3.OperationalError:
                # Fine only if another process added the column between
                # the PRAGMA read and the ALTER (unreachable in a
                # single-process test run); anything else, such as a lock
                # timeout, must not be recorded as a finished migration.
                if column not in {row[1] for row in conn.execute("PRAGMA table_info(pages)")}:
                    raise
        # Covering index for sync's snapshot query: revision and stat_key sit
        # after the embedding BLOB in each row, so without it every sync
        # would read every row's overflow pages (the whole file).
        conn.execute(
            "CREATE INDEX IF NOT EXISTS pages_sync"
            " ON pages (filename, sha256, input_format, revision, stat_key)"
        )
        # The generated pages alone, for the searches that leave them out or
        # take only them (see :meth:`_among`), and the rows SQL is not sure
        # of.  SQLite keeps both for every process that writes a row, also
        # one that predates them.
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS pages_generated ON pages (filename) WHERE {_GENERATED}"
        )
        conn.execute(f"CREATE INDEX IF NOT EXISTS pages_unsure ON pages (filename) WHERE {_UNSURE}")
        # One row per page: the embeddings of its statements in one of two
        # layouts, int8 codes or float16 (serialize_statements), which its
        # ``format`` names.  The row counts only while its ``revision`` equals
        # the page row's and its ``format`` is one of _STATEMENT_FORMATS, so
        # a page row rewritten by a process that predates this table simply
        # outdates it.  The index covers sync's snapshot query, as above.
        conn.execute(
            "CREATE TABLE IF NOT EXISTS statements ("
            " filename TEXT PRIMARY KEY,"
            " revision INTEGER NOT NULL,"
            " format TEXT NOT NULL,"
            " embeddings BLOB NOT NULL)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS statements_sync ON statements (filename, revision, format)"
        )
        for statement in derived.SCHEMA:
            conn.execute(statement)
        conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.executemany(
            "INSERT OR IGNORE INTO meta (key, value) VALUES (?, ?)",
            [("model_code", self.model_code), ("revision", "0"), ("generation", uuid.uuid4().hex)],
        )
        conn.execute(
            "INSERT OR IGNORE INTO meta (key, value)"
            " SELECT 'derived', (SELECT value FROM meta WHERE key = 'generation') || ':'"
            " || (SELECT value FROM meta WHERE key = 'revision')"
            " WHERE NOT EXISTS (SELECT 1 FROM pages) AND NOT EXISTS (SELECT 1 FROM chunks)"
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
            (SCHEMA_VERSION,),
        )
        conn.commit()

    def embedding_input(self, raw: str) -> str:
        """The text that gets embedded for a page, capped at 8192 bytes.

        :func:`embedding_text` (title, summary and Markdown body — no
        volatile frontmatter), truncated to :data:`MAX_PAGE_BYTES` of UTF-8.
        :meth:`sync` embeds a page for which this is blank as its name.

        Args:
            raw: Complete page text including frontmatter.
        """
        return _capped(embedding_text(raw))

    def sync(
        self,
        verify: bool = False,
        cancel: threading.Event | None = None,
        names: Collection[str] | None = None,
        backfill_seconds: float | None = None,
    ) -> SyncReport:
        """Bring the index in line with the pages on disk.

        The directory is gone through in blocks of
        :data:`SYNC_BLOCK_PAGES` pages, each compared with its rows and
        written before the next is listed, so a sync holds a block of a
        memory and never all of it.  Last, the derived data of the rows
        this sync did not write is brought in step where a process that
        predates it wrote them (:meth:`_repair`).

        A page is skipped when its row was embedded under the current
        :data:`EMBEDDING_INPUT_FORMAT`, its statement vectors (on an index
        with statements) were written with that row under the current
        :data:`~kiss.core.memoryfield.statements.STATEMENT_FORMAT`, and
        either its stored stat key (size,
        mtime, ctime and inode, see :func:`stat_key`) equals the file's
        current one — no read at all — or its stored sha256 matches the
        file's content.  A stat key is stored only once the file's
        timestamps are :data:`RACY_WINDOW_NS` older than the scan that
        recorded them (git's "racy clean" rule), so a same-size rewrite
        within one timestamp tick of a scan is still caught by hashing.
        New or modified pages and rows embedded under an older input mapping
        — even ones written by a still-running old process after this code
        has synced — are re-embedded, as are rows that :meth:`_repair`
        derived without their keywords, in batches of at most
        :data:`EMBED_BATCH_INPUTS` inputs / :data:`EMBED_BATCH_BYTES` bytes
        (one request each when the embedder has an ``embed_many`` method).
        A row of the format before the current one is kept when its page is
        unchanged and not blank: that mapping gave it the vector the current
        one would (see :data:`_SAME_NON_BLANK_FORMAT`), so only its format
        is brought up to date.
        A page's statements are embedded in the request of the page and
        stored in the transaction of its row.  A page whose row is current
        and only lacks statement vectors (every page of an index that
        predates them, or a row written since by a process that does) is
        embedded again too, after the new and modified pages and, with
        *backfill_seconds*, only for that long: :meth:`search` ranks by
        page embeddings where statement vectors are missing, so this
        backfill can be spread over several syncs.
        Rows for pages that no longer exist are removed.  Embeddings are
        computed with no database transaction open, and each batch's rows
        are then written in one short transaction, so an interrupted build
        keeps the batches it finished.  A page that changes while it is being
        embedded is left for the next sync rather than stored with a stale
        vector.  That check and the write of the batch's rows are made under
        the memory's lock, and so is the removal of the rows of missing
        pages, after the directory is listed again (a page that is back
        keeps its row): a :meth:`MemoryDir.write` or :meth:`MemoryDir.delete`
        of the page waits for the transaction, so the sync that follows it
        finds the row and brings it in line.

        Every write is an optimistic compare-and-swap against the snapshot
        of the index this sync started from.  Each row carries a
        ``revision`` drawn from a counter in the ``meta`` table that only
        ever increases, so no two writes to the index ever share one; a row
        is inserted only if still absent, and updated or deleted only while
        its ``revision`` still equals the snapshot's.  A row that another
        sync inserted, updated, deleted or deleted-and-re-inserted after the
        snapshot — even with byte-identical content — therefore never
        matches, so a sync never overwrites or removes a row written by a
        concurrent sync.  Writes skipped this way are counted in no
        category.  (Recording a stat key for an unchanged row, or the
        current format for a kept one, is not a content write: it applies
        only while the row still holds the digest and the format it was
        verified against.)  Two things neither the CAS nor the lock can
        see: a page changed or deleted after its post-embed check by
        something that takes no lock (an editor), whose row stays as
        checked until the next sync, and a
        still-running process on the pre-``revision`` code, whose rows land
        with the column default ``0`` and are matched (or blindly replaced
        by that process) until every writer runs this version.  Both are
        healed by the next sync because the ``sha256`` check is unaffected.
        The snapshot also records the index's ``generation``: a batch that
        finds another one (the index was cleared and rebuilt by
        :meth:`clear` + ``sync`` meanwhile, or the file deleted by hand,
        which restarts the ``revision`` counter, so the snapshot's tokens
        could match the new rows by coincidence) is skipped whole and
        left to the next sync.

        A guest's memory is in a store that is sealed while nobody uses
        it, and a sync can go on after the task that started it.  So
        each of its steps in the store (the snapshot, the listing of
        the pages, the read of a page, a write) holds the store open
        for itself (:func:`kiss.core.guest.store_open`), and none is
        made in a store that is closed.  An embedding request holds
        nothing; the client of a provider's model, which looks the
        guest's key up in the store, is made with the store held
        (:class:`ModelEmbedder`).

        Args:
            verify: Hash every page even when its stat key matches (used by
                ``memory_refresh`` to catch edits that preserved size and
                timestamps).
            cancel: Once set, no further embedding batch starts and no
                further block of the directory is listed; the batch in
                flight is still written, as with an interrupted build.  A
                pass over the whole memory that is ended this way removes
                no row and does not count as one (:meth:`full_pass_due`).
            names: Sync only these pages: every other page and row is
                left as it is and the directory is not listed
                (``memory_write`` indexes the page it wrote; a search
                of a large memory passes none between two passes over
                all of it, see :meth:`full_pass_due`).  The repair of
                an index that an earlier release made or wrote rows to
                (:meth:`_repair`) is not limited to them: it reads
                every row of such an index, and is one read when
                nothing is to repair.
            backfill_seconds: Once the sync has run this long, no further
                batch of pages that only lack statement vectors starts;
                they are left to a later sync and counted in no category.
                ``None`` embeds them all.

        Returns:
            A :class:`SyncReport` with per-category counts of the writes
            that were actually applied.

        Raises:
            TimeoutError: If another process holds the memory's lock past
                :data:`~kiss.core.memoryfield.pages.MUTATION_LOCK_TIMEOUT`
                when rows are to be written or removed; the batches written
                before are kept.
            OSError: If the memory is a guest's whose store is closed (a
                ``FileNotFoundError``), also when it was closed while
                this sync was embedding, or cannot be held: nothing
                more is read or written there (:meth:`_database`).
        """
        started = time.monotonic()
        with self._database() as conn:
            generation, recorded = conn.execute(
                "SELECT (SELECT value FROM meta WHERE key = 'generation'),"
                " (SELECT value FROM meta WHERE key = 'full_pass')"
            ).fetchone()
            found = bytearray()
            if names is None:  # only a pass over the whole memory marks the rows it finds
                top = conn.execute("SELECT max(rowid) FROM pages").fetchone()[0]
                found = bytearray((top or 0) + 1)
        run = _SyncRun(
            generation=generation,
            verify=verify,
            cancel=cancel,
            backfill_until=None if backfill_seconds is None else started + backfill_seconds,
            found=found,
            report=SyncReport(added=0, updated=0, removed=0, unchanged=0),
        )
        if names is not None:
            scan_ns = time.time_ns()
            with guest.store_open(self.memory.store):
                stats = {name: self.memory.page_stat(name) for name in names}
            pages = {name: st for name, st in stats.items() if st is not None}
            stale = self._sync_block(run, pages, [f"{name}.md" for name in names], scan_ns)
        else:
            stale = []  # stays empty when the pass is cancelled before its listing has ended
            with closing(self.memory.iter_page_stats()) as entries:
                while not run.cancelled():
                    scan_ns = time.time_ns()
                    listing = time.monotonic()
                    with guest.store_open(self.memory.store):
                        pages = dict(itertools.islice(entries, SYNC_BLOCK_PAGES))
                    run.seconds += time.monotonic() - listing
                    if not pages:
                        if not run.cancelled():
                            stale = self._unseen(run)
                        break
                    self._sync_block(run, pages, [f"{name}.md" for name in pages], scan_ns)
        self._remove(run, stale)
        if names is None and not verify and not run.cancelled():
            self._record_full_pass(run.seconds, recorded, run.generation)
        self._repair(cancel)
        return run.report

    def _sync_block(
        self, run: _SyncRun, pages: dict[str, os.stat_result], filenames: list[str], scan_ns: int
    ) -> list[tuple[str, int]]:
        """Bring the rows of some pages in line with their files, for :meth:`sync`.

        Args:
            run: The sync this is part of: it gets the counts and the
                rows whose page was found.
            pages: The pages to look at, with the ``lstat`` result of each.
            filenames: The rows to look at: those of *pages* and, when
                only named pages are synced, those of named pages that
                are gone.
            scan_ns: A time before *pages* was listed (see :func:`stat_key`).

        Returns:
            ``(filename, revision)`` of the rows read whose page is not there.
        """
        reading = time.monotonic()
        listed = json.dumps(filenames)
        stored: dict[str, tuple[bytes, str, int, str]] = {}
        slots: dict[str, int] = {}
        with self._database() as conn:
            conn.execute("BEGIN")  # one snapshot for the two reads
            # INDEXED BY: left to itself SQLite looks each name up in the
            # primary key and then reads the row, past its embedding.
            for slot, filename, digest, input_format, revision, key in conn.execute(
                "SELECT rowid, filename, sha256, input_format, revision, stat_key"
                f" FROM pages INDEXED BY pages_sync WHERE filename {_IN}",
                (listed,),
            ):
                stored[filename] = (bytes(digest), input_format, revision, key)
                slots[filename] = slot
            # filename -> (the revision its statement vectors carry, their format)
            statements: dict[str, tuple[int, str]] = {}
            if self.statements:
                statements = {
                    row[0]: (row[1], row[2])
                    for row in conn.execute(
                        "SELECT filename, revision, format"
                        f" FROM statements INDEXED BY statements_sync WHERE filename {_IN}",
                        (listed,),
                    )
                }
        run.seconds += time.monotonic() - reading
        verify = run.verify
        unchanged = 0
        on_disk = {f"{name}.md" for name in pages}
        restats: list[tuple[str, str, bytes, str]] = []
        pending: list[_Pending] = []  # new and modified pages
        backfill: list[_Pending] = []  # pages whose current row only lacks statement vectors
        for name in sorted(pages):
            filename = f"{name}.md"
            snapshot = stored.get(filename)
            # The row, if it was embedded under the current input mapping.
            current = (
                snapshot if snapshot is not None and snapshot[1] == EMBEDDING_INPUT_FORMAT else None
            )
            vectors_revision, vectors_format = statements.get(filename, (None, ""))
            has_statements = not self.statements or (
                current is not None
                and vectors_revision == current[2]
                and vectors_format in _STATEMENT_FORMATS
            )
            if (
                current is not None
                and has_statements
                and not verify
                and current[3]
                and current[3] == stat_key(pages[name], scan_ns, current[0])
            ):
                unchanged += 1
                continue
            with guest.store_open(self.memory.store):  # a closed store is not read: it raises
                try:
                    path = self.memory.page_path(name)  # refuses a page swapped for a symlink
                    data = read_page_bytes(path)
                except FileNotFoundError:
                    # Deleted by another process since the scan: its row (if
                    # any) is stale and is removed below.
                    on_disk.discard(filename)
                    continue
            digest = hashlib.sha256(data).digest()
            key = stat_key(pages[name], scan_ns, digest)
            queue = pending
            if current is not None and current[0] == digest:
                if has_statements:
                    unchanged += 1
                    if key != current[3]:
                        restats.append((key, filename, digest, EMBEDDING_INPUT_FORMAT))
                    continue
                queue = backfill
            page = _page_text(name, data.decode("utf-8", errors="replace"))
            text = page.text
            if (
                snapshot is not None
                and snapshot[1] == _SAME_NON_BLANK_FORMAT
                and snapshot[0] == digest
                and text.strip()
            ):
                # The row holds the vector the current mapping gives this
                # page: it is kept, its format is brought up to date, and an
                # index with statements leaves the page's to the backfill.
                restats.append((key, filename, digest, _SAME_NON_BLANK_FORMAT))
                if not self.statements:
                    unchanged += 1
                    continue
                queue = backfill
            # An embeddings API rejects an empty input and, with it, the whole
            # batch: one empty page file would fail every sync.  A page with
            # nothing to embed is embedded as its name, which is its title.
            inputs = [text if text.strip() else name]
            if self.statements:
                inputs += page.statements
            queue.append((filename, digest, page, key, inputs))

        for filename in on_disk & slots.keys():
            if slots[filename] < len(run.found):
                run.found[slots[filename]] = 1
        run.report = replace(run.report, unchanged=run.report.unchanged + unchanged)
        if restats:
            run.report = self._write(stored, [], restats, [], run.report, run.generation)
        batches = [(batch, False) for batch in _batches(pending)]
        batches += [(batch, True) for batch in _batches(backfill)]
        for batch, is_backfill in batches:
            if run.cancelled():
                break
            if (
                is_backfill
                and run.backfill_until is not None
                and time.monotonic() >= run.backfill_until
            ):
                break
            vectors = iter(_embed_all(self.embed, [text for item in batch for text in item[4]]))
            rows = []
            with self.memory._mutation_lock():  # no write or delete between check and rows
                for filename, digest, page, key, inputs in batch:
                    vector, *statement_vectors = itertools.islice(vectors, len(inputs))
                    if not len(vector) or any(len(v) != len(vector) for v in statement_vectors):
                        logger.warning(
                            "The embedder returned an empty vector, or vectors of different"
                            " lengths, for %s; the page is left to the next sync",
                            filename,
                        )
                        continue
                    path = self.memory.root / filename  # validated by page_path above
                    try:
                        data = read_page_bytes(path)
                        changed = hashlib.sha256(data).digest() != digest
                        mtime = path.stat().st_mtime
                    except FileNotFoundError:
                        changed, mtime = True, 0.0  # deleted mid-embed; skipped below
                    if changed:
                        logger.info(
                            "%s changed while being embedded; it will be indexed on the next sync",
                            filename,
                        )
                        continue
                    rows.append(
                        (
                            filename,
                            page.frontmatter,
                            mtime,
                            digest,
                            serialize_float32(normalize(vector)),
                            EMBEDDING_INPUT_FORMAT,
                            key,
                            serialize_statements(statement_vectors) if self.statements else None,
                            page.keywords,
                        )
                    )
                run.report = self._write(stored, rows, [], [], run.report, run.generation)
        return [(filename, stored[filename][2]) for filename in sorted(stored.keys() - on_disk)]

    def _unseen(self, run: _SyncRun) -> list[tuple[str, int]]:
        """The rows that were there when *run* began and whose page it did not find.

        Returns:
            ``(filename, revision)`` of each, in filename order.
        """
        started = time.monotonic()
        with self._database() as conn:
            unseen = [
                slot
                for (slot,) in conn.execute("SELECT rowid FROM pages")
                if slot < len(run.found) and not run.found[slot]
            ]
            rows: list[tuple[str, int]] = conn.execute(
                f"SELECT filename, revision FROM pages WHERE rowid {_IN} ORDER BY filename",
                (json.dumps(unseen),),
            ).fetchall()
        run.seconds += time.monotonic() - started
        return rows

    def _remove(self, run: _SyncRun, stale: list[tuple[str, int]]) -> None:
        """Remove the rows of *stale* whose page is still missing, a batch per transaction.

        Args:
            run: The sync this is part of; gets the count.
            stale: ``(filename, revision)`` of rows whose page was not found.
        """
        for batch in itertools.batched(stale, _ROWS_PER_TRANSACTION):
            with self.memory._mutation_lock():
                # A page that is back since the scan keeps its row: the row's
                # revision does not tell (a sync that found the page again,
                # unchanged, wrote nothing).
                gone = {
                    filename: (b"", "", revision, "")
                    for filename, revision in batch
                    if self.memory.page_stat(filename[:-3]) is None
                }
                if gone:
                    run.report = self._write(gone, [], [], list(gone), run.report, run.generation)

    def _record_full_pass(self, seconds: float, recorded: str | None, generation: str) -> None:
        """Note in the index what a pass over the whole memory cost, for :meth:`full_pass_due`.

        Args:
            seconds: Time the pass spent listing the directory and
                reading the rows, the cost of a pass that finds nothing
                changed.
            recorded: The note in the index when the pass began, if any.
            generation: The ``generation`` of the index when the pass
                began: an index emptied since (:meth:`clear`) holds
                nothing of the pass and gets no note of it.
        """
        if seconds <= FULL_PASS_FREE_SECONDS and recorded is None:
            return  # the usual case of a small memory: nothing to write
        with self._database() as conn, conn:
            if seconds <= FULL_PASS_FREE_SECONDS:
                conn.execute("DELETE FROM meta WHERE key = 'full_pass'")
            else:
                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) SELECT 'full_pass', ?"
                    " WHERE (SELECT value FROM meta WHERE key = 'generation') = ?",
                    (f"{time.time()}:{seconds}", generation),
                )

    def full_pass_due(self) -> bool:
        """Whether it is time for a :meth:`sync` of the whole memory.

        Such a sync lists the directory, which finds the pages changed by
        something other than the memory tools (an editor, a file sync)
        and takes seconds once a memory holds a million pages.  It is
        always due in a memory small enough for the listing to take at
        most :data:`FULL_PASS_FREE_SECONDS`; in a larger one, once
        :data:`FULL_PASS_INTERVAL` times the duration of the last listing
        has passed since it.  ``sync(names=...)`` of the pages a caller
        wrote costs the same at any size and is never skipped.

        So a page written by something that does not tell the index (an
        editor, a file sync between machines, a program that holds no
        index) is found by the next full pass: where the listing takes
        *t* seconds, at most ``FULL_PASS_INTERVAL * t`` after it was
        written.  A page changed or deleted that way is not returned in
        its old state meanwhile: the memory tools check the pages a
        search returns against their files (:meth:`stale`).
        """
        with self._database() as conn:
            recorded = conn.execute("SELECT value FROM meta WHERE key = 'full_pass'").fetchone()
        if recorded is None:
            return True
        finished, seconds = map(float, recorded[0].split(":"))
        return not 0 <= time.time() - finished < FULL_PASS_INTERVAL * seconds

    def try_sync(self, names: Collection[str]) -> None:
        """Index the pages *names*, which the caller has written or deleted, if that works now.

        For a program that changes pages without the memory tools (a
        maintenance job): between two passes over a large memory
        (:meth:`full_pass_due`) a search finds a page by the text of its
        row, so a page such a program wrote is not found, or is found by
        the text it replaced, until its row is written.  A sync that fails
        (the embedding model is down) is logged and left to the next
        pass: the pages are on disk already, and the caller's work stands.

        Args:
            names: Names of the pages (without ``.md``).
        """
        try:
            self.sync(names=names)
        except Exception as error:
            logger.warning("Memory pages %s were not indexed: %r", ", ".join(names), error)

    def _write(
        self,
        stored: dict[str, tuple[bytes, str, int, str]],
        rows: list[_Row],
        restats: list[tuple[str, str, bytes, str]],
        stale: list[str],
        report: SyncReport,
        generation: str,
    ) -> SyncReport:
        """Apply one batch of :meth:`sync` writes in a single transaction.

        A page's statement vectors are stored under the ``revision`` its
        row gets here, and only when that row was written: whoever writes
        the row later, with or without statements, outdates them.  The
        data derived from the row (its code, its keyword row, its term
        counts; see :mod:`kiss.core.memoryfield.derived`) is replaced in
        the same transaction, and dropped with a row that is deleted.
        The index notes in ``meta`` (key ``derived``) the generation and
        revision counter up to which every write kept the derived data
        in step; the note moves on only from a state that was in step,
        so that a write by a process that predates the derived tables
        leaves it behind for :meth:`_repair` to find.

        Args:
            stored: The snapshot the sync started from (the CAS tokens).
            rows: Embedded rows to insert or update: the columns of a
                ``pages`` row, then the ``format`` and ``embeddings`` of
                the page's ``statements`` row (``None`` on an index
                without statements) and its keywords (:func:`_keywords`).
            restats: ``(stat_key, filename, sha256, input_format)`` for rows
                whose vector stands: one that still holds that digest and
                format gets the stat key and the current format.
            stale: Filenames whose rows should be deleted.
            report: Counts so far.
            generation: The ``generation`` of the index file *stored* was
                read from; nothing is written to a file with another one.

        Returns:
            *report* plus the writes that this transaction applied.
        """
        from kiss.core.memoryfield import derived

        added, updated, removed = report.added, report.updated, report.removed
        skipped_message = "%s row changed or was removed after this sync started; skipping it"
        written: list[Derived] = []
        dropped: list[int] = []  # slots of the rows deleted
        with self._database() as conn, conn:
            # Take the write lock up front so reading and advancing the
            # revision counter is atomic with the row writes it numbers.
            conn.execute("BEGIN IMMEDIATE")
            current = conn.execute("SELECT value FROM meta WHERE key = 'generation'").fetchone()[0]
            if current != generation:
                logger.info("index rebuilt after this sync started; skipping this batch")
                return report
            conn.executemany(
                f"UPDATE pages SET stat_key = ?, input_format = '{EMBEDDING_INPUT_FORMAT}'"
                " WHERE filename = ? AND sha256 = ? AND input_format = ?",
                restats,
            )
            if not rows and not stale:
                return report
            before = self._marks(conn)
            revision = before[1]
            for row in rows:
                filename, *columns, statements, keywords = row
                snapshot = stored.get(filename)
                revision += 1
                # fetchall(): a statement with RETURNING is done only once read.
                if snapshot is None:
                    applied = conn.execute(
                        "INSERT OR IGNORE INTO pages"
                        " (filename, frontmatter, last_modified, sha256, embedding, input_format,"
                        " stat_key, revision) VALUES (?, ?, ?, ?, ?, ?, ?, ?) RETURNING rowid",
                        (filename, *columns, revision),
                    ).fetchall()
                    added += len(applied)
                else:
                    applied = conn.execute(
                        "UPDATE pages SET frontmatter = ?, last_modified = ?, sha256 = ?,"
                        " embedding = ?, input_format = ?, stat_key = ?, revision = ?"
                        " WHERE filename = ? AND revision = ? RETURNING rowid",
                        (*columns, revision, filename, snapshot[2]),
                    ).fetchall()
                    updated += len(applied)
                if not applied:
                    logger.info(skipped_message, filename)
                    continue
                written.append(derived.Derived(applied[0][0], revision, row[4], keywords))
                if statements is not None:
                    conn.execute(
                        "INSERT OR REPLACE INTO statements (filename, revision, format, embeddings)"
                        " VALUES (?, ?, ?, ?)",
                        (filename, revision, *statements),
                    )
            for filename in stale:
                revision += 1  # a delete changes what a process holds of the index too
                applied = conn.execute(
                    "DELETE FROM pages WHERE filename = ? AND revision = ? RETURNING rowid",
                    (filename, stored[filename][2]),
                ).fetchall()
                removed += len(applied)
                dropped += [slot for (slot,) in applied]
                if applied:
                    # By name, not "every row without a page": that reads the
                    # whole table (seconds, once it holds a million rows).
                    conn.execute("DELETE FROM statements WHERE filename = ?", (filename,))
                else:
                    logger.info(skipped_message, filename)
            derived.write(conn, revision, dropped, written)
            self._set_marks(conn, before, revision)
        return SyncReport(added=added, updated=updated, removed=removed, unchanged=report.unchanged)

    @staticmethod
    def _marks(conn: sqlite3.Connection) -> tuple[str, int, str | None]:
        """The index's ``generation``, its revision counter and its note on the derived data."""
        generation, revision, mark = conn.execute(
            "SELECT (SELECT value FROM meta WHERE key = 'generation'),"
            " (SELECT value FROM meta WHERE key = 'revision'),"
            " (SELECT value FROM meta WHERE key = 'derived')"
        ).fetchone()
        return generation, int(revision), mark

    @staticmethod
    def _set_marks(
        conn: sqlite3.Connection, before: tuple[str, int, str | None], revision: int
    ) -> None:
        """Advance the revision counter to *revision*, and the note on the derived data with it.

        The note moves only when it stood at the state *before* the
        transaction: the derived data was in step then, and the
        transaction has kept it so.
        """
        conn.execute("UPDATE meta SET value = ? WHERE key = 'revision'", (str(revision),))
        if before[2] == f"{before[0]}:{before[1]}":
            conn.execute(
                "UPDATE meta SET value = ? WHERE key = 'derived'", (f"{before[0]}:{revision}",)
            )

    def _repair(self, cancel: threading.Event | None = None) -> None:
        """Bring the derived data of every page row in step with the row.

        It costs one read while the note in ``meta`` says that every
        write so far kept the derived data in step (:meth:`_write`).
        The note is missing in an index made before the derived tables
        existed, and falls behind when a process that predates them
        writes a row.  Then every slot whose code does not carry the
        ``revision`` of its page row is derived again, a batch per
        transaction: the code from the row's vector, the keywords from
        the page file while that still holds the text the row was made
        from, and the derived data of a slot without a row is
        dropped, as are the statement vectors of pages whose row a
        process that predates their table removed.  Nothing is embedded.
        A row whose page text is not at hand (the file is gone, cannot
        be read or holds another text) is derived without keywords and
        found by its vector only.  Its ``input_format`` is set to
        :data:`_WITHOUT_KEYWORDS_FORMAT`, so that the :meth:`sync` that
        next finds its page embeds the page and writes the row again,
        keywords included, also when the file then holds the very text
        the row was made from.
        The note is brought up to date when no other process wrote to the
        index meanwhile; if one did, the next call looks again.

        Args:
            cancel: Once set, no further batch starts.
        """
        import numpy as np

        from kiss.core.memoryfield import derived

        with self._database() as conn:
            conn.execute("BEGIN")  # one view of the index for the note, the codes and the rows
            generation, revision, mark = self._marks(conn)
            if mark == f"{generation}:{revision}":
                return
            tables = self._code_tables(conn)
            top = conn.execute("SELECT max(rowid) FROM pages").fetchone()[0] or 0
            size = max([top + 1, *(len(table.revisions) for table in tables.values())])
            coded = np.zeros(size, dtype=np.int64)  # by slot: the revision its code carries
            for table in tables.values():
                held = coded[: len(table.revisions)]
                np.maximum(held, table.revisions, out=held)
            current = np.zeros(size, dtype=np.int64)  # by slot: the revision of its page row
            for slot, row_revision in conn.execute("SELECT rowid, revision FROM pages"):
                current[slot] = row_revision
        undisturbed = True
        behind = np.flatnonzero(coded != current).tolist()
        for batch in itertools.batched(behind, _ROWS_PER_TRANSACTION):
            if cancel is not None and cancel.is_set():
                return
            with self._database() as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                now = self._marks(conn)
                if now[0] != generation:
                    return  # cleared meanwhile: the index starts over
                undisturbed = undisturbed and now[1] == revision
                rows = conn.execute(
                    "SELECT rowid, filename, revision, sha256, embedding FROM pages"
                    f" WHERE rowid {_IN}",
                    (json.dumps(batch),),
                ).fetchall()
                written = [
                    derived.Derived(
                        slot, row_revision, blob, self._stored_keywords(filename, bytes(digest))
                    )
                    for slot, filename, row_revision, digest, blob in rows
                ]
                revision = now[1] + 1  # the chunks written get it: other processes reload them
                derived.write(conn, revision, batch, written)
                conn.executemany(
                    f"UPDATE pages SET input_format = '{_WITHOUT_KEYWORDS_FORMAT}' WHERE rowid = ?",
                    [(item.slot,) for item in written if item.keywords is None],
                )
                conn.execute("UPDATE meta SET value = ? WHERE key = 'revision'", (str(revision),))
        with self._database() as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "DELETE FROM statements WHERE filename NOT IN (SELECT filename FROM pages)"
            )
            if undisturbed and self._marks(conn)[:2] == (generation, revision):
                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('derived', ?)",
                    (f"{generation}:{revision}",),
                )

    def _stored_keywords(self, filename: str, digest: bytes) -> tuple[str, str, bytes] | None:
        """The keywords of the page of a row, while its file holds the text the row was made from.

        Args:
            filename: The row's ``filename``.
            digest: The row's ``sha256``.

        Returns:
            The page's keywords (:class:`_PageText`), or ``None`` when the
            text is not at hand: the file is gone, cannot be read (a
            directory in its place, no permission), is no page any more
            or holds another text.
        """
        try:
            data = read_page_bytes(self.memory.page_path(filename[:-3]))
        except (OSError, ValueError):
            return None
        if hashlib.sha256(data).digest() != digest:
            return None
        return _page_text(filename[:-3], data.decode("utf-8", errors="replace")).keywords

    def _code_tables(self, conn: sqlite3.Connection) -> dict[int, "CodeTable"]:
        """The 1-bit codes of the index by vector dimension, as *conn* sees the index.

        The codes are the one part of the index a process holds in
        memory.  They are read once, and after that only the chunks
        written since the last call (see
        :func:`kiss.core.memoryfield.derived.load`); an index with
        another ``generation`` (cleared, or deleted and rebuilt) is read
        afresh.
        """
        generation, revision, _mark = self._marks(conn)
        return locked_call(self._codes_lock, self._load_codes, conn, generation, revision)

    def _load_codes(
        self, conn: sqlite3.Connection, generation: str, revision: int
    ) -> dict[int, "CodeTable"]:
        """Bring the code tables held up to *revision*; the caller holds ``_codes_lock``."""
        from kiss.core.memoryfield import derived

        held = self._codes
        if held is None or held[0] != generation:
            held = (generation, -1, {})
        if held[1] < revision:  # never back: a thread with an older view takes what is held
            derived.load(conn, held[2], held[1])
            held = (generation, revision, held[2])
            self._codes = held
        return dict(held[2])  # a copy: another thread may add a dimension to the one held

    def _among(self, conn: sqlite3.Connection, generated: bool, slots: int) -> "np.ndarray":
        """Which of the first *slots* slots hold a page that a search for one kind of page may find.

        A page is of the kind that
        :func:`~kiss.core.memoryfield.pages.is_generated` says of its
        row's frontmatter.  The slots of the generated pages are read
        once per state of the index, from its two partial indexes: the
        rows SQL says that of (``pages_generated``), with Python's word
        in place of SQL's for the few rows SQL is not sure of
        (``pages_unsure``, see :data:`_UNSURE`).  They are held with
        the ``generation`` and the revision counter they were read at,
        which the transaction that inserts a page row, writes its
        frontmatter anew or deletes it advances (:meth:`_write`).

        Args:
            conn: A connection to the index, with one view of it.
            generated: ``True`` for the generated pages, ``False`` for the others.
            slots: Length of the array wanted.

        Returns:
            Boolean array by slot: ``True`` for the slots of the pages wanted.
        """
        import numpy as np

        generation, revision, _mark = self._marks(conn)
        held = self._generated
        if held is None or held[:2] != (generation, revision):
            found = {
                slot for (slot,) in conn.execute(f"SELECT rowid FROM pages WHERE {_GENERATED}")
            }
            unsure = conn.execute(f"SELECT rowid, frontmatter FROM pages WHERE {_UNSURE}")
            for slot, text in unsure:  # Python's word for these rows, in place of SQL's
                found.discard(slot)
                if is_generated(json.loads(text)):
                    found.add(slot)
            held = (generation, revision, np.fromiter(found, np.int64, len(found)))
            self._generated = held
        among = np.zeros(slots, dtype=bool)
        among[held[2][held[2] < slots]] = True
        return among if generated else ~among

    def frontmatters(self) -> dict[str, dict[str, Any]]:
        """Return the frontmatter of every indexed page, by page name, as of the last sync.

        Read from the index rather than from the pages, so a caller that
        has just synced need not open every page file a second time.
        """
        with self._database() as conn:
            rows = conn.execute("SELECT filename, frontmatter FROM pages").fetchall()
        # Page-name order: "foo" comes before "foo-bar", though "foo-bar.md"
        # sorts before "foo.md".
        return {
            name: json.loads(frontmatter)
            for name, frontmatter in sorted((filename[:-3], text) for filename, text in rows)
        }

    def search(
        self,
        query: str,
        k: int = 5,
        min_score: float = 0.0,
        by_page: bool = False,
        generated: bool | None = None,
    ) -> list[SearchHit]:
        """Return the *k* pages that answer *query* best.

        The 1-bit codes held in memory give the
        :data:`~kiss.core.memoryfield.codes.SHORTLIST` pages (at least
        *k*) whose page embeddings are likely nearest to the query, all
        pages while the index holds no more than that; their rows are
        read and scored exactly.  On an index with statements the
        :data:`SHORTLIST_PAGES` nearest of them (at least *k*; equal
        float32 scores in name order) and the :data:`SHORTLIST_PAGES`
        pages with the best BM25 score for the query's words are the
        candidates, and :func:`_fused` ranks them: by the cosine of the
        page mixed with that of its best statement (the page's own again
        for a page with no statement), and by the BM25 scores of the page
        and of its best statement.  The page embedding tells what the
        page is about, the statement finds the fact asked for, and the
        words find the names, numbers and identifiers that an embedding
        blurs.  A best statement scores higher than its whole page does,
        so a page scored by its page embedding among pages scored with a
        statement is buried: while any candidate has no statement vectors
        in step with its row (the backfill of :meth:`sync` has not
        reached it), the pages are ranked by page embedding alone, as on
        an index without statements.

        Rows whose stored dimension differs from the query's (written by a
        different embedder into a shared index file) are skipped with a
        warning.

        A search of one kind of page (*generated*) takes its candidates
        from the pages of that kind alone, on both sides: as many pages
        of the other kind as there may be, they take no place among the
        nearest pages nor among the best by BM25.  The words still count
        as they do in the whole index (which words are rare, how long a
        page is on average).

        Args:
            query: Natural-language query.
            k: Maximum number of hits.
            min_score: Drop hits whose score is not above this
                value. The default drops orthogonal pages (no overlap at all);
                pass ``-1.0`` to always return *k* hits when the index has them.
            by_page: Rank by page embedding alone, whatever statement
                vectors are stored: the scores then compare with those of
                an index that fell back to it.
            generated: ``True`` searches only the generated pages
                (:func:`kiss.core.memoryfield.pages.is_generated`),
                ``False`` only the others, ``None`` every page.

        Returns:
            Hits sorted by descending score (ties in page-name order).
        """
        import numpy as np

        from kiss.core.memoryfield import codes

        if k <= 0:
            return []
        query_vector = self.embed_query(query)
        self._repair()
        query32 = np.asarray(query_vector, dtype=np.float32)
        with self._database() as conn:
            conn.execute("BEGIN")  # one view of the index for every read of this search
            tables = self._code_tables(conn)
            for dims, other in tables.items():
                rows = 0 if dims == len(query_vector) else int(np.count_nonzero(other.revisions))
                if rows:
                    logger.warning(
                        "Skipping %d row(s): stored dimension %d != query dimension %d "
                        "(delete %s to rebuild the index)",
                        rows,
                        dims,
                        len(query_vector),
                        self.path,
                    )
            table = tables.get(len(query_vector))
            if table is None:
                return []
            among = None
            if generated is not None:
                among = self._among(conn, generated, len(table.revisions))
            nearest = self._candidates(
                conn, table, table.shortlist(query32, max(codes.SHORTLIST, k), among), query32
            )
            if self.statements and not by_page:
                hits = self._ranked(conn, table, nearest, query, query32, k, among)
                if hits is not None:
                    # Only the final score is cut: a page under min_score may
                    # hold a statement or words that lift it above.
                    return [hit for hit in hits if hit.score > min_score]
        return self._by_page(nearest, query_vector, k, min_score)

    def stale(self, hits: Iterable[SearchHit]) -> list[str]:
        """The pages of *hits* whose file no longer holds the text the hit was found in.

        A search reads the index and no page file, and between two passes
        over a large memory (:meth:`full_pass_due`) nothing else looks at
        the files either: a page that something other than the memory
        tools changed or deleted since its row was written is found as it
        was.  Hashing the few pages a search returns tells; a
        ``sync(names=...)`` of the names returned here and a second
        search give the current state.

        Args:
            hits: Hits of a :meth:`search` of this index.

        Returns:
            The names of the hits whose page is gone, is no page any more
            or has another SHA-256 than the hit's ``digest``, in the order
            of *hits*.

        Raises:
            OSError: If the memory is a guest's whose store is closed.
        """
        stale = []
        with guest.store_open(self.memory.store):
            for hit in hits:
                try:
                    data = read_page_bytes(self.memory.page_path(hit.name))
                except (OSError, ValueError):
                    # Gone, or no page any more: a directory, a pipe, a symlink.
                    stale.append(hit.name)
                    continue
                if hashlib.sha256(data).digest() != hit.digest:
                    stale.append(hit.name)
        return stale

    def _candidates(
        self,
        conn: sqlite3.Connection,
        table: "CodeTable",
        slots: Iterable[int],
        vector: "np.ndarray",
    ) -> list[_Candidate]:
        """Read the page rows of *slots* and score them against *vector*.

        A slot counts only while its code carries the ``revision`` of the
        row read, in the table of the vector's dimension: derived data
        that a process predating it left behind for a row it rewrote, or
        for a ``rowid`` used again, is never taken for the row's.

        Args:
            conn: A connection to the index.
            table: The codes of the vector's dimension.
            slots: The rows to read.
            vector: A unit embedding as float32.
        """
        import numpy as np

        revisions = table.revisions
        rows = [
            row
            for row in conn.execute(
                "SELECT rowid, filename, frontmatter, revision, sha256, embedding FROM pages"
                f" WHERE rowid {_IN}",
                (json.dumps([int(slot) for slot in slots]),),
            )
            if row[0] < len(revisions)
            and revisions[row[0]] == row[3]
            and len(row[5]) == 4 * len(vector)
        ]
        packed = np.frombuffer(b"".join(row[5] for row in rows), dtype=np.float32)
        vectors = packed.reshape(len(rows), len(vector))
        # einsum, not ``@``: OpenBLAS runs the product of some 300 vectors
        # on all its threads, which then spin for about 0.1 s each.
        cosines = np.einsum("ij,j->i", vectors, vector).tolist()
        return [
            _Candidate(
                slot, filename[:-3], frontmatter, revision, bytes(digest), vectors[i], cosines[i]
            )
            for i, (slot, filename, frontmatter, revision, digest, _blob) in enumerate(rows)
        ]

    @staticmethod
    def _by_page(
        candidates: list[_Candidate], query_vector: list[float], k: int, min_score: float
    ) -> list[SearchHit]:
        """The *k* best of *candidates* by page embedding, scored exactly.

        The float32 scores only select: each is within slack of its
        exact score.  The k best approximate rows all score at least
        kth_best - slack exactly, so every true top-k row does too and
        its approximation is at least kth_best - 2 * slack.  Every row
        above that floor (or within slack of *min_score*) is rescored
        exactly with :func:`math.sumprod`, so scores, ties and the
        *min_score* cut are those of an exact scan of the candidates (an
        orthogonal page scores 0.0).
        """
        slack = float32_dot_error(len(query_vector))
        floor = min_score - slack
        if len(candidates) > k:
            kth_best = sorted(candidate.cosine for candidate in candidates)[-k]
            floor = max(floor, kth_best - 2 * slack)
        scored = sorted(
            (
                (-math.sumprod(candidate.vector.tolist(), query_vector), candidate.name, candidate)
                for candidate in candidates
                if candidate.cosine >= floor
            ),
            key=operator.itemgetter(0, 1),
        )
        return [
            SearchHit(
                name=name,
                score=-negated,
                frontmatter=json.loads(candidate.frontmatter),
                by_page=True,
                digest=candidate.digest,
            )
            for negated, name, candidate in scored[:k]
            if -negated > min_score
        ]

    def _ranked(
        self,
        conn: sqlite3.Connection,
        table: "CodeTable",
        nearest: list[_Candidate],
        query: str,
        query32: "np.ndarray",
        k: int,
        among: "np.ndarray | None",
    ) -> list[SearchHit] | None:
        """Rank pages for a query by their vectors, their statements and their words.

        Args:
            conn: A connection to the index, with one view of it.
            table: The codes of the query's dimension.
            nearest: The pages nearest to the query by page embedding.
            query: The query text, for its words.
            query32: Its unit embedding as float32.
            k: Maximum number of hits.
            among: Boolean array by slot (:meth:`_among`): the pages the
                words may add, a slot past its end is none of them;
                ``None`` for every page.

        Returns:
            The *k* best hits (see :meth:`search`), or ``None`` when some
            candidate has no statement vectors in step with its row.
        """
        import numpy as np

        from kiss.core.memoryfield import derived, lexical

        size = max(k, SHORTLIST_PAGES)
        candidates = sorted(nearest, key=_by_cosine)[:size]
        held = {candidate.slot for candidate in candidates}
        words = lexical.query_words(query)
        page_bm25 = derived.page_scores(conn, words, sorted(held))
        # The best pages by BM25, equal scores in slot order (the sort is stable).
        matched = sorted(sorted(page_bm25), key=page_bm25.__getitem__, reverse=True)
        if among is not None:
            matched = [slot for slot in matched if slot < len(among) and among[slot]]
        candidates += self._candidates(
            conn, table, [slot for slot in matched[:size] if slot not in held], query32
        )
        if not candidates:
            return []
        best = self._best_statements(conn, candidates, query32)
        if best is None:
            return None
        statement_bm25 = derived.statement_scores(
            conn, words, [candidate.slot for candidate in candidates]
        )
        # No more exact than the int8 statement vectors: the float32 page
        # scores will do.
        pages = np.array([candidate.cosine for candidate in candidates])
        scores = _fused(
            pages,
            np.array([best[i][0] if i in best else pages[i] for i in range(len(candidates))]),
            np.array([page_bm25.get(candidate.slot, 0.0) for candidate in candidates]),
            np.array([statement_bm25.get(candidate.slot, 0.0) for candidate in candidates]),
        ).tolist()
        ranked = sorted(
            (-score, candidate.name, i)
            for i, (score, candidate) in enumerate(zip(scores, candidates, strict=True))
        )
        return [
            SearchHit(
                name=name,
                score=-negated,
                frontmatter=json.loads(candidates[i].frontmatter),
                statement=best[i][1][0] if i in best else None,
                digest=candidates[i].digest,
                statements=best[i][1] if i in best else (),
            )
            for negated, name, i in ranked[:k]
        ]

    def _best_statements(
        self, conn: sqlite3.Connection, candidates: list[_Candidate], query: "np.ndarray"
    ) -> dict[int, tuple[float, tuple[int, ...]]] | None:
        """Score the candidate pages by their best statement.

        Args:
            conn: A connection to the index, with the view of it that
                *candidates* was read in.
            candidates: The page rows to score.
            query: The unit query embedding as float32.

        Returns:
            ``{position in candidates: (cosine of the best statement,
            ordinals of the nearest statements)}`` (see
            :func:`_best_statement`), without the pages that have no
            statement; ``None`` when some candidate has no statement
            vectors that carry its row's ``revision`` (none stored yet, or
            the row was rewritten since) and a format this code reads, or
            has a BLOB that is not such vectors.
        """
        position = {f"{candidate.name}.md": i for i, candidate in enumerate(candidates)}
        found = conn.execute(
            "SELECT filename, revision, format, embeddings FROM statements"
            f" WHERE format IN (?, ?) AND filename {_IN}",
            (*_STATEMENT_FORMATS, json.dumps(list(position))),
        )
        best: dict[int, tuple[float, tuple[int, ...]]] = {}
        scored = 0
        # One row at a time: the vectors of one page (up to 100) are all the
        # memory this takes.  On one thread: with int8 codes a pool of
        # threads costs more than it saves, at 1 and at 64 statements a page.
        for filename, revision, layout, blob in found:
            i = position[filename]
            if revision != candidates[i].revision:
                continue
            if blob:  # else a page without statements
                nearest = _best_statement(layout, blob, query)
                if nearest is None:
                    continue
                best[i] = nearest
            scored += 1
        return best if scored == len(candidates) else None

    def _neighbours(
        self,
        conn: sqlite3.Connection,
        table: "CodeTable",
        slot: int,
        vector: "np.ndarray",
        threshold: float,
        keep: int,
    ) -> list[tuple[str, float]]:
        """The pages whose embeddings are at least *threshold* similar to that of page *slot*.

        Args:
            conn: A connection to the index.
            table: The codes of the page's dimension.
            slot: The page's row, which is left out.
            vector: Its unit embedding as float32.
            threshold: Minimum cosine similarity, checked exactly.
            keep: How many of the nearest pages by code are compared.

        Returns:
            ``(other name, exact score)`` pairs, in no order.
        """
        floor = threshold - float32_dot_error(len(vector))
        exact = vector.tolist()
        scored = [
            (candidate.name, math.sumprod(exact, candidate.vector.tolist()))
            for candidate in self._candidates(conn, table, table.shortlist(vector, keep), vector)
            if candidate.slot != slot and candidate.cosine >= floor
        ]
        return [pair for pair in scored if pair[1] >= threshold]

    def similar_pages(
        self, name: str, threshold: float = 0.9, k: int = 3
    ) -> list[tuple[str, float]]:
        """Return the pages whose embeddings are at least *threshold* similar to page *name*'s.

        The comparison :meth:`near_duplicates` makes for every pair, for
        one page: page embeddings, rescored exactly.

        Args:
            name: An indexed page (without ``.md``).
            threshold: Minimum cosine similarity.
            k: Maximum number of pages returned.

        Returns:
            ``(other name, score)`` by descending score (ties in name
            order); empty when *name* is not in the index.
        """
        import numpy as np

        from kiss.core.memoryfield import codes

        self._repair()
        with self._database() as conn:
            conn.execute("BEGIN")  # one view of the index for the page, the codes and the rows
            page = conn.execute(
                "SELECT rowid, embedding FROM pages WHERE filename = ?", (f"{name}.md",)
            ).fetchone()
            if page is None:
                return []
            vector = np.frombuffer(page[1], dtype=np.float32)
            table = self._code_tables(conn).get(len(vector))
            if table is None:
                return []
            similar = self._neighbours(
                conn, table, page[0], vector, threshold, max(codes.SHORTLIST, k + 1)
            )
        similar.sort(key=lambda pair: (-pair[1], pair[0]))
        return similar[:k]

    def near_duplicates(self, threshold: float = 0.9) -> list[tuple[str, str, float]]:
        """Return page pairs whose embeddings are at least *threshold* similar.

        An exact pairwise scan computed as blocks of a matrix product, so
        thousands of pages take well under a second. Pairs whose stored
        dimensions differ (rows written by different embedders into a
        shared index file) are skipped, matching :meth:`search`.

        Args:
            threshold: Minimum cosine similarity for a pair to be reported.

        Returns:
            ``(name_a, name_b, score)`` triples, names in lexical order within
            each pair, sorted by descending score.
        """
        self._repair()
        with self._database() as conn:
            conn.execute("BEGIN")  # one view of the index for every read
            recent = [
                slot
                for (slot,) in conn.execute(
                    "SELECT rowid FROM pages ORDER BY revision DESC LIMIT ?", (_PAIR_PAGES + 1,)
                )
            ]
            if len(recent) <= _PAIR_PAGES:
                pairs = self._all_pairs(conn, threshold)
            else:
                pairs = self._recent_pairs(conn, recent[:_PAIR_PAGES], threshold)
        pairs.sort(key=lambda pair: pair[2], reverse=True)
        return pairs

    @staticmethod
    def _all_pairs(conn: sqlite3.Connection, threshold: float) -> list[tuple[str, str, float]]:
        """Every pair of pages at least *threshold* similar: blocks of a matrix product."""
        import numpy as np

        by_dims: dict[int, list[tuple[str, bytes]]] = {}
        for filename, blob in conn.execute("SELECT filename, embedding FROM pages"):
            by_dims.setdefault(len(blob) // 4, []).append((filename[:-3], blob))
        pairs: list[tuple[str, str, float]] = []
        for dims, group in by_dims.items():
            group.sort()  # page-name order, the order of the names within a pair
            names = [name for name, _blob in group]
            packed = np.frombuffer(b"".join(blob for _name, blob in group), dtype=np.float32)
            vectors = packed.reshape(len(group), dims)
            floor = threshold - float32_dot_error(dims)
            for start in range(0, len(names), _PAIR_BLOCK_ROWS):
                # The one product here left to the BLAS library and its
                # threads: every pair of up to _PAIR_PAGES pages, in a batch
                # job (memory_refresh, a consolidation), not in a search, a
                # sync or a page write.
                block = vectors[start : start + _PAIR_BLOCK_ROWS] @ vectors.T
                for i, j in zip(*np.nonzero(block >= floor), strict=True):
                    if j <= start + i:
                        continue
                    # Exact rescoring, as in search().
                    score = math.sumprod(vectors[start + i].tolist(), vectors[j].tolist())
                    if score >= threshold:
                        pairs.append((names[start + i], names[j], score))
        return pairs

    def _recent_pairs(
        self, conn: sqlite3.Connection, slots: list[int], threshold: float
    ) -> list[tuple[str, str, float]]:
        """The pairs at least *threshold* similar that hold one of the pages of *slots*.

        Each of those pages is compared with its :data:`_PAIR_NEIGHBOURS`
        nearest pages by code, out of the whole index.
        """
        import numpy as np

        tables = self._code_tables(conn)
        pages = conn.execute(
            f"SELECT rowid, filename, embedding FROM pages WHERE rowid {_IN}", (json.dumps(slots),)
        ).fetchall()
        found: dict[tuple[str, str], float] = {}
        for slot, filename, blob in pages:
            vector = np.frombuffer(blob, dtype=np.float32)
            table = tables.get(len(vector))
            if table is None:
                continue
            for other, score in self._neighbours(
                conn, table, slot, vector, threshold, _PAIR_NEIGHBOURS
            ):
                first, second = sorted((filename[:-3], other))
                found[first, second] = score
        return [(first, second, score) for (first, second), score in found.items()]

    def count(self) -> int:
        """Number of pages currently in the index."""
        with self._database() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0])

    def clear(self) -> None:
        """Empty the index in place; the next :meth:`sync` rebuilds it from the pages.

        The file is never deleted: SQLite names a connection's rollback
        journal after the database path, so a transaction still open on
        a deleted file and those of the file rebuilt at that path would
        share one journal, and the first commit would remove the other's
        (``disk I/O error``).  Instead the rows are deleted under the
        write lock, after any transaction in flight, and the index gets
        a fresh ``generation`` so a sync that snapshotted the old rows
        writes nothing into the emptied index (see :meth:`_write`).  A
        concurrent clear (another thread, or a parallel ``evaluate.py``
        run) just empties the same file again.
        """
        from kiss.core.memoryfield import derived

        with self._database() as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM pages")
            conn.execute("DELETE FROM statements")
            derived.clear(conn)
            generation = uuid.uuid4().hex
            conn.execute("UPDATE meta SET value = ? WHERE key = 'generation'", (generation,))
            # The emptied index holds no page of the memory: a pass over it is due.
            conn.execute("DELETE FROM meta WHERE key = 'full_pass'")
            # Nothing is left to derive: the emptied index is in step.
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('derived', ?)",
                (f"{generation}:{self._marks(conn)[1]}",),
            )

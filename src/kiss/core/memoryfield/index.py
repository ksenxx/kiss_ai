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
paragraphs, table rows and code blocks) as one float16 BLOB, written in the
same transaction as the page row and valid only while it carries that row's
``revision``.

Search has two stages. An exhaustive cosine scan, one numpy float32
matrix-vector product over the page embeddings, shortlists the best pages;
the shortlist is then ranked by the mean similarity of each page and its
best statement, or, while statement vectors are missing for some of it, by
page embedding, rescored exactly with :func:`math.sumprod`. Each
:class:`VectorIndex` keeps the decoded page rows in memory until a write to
the index changes its change token (see :meth:`VectorIndex._rows`);
statement vectors are read per search, for the shortlist only. No SQLite
extension is needed (``sqlite-vec`` cannot be loaded by the macOS system
Python). The index is a cache: deleting the ``.sqlite3`` file loses nothing.
"""

import hashlib
import itertools
import json
import logging
import math
import operator
import os
import re
import sqlite3
import struct
import threading
import time
import uuid
from array import array
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kiss.core import guest, model_access, user_context
from kiss.core.locked import locked_call
from kiss.core.memoryfield.pages import (
    MAX_PAGE_BYTES,
    MemoryDir,
    page_summary,
    page_title,
    read_page_bytes,
    split_frontmatter,
)
from kiss.core.memoryfield.statements import STATEMENT_FORMAT, page_statements
from kiss.core.tool_interrupt import call_without_injection

if TYPE_CHECKING:
    import numpy as np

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
SCHEMA_VERSION = "4"  # "4" added the statements table

# Pages the first search stage hands to the second, which ranks them with
# their statement vectors (at least the *k* asked for).  Statement vectors are
# read from the index file for these pages only: all of them would be
# several times the page matrix, loaded by every task.
SHORTLIST_PAGES = 100

# Pages per query of :meth:`VectorIndex._best_statements`, under SQLite's
# limit on bound parameters (999 before 3.32).
_STATEMENT_QUERY_PAGES = 500

# Rows per block of the pairwise similarity matrix in
# :meth:`VectorIndex.near_duplicates` (bounds its memory to
# ``_PAIR_BLOCK_ROWS * rows * 4`` bytes).
_PAIR_BLOCK_ROWS = 1024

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
    frontmatter, body = split_frontmatter(raw)
    parts = [str(frontmatter[key]) for key in ("title", "summary") if frontmatter.get(key)]
    return "\n".join([*parts, body])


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


def serialize_float16(vectors: list[list[float]]) -> bytes:
    """Pack *vectors*, scaled to unit length, as consecutive little-endian float16 values.

    The layout of a page's ``statements.embeddings`` BLOB: half the bytes
    of float32, and no measured change in ranking.

    Args:
        vectors: Embeddings of one length.
    """
    return b"".join(struct.pack(f"<{len(vector)}e", *normalize(vector)) for vector in vectors)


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


def _highest(scores: "np.ndarray", n: int) -> list[int]:
    """Positions of the *n* highest *scores*, exactly *n*: equal scores in position order."""
    import numpy as np

    if len(scores) <= n:
        return list(range(len(scores)))
    nth_best = np.partition(scores, len(scores) - n)[len(scores) - n]
    above = np.flatnonzero(scores > nth_best)
    tied = np.flatnonzero(scores == nth_best)[: n - len(above)]
    return [*above.tolist(), *tied.tolist()]


_Pending = tuple[str, bytes, str, str, list[str]]
"""A page awaiting embedding: filename, sha256, raw text, stat key and its
embedding inputs (the page's own, then one per statement)."""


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
        score: Similarity to the query in ``[-1, 1]``; higher is closer.
            The cosine of the page embedding, averaged with that of the
            page's best statement unless *statement* is ``None``.
        frontmatter: The page's frontmatter as stored in the index.
        statement: Position of the best statement in
            :func:`~kiss.core.memoryfield.statements.page_statements`, or
            ``None`` for a page scored by its page embedding alone.
        by_page: Whether the search ranked by page embedding alone (asked
            to, or for want of statement vectors): its scores are lower
            than, and do not compare with, those of a search that ranked
            with statements.
        digest: SHA-256 of the page file as indexed: *statement* is a
            position in that text, and in no later one.
    """

    name: str
    score: float
    frontmatter: dict[str, Any]
    statement: int | None = None
    by_page: bool = False
    digest: bytes = b""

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


@dataclass(frozen=True)
class _Rows:
    """Decoded index rows that share one embedding dimension, in page-name order.

    Attributes:
        generation: The ``generation`` of the index the rows were read from.
        names: Page names (without ``.md``).
        frontmatter: Each row's frontmatter as stored (JSON text).
        revisions: Each row's ``revision``, which its statement vectors
            must carry, in that generation, to count (see
            :meth:`VectorIndex._write`).
        digests: Each row's ``sha256``: of the page file it was made from.
        vectors: ``len(names) x dims`` float32 matrix of unit embeddings.
    """

    generation: str
    names: list[str]
    frontmatter: list[str]
    revisions: list[int]
    digests: list[bytes]
    vectors: "np.ndarray"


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
        # (change token, rows grouped by dimension) from the last _rows()
        # load; replaced as one tuple so concurrent threads never see a
        # token paired with another load's rows.
        self._cache: tuple[tuple[Any, ...], dict[int, _Rows]] | None = None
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
        and rebuilt index never matches a change token cached from the
        old rows (see :meth:`_rows`) nor the snapshot of a sync started
        on them (see :meth:`_write`).
        """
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
        # One row per page: the float16 unit embeddings of its statements,
        # end to end.  The row counts only while its ``revision`` equals the
        # page row's and its ``format`` is STATEMENT_FORMAT (see _write), so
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
            "CREATE INDEX IF NOT EXISTS statements_sync"
            " ON statements (filename, revision, format)"
        )
        conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.executemany(
            "INSERT OR IGNORE INTO meta (key, value) VALUES (?, ?)",
            [("model_code", self.model_code), ("revision", "0"), ("generation", uuid.uuid4().hex)],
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
        text = embedding_text(raw)
        data = text.encode("utf-8")
        if len(data) <= MAX_PAGE_BYTES:
            return text
        return data[:MAX_PAGE_BYTES].decode("utf-8", errors="ignore")

    def sync(
        self,
        verify: bool = False,
        cancel: threading.Event | None = None,
        names: Collection[str] | None = None,
        backfill_seconds: float | None = None,
    ) -> SyncReport:
        """Bring the index in line with the pages on disk.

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
        has synced — are re-embedded, in batches of at most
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
            cancel: Once set, no further embedding batch starts; the batch
                in flight is still written, as with an interrupted build.
            names: Sync only these pages: every other page and row is
                left as it is (``memory_write`` indexes the page it wrote).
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
        unchanged = 0
        with self._database() as conn:
            conn.execute("BEGIN")  # one snapshot for the three reads
            meta = conn.execute("SELECT value FROM meta WHERE key = 'generation'").fetchone()
            generation = meta[0]
            stored = {
                row[0]: (bytes(row[1]), row[2], row[3], row[4])
                for row in conn.execute(
                    "SELECT filename, sha256, input_format, revision, stat_key FROM pages"
                )
            }
            # filename -> (the revision its statement vectors carry, their format)
            statements: dict[str, tuple[int, str]] = {}
            if self.statements:
                statements = {
                    row[0]: (row[1], row[2])
                    for row in conn.execute("SELECT filename, revision, format FROM statements")
                }
        scan_ns = time.time_ns()
        with guest.store_open(self.memory.store):
            pages = self.memory.page_stats()
        if names is not None:
            pages = {name: st for name, st in pages.items() if name in names}
            stored = {filename: row for filename, row in stored.items() if filename[:-3] in names}
        on_disk = {f"{name}.md" for name in pages}
        restats: list[tuple[str, str, bytes, str]] = []
        pending: list[_Pending] = []  # new and modified pages
        backfill: list[_Pending] = []  # pages whose current row only lacks statement vectors
        for name in sorted(pages):
            filename = f"{name}.md"
            snapshot = stored.get(filename)
            # The row, if it was embedded under the current input mapping.
            current = (
                snapshot
                if snapshot is not None and snapshot[1] == EMBEDDING_INPUT_FORMAT
                else None
            )
            has_statements = not self.statements or (
                current is not None
                and statements.get(filename) == (current[2], STATEMENT_FORMAT)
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
            raw = data.decode("utf-8", errors="replace")
            text = self.embedding_input(raw)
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
                inputs += page_statements(name, raw)
            queue.append((filename, digest, raw, key, inputs))

        stale = sorted(stored.keys() - on_disk)
        report = SyncReport(added=0, updated=0, removed=0, unchanged=unchanged)
        if restats:
            report = self._write(stored, [], restats, [], report, generation)
        batches = [(batch, False) for batch in _batches(pending)]
        batches += [(batch, True) for batch in _batches(backfill)]
        for batch, is_backfill in batches:
            if cancel is not None and cancel.is_set():
                break
            if (
                is_backfill
                and backfill_seconds is not None
                and time.monotonic() - started >= backfill_seconds
            ):
                break
            vectors = iter(_embed_all(self.embed, [text for item in batch for text in item[4]]))
            rows = []
            with self.memory._mutation_lock():  # no write or delete between check and rows
                for filename, digest, raw, key, inputs in batch:
                    vector, *statement_vectors = itertools.islice(vectors, len(inputs))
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
                            _frontmatter_json(split_frontmatter(raw)[0]),
                            mtime,
                            digest,
                            serialize_float32(normalize(vector)),
                            EMBEDDING_INPUT_FORMAT,
                            key,
                            serialize_float16(statement_vectors) if self.statements else None,
                        )
                    )
                report = self._write(stored, rows, [], [], report, generation)
        if stale:
            with self.memory._mutation_lock():
                # A page that is back since the scan keeps its row: the row's
                # revision does not tell (a sync that found the page again,
                # unchanged, wrote nothing).
                pages = self.memory.page_stats()
                stale = [filename for filename in stale if filename[:-3] not in pages]
                report = self._write(stored, [], [], stale, report, generation)
        return report

    def _write(
        self,
        stored: dict[str, tuple[bytes, str, int, str]],
        rows: list[tuple[str, str, float, bytes, bytes, str, str, bytes | None]],
        restats: list[tuple[str, str, bytes, str]],
        stale: list[str],
        report: SyncReport,
        generation: str,
    ) -> SyncReport:
        """Apply one batch of :meth:`sync` writes in a single transaction.

        A page's statement vectors are stored under the ``revision`` its
        row gets here, and only when that row was written: whoever writes
        the row later, with or without statements, outdates them.

        Args:
            stored: The snapshot the sync started from (the CAS tokens).
            rows: Embedded rows to insert or update: the columns of a
                ``pages`` row, then the page's statement vectors (``None``
                on an index without statements).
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
        added, updated, removed = report.added, report.updated, report.removed
        skipped_message = "%s row changed or was removed after this sync started; skipping it"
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
            revision = int(
                conn.execute("SELECT value FROM meta WHERE key = 'revision'").fetchone()[0]
            )
            for filename, *columns, statements in rows:
                snapshot = stored.get(filename)
                revision += 1
                if snapshot is None:
                    applied = conn.execute(
                        "INSERT OR IGNORE INTO pages"
                        " (filename, frontmatter, last_modified, sha256, embedding, input_format,"
                        " stat_key, revision) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (filename, *columns, revision),
                    ).rowcount
                    added += applied
                else:
                    applied = conn.execute(
                        "UPDATE pages SET frontmatter = ?, last_modified = ?, sha256 = ?,"
                        " embedding = ?, input_format = ?, stat_key = ?, revision = ?"
                        " WHERE filename = ? AND revision = ?",
                        (*columns, revision, filename, snapshot[2]),
                    ).rowcount
                    updated += applied
                if not applied:
                    logger.info(skipped_message, filename)
                elif statements is not None:
                    conn.execute(
                        "INSERT OR REPLACE INTO statements (filename, revision, format, embeddings)"
                        " VALUES (?, ?, ?, ?)",
                        (filename, revision, STATEMENT_FORMAT, statements),
                    )
            for filename in stale:
                revision += 1  # a delete changes the token that _rows() caches on
                applied = conn.execute(
                    "DELETE FROM pages WHERE filename = ? AND revision = ?",
                    (filename, stored[filename][2]),
                ).rowcount
                removed += applied
                if not applied:
                    logger.info(skipped_message, filename)
            if stale:
                # The statement vectors of the removed pages, and of pages
                # whose row a process that predates the table removed.
                conn.execute(
                    "DELETE FROM statements WHERE filename NOT IN (SELECT filename FROM pages)"
                )
            conn.execute("UPDATE meta SET value = ? WHERE key = 'revision'", (str(revision),))
        return SyncReport(added=added, updated=updated, removed=removed, unchanged=report.unchanged)

    def _rows(self) -> dict[int, _Rows]:
        """All index rows, decoded and grouped by embedding dimension.

        The decoded rows are cached until the index's change token — its
        ``generation``, its ``revision`` counter (advanced by every insert,
        update and delete) and its row count (which also catches deletes by
        pre-token processes) — changes.  The token is read before the rows,
        so a write landing in between only makes the cache newer than its
        token and the next call reloads.
        """
        import numpy as np

        with self._database() as conn:
            token = conn.execute(
                "SELECT (SELECT value FROM meta WHERE key = 'generation'),"
                " (SELECT value FROM meta WHERE key = 'revision'), COUNT(*) FROM pages"
            ).fetchone()
            cache = self._cache
            if cache is not None and cache[0] == token:
                return cache[1]
            rows = conn.execute(
                "SELECT filename, frontmatter, revision, sha256, embedding FROM pages"
            ).fetchall()
        by_dims: dict[int, list[tuple[str, str, int, bytes, bytes]]] = {}
        for filename, frontmatter_json, revision, digest, blob in rows:
            by_dims.setdefault(len(blob) // 4, []).append(
                (filename[:-3], frontmatter_json, revision, digest, blob)
            )
        for group in by_dims.values():
            # Page-name order, the order of equal scores: "foo" comes before
            # "foo-bar", though "foo-bar.md" sorts before "foo.md".
            group.sort(key=operator.itemgetter(0))
        groups = {
            dims: _Rows(
                generation=token[0],
                names=[row[0] for row in group],
                frontmatter=[row[1] for row in group],
                revisions=[row[2] for row in group],
                digests=[row[3] for row in group],
                vectors=np.frombuffer(b"".join(row[4] for row in group), dtype=np.float32).reshape(
                    len(group), dims
                ),
            )
            for dims, group in by_dims.items()
        }
        self._cache = (token, groups)
        return groups

    def frontmatters(self) -> dict[str, dict[str, Any]]:
        """Return the frontmatter of every indexed page, by page name, as of the last sync.

        Read from the index rather than from the pages, so a caller that
        has just synced need not open every page file a second time.
        """
        return {
            name: json.loads(frontmatter)
            for rows in self._rows().values()
            for name, frontmatter in zip(rows.names, rows.frontmatter, strict=True)
        }

    def search(
        self, query: str, k: int = 5, min_score: float = 0.0, by_page: bool = False
    ) -> list[SearchHit]:
        """Return the *k* pages most similar to *query*.

        On an index with statements the :data:`SHORTLIST_PAGES` pages (at
        least *k*, and no more: equal float32 scores in name order) whose
        page embeddings are closest to the query are ranked by the mean
        of two cosine similarities: the page's and its best statement's
        (the page's own again, exactly, for a page with no statement).
        The page embedding tells what the page is about, the
        statement finds the fact asked for; on the stores measured the
        mean ranked better than either alone.  A best statement scores
        higher than its whole page does, so a page scored by its page
        embedding among pages scored with a statement is buried: while any
        shortlisted page has no statement vectors in step with its row
        (the backfill of :meth:`sync` has not reached it), the whole
        shortlist is ranked by page embedding, as on an index without
        statements.

        Rows whose stored dimension differs from the query's (written by a
        different embedder into a shared index file) are skipped with a
        warning.

        Args:
            query: Natural-language query.
            k: Maximum number of hits.
            min_score: Drop hits whose score is not above this
                value. The default drops orthogonal pages (no overlap at all);
                pass ``-1.0`` to always return *k* hits when the index has them.
            by_page: Rank by page embedding alone, whatever statement
                vectors are stored: the scores then compare with those of
                an index that fell back to it.

        Returns:
            Hits sorted by descending score (ties in page-name order).
        """
        import numpy as np

        if k <= 0:
            return []
        query_vector = self.embed_query(query)
        groups = self._rows()
        for dims, group in groups.items():
            if dims != len(query_vector):
                logger.warning(
                    "Skipping %d row(s): stored dimension %d != query dimension %d "
                    "(delete %s to rebuild the index)",
                    len(group.names),
                    dims,
                    len(query_vector),
                    self.path,
                )
        rows = groups.get(len(query_vector))
        if rows is None:
            return []
        query32 = np.asarray(query_vector, dtype=np.float32)
        approx = rows.vectors @ query32
        shortlist: list[int] = []
        best = None
        if self.statements and not by_page:
            shortlist = _highest(approx, max(k, SHORTLIST_PAGES))
            best = self._best_statements(rows, shortlist, query32)
        scored: list[tuple[float, int, int | None]] = []
        if best is None:
            # float32 BLAS scores only select candidates; each is within
            # slack of its exact score.  The k best approximate rows all
            # score at least kth_best - slack exactly, so every true top-k
            # row does too and its approximation is at least kth_best -
            # 2 * slack.  Every row above that floor (or within slack of
            # min_score) is rescored exactly with math.sumprod, so scores,
            # ties and the min_score cut are the same as an exact scan (an
            # orthogonal page scores 0.0).
            slack = float32_dot_error(len(query_vector))
            floor = min_score - slack
            if len(approx) > k:
                kth_best = float(np.partition(approx, len(approx) - k)[len(approx) - k])
                floor = max(floor, kth_best - 2 * slack)
            shortlist = [int(i) for i in np.flatnonzero(approx >= floor)]
        for i in shortlist:
            if best is not None and i in best:
                # No more exact than the float16 statement vectors: the
                # float32 page score will do.
                cosine, statement = best[i]
                scored.append((-(float(approx[i]) + cosine) / 2, i, statement))
            else:
                exact = math.sumprod(rows.vectors[i].tolist(), query_vector)
                scored.append((-exact, i, None))
        scored.sort(key=operator.itemgetter(0, 1))
        # With statements only the final score is cut: a page under
        # min_score may hold a statement that lifts it above.
        return [
            SearchHit(
                name=rows.names[i],
                score=-negated,
                frontmatter=json.loads(rows.frontmatter[i]),
                statement=statement,
                by_page=best is None,
                digest=rows.digests[i],
            )
            for negated, i, statement in scored[:k]
            if -negated > min_score
        ]

    def _best_statements(
        self, rows: _Rows, candidates: list[int], query: "np.ndarray"
    ) -> dict[int, tuple[float, int]] | None:
        """Score the candidate pages by their best statement.

        Args:
            rows: The decoded page rows the candidates index into.
            candidates: Positions in *rows* of the shortlisted pages.
            query: The unit query embedding as float32.

        Returns:
            ``{position: (cosine of the best statement, its ordinal)}``,
            without the pages that have no statement; ``None`` when some
            candidate has no statement vectors that carry its row's
            ``revision`` (none stored yet, or the row was rewritten or the
            index rebuilt since) and the current format.
        """
        import numpy as np

        position = {f"{rows.names[i]}.md": i for i in candidates}
        filenames = list(position)
        best: dict[int, tuple[float, int]] = {}
        in_step = 0
        with self._database() as conn:
            for start in range(0, len(filenames), _STATEMENT_QUERY_PAGES):
                chunk = filenames[start : start + _STATEMENT_QUERY_PAGES]
                # No row counts once the index is another build than the one
                # *rows* was read from (the file deleted and rebuilt since):
                # its revisions start over and could match by coincidence.
                found = conn.execute(
                    "SELECT filename, revision, embeddings FROM statements"
                    f" WHERE format = ? AND filename IN ({','.join('?' * len(chunk))})"
                    " AND (SELECT value FROM meta WHERE key = 'generation') = ?",
                    (STATEMENT_FORMAT, *chunk, rows.generation),
                )
                for filename, revision, blob in found:
                    i = position[filename]
                    if revision != rows.revisions[i]:
                        continue
                    in_step += 1
                    if not blob or len(blob) % (2 * len(query)):
                        continue  # no statement (or not vectors of this dimension)
                    vectors = np.frombuffer(blob, dtype="<f2").reshape(-1, len(query))
                    scores = vectors.astype(np.float32) @ query
                    ordinal = int(scores.argmax())
                    best[i] = (float(scores[ordinal]), ordinal)
        return best if in_step == len(candidates) else None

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

        for rows in self._rows().values():
            if name not in rows.names:
                continue
            vectors = rows.vectors
            page = rows.names.index(name)
            floor = threshold - float32_dot_error(vectors.shape[1])
            exact = vectors[page].tolist()
            similar = [
                (rows.names[i], math.sumprod(exact, vectors[i].tolist()))
                for i in np.flatnonzero(vectors @ vectors[page] >= floor)
                if i != page
            ]
            similar = [pair for pair in similar if pair[1] >= threshold]
            similar.sort(key=lambda pair: (-pair[1], pair[0]))
            return similar[:k]
        return []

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
        import numpy as np

        pairs: list[tuple[str, str, float]] = []
        for rows in self._rows().values():
            vectors = rows.vectors
            floor = threshold - float32_dot_error(vectors.shape[1])
            for start in range(0, len(rows.names), _PAIR_BLOCK_ROWS):
                block = vectors[start : start + _PAIR_BLOCK_ROWS] @ vectors.T
                for i, j in zip(*np.nonzero(block >= floor), strict=True):
                    if j <= start + i:
                        continue
                    # Exact rescoring, as in search().
                    score = math.sumprod(vectors[start + i].tolist(), vectors[j].tolist())
                    if score >= threshold:
                        pairs.append((rows.names[start + i], rows.names[j], score))
        pairs.sort(key=lambda pair: pair[2], reverse=True)
        return pairs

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
        with self._database() as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM pages")
            conn.execute("DELETE FROM statements")
            conn.execute("UPDATE meta SET value = ? WHERE key = 'generation'", (uuid.uuid4().hex,))

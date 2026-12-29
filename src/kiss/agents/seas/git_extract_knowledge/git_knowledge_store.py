# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""SQLite store behind the ``/git_extract_knowledge`` SEA: searchable blocks and exact content.

A *block* is one unit of durable knowledge about a repository: a file, a
chunk of a file, a symbol definition, a commit, one commit's change to
one file, a tag, a branch, a contributor, a directory, or a note written
by the agent.  Blocks live in one SQLite database with an FTS5 index
(:class:`KnowledgeStore`); the database holds millions of rows without
loading anything into memory, which is what sets it apart from the
Markdown page memory of :mod:`kiss.core.memoryfield` (whose vector index
is decoded into RAM and is meant for thousands of curated pages).

Search is BM25 over the block title, text and key (:data:`RANK`).  A query is
tokenized here, never handed to FTS5 raw, so any text is a valid query:
first every token must match (precise), and when that leaves fewer than
*k* hits the union of the tokens fills the rest (recall).

Beside the blocks, the same database holds what they were built from, so
that every question about the source is answered from the store alone,
also once the checkout or folder is gone: one row per file of the last
snapshot (``files``) with its exact bytes (``blobs``, zlib-compressed and
shared by identical files), the text an extractor read from a document or
a notebook (``texts``), the definitions (``symbols``) and imports (``imports``) of
every file, the tables found in data files (``data_tables`` and one sql
table ``t_<n>`` each) and the ledger of the memory pages written about
the source (``pages``).  While the snapshot of a plain folder is written,
``base_files`` keeps the row every file it touches had in the snapshot
before, from which the change of each is told when the snapshot closes
(:meth:`KnowledgeStore.base_rows`).  :data:`SCHEMA_VERSION` names the version of these
tables: the index run that filled them stores it as the ``schema`` meta,
a store with an earlier value is filled again from every file, and a store
with a later one is not opened (:class:`KnowledgeError`): a newer version of
this code wrote it.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import zlib
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from kiss.agents.seas.git_extract_knowledge.git_knowledge_extract import Table
from kiss.core.file_lock import exclusive_file_lock

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS blocks (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    key TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    path TEXT NOT NULL DEFAULT '',
    sha TEXT NOT NULL DEFAULT '',
    updated TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS blocks_kind ON blocks (kind);
CREATE INDEX IF NOT EXISTS blocks_path ON blocks (path);
CREATE INDEX IF NOT EXISTS blocks_sha ON blocks (sha);
CREATE VIRTUAL TABLE IF NOT EXISTS blocks_fts USING fts5(
    title, text, key, content='blocks', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS blocks_ai AFTER INSERT ON blocks BEGIN
    INSERT INTO blocks_fts(rowid, title, text, key)
    VALUES (new.id, new.title, new.text, new.key);
END;
CREATE TRIGGER IF NOT EXISTS blocks_ad AFTER DELETE ON blocks BEGIN
    INSERT INTO blocks_fts(blocks_fts, rowid, title, text, key)
    VALUES ('delete', old.id, old.title, old.text, old.key);
END;
CREATE TRIGGER IF NOT EXISTS blocks_au AFTER UPDATE ON blocks BEGIN
    INSERT INTO blocks_fts(blocks_fts, rowid, title, text, key)
    VALUES ('delete', old.id, old.title, old.text, old.key);
    INSERT INTO blocks_fts(rowid, title, text, key)
    VALUES (new.id, new.title, new.text, new.key);
END;
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    sha TEXT NOT NULL,
    mode TEXT NOT NULL,
    size INTEGER NOT NULL,
    lines INTEGER NOT NULL,
    language TEXT NOT NULL,
    class TEXT NOT NULL,
    stored INTEGER NOT NULL,
    binary INTEGER NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    mtime_ns INTEGER NOT NULL DEFAULT 0,
    page TEXT NOT NULL DEFAULT '',
    extracted INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS files_sha ON files (sha);
CREATE TABLE IF NOT EXISTS base_files (
    path TEXT PRIMARY KEY,
    sha TEXT,
    mode TEXT,
    size INTEGER,
    lines INTEGER,
    language TEXT,
    class TEXT,
    stored INTEGER,
    binary INTEGER,
    reason TEXT,
    mtime_ns INTEGER,
    page TEXT,
    extracted INTEGER
);
CREATE TABLE IF NOT EXISTS blobs (sha TEXT PRIMARY KEY, size INTEGER NOT NULL, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS texts (sha TEXT PRIMARY KEY, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS symbols (
    path TEXT NOT NULL,
    name TEXT NOT NULL,
    qualname TEXT NOT NULL,
    kind TEXT NOT NULL,
    line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    signature TEXT NOT NULL DEFAULT '',
    doc TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS symbols_path ON symbols (path);
CREATE INDEX IF NOT EXISTS symbols_name ON symbols (name);
CREATE TABLE IF NOT EXISTS imports (path TEXT NOT NULL, module TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS imports_path ON imports (path);
CREATE INDEX IF NOT EXISTS imports_module ON imports (module);
CREATE TABLE IF NOT EXISTS data_tables (
    name TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    label TEXT NOT NULL,
    columns TEXT NOT NULL,
    rows INTEGER NOT NULL,
    truncated INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS data_tables_path ON data_tables (path);
CREATE TABLE IF NOT EXISTS pages (
    name TEXT PRIMARY KEY,
    family TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT '',
    part INTEGER NOT NULL DEFAULT 0,
    digest TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    written TEXT NOT NULL DEFAULT ''
);
"""

SCHEMA_VERSION = "4"
"""Version of the tables beside the blocks (``files``, ``blobs``, ``texts``, ``symbols``,
``imports``, the data tables), kept as the ``schema`` meta by the index run that filled
them; the next run fills a store with an earlier value again from every file, and a store
with a later value, or one that is no number, is not opened (:func:`_refuse_newer`).
Schema 4 has the tables of schema 3; a data table of schema 3 may be called complete
though its file holds more (``truncated`` did not count the columns and the records that
the extractor leaves out), and a file that does not change is not read again."""

_ADD_EXTRACTED = """
BEGIN;
ALTER TABLE files ADD COLUMN extracted INTEGER NOT NULL DEFAULT 0;
UPDATE files SET extracted = 1 WHERE binary = 1 AND lines > 0;
COMMIT;
"""
"""Gives the ``files`` table of schema 2 its ``extracted`` column.  That schema kept an
extracted text of binary documents alone: of the binary files that have lines."""

MAX_TABLE_COLUMNS = 2000
"""Columns of one sql table (SQLite's own limit); a wider table keeps its first ones."""

_READ_ACTIONS = frozenset({
    sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE,
})
"""What a statement of :meth:`KnowledgeStore.select` may do: select, read the columns of
tables, call functions and recurse in a common table expression."""

_OPENS = ("OpenRead", "ReopenIdx")
"""The instructions with which the program of a statement opens a table or an index
for reading (:func:`_tables_read`)."""

KINDS = (
    "repo", "dir", "file", "chunk", "symbol", "commit", "change", "tag", "branch",
    "author", "note",
)
"""Every block kind the indexer and the agent write, in display order."""

WRITE_BATCH = 2000
"""Rows per ``executemany`` inside one transaction."""

INIT_LOCK_TIMEOUT = 60.0
"""Seconds a first open waits for another process creating the same database."""

RANK = "bm25(blocks_fts, 4.0, 1.0, 2.0)"
"""BM25 with the title weighted 4x and the key 2x over the text, so a definition or a
file named after the query outranks a block that merely mentions it often."""

HISTORY_RANK_FACTOR = {"change": 0.6, "commit": 0.8}
"""Rank factors of the history kinds (BM25 scores are negative: nearer zero ranks
lower).  A ``change`` block is a short patch and a ``commit`` block a short message,
which BM25 favours over the longer current-state blocks (``chunk``, ``symbol``,
``file``, ``note``), so a question about the code as it is found mostly old diffs
and tests that mention it: with these factors, a history block outranks a
current-state block only when its BM25 score is clearly better (1/0.6 = 1.7x for a
change, 1.25x for a commit).  ``kinds=["change"]`` still returns history alone."""

_ORDER = f"{RANK} * CASE b.kind " + " ".join(
    f"WHEN '{kind}' THEN {factor}" for kind, factor in HISTORY_RANK_FACTOR.items()
) + " ELSE 1.0 END"

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


class KnowledgeError(Exception):
    """A source cannot be indexed (not a repository, no commits, git failure), a lookup
    cannot be answered, or the store is one that a newer version of this code wrote."""


@dataclass(frozen=True)
class Block:
    """One unit of knowledge.

    Attributes:
        kind: One of :data:`KINDS`.
        key: Unique key, ``<kind>:<identifier>`` (e.g. ``file:src/a.py``,
            ``commit:abc123``, ``change:abc123:src/a.py``).
        title: One-line title shown in search results.
        text: Searchable body.
        path: Repository path the block is about, when it is about one file.
        sha: Blob or commit hash the block was built from (for change detection).
    """

    kind: str
    key: str
    title: str
    text: str
    path: str = ""
    sha: str = ""


@dataclass(frozen=True)
class Hit:
    """One search result: the block plus its rank (scaled BM25, lower is better) and a snippet."""

    block: Block
    rank: float
    snippet: str


@dataclass(frozen=True)
class FileRow:
    """One file of the last snapshot of the source.

    Attributes:
        path: Path below the root of the source, with ``/`` separators.
        sha: The git blob id of the file's bytes (``''`` for a file that could not be read).
        mode: The git file mode: ``100644``, ``100755`` (executable) or ``120000`` (a
            symbolic link, whose bytes are its target).
        size: Bytes of the file.
        lines: Lines of the file's text: its own, or the text extracted from it
            (:attr:`extracted`); 0 for a file without text.
        language: Language name by the file's extension (``''`` when unknown).
        file_class: ``code``, ``test``, ``doc``, ``data``, ``config``, ``binary`` or
            ``other`` (the ``class`` column).
        stored: Whether the store holds the file's exact bytes (:meth:`KnowledgeStore.blob`).
        binary: Whether the bytes are not text.
        reason: ``''``, or why the content is not stored or not indexed.
        mtime_ns: Modification time of a file of a plain folder, by which an unchanged
            file is skipped (0 in a git source).
        page: Name of the generated memory page that covers the file (``''``: none yet).
        extracted: Whether the file's text is what an extractor read from its bytes (a
            document, a notebook) and not the bytes themselves.
    """

    path: str
    sha: str
    mode: str
    size: int
    lines: int
    language: str
    file_class: str
    stored: bool
    binary: bool
    reason: str = ""
    mtime_ns: int = 0
    page: str = ""
    extracted: bool = False


@dataclass(frozen=True)
class Symbol:
    """One definition in a file.

    Attributes:
        path: The file.
        name: The defined name (``deposit``).
        qualname: The name with the definitions around it (``Ledger.deposit``).
        kind: ``def``, ``class``, ``variable``, ``function``, ``heading``, ...
        line: First line of the definition, its decorators included (1-based).
        end_line: Last line of the definition.
        signature: The header of the definition on one line.
        doc: First line of the docstring.
    """

    path: str
    name: str
    qualname: str
    kind: str
    line: int
    end_line: int
    signature: str = ""
    doc: str = ""


@dataclass(frozen=True)
class DataTable:
    """One table extracted from a data file and stored as the sql table :attr:`name`.

    Attributes:
        name: The sql table, ``t_<n>``.
        path: The file the table was read from.
        label: The table's name inside the file (a sheet, ``rows``, a sqlite table).
        columns: ``(column name, declared sql type)`` in order.
        rows: Rows of the table in the file, as far as they could be counted
            (``Table.total_rows``).
        truncated: Whether the sql table holds fewer rows or fewer columns than the
            table in the file, whether the extractor or the store dropped them.
    """

    name: str
    path: str
    label: str
    columns: tuple[tuple[str, str], ...]
    rows: int
    truncated: bool


@dataclass(frozen=True)
class Page:
    """The ledger entry of one memory page written about the source.

    Attributes:
        name: The page name.
        family: ``file``, ``dir``, ``history`` (generated) or ``curated``.
        source: What the page describes: a path, a directory, a month, or the paths a
            curated page declares.
        part: Number of the part when the source needs several pages (0: the only one).
        digest: Digest of what the page was written from; the page is stale when the
            digest of its source is another.
        summary: One-line summary of the page.
        model: The model that wrote it.
        written: ISO timestamp of the writing.
    """

    name: str
    family: str
    source: str = ""
    part: int = 0
    digest: str = ""
    summary: str = ""
    model: str = ""
    written: str = ""


@dataclass(frozen=True)
class FileEntry:
    """One file with everything :meth:`KnowledgeStore.put_files` stores of it.

    Attributes:
        row: The file's facts (its ``page`` is not written: the stored one is kept).
        data: The exact bytes when ``row.stored``, else ``None``.
        text: The text extracted from the file when ``row.extracted``, else ``None``.
        symbols: The definitions found in the file.
        imports: The modules the file imports.
        tables: The tables extracted from the file.
        blocks: The file's ``chunk``, ``symbol`` and (last) ``file`` blocks.
    """

    row: FileRow
    data: bytes | None = None
    text: str | None = None
    symbols: Sequence[Symbol] = ()
    imports: Sequence[str] = ()
    tables: Sequence[Table] = ()
    blocks: Sequence[Block] = ()


STOP_WORDS = frozenset(
    "a an and are as at be by do does for from how in is it of on or that the this to what"
    " when where which who why with".split()
)
"""Question words dropped from a query when other words remain: they match almost every
block, so they only slow the search down and blur the ranking."""


def query_tokens(query: str) -> list[str]:
    """Split free text into the FTS tokens it consists of.

    Splits on every non-alphanumeric character (including ``_``, which the
    ``unicode61`` tokenizer also treats as a separator), lowercases, and
    drops duplicates while keeping order.  A token followed by ``*`` in the
    query keeps a trailing ``*`` for prefix matching: that token alone (the
    ``*`` of ``id_grid*`` went to ``id`` as well, which ``grid`` ends in),
    and wherever it stands (``dep*,`` lost its ``*`` to the comma).
    :data:`STOP_WORDS` are dropped unless the query consists of nothing else.

    Args:
        query: Free text such as a question or an identifier.
    """
    text = query.lower()
    tokens: dict[str, None] = {}  # in order, each once
    for match in _TOKEN_RE.finditer(text):
        tokens[match.group() + ("*" if text.startswith("*", match.end()) else "")] = None
    content = [token for token in tokens if token not in STOP_WORDS]
    return content or list(tokens)


def fts_expression(tokens: list[str], operator: str) -> str:
    """Join tokens into an FTS5 MATCH expression, quoting each as a phrase."""
    parts = []
    for token in tokens:
        if token.endswith("*"):
            parts.append(f'"{token[:-1]}"*')
        else:
            parts.append(f'"{token}"')
    return f" {operator} ".join(parts)


def _read_only(path: Path) -> sqlite3.Connection:
    """A connection that cannot write the database file *path*: it creates no database,
    and neither a statement nor its closing moves a page of the write-ahead log into
    the file (a connection that can write does that when it is the last to close).
    Beside a database that keeps a write-ahead log, SQLite makes the ``-wal`` and
    ``-shm`` files of that log for a reader too, when they are not there."""
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=60)


def _refuse_newer(path: Path) -> None:
    """Raise when the store file *path* records a ``schema`` after :data:`SCHEMA_VERSION`
    or one that is no number: a newer version of this code wrote it, and may keep in it
    what this version cannot read and would overwrite.  The file is read through a
    connection that cannot write it (:func:`_read_only`), so the file and its
    write-ahead log stay as they are.  A file that does not exist and one without a
    ``schema`` meta (a new one, a store of the version before the file tables) pass.

    Raises:
        KnowledgeError: For such a store, naming both schemas.
    """
    if not path.exists():
        return
    with closing(_read_only(path)) as conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'meta'").fetchone() is None:
            return
        row = conn.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()
    if row is None:
        return
    try:
        newer = int(row[0]) > int(SCHEMA_VERSION)
    except ValueError:
        newer = True
    if newer:
        raise KnowledgeError(
            f"the knowledge store {path} was written by a newer version of "
            f"/git_extract_knowledge (schema {row[0]}; this version reads schema "
            f"{SCHEMA_VERSION} and older) and is left as it is: update KISS Sorcar to use it"
        )


def stored_meta(path: Path) -> dict[str, str]:
    """Return the meta of the store file *path*, value by key; empty when it has none.

    The file is read as it is (:func:`_read_only`), without opening it as a store:
    no table is created and nothing is written into the database, and a store that a
    newer version of this code wrote, which :class:`KnowledgeStore` refuses, still
    tells which source it is the store of.  A database without a ``meta`` table has
    no meta: it is a store that another process is creating at this moment, and it
    holds nothing yet.

    Raises:
        sqlite3.Error: When the file does not exist or cannot be read as a database.
    """
    with closing(_read_only(path)) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'meta'").fetchone():
            return {}
        return dict(conn.execute("SELECT key, value FROM meta").fetchall())


class KnowledgeStore:
    """The block store of one repository.

    Args:
        path: The SQLite database file; created with its parent directory
            on first use.

    Raises:
        KnowledgeError: When a newer version of this code wrote the file
            (:func:`_refuse_newer`); it is left untouched.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The switch to WAL needs the database to itself and is not covered by the
        # busy timeout: of two first opens racing for it, one failed at once with
        # "database is locked".  The mode is stored in the file, so it is set here,
        # one process at a time, and not again by every connection.
        lock = self.path.with_name(self.path.name + ".lock")
        with exclusive_file_lock(lock, timeout=INIT_LOCK_TIMEOUT):
            _refuse_newer(self.path)
            with closing(self._connect()) as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript(SCHEMA)
                columns = conn.execute("SELECT name FROM pragma_table_info('files')").fetchall()
                if ("extracted",) not in columns:
                    conn.executescript(_ADD_EXTRACTED)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=60)
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    # ----- meta -------------------------------------------------------------

    def get_meta(self, key: str, default: str = "") -> str:
        """Return the stored value of *key*, or *default*."""
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row else default

    def set_meta(self, **values: str) -> None:
        """Store every keyword argument as a meta key."""
        with closing(self._connect()) as conn, conn:
            conn.executemany(_SET_META, list(values.items()))

    def check_schema(self) -> None:
        """Refuse the store when a newer version of this code wrote it since it was opened.

        An index run calls it before its first write: the run would fill the tables
        again in the form this version knows and record its own, earlier ``schema``.

        Raises:
            KnowledgeError: When the ``schema`` meta is after :data:`SCHEMA_VERSION`
                or is no number (:func:`_refuse_newer`).
        """
        _refuse_newer(self.path)

    # ----- writes -----------------------------------------------------------

    def upsert(self, blocks: Iterable[Block], updated: str) -> int:
        """Insert or replace blocks by key, in batches of :data:`WRITE_BATCH`.

        Args:
            blocks: The blocks to store.
            updated: ISO timestamp recorded on every written row.

        Returns:
            The number of rows written.
        """
        written = 0
        with closing(self._connect()) as conn:
            batch: list[tuple[str, ...]] = []
            for block in blocks:
                batch.append(_block_values(block, updated))
                if len(batch) >= WRITE_BATCH:
                    with conn:
                        conn.executemany(_UPSERT_BLOCK, batch)
                    written += len(batch)
                    batch = []
            if batch:
                with conn:
                    conn.executemany(_UPSERT_BLOCK, batch)
                written += len(batch)
        return written

    def replace_kind(self, kind: str, blocks: list[Block], updated: str) -> int:
        """Replace every block of *kind* by *blocks* in one transaction.

        A reader sees the old blocks or the new ones, never neither.

        Args:
            kind: The kind whose blocks are dropped.
            blocks: The blocks stored instead (of that kind, with distinct keys).
            updated: ISO timestamp recorded on every written row.

        Returns:
            The number of rows written.
        """
        rows = [(b.kind, b.key, b.title, b.text, b.path, b.sha, updated) for b in blocks]
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM blocks WHERE kind = ?", (kind,))
            conn.executemany(
                "INSERT INTO blocks(kind, key, title, text, path, sha, updated)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        return len(rows)

    def delete_orphans(self) -> int:
        """Delete the children an interrupted run wrote before their marker block.

        ``chunk`` and ``symbol`` blocks without the ``file`` block of their path and
        blob, and ``change`` blocks without the ``commit`` block of their commit.
        Blocks are written children-first, so these are what a run that died before
        the marker left behind; when the file or commit is gone by the next run,
        nothing else would ever remove them.

        Returns:
            The number of deleted rows.
        """
        with closing(self._connect()) as conn, conn:
            files = conn.execute(
                "DELETE FROM blocks WHERE kind IN ('chunk', 'symbol') AND (path, sha) NOT IN"
                " (SELECT path, sha FROM blocks WHERE kind = 'file')"
            )
            changes = conn.execute(
                "DELETE FROM blocks WHERE kind = 'change' AND sha NOT IN"
                " (SELECT sha FROM blocks WHERE kind = 'commit')"
            )
            return int(files.rowcount) + int(changes.rowcount)

    def delete(self, kind: str = "", path: str = "", key: str = "") -> int:
        """Delete the blocks matching every given filter.

        Args:
            kind: Restrict to this kind.
            path: Restrict to blocks about this repository path.
            key: Delete exactly this key.

        Returns:
            The number of deleted rows.
        """
        clauses, params = _filters(kind=kind, path=path, key=key)
        if not clauses:
            raise ValueError("delete() needs at least one filter")
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(f"DELETE FROM blocks WHERE {' AND '.join(clauses)}", params)
            return int(cursor.rowcount)

    def paths_of_shas(self, shas: Iterable[str]) -> set[str]:
        """The paths whose ``change`` blocks belong to any commit in *shas*."""
        paths: set[str] = set()
        with closing(self._connect()) as conn:
            for sha in shas:
                rows = conn.execute(
                    "SELECT DISTINCT path FROM blocks WHERE sha = ? AND kind = 'change'", (sha,),
                ).fetchall()
                paths.update(str(row[0]) for row in rows)
        return paths

    def delete_shas(self, shas: Iterable[str]) -> int:
        """Delete the ``commit`` and ``change`` blocks of every commit in *shas*."""
        deleted = 0
        with closing(self._connect()) as conn, conn:
            for sha in shas:
                cursor = conn.execute(
                    "DELETE FROM blocks WHERE sha = ? AND kind IN ('commit', 'change')", (sha,),
                )
                deleted += int(cursor.rowcount)
        return deleted

    def delete_paths(self, paths: Iterable[str]) -> int:
        """Delete every block about any of *paths* (file, chunk and symbol blocks)."""
        deleted = 0
        with closing(self._connect()) as conn, conn:
            for path in paths:
                cursor = conn.execute(
                    "DELETE FROM blocks WHERE path = ? AND kind IN ('file', 'chunk', 'symbol')",
                    (path,),
                )
                deleted += int(cursor.rowcount)
        return deleted

    # ----- files: writes ----------------------------------------------------

    def put_files(
        self, entries: Iterable[FileEntry], updated: str, keep_base: bool = False,
    ) -> int:
        """Store every file of *entries* with all that hangs on it, one transaction each.

        The file's row replaces the one of its path (the ``page`` of that row is
        kept), its bytes are stored under its blob id unless they are there, and its
        symbols, imports, data tables and ``file``, ``chunk`` and ``symbol`` blocks
        replace the former ones: a reader sees the file as it was or as it is, never
        a part of it.  A data table whose label the file had before keeps its sql
        name; another one gets the next ``t_<n>``, a number that is never used twice.

        Args:
            entries: The files, read one at a time.
            updated: ISO timestamp recorded on every written block.
            keep_base: Whether the files belong to the open snapshot of a plain folder:
                the row a path had before the snapshot's first write to it is kept, in
                the same transaction (:meth:`base_rows`).

        Returns:
            The number of files written.
        """
        written = 0
        with closing(self._connect()) as conn:
            for entry in entries:
                packed = None if entry.data is None else zlib.compress(entry.data)
                text = None if entry.text is None else _pack_text(entry.text)
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    if keep_base:
                        conn.execute(_KEEP_BASE, (entry.row.path,))
                    _write_file(conn, entry, packed, text, updated)
                written += 1
        return written

    def delete_files(self, paths: Iterable[str], keep_base: bool = False) -> int:
        """Delete the files at *paths*: their rows, symbols, imports, data tables and
        ``file``, ``chunk`` and ``symbol`` blocks, in one transaction.

        Their bytes stay until :meth:`drop_unreferenced_blobs`.

        Args:
            paths: The files.
            keep_base: As for :meth:`put_files`.

        Returns:
            The number of deleted file rows.
        """
        deleted = 0
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            for path in paths:
                if keep_base:
                    conn.execute(_KEEP_BASE, (path,))
                _drop_derived(conn, path)
                conn.execute(
                    "DELETE FROM blocks WHERE path = ? AND kind IN ('file', 'chunk', 'symbol')",
                    (path,),
                )
                cursor = conn.execute("DELETE FROM files WHERE path = ?", (path,))
                deleted += int(cursor.rowcount)
        return deleted

    def base_rows(self) -> dict[str, FileRow | None]:
        """Return what the open snapshot of a plain folder has changed so far: every path
        it wrote or deleted (``keep_base``), in path order, with the row the file had
        in the snapshot before (None: it had none).

        The bytes and the text of those rows are still stored (:meth:`text_of`) as long
        as :meth:`drop_unreferenced_blobs` is not called: a run calls it once its
        snapshot is closed (:meth:`close_snapshot`).
        """
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT {_FILE_COLUMNS} FROM base_files ORDER BY path"
            ).fetchall()
        return {str(row[0]): None if row[1] is None else _file_row(row) for row in rows}

    def close_snapshot(self, **meta: str) -> None:
        """Forget the rows kept of the snapshot before (:meth:`base_rows`) and store every
        keyword argument as a meta key, in one transaction: the open snapshot becomes
        the last one, with the changes told from those rows, or it stays open with them.
        """
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM base_files")
            conn.executemany(_SET_META, list(meta.items()))

    def drop_unreferenced_blobs(self) -> int:
        """Delete the stored bytes and extracted texts that no file row names any more,
        those of the rows kept of the snapshot before (:meth:`base_rows`) included.

        Returns:
            The number of deleted blobs.
        """
        with closing(self._connect()) as conn, conn:
            blobs = conn.execute(
                "DELETE FROM blobs WHERE sha NOT IN (SELECT sha FROM files WHERE stored = 1)"
            )
            conn.execute("DELETE FROM texts WHERE sha NOT IN (SELECT sha FROM files)")
            return int(blobs.rowcount)

    def set_stats(self, stats: dict[str, tuple[str, int]]) -> None:
        """Record the mode and the modification time of files whose content is the stored one.

        Args:
            stats: Path to ``(git file mode, modification time in nanoseconds)``.
        """
        with closing(self._connect()) as conn, conn:
            conn.executemany(
                "UPDATE files SET mode = ?, mtime_ns = ? WHERE path = ?",
                [(mode, mtime, path) for path, (mode, mtime) in stats.items()],
            )

    def set_file_page(self, page: str, paths: Iterable[str]) -> int:
        """Record *page* as the generated page that covers every file of *paths*.

        Returns:
            The number of file rows updated.
        """
        with closing(self._connect()) as conn, conn:
            cursor = conn.executemany(
                "UPDATE files SET page = ? WHERE path = ?", [(page, path) for path in paths]
            )
            return int(cursor.rowcount)

    # ----- files: reads -----------------------------------------------------

    def file_row(self, path: str) -> FileRow | None:
        """Return the row of the file at *path*, or None."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                f"SELECT {_FILE_COLUMNS} FROM files WHERE path = ?", (path,)
            ).fetchone()
        return _file_row(row) if row else None

    def file_rows(self, under: str = "") -> list[FileRow]:
        """Return the rows of every file in path order.

        Args:
            under: Restrict to the file at this path and the files below this directory.
        """
        where, params = _under(under)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT {_FILE_COLUMNS} FROM files{where} ORDER BY path", params
            ).fetchall()
        return [_file_row(row) for row in rows]

    def blob(self, sha: str) -> bytes | None:
        """Return the exact bytes stored under the blob id *sha*, or None."""
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT data FROM blobs WHERE sha = ?", (sha,)).fetchone()
        return zlib.decompress(row[0]) if row else None

    def text_of(self, row: FileRow) -> str | None:
        """Return the text of the file *row*: the text extracted from it when it has one
        (``row.extracted``: a document, a notebook), else the content of a stored text
        file; None for a file without text."""
        with closing(self._connect()) as conn:
            return _text_of(conn, row)

    def iter_texts(self, rows: Iterable[FileRow]) -> Iterator[tuple[FileRow, str]]:
        """Yield ``(row, text)`` for every row of *rows* that has text (:meth:`text_of`)."""
        with closing(self._connect()) as conn:
            for row in rows:
                text = _text_of(conn, row)
                if text is not None:
                    yield row, text

    def symbols_of(self, path: str) -> list[Symbol]:
        """Return the definitions in the file at *path*, in line order."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT {_SYMBOL_COLUMNS} FROM symbols WHERE path = ?"
                " ORDER BY line, end_line DESC",
                (path,),
            ).fetchall()
        return [Symbol(*row) for row in rows]

    def symbols(self) -> Iterator[Symbol]:
        """Yield every definition of the store, file by file in line order: what a plan
        of every page reads in one pass instead of one query per file."""
        with closing(self._connect()) as conn:
            for row in conn.execute(
                f"SELECT {_SYMBOL_COLUMNS} FROM symbols ORDER BY path, line, end_line DESC"
            ):
                yield Symbol(*row)

    def symbols_named(self, name: str) -> list[Symbol]:
        """Return every definition whose name or qualified name is *name*, by path and line."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT {_SYMBOL_COLUMNS} FROM symbols WHERE name = ? OR qualname = ?"
                " ORDER BY path, line",
                (name, name),
            ).fetchall()
        return [Symbol(*row) for row in rows]

    def symbols_like(self, fragment: str, limit: int) -> list[Symbol]:
        """Return up to *limit* definitions whose name contains *fragment*, whatever the
        case of its letters, by path and line."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT {_SYMBOL_COLUMNS} FROM symbols WHERE instr(lower(name), lower(?))"
                " ORDER BY path, line LIMIT ?",
                (fragment, limit),
            ).fetchall()
        return [Symbol(*row) for row in rows]

    def imports_of(self, path: str) -> list[str]:
        """Return the modules the file at *path* imports, in the order of the file."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT module FROM imports WHERE path = ? ORDER BY rowid", (path,)
            ).fetchall()
        return [str(row[0]) for row in rows]

    def importers_of(self, modules: Iterable[str]) -> list[str]:
        """Return the sorted paths of the files that import any of *modules*."""
        names = list(modules)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT DISTINCT path FROM imports WHERE module IN"
                f" ({','.join('?' * len(names))}) ORDER BY path",
                names,
            ).fetchall()
        return [str(row[0]) for row in rows]

    def importers(self) -> dict[str, list[str]]:
        """Map every imported module to the sorted paths of the files that import it."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT DISTINCT module, path FROM imports ORDER BY module, path"
            ).fetchall()
        found: dict[str, list[str]] = {}
        for module, path in rows:
            found.setdefault(str(module), []).append(str(path))
        return found

    def data_tables(self, path: str = "") -> list[DataTable]:
        """Return the data tables of the file at *path* (of every file when empty), by
        path and sql name."""
        clauses, params = _filters(path=path)
        where = f" WHERE {clauses[0]}" if clauses else ""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT name, path, label, columns, rows, truncated FROM data_tables"
                f"{where} ORDER BY path, CAST(substr(name, 3) AS INTEGER)",
                params,
            ).fetchall()
        return [
            DataTable(
                name, path, label, tuple((str(c), str(t)) for c, t in json.loads(columns)),
                int(count), bool(truncated),
            )
            for name, path, label, columns, count, truncated in rows
        ]

    def select(
        self, query: str, limit: int, seconds: float,
    ) -> tuple[list[str], list[tuple[Any, ...]], bool, set[str]]:
        """Run one read-only ``SELECT`` and return its first *limit* rows.

        The statement runs on a read-only connection that may read the tables of
        the store and nothing else: no write, no ``PRAGMA``, no ``ATTACH`` of another
        file.  It is interrupted once it has run *seconds*.

        Returns:
            ``(column names, rows, whether the statement has more rows, the tables
            the statement reads)``; the tables are those that SQLite opens for the
            statement (:func:`_tables_read`), named as the store names them.

        Raises:
            sqlite3.Error: When the statement is refused, is wrong or was interrupted, and
                when SQLite does not explain it (:func:`_tables_read`): it is not run.
        """
        deadline = time.monotonic() + seconds
        uri = f"{self.path.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=seconds)) as conn:
            conn.set_authorizer(_authorize_read)
            read = _tables_read(conn, query)
            conn.set_progress_handler(partial(_expired, deadline), 10_000)
            cursor = conn.execute(query)
            columns = [str(column[0]) for column in cursor.description or ()]
            rows = cursor.fetchmany(limit + 1)
        return columns, rows[:limit], len(rows) > limit, read

    # ----- pages ------------------------------------------------------------

    def put_page(self, page: Page) -> None:
        """Insert or replace the ledger entry of the memory page ``page.name``."""
        with closing(self._connect()) as conn, conn:
            conn.execute(
                f"INSERT OR REPLACE INTO pages({_PAGE_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (page.name, page.family, page.source, page.part, page.digest, page.summary,
                 page.model, page.written),
            )

    def page(self, name: str) -> Page | None:
        """Return the ledger entry of the memory page *name*, or None."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                f"SELECT {_PAGE_COLUMNS} FROM pages WHERE name = ?", (name,)
            ).fetchone()
        return Page(*row) if row else None

    def pages(self, family: str = "") -> list[Page]:
        """Return the ledger entries of *family* (of every family when empty), by name."""
        clauses, params = _filters(family=family)
        where = f" WHERE {clauses[0]}" if clauses else ""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT {_PAGE_COLUMNS} FROM pages{where} ORDER BY name", params
            ).fetchall()
        return [Page(*row) for row in rows]

    def delete_page(self, name: str) -> bool:
        """Delete the ledger entry of the memory page *name*; the files it covered have
        no page from then on.

        Returns:
            Whether there was such an entry.
        """
        with closing(self._connect()) as conn, conn:
            conn.execute("UPDATE files SET page = '' WHERE page = ?", (name,))
            cursor = conn.execute("DELETE FROM pages WHERE name = ?", (name,))
            return cursor.rowcount > 0

    # ----- history ----------------------------------------------------------

    def changes(self, under: str = "") -> list[tuple[str, str, str]]:
        """Return ``(commit, path, title)`` of every ``change`` block, in key order.

        Args:
            under: Restrict to the changes of the file at this path and of the files
                below this directory, whether they still exist or not.
        """
        where, params = _under(under)
        # ``+kind`` keeps the index on the kind out of the plan: the planner would take it
        # and walk every change of the store (a million in a large repository) to find
        # the ones of a path, which the index on the path finds at once.
        where = f"{where} AND +kind = 'change'" if where else " WHERE kind = 'change'"
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT sha, path, title FROM blocks{where} ORDER BY key", params
            ).fetchall()
        return [(str(sha), str(path), str(title)) for sha, path, title in rows]

    def changed_paths(self) -> Iterator[tuple[str, str]]:
        """Yield ``(commit, path)`` of every ``change`` block, in no order: the pass over
        the whole history that a plan of every page makes."""
        with closing(self._connect()) as conn:
            for sha, path in conn.execute("SELECT sha, path FROM blocks WHERE kind = 'change'"):
                yield str(sha), str(path)

    def commit_heads(self) -> list[tuple[str, str, str]]:
        """Return ``(commit, title, the first 400 characters of the text)`` of every
        ``commit`` block: the text begins with the lines that name the commit, its
        author and its date."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT sha, title, substr(text, 1, 400) FROM blocks WHERE kind = 'commit'"
            ).fetchall()
        return [(str(sha), str(title), str(head)) for sha, title, head in rows]

    # ----- reads ------------------------------------------------------------

    def get(self, key: str) -> Block | None:
        """Return the block with *key*, or None."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT kind, key, title, text, path, sha FROM blocks WHERE key = ?", (key,)
            ).fetchone()
        return Block(*row) if row else None

    def file_shas(self) -> dict[str, str]:
        """Map every indexed file path to the blob hash its blocks were built from."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT path, sha FROM blocks WHERE kind = 'file'").fetchall()
        return {str(path): str(sha) for path, sha in rows}

    def keys(self, kind: str) -> list[str]:
        """Return the sorted keys of every block of *kind*."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT key FROM blocks WHERE kind = ? ORDER BY key", (kind,)
            ).fetchall()
        return [str(row[0]) for row in rows]

    def iter_blocks(self, kind: str, containing: str = "") -> Iterator[Block]:
        """Yield every block of *kind* whose text contains *containing*, in key order."""
        with closing(self._connect()) as conn:
            for row in conn.execute(
                "SELECT kind, key, title, text, path, sha FROM blocks"
                " WHERE kind = ? AND instr(text, ?) ORDER BY key",
                (kind, containing),
            ):
                yield Block(*row)

    def counts(self) -> dict[str, int]:
        """Return ``{kind: number of blocks}`` for every kind with at least one block."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT kind, COUNT(*) FROM blocks GROUP BY kind").fetchall()
        return {str(kind): int(count) for kind, count in rows}

    def search(
        self, query: str, k: int = 10, kinds: Iterable[str] = (), path_prefix: str = "",
    ) -> list[Hit]:
        """Return the *k* blocks that best match *query*.

        Args:
            query: Free text; see :func:`query_tokens`.
            k: Maximum number of hits.
            kinds: Restrict to these block kinds (empty: all).
            path_prefix: Restrict to blocks whose path starts with this prefix.

        Returns:
            Hits in rank order (BM25 scaled by :data:`HISTORY_RANK_FACTOR`
            for the history kinds) — every hit matching all tokens first,
            then hits matching some of them when the first pass returned
            fewer than *k* rows.  An empty query returns no hits.
        """
        tokens = query_tokens(query)
        if not tokens or k <= 0:
            return []
        wanted = tuple(kinds)  # once: an iterator is empty, i.e. "all kinds", the second time
        hits = self._match(fts_expression(tokens, "AND"), k, wanted, path_prefix)
        if len(hits) < k and len(tokens) > 1:
            seen = {hit.block.key for hit in hits}
            for hit in self._match(fts_expression(tokens, "OR"), k, wanted, path_prefix):
                if hit.block.key not in seen and len(hits) < k:
                    hits.append(hit)
        return hits

    def _match(
        self, expression: str, k: int, kinds: tuple[str, ...], path_prefix: str,
    ) -> list[Hit]:
        clauses = ["blocks_fts MATCH ?"]
        params: list[object] = [expression]
        if kinds:
            clauses.append(f"b.kind IN ({','.join('?' * len(kinds))})")
            params.extend(kinds)
        if path_prefix:
            clauses.append("substr(b.path, 1, ?) = ?")
            params.extend([len(path_prefix), path_prefix])
        params.append(k)
        sql = (
            f"SELECT b.kind, b.key, b.title, b.text, b.path, b.sha, {_ORDER},"
            " snippet(blocks_fts, 1, '[', ']', ' … ', 24)"
            " FROM blocks_fts JOIN blocks AS b ON b.id = blocks_fts.rowid"
            f" WHERE {' AND '.join(clauses)} ORDER BY {_ORDER} LIMIT ?"
        )
        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [Hit(Block(*row[:6]), float(row[6]), str(row[7])) for row in rows]


def _under(path: str) -> tuple[str, list[str]]:
    """The ``WHERE`` clause (empty for an empty *path*) and its parameters that keep
    the rows whose ``path`` is *path* or lies below that directory."""
    if not path:
        return "", []
    prefix = path.rstrip("/") + "/"
    # The paths below a directory are those from ``dir/`` up to ``dir0``, the
    # character after the slash: a range the index on the path serves.
    return " WHERE (path = ? OR (path >= ? AND path < ?))", [path, prefix, prefix[:-1] + "0"]


def _filters(**filters: str) -> tuple[list[str], list[str]]:
    """Turn non-empty keyword filters into SQL clauses and parameters."""
    clauses = [f"{column} = ?" for column, value in filters.items() if value]
    params = [value for value in filters.values() if value]
    return clauses, params


_UPSERT_BLOCK = (
    "INSERT INTO blocks(kind, key, title, text, path, sha, updated)"
    " VALUES (?, ?, ?, ?, ?, ?, ?)"
    " ON CONFLICT(key) DO UPDATE SET kind = excluded.kind, title = excluded.title,"
    " text = excluded.text, path = excluded.path, sha = excluded.sha,"
    " updated = excluded.updated"
)
_FILE_COLUMNS = (
    "path, sha, mode, size, lines, language, class, stored, binary, reason, mtime_ns, page,"
    " extracted"
)
_UPSERT_FILE = (
    "INSERT INTO files(path, sha, mode, size, lines, language, class, stored, binary, reason,"
    " mtime_ns, extracted) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
    " ON CONFLICT(path) DO UPDATE SET sha = excluded.sha, mode = excluded.mode,"
    " size = excluded.size, lines = excluded.lines, language = excluded.language,"
    " class = excluded.class, stored = excluded.stored, binary = excluded.binary,"
    " reason = excluded.reason, mtime_ns = excluded.mtime_ns, extracted = excluded.extracted"
)
_KEEP_BASE = (
    f"INSERT OR IGNORE INTO base_files({_FILE_COLUMNS})"
    f" SELECT ?1, {_FILE_COLUMNS.partition(', ')[2]} FROM (SELECT 1) LEFT JOIN files"
    " ON path = ?1"
)
"""Keeps the row of a path as it is, or that it has none (every other column NULL), unless
one is kept of the path already."""
_SET_META = (
    "INSERT INTO meta(key, value) VALUES (?, ?)"
    " ON CONFLICT(key) DO UPDATE SET value = excluded.value"
)
_SYMBOL_COLUMNS = "path, name, qualname, kind, line, end_line, signature, doc"
_PAGE_COLUMNS = "name, family, source, part, digest, summary, model, written"
_INT64 = 1 << 63


def _block_values(block: Block, updated: str) -> tuple[str, ...]:
    """The parameters of :data:`_UPSERT_BLOCK` for *block*."""
    return (block.kind, block.key, block.title, block.text, block.path, block.sha, updated)


def _file_row(row: tuple[Any, ...]) -> FileRow:
    """The :class:`FileRow` of one row of :data:`_FILE_COLUMNS`."""
    (path, sha, mode, size, lines, language, file_class, stored, binary, reason, mtime_ns, page,
     extracted) = row
    return FileRow(
        path, sha, mode, size, lines, language, file_class, bool(stored), bool(binary), reason,
        mtime_ns, page, bool(extracted),
    )


def _pack_text(text: str) -> bytes:
    """*text* as the ``texts`` table keeps it."""
    return zlib.compress(text.encode("utf-8", errors="replace"))


def _text_of(conn: sqlite3.Connection, row: FileRow) -> str | None:
    """The text of the file *row* (:meth:`KnowledgeStore.text_of`), read through *conn*."""
    if not row.extracted and (row.binary or not row.stored):
        return None
    table = "texts" if row.extracted else "blobs"
    found = conn.execute(f"SELECT data FROM {table} WHERE sha = ?", (row.sha,)).fetchone()
    return zlib.decompress(found[0]).decode("utf-8", errors="replace") if found else None


def _drop_derived(conn: sqlite3.Connection, path: str) -> dict[str, str]:
    """Delete the symbols, imports and data tables of the file at *path*.

    Returns:
        The label of each dropped data table to its sql name.
    """
    names = {
        str(label): str(name)
        for label, name in conn.execute(
            "SELECT label, name FROM data_tables WHERE path = ?", (path,)
        ).fetchall()
    }
    for name in names.values():
        conn.execute(f"DROP TABLE IF EXISTS {_quoted(name)}")
    for table in ("symbols", "imports", "data_tables"):
        conn.execute(f"DELETE FROM {table} WHERE path = ?", (path,))
    return names


def _write_file(
    conn: sqlite3.Connection, entry: FileEntry, packed: bytes | None, text: bytes | None,
    updated: str,
) -> None:
    """Write *entry* in the transaction open on *conn* (:meth:`KnowledgeStore.put_files`).

    Args:
        conn: The connection.
        entry: The file.
        packed: Its compressed bytes, when they are stored.
        text: Its compressed extracted text, when it has one.
        updated: ISO timestamp recorded on every written block.
    """
    row = entry.row
    names = _drop_derived(conn, row.path)
    conn.execute(
        "DELETE FROM blocks WHERE path = ? AND kind IN ('file', 'chunk', 'symbol')", (row.path,)
    )
    conn.execute(
        _UPSERT_FILE,
        (row.path, row.sha, row.mode, row.size, row.lines, row.language, row.file_class,
         int(row.stored), int(row.binary), row.reason, row.mtime_ns, int(row.extracted)),
    )
    if packed is not None:
        conn.execute(
            "INSERT OR IGNORE INTO blobs(sha, size, data) VALUES (?, ?, ?)",
            (row.sha, row.size, packed),
        )
    if text is not None:
        conn.execute("INSERT OR REPLACE INTO texts(sha, data) VALUES (?, ?)", (row.sha, text))
    conn.executemany(
        f"INSERT INTO symbols({_SYMBOL_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (s.path, s.name, s.qualname, s.kind, s.line, s.end_line, s.signature, s.doc)
            for s in entry.symbols
        ],
    )
    conn.executemany(
        "INSERT INTO imports(path, module) VALUES (?, ?)",
        [(row.path, module) for module in entry.imports],
    )
    for table in entry.tables:
        if table.columns:  # a table without columns has nothing to select
            _create_table(conn, row.path, table, names.pop(table.label, ""))
    conn.executemany(_UPSERT_BLOCK, [_block_values(block, updated) for block in entry.blocks])


def _create_table(conn: sqlite3.Connection, path: str, table: Table, name: str) -> None:
    """Store *table* of the file at *path* as a sql table and its ``data_tables`` row.

    Args:
        conn: The connection, inside a transaction.
        path: The file the table was extracted from.
        table: The table.
        name: The sql name the file's table of this label had before (``''``: none, the
            table gets the next number of the ``table_seq`` meta).
    """
    if not name:
        last = conn.execute("SELECT value FROM meta WHERE key = 'table_seq'").fetchone()
        number = int(last[0]) + 1 if last else 1
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('table_seq', ?)", (number,))
        name = f"t_{number}"
    columns = _column_names(table.columns)
    width = len(columns)
    rows = [
        tuple(_sql_value(value) for value in row[:width]) + (None,) * (width - len(row))
        for row in table.rows
    ]
    types = _column_types(rows, width)
    declared = ", ".join(f"{_quoted(column)} {kind}" for column, kind in zip(columns, types))
    conn.execute(f"CREATE TABLE {_quoted(name)} ({declared})")
    conn.executemany(f"INSERT INTO {_quoted(name)} VALUES ({','.join('?' * width)})", rows)
    # Fewer rows or columns than the table in the file: rows or columns that the extractor
    # counted and did not keep, or columns beyond the store's own ceiling.
    truncated = (
        table.total_rows > len(rows) or table.dropped_columns > 0 or len(table.columns) > width
    )
    conn.execute(
        "INSERT INTO data_tables(name, path, label, columns, rows, truncated)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (name, path, table.label, json.dumps(list(zip(columns, types))), table.total_rows,
         int(truncated)),
    )


def _quoted(name: str) -> str:
    """*name* as a quoted sql identifier."""
    return '"' + name.replace('"', '""') + '"'


def _column_names(columns: Sequence[str]) -> list[str]:
    """The sql names of the first :data:`MAX_TABLE_COLUMNS` of *columns*: each non-empty
    and unique whatever its case, as SQLite compares column names."""
    names: list[str] = []
    taken: set[str] = set()
    for number, column in enumerate(columns[:MAX_TABLE_COLUMNS], start=1):
        base = str(column).replace("\0", "") or f"column_{number}"
        name, copy = base, 1
        while name.lower() in taken:
            copy += 1
            name = f"{base}_{copy}"
        taken.add(name.lower())
        names.append(name)
    return names


def _sql_value(value: Any) -> Any:
    """*value* as SQLite stores it: an integer beyond 64 bits and any value that is no
    number, text or bytes become text."""
    if value is None or isinstance(value, (str, float, bytes)):
        return value
    if isinstance(value, int):
        return int(value) if -_INT64 <= value < _INT64 else str(value)
    return str(value)


def _column_types(rows: list[tuple[Any, ...]], width: int) -> list[str]:
    """The declared type of each of *width* columns of *rows*: ``INTEGER`` or ``REAL``
    when every value of the column is such a number, else ``TEXT``."""
    found: list[set[type]] = [set() for _ in range(width)]
    for row in rows:
        for types, value in zip(found, row):
            if value is not None:
                types.add(type(value))
    return [
        "INTEGER" if types == {int} else "REAL" if types and types <= {int, float} else "TEXT"
        for types in found
    ]


def _authorize_read(
    action: int, first: str | None, second: str | None, database: str | None,
    source: str | None,
) -> int:
    """The SQLite authorizer of :meth:`KnowledgeStore.select`: allow *action* when it is
    one of :data:`_READ_ACTIONS`, deny every other one."""
    return sqlite3.SQLITE_OK if action in _READ_ACTIONS else sqlite3.SQLITE_DENY


def _tables_read(conn: sqlite3.Connection, query: str) -> set[str]:
    """The tables of the store that the statement *query* reads when it is run on *conn*.

    They are the tables that the program SQLite compiles for the statement opens
    (``EXPLAIN``), found by the root page of the table or of one of its indexes: a
    table read through a view or a sub-select is one of them under whatever case the
    statement writes its name, and a name that is only a word of the statement (in a
    comment or a string, of a common table expression or an alias) is none.  What the
    authorizer is told is not that: for a table of which no column is taken
    (``count(*)``) it gets the name as written, of a common table expression too.

    Raises:
        sqlite3.Error: When SQLite does not explain the statement: one that is wrong, an
            ``EXPLAIN`` itself, and text that begins with an empty statement
            (``; SELECT ...``), which SQLite runs, so that what it read would not be known.
    """
    program = conn.execute(f"EXPLAIN {query}").fetchall()
    # A row of the listing: (address, opcode, p1, p2: root page, p3: database, ...); 0 is main.
    pages = {row[3] for row in program if row[1] in _OPENS and row[4] == 0}
    names = conn.execute(
        f"SELECT tbl_name FROM sqlite_master WHERE rootpage IN ({','.join(map(str, pages))})"
    )
    return {str(name) for (name,) in names}


def _expired(deadline: float) -> int:
    """The SQLite progress handler of :meth:`KnowledgeStore.select`: non-zero, which
    interrupts the statement, once the monotonic clock is past *deadline*."""
    return int(time.monotonic() > deadline)

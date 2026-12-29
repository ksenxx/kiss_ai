# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Generated memory pages of a knowledge store: one per file, directory and month of history.

The store of a source (``git_knowledge_store``) answers exact lookups; a semantic
search of the memory needs pages to land on.  :func:`generate` writes them, as
many as the source needs, and keeps them fresh:

- a text file of at least :data:`MIN_PAGE_LINES` lines, a file whose text an
  extractor read (a document, a notebook) and a file with data tables get a page
  of their own, ``kb-file-...``; code and documents longer than
  :data:`PART_LINES` lines get one page per part, cut where a definition starts;
- every directory gets a page, ``kb-dir-...`` (the root: ``kb-root``, which a source
  without a file has too), which lists its children with their one-line summaries
  and describes the files that have no page of their own; a directory whose
  children do not fit on one page gets several, and every child is named on one;
- every month of commits (of a plain folder: of snapshots) gets a page,
  ``kb-history-YYYY-MM``.

A page begins with a header written by code (the facts of its source, the
definitions with their lines, what imports what, the lookup commands that return
the exact content) and goes on with sections that a model writes from the
content.  Without a model, and when its call fails, the sections are written by
code too.  A page file is at most ``MAX_PAGE_BYTES`` bytes, whatever the paths, the
names and the reply of the model are.  The ledger of the store (its ``pages``
table) records the digest of everything the text of each page is computed from: a
run writes only the pages whose digest is another, deletes the pages whose source
is gone, and records for every file the page that covers it (``files.page``).  A
page that another writer wrote under one of these names is left as it is and
reported; a page that cannot be written fails alone, and the next run writes it.

:func:`record_curated` and :func:`stale` keep the same books for the pages an
agent writes by hand, and :func:`check_memory` measures whether a search of the
memory finds the page that covers a file or a definition.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shlex
import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from itertools import groupby
from operator import attrgetter
from queue import Empty, SimpleQueue
from uuid import uuid4

from kiss.agents.seas.git_extract_knowledge.git_knowledge_index import (
    GENERATED_SUFFIXES,
    MAX_LINE_CHARS,
    SYMLINK_MODE,
    _short,
    module_names,
    split_lines,
)
from kiss.agents.seas.git_extract_knowledge.git_knowledge_lookup import (
    _commit_date,
    _listed,
    select_files,
    source_digest,
)
from kiss.agents.seas.git_extract_knowledge.git_knowledge_store import (
    DataTable,
    FileRow,
    KnowledgeStore,
    Page,
    Symbol,
)
from kiss.core.memoryfield.pages import (
    KNOWLEDGE,
    MAX_PAGE_BYTES,
    MemoryDir,
    PageChangedError,
    now_iso,
    read_page_bytes,
    render_page,
    split_frontmatter,
)
from kiss.core.memoryfield.tools import MemoryTools

WRITER = KNOWLEDGE
"""Frontmatter ``writer`` of every generated page: ``/memory_consolidate`` leaves these alone,
and a task is shown them apart from the pages agents wrote (``MemoryTools.recall``)."""

PAGE_PREFIX = "kb-"
"""Every generated page name starts with it."""

HASH_DIGITS = 8
"""Hex digits of the SHA-1 of a path at the end of the name of its pages; the paths of a
source that would share a name get all 40."""

GENERATOR_VERSION = "1"
"""Part of every digest: bump it to regenerate every page."""

MIN_PAGE_LINES = 20
"""A text file of fewer lines is described in the page of its directory."""

PART_LINES = 600
"""Lines of a file that one page describes; longer code and documents get several pages."""

MAX_PARTS = 40
"""Most pages of one file; the last one covers whatever is left."""

DIR_ENTRIES = 150
"""Children that one directory page lists; a larger directory gets several pages."""

HISTORY_COMMITS = 50
"""Commits that one history page lists, each with its subject, and that its prompt quotes
whole; a busier month gets several pages."""

PAGE_WORKERS = 32
"""Model calls that run at once.  A call takes about half a minute, so this is about a page
a second: the 24 000 pages of a repository of 21 000 files in about eight hours."""

FAILED_IN_A_ROW = 24
"""Pages in a row, in the order in which their model calls ended, whose call failed before
a run stops asking: the model is down or refuses the caller (no credit, a rate limit), and
a run that went on would write every other page by code, one failed call after the other."""

MAX_BODY_BYTES = 7600
"""Bytes of a page body.  With the frontmatter of most pages the file stays within the
8,192 bytes that the memory index embeds (``MAX_PAGE_BYTES``); a body whose frontmatter
takes more (a title and a summary that are not ASCII) gets the bytes that it leaves."""

PATH_BYTES = 120
"""Bytes of a path as its own page shows it (title, sources, header); a longer path is
cut there, and the page says where the whole path is."""

LISTING_BYTES = 2400
"""Bytes of the list of definitions or of tables in the header of a file page."""

ENTRIES_BYTES = 4400
"""Bytes of the list of children in the header of a directory page and of the list of
commits in the header of a history page: the list is most of what such a page says.
With what comes before it and the largest frontmatter (a path of :data:`PATH_BYTES`
and a summary of :data:`SUMMARY_BYTES` bytes of characters that the frontmatter
escapes: about 2,800 bytes) the list still ends within the page."""

SUMMARY_CHARS = 200
"""Characters of the one-sentence summary of a page."""

SUMMARY_BYTES = 600
"""Bytes of that summary: :data:`SUMMARY_CHARS` characters of three bytes each."""

PROMPT_CHARS = 60_000
"""Characters of content quoted in one prompt."""

OUTLINE_CHARS = 12_000
"""Characters of the outline of a file quoted in its prompt."""

COMMIT_CHARS = 700
"""Characters of one commit (message and changed files) quoted in a history prompt."""

FIRST_LINES = 40
"""First lines of a file quoted in a page that no model wrote, and of a data file in its prompt."""

LAST_COMMITS = 3
"""Commits listed in the header of a file page."""

PROFILE_COLUMNS = 30
"""Columns of a data table that its profile describes."""

SAMPLE_ROWS = 3
"""Rows of a data table quoted in its profile."""

PROFILE_SECONDS = 20.0
"""Time one profile query may take; a slower table is described by its columns alone."""

CHECK_TOP = 5
"""Search results among which :func:`check_memory` expects the covering page."""

PART_CLASSES = frozenset({"code", "doc"})
"""File classes that get one page per part when long; a long file of another class (a test,
a dataset, a lock file) gets one page that describes its beginning and its outline."""

FAMILIES = ("file", "dir", "history")
"""Ledger families of the generated pages."""

PROMPT = """\
You are writing one page of a knowledge memory about {origin}. Readers answer questions about \
it and build on it from the memory alone, without opening the files, so the page must carry \
what they need.

This page is about {subject}.

Reply format:
- First line: `SUMMARY: ` and one sentence of at most 200 characters that says {summary_of}.
- Then the Markdown sections below, in this order, each under its `## ` heading. Leave out a \
section that has nothing to say.
{sections}
Rules:
- Write only what the facts and the content below show. No speculation, no filler, no \
introduction, no closing remark.
- Quote identifiers, values, commands, paths and messages exactly, in backticks.
- The page already begins with the facts below: do not repeat them.
- At most {budget} characters in all.

Facts (computed by code, exact):
{facts}

{content}
"""
"""The prompt of every page; the sections and the content depend on what the page is about."""

FILE_SECTIONS = """\
## Purpose
(what the file is for)
## Contents
(every public symbol, section or column with its line range, written `L10-L42`, and what it does)
## How it works
(control flow, data flow, algorithms)
## Constants and configuration
(exact names and values)
## Invariants and gotchas
(what the code relies on, limits, error cases, surprises)
## Relationships
(what it uses, what uses it)
## How to use or extend it
(how a caller uses it, where a change goes)
"""
"""Sections of the page of a code, document or configuration file."""

TEST_SECTIONS = """\
## What is covered
(the behaviours under test, by test name)
## Fixtures and helpers
(what they build)
## Notable scenarios
(edge cases and regressions that the tests pin down)
"""
"""Sections of the page of a test file."""

DATA_SECTIONS = """\
## What the data represents
(what one row is, and where the data comes from as far as the content shows)
## Tables and columns
(the meaning of each table and column, units and value ranges)
## How to query it
(queries for the `sql` lookup over the tables named in the facts, such as \
`sql <repo> 'SELECT ... FROM t_1'`)
## Caveats
(missing values, truncation, oddities)
"""
"""Sections of the page of a data file."""

DIR_SECTIONS = """\
## Purpose
(what this directory holds and why)
## What is where
(which child holds what, by name)
## Entry points
(where to start reading or running)
## How the parts fit
(how the children depend on each other)
"""
"""Sections of the page of a directory."""

HISTORY_SECTIONS = """\
## Themes
(the lines of work of the period)
## Notable changes
(each with its commit id in backticks)
## Areas touched
(the directories and files that changed most)
"""
"""Sections of the page of a month of history."""

_SUMMARY_RE = re.compile(r"^\W*SUMMARY\W*?:[ \t]*(.+)$", re.MULTILINE)
"""The line of a reply that holds the summary: what follows ``SUMMARY:`` on that line."""
_CUT_MARK = "\n… cut here: the page is full"


@dataclass(frozen=True)
class PagePlan:
    """One page that must exist.

    Attributes:
        name: The page name.
        family: ``file``, ``dir`` or ``history``.
        source: What the page describes: the path of a file or of a directory (``''``:
            the root), or a month ``YYYY-MM``.
        part: Number of the page among the pages of its source, from 1.
        digest: Digest of what the page is generated from; the page is written again
            when the ledger holds another.
        title: The page title: the path, or ``history YYYY-MM``, with the part when the
            source has several pages.
    """

    name: str
    family: str
    source: str
    part: int
    digest: str
    title: str


@dataclass(frozen=True)
class PageRun:
    """The outcome of one :func:`generate` run.

    Attributes:
        written: Pages written: by the model, or by code when the run has no model.
        unchanged: Pages that were up to date.
        deleted: Pages that the run deleted from the memory because their source is gone,
            and no other: not a page that was not there any more, nor one that stays
            because another writer stored it.
        failed: Pages that the next run tries again: written by code because the model
            call failed; not written because the page could not be drafted or stored, or
            because a page of that name that the generator did not write exists, or was
            stored while the page was being written; not deleted, though its source is
            gone, because its bytes are not UTF-8, or because the page was stored again
            while the run deleted it.
        pending: Pages not attempted because the budget or the limit was reached, or
            because the model kept failing (:data:`FAILED_IN_A_ROW`).
        cost: Dollars the run spent.
        seconds: Seconds the run took.
        model: The model that wrote the pages (``''``: none).
        errors: One line per failed page, in the order in which the pages failed: its
            name, then why it failed.  Then, last, one line when the run stopped
            because the model kept failing.
    """

    written: int
    unchanged: int
    deleted: int
    failed: int
    pending: int
    cost: float
    seconds: float
    model: str
    errors: tuple[str, ...]


@dataclass(frozen=True, order=True)
class _Commit:
    """One commit (of a plain folder: one snapshot); commits order by time.

    Attributes:
        moment: When the author made it.
        sha: Its id.
        day: The UTC day of *moment*, ``YYYY-MM-DD``, which begins with its month.
        author: The name of the author.
        subject: The first line of the message.
        refs: The line of its block that names the branches and tags at it (``''``: none).
    """

    moment: datetime
    sha: str
    day: str
    author: str
    subject: str
    refs: str = ""


@dataclass(frozen=True)
class _Entry:
    """One child of a directory as the page of the directory lists it.

    Attributes:
        name: Its name, a directory's with a slash at the end.
        path: Its path below the root of the source.
        row: The file; None for a directory.
        page: The first page of the child; ``''`` for a file that has no page of its
            own, which the page of the directory covers.
        digest: What the child adds to the digest of the directory page.
        files: Files below a directory.
    """

    name: str
    path: str
    row: FileRow | None
    page: str
    digest: str
    files: int


@dataclass(frozen=True)
class _Spec:
    """A planned page with what it is written from.

    Attributes:
        plan: The page.
        parts: Pages of its source.
        row: The file of a file page.
        ranges: The first and last line of every part of that file.
        entries: The children that a directory page lists.
        below: Files below that directory.
        commits: The commits of a history page, oldest first; of the first page of a
            file, the last commits of the history of its path (:func:`_last_commits`),
            newest first.
        users: Of the first page of a file, the files that import it.
        above: The name of the page of the directory that the file or the directory is
            in, which the page names (``''``: the root, a history page).
    """

    plan: PagePlan
    parts: int = 1
    row: FileRow | None = None
    ranges: tuple[tuple[int, int], ...] = ()
    entries: tuple[_Entry, ...] = ()
    below: int = 0
    commits: tuple[_Commit, ...] = ()
    users: tuple[str, ...] = ()
    above: str = ""


@dataclass(frozen=True)
class _Layout:
    """Every page a source needs, children first, with the page that covers each file and
    the paths whose pages are named with the whole hash (:func:`_long_names`)."""

    specs: list[_Spec]
    covering: dict[str, str]
    long: set[str]


@dataclass(frozen=True)
class _Draft:
    """A page ready to be written.

    Attributes:
        spec: What the page is.
        header: The beginning of its body, written by code.
        plain: The sections written by code, used when no model writes them.
        summary: The one-line summary written by code.
        prompt: What a model is asked.
        stored: The text of the page that the run read in the memory before it drafted
            this one, which the write replaces and no other; ``''``: there was none.
    """

    spec: _Spec
    header: str
    plain: str
    summary: str
    prompt: str
    stored: str = ""


@dataclass
class _State:
    """What a :func:`generate` run knows and counts as it goes.

    Attributes:
        ledger: The ledger entries by page name, as the store holds them; of a page whose
            write failed, the entry of before, which the store may hold without its digest.
        existing: The names of the pages in the memory when the run began, and of those
            it has written since.
        failed: Pages counted as failed; ``errors`` has one line for each.
        started: Pages the run set out to write.
        stopped: Whether the run starts no other page: the budget or the limit was
            reached, or the model kept failing.  It stays so until the run ends.
        misses: Pages in a row, up to the last one whose model call ended, whose call
            gave no usable reply.
        down: Whether the run stopped because the model kept failing: *misses* reached
            :data:`FAILED_IN_A_ROW`.
    """

    ledger: dict[str, Page]
    existing: set[str]
    written: int = 0
    unchanged: int = 0
    failed: int = 0
    pending: int = 0
    started: int = 0
    stopped: bool = False
    misses: int = 0
    down: bool = False
    errors: list[str] = field(default_factory=list)


# ----- names, digests, small helpers ------------------------------------------------


def is_generated(name: str) -> bool:
    """Return whether *name* is the name of a page that :func:`generate` writes.

    Args:
        name: A page name.
    """
    return name.startswith(PAGE_PREFIX)


def lookup_hint(kind: str, path: str = "", lines: str = "") -> str:
    """Return the lookup command of *kind*, from the subcommand on, with ``<repo>`` in
    the place of the source.

    The commands are those of the CLI of ``git_extract_knowledge_sea``, which the
    memory page ``knowledge-lookup`` documents: ``read-file <repo> src/x.py --lines
    1-80``, ``grep <repo> PATTERN --path src``, ``tree <repo> src``, ``outline <repo>
    src/x.py``, ``history <repo> src/x.py``, ``sql <repo> 'SELECT ...'``.

    Args:
        kind: The subcommand: ``read-file``, ``grep``, ``tree``, ``outline``,
            ``symbol``, ``history``, ``sql``, ``export``, ``coverage`` or ``read``.
        path: What the command is about, quoted for a shell: a path, the name of a
            symbol, an sql query, a block key.  Of ``grep`` and ``export`` it is the
            ``--path`` filter, after the placeholder of the pattern or the destination.
            One that begins with ``-`` is printed after ``./``, which the lookups
            strip, so that the command line does not take it for an option.
        lines: ``A-B``, the ``--lines`` of ``read-file``.
    """
    if path.startswith("-"):
        path = f"./{path}"
    target = f" {shlex.quote(path)}" if path else ""
    if kind == "read-file":
        return f"read-file <repo>{target}" + (f" --lines {lines}" if lines else "")
    if kind in ("grep", "export"):
        what = "PATTERN" if kind == "grep" else "DEST"
        return f"{kind} <repo> {what}" + (f" --path{target}" if path else "")
    return f"{kind} <repo>{target}"


def _now() -> str:
    """The current UTC time as the ledger records it: ISO 8601 with microseconds, so the
    pages of one run order by the time they were written."""
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _digest(family: str, source: str, *facts: str) -> str:
    """The digest of what a page is generated from: the version of the generator, the
    family, the source and *facts*."""
    text = "\0".join((GENERATOR_VERSION, family, source, *facts))
    return hashlib.sha1(text.encode()).hexdigest()


def _page_name(family: str, source: str, part: int, long: bool = False) -> str:
    """The name of page *part* of *source*.

    ``kb-file-<slug>-<hash>`` and ``kb-dir-<slug>-<hash>``: the slug is the end of the
    path in at most 60 characters, the hash the first :data:`HASH_DIGITS` hex digits of
    the SHA-1 of the path, all 40 of them when *long* (:func:`_long_names`).
    ``kb-root`` for the root, ``kb-history-<month>`` for a month, and ``-p<N>`` after
    each from the second part on.
    """
    if family == "history":
        stem = f"{PAGE_PREFIX}history-{source}"
    elif not source:
        stem = f"{PAGE_PREFIX}root"
    else:
        slug = re.sub(r"[^a-z0-9]+", "-", source.lower()).strip("-")
        if len(slug) > 60:  # keep the end, which names the file, from a whole word on
            slug = slug[-60:].partition("-")[2] or slug[-60:]
        digest = hashlib.sha1(source.encode()).hexdigest()
        pieces = (f"{PAGE_PREFIX}{family}", slug, digest if long else digest[:HASH_DIGITS])
        stem = "-".join(piece for piece in pieces if piece)
    return stem if part <= 1 else f"{stem}-p{part}"


def _long_names(family: str, sources: Iterable[str]) -> set[str]:
    """Those of *sources*, the paths of one *family*, whose pages would have the name of
    the pages of another: they are named with the whole hash, so that no two sources
    share a page."""
    named: dict[str, list[str]] = {}
    for source in sources:
        named.setdefault(_page_name(family, source, 1), []).append(source)
    return {source for group in named.values() if len(group) > 1 for source in group}


def _clip(text: str, limit: int) -> str:
    """*text* on one line, cut to *limit* characters with a mark when it is longer."""
    line = " ".join(text.split())
    return line if len(line) <= limit else f"{line[: max(limit - 1, 0)].rstrip()}…"


def _cut(text: str, limit: int) -> str:
    """*text*, or its beginning and a mark, in at most *limit* bytes."""
    data = text.encode()
    if len(data) <= limit:
        return text
    return data[: limit - len("…".encode())].decode(errors="ignore") + "…"


def _shown(path: str) -> str:
    """*path* as its own page shows it: whole, or cut at :data:`PATH_BYTES` bytes."""
    return _cut(path, PATH_BYTES)


def _whole_path(path: str) -> list[str]:
    """What the header of a page says when it shows *path* cut (:func:`_shown`): where the
    whole path is.  Nothing for a path that is shown whole."""
    if _shown(path) == path:
        return []
    return [
        f"The path is cut at `…`: `{lookup_hint('tree', '**')}` lists every file with its "
        "whole path and its page."
    ]


def _whole_lines(text: str, limit: int) -> str:
    """*text*, or the whole lines of it that fit in *limit* characters and a line that says
    it goes on."""
    if len(text) <= limit:
        return text
    return text[:limit].rpartition("\n")[0] + "\n[the rest is not shown]"


def _split(sources: str) -> list[str]:
    """The sources that a comma-separated list names."""
    return [part.strip() for part in sources.split(",") if part.strip()]


def _listing(items: list[str], budget: int, rest: str) -> list[str]:
    """The first of *items* that fit in *budget* bytes and, when some do not, a line that
    counts them and names *rest*, the lookup command that returns them all."""
    shown: list[str] = []
    used = 0
    for item in items:
        used += len(item.encode()) + 1
        if used > budget:
            break
        shown.append(item)
    if len(shown) < len(items):
        shown.append(f"- … {len(items) - len(shown)} more: `{rest}`")
    return shown


def _shared(labels: list[str], details: list[str], budget: int) -> list[str]:
    """One bullet per label with its detail, the details cut so that the bullets take at
    most *budget* bytes when the labels fit in them; details left with under 20 bytes
    each are dropped."""
    taken = sum(len(label.encode()) + 5 for label in labels)
    room = max(0, budget - taken) // len(labels)
    if room < 20:
        return [f"- {label}" for label in labels]
    return [
        f"- {label}: {_cut(_clip(detail, room), room)}" for label, detail in zip(labels, details)
    ]


def _exact(hints: list[str]) -> str:
    """The last paragraph of a header: the lookup commands that return the exact content."""
    commands = "; ".join(f"`{hint}`" for hint in hints)
    return f"Exact content, with the commands of the page `knowledge-lookup`: {commands}."


def _fit(header: str, sections: str, limit: int) -> str:
    """The body of a page: *header*, then *sections*, in at most *limit* bytes, which the
    mark of a cut body fits in; a longer body ends at the last whole line that fits, with
    the mark.  What goes first is the end of the sections, and the commands at the end of
    the header before one of its lists."""
    body = f"{header}\n\n{sections.strip()}".strip()
    data = body.encode()
    if len(data) <= limit:
        return body
    room = limit - len(_CUT_MARK.encode())
    return data[:room].rpartition(b"\n")[0].decode().rstrip() + _CUT_MARK


def _kind(row: FileRow) -> str:
    """What the file *row* is, in words: its language and its class."""
    return " ".join(word for word in (row.language, row.file_class) if word)


def _count(number: int, one: str, many: str) -> str:
    """*number* with the noun it counts: ``1 file``, ``3 files``."""
    return f"{number} {one if number == 1 else many}"


def _lines_of(row: FileRow) -> str:
    """The lines of the text of the file *row*, in words that follow what the file is:
    ``, 24 lines``; ``''`` for a file that has bytes and no text (a binary file, a text
    too large to index)."""
    if row.size and not row.lines:
        return ""
    extracted = " of extracted text" if row.extracted else ""
    return f", {_count(row.lines, 'line', 'lines')}{extracted}"


def _depths(symbols: list[Symbol]) -> list[int]:
    """How many of the definitions before it each of *symbols*, in line order, is inside of."""
    depths = []
    around: list[Symbol] = []
    for symbol in symbols:
        while around and not around[-1].line < symbol.line <= around[-1].end_line:
            around.pop()
        depths.append(len(around))
        around.append(symbol)
    return depths


def _parent(path: str) -> str:
    """The directory of *path* (``''``: the root)."""
    return path.rpartition("/")[0]


def _dir_title(directory: str) -> str:
    """The title of the page of *directory*: its path as a page shows it (:func:`_shown`)
    with a slash at the end."""
    return f"{_shown(directory)}/" if directory else "./ (root directory)"


# ----- which pages a source needs ---------------------------------------------------


def _has_own_page(row: FileRow, tables: dict[str, list[str]]) -> bool:
    """Whether the file *row* gets a page of its own: it has data tables (*tables*: the
    sql tables of each data file), its text is what an extractor read (a document, a
    notebook), or it is a text of at least :data:`MIN_PAGE_LINES` lines that is not a
    generated artifact."""
    if row.path in tables or row.extracted:
        return True
    return (
        row.stored and not row.binary and row.lines >= MIN_PAGE_LINES
        and not row.path.endswith(GENERATED_SUFFIXES)
    )


def _part_ranges(lines: int, symbols: list[Symbol]) -> list[tuple[int, int]]:
    """Cut a file of *lines* lines into parts of at most :data:`PART_LINES` lines.

    A part ends before the least nested definition that starts in its second half
    (a function or class of the module rather than a method), else after
    :data:`PART_LINES` lines.  The part number :data:`MAX_PARTS` takes what is left.

    Returns:
        The first and the last line of every part.
    """
    ranked = [(depth, -symbol.line) for symbol, depth in zip(symbols, _depths(symbols))]
    ranges: list[tuple[int, int]] = []
    first = 1
    while lines - first + 1 > PART_LINES and len(ranges) < MAX_PARTS - 1:
        limit = first + PART_LINES
        starts = [rank for rank in ranked if first + PART_LINES // 2 < -rank[1] <= limit]
        cut = -min(starts)[1] if starts else limit  # the least nested, then the last one
        ranges.append((first, cut - 1))
        first = cut
    ranges.append((first, lines))
    return ranges


def _is_long(row: FileRow) -> bool:
    """Whether the file *row* gets a page per part: a long code or document file."""
    return row.file_class in PART_CLASSES and row.lines > PART_LINES


def _importers(importers: dict[str, list[str]], row: FileRow) -> tuple[str, ...]:
    """The files that import the Python file *row*, by the names it may be imported as,
    in path order; *importers* are those of every module
    (:meth:`KnowledgeStore.importers`)."""
    if row.language != "Python":
        return ()
    users = {user for name in module_names(row.path) for user in importers.get(name, ())}
    return tuple(sorted(users - {row.path}))


def _last_commits(
    store: KnowledgeStore, commits: dict[str, _Commit], files: set[str],
) -> dict[str, tuple[_Commit, ...]]:
    """The last :data:`LAST_COMMITS` commits in the history of each path of *files* that
    has one, newest first.  The history of a path is what ``git log -- <path>`` and
    ``KnowledgeStore.changes(path)`` list: the commits that changed the path itself or
    anything below a directory of that name, which a file may have replaced.

    It is read in one pass over the changes of the store: a query per file is hours in a
    repository of twenty thousand files and a million changes.  The paths that the
    changes name are walked a second time only when a path of *files* is a directory of
    one of them.  The commits of a path are sorted by a key, their time and their id,
    which is the order of commits: a comparison of two commits themselves is a call in
    Python for every pair, and was most of what the pass took beyond its reading.

    A change whose commit is not in *commits* is left out: an index run that died wrote
    the changes of a commit and not the commit, and the next run deletes them.
    """
    touched: dict[str, set[_Commit]] = {}
    for sha, path in store.changed_paths():
        if sha in commits:
            touched.setdefault(path, set()).add(commits[sha])
    folders: set[str] = set()  # every directory of a changed path
    for path in touched:
        folder = _parent(path)
        while folder and folder not in folders:  # the ones above a known one are known
            folders.add(folder)
            folder = _parent(folder)
    if not files.isdisjoint(folders):
        below: dict[str, set[_Commit]] = {}
        for path, found in touched.items():
            at = path.find("/")
            while at != -1:
                if path[:at] in files:
                    below.setdefault(path[:at], set()).update(found)
                at = path.find("/", at + 1)
        for path, found in below.items():
            touched.setdefault(path, set()).update(found)
    newest = attrgetter("moment", "sha")
    return {
        path: tuple(sorted(touched[path], key=newest, reverse=True)[:LAST_COMMITS])
        for path in files & touched.keys()
    }


def _file_specs(
    row: FileRow, tables: list[str], symbols: list[Symbol], users: tuple[str, ...],
    recent: tuple[_Commit, ...], long: set[str],
) -> list[_Spec]:
    """The pages of the file *row*: one, or one per part of a long code or document file
    (cut between its definitions *symbols*).  The pages of the paths in *long* are named
    with the whole hash (:func:`_long_names`).

    The digest of a page covers what the page is computed from: the content and the mode
    of the file, the lines of the part, the sql *tables* of the file and the name of the
    page of its directory, which the page names; the one of the first page also the last
    commits of the file (*recent*) and the files that import it (*users*), which its
    header lists.
    """
    ranges = _part_ranges(row.lines, symbols) if _is_long(row) else [(1, row.lines)]
    directory = _parent(row.path)
    above = _page_name("dir", directory, 1, directory in long)
    specs = []
    for number, (first, last) in enumerate(ranges, start=1):
        lead = number == 1
        facts = [
            row.sha, row.mode, f"{number}/{len(ranges)}", f"{first}-{last}", " ".join(tables),
            above,
        ]
        if lead:
            facts += [" ".join(commit.sha for commit in recent), *users]
        part = f" (part {number} of {len(ranges)}, lines {first}-{last})" if len(ranges) > 1 else ""
        plan = PagePlan(
            _page_name("file", row.path, number, row.path in long), "file", row.path, number,
            _digest("file", row.path, *facts), f"{_shown(row.path)}{part}",
        )
        specs.append(_Spec(
            plan, len(ranges), row=row, ranges=tuple(ranges), commits=recent if lead else (),
            users=users if lead else (), above=above,
        ))
    return specs


def _commits(store: KnowledgeStore) -> dict[str, _Commit]:
    """Every commit of the store by its id."""
    refs = {}
    for block in store.iter_blocks("commit", containing="\nrefs: "):
        # the line after the id, the author, the date and the parents of the commit
        line = "".join(block.text.split("\n", 5)[4:5])
        if line.startswith("refs: "):  # else a line of the message says so
            refs[block.sha] = line
    commits = {}
    for sha, title, head in store.commit_heads():
        moment, _, author = _commit_date(head)
        day = moment.date().isoformat()
        subject = title.partition(" ")[2]
        commits[sha] = _Commit(moment, sha, day, author, subject, refs.get(sha, ""))
    return commits


def _history_specs(commits: dict[str, _Commit]) -> list[_Spec]:
    """The history pages: one per month of *commits* (by the UTC date of the author),
    in parts of :data:`HISTORY_COMMITS` commits, oldest first.  The digest of a page
    covers its commits and the refs at each, which its prompt quotes."""
    months: dict[str, list[_Commit]] = {}
    for commit in sorted(commits.values()):
        months.setdefault(commit.day[:7], []).append(commit)
    specs = []
    for month, found in months.items():
        chunks = [found[at:at + HISTORY_COMMITS] for at in range(0, len(found), HISTORY_COMMITS)]
        for number, chunk in enumerate(chunks, start=1):
            digest = _digest(
                "history", month, f"{number}/{len(chunks)}",
                *(f"{commit.sha} {commit.refs}" for commit in chunk),
            )
            part = f" (part {number} of {len(chunks)})" if len(chunks) > 1 else ""
            plan = PagePlan(
                _page_name("history", month, number), "history", month, number, digest,
                f"history {month}{part}",
            )
            specs.append(_Spec(plan, len(chunks), commits=tuple(chunk)))
    return specs


def _deepest_first(directory: str) -> tuple[int, str]:
    """Sort key that puts a directory before the directories it is in."""
    return (-directory.count("/") - 1 if directory else 0), directory


def _tree(rows: list[FileRow]) -> tuple[dict[str, dict[str, FileRow | None]], Counter[str]]:
    """The directories of the files *rows*: the children of each by name (a file, None for
    a directory) and the number of files below each.  The root (``''``) is one of them
    even when the source holds no file."""
    children: dict[str, dict[str, FileRow | None]] = {"": {}}
    below: Counter[str] = Counter()
    for row in rows:
        names = row.path.split("/")
        for depth, name in enumerate(names):
            directory = "/".join(names[:depth])
            below[directory] += 1
            children.setdefault(directory, {})[name] = row if depth == len(names) - 1 else None
    return children, below


def _dir_chunks(entries: list[_Entry]) -> list[list[_Entry]]:
    """*entries* by the part of the directory page that lists them.  A part ends at
    :data:`DIR_ENTRIES` children, and before a child whose name no longer fits in
    :data:`ENTRIES_BYTES` bytes with the names before it (counted as :func:`_shared`
    counts them), so that every name is on a part whatever the length of the names.  A
    directory without a child has one part."""
    chunks: list[list[_Entry]] = [[]]
    used = 0
    for entry in entries:
        size = len(entry.name.encode()) + 7
        if chunks[-1] and (len(chunks[-1]) == DIR_ENTRIES or used + size > ENTRIES_BYTES):
            chunks.append([])
            used = 0
        chunks[-1].append(entry)
        used += size
    return chunks


def _dir_specs(
    children: dict[str, dict[str, FileRow | None]], below: Counter[str],
    own: dict[str, list[PagePlan]], long: set[str],
) -> list[_Spec]:
    """The directory pages, a directory before the one it is in.

    Every directory gets one page per part of its children in name order
    (:func:`_dir_chunks`).  The digest of a page covers the files below the directory,
    which the page counts, the name of the page of the directory it is in, which the
    page names, and its children: the name of the page of a child, whose summary the
    page quotes, the digests of the pages of a child, the content and the mode of a
    file that has no page of its own.

    Args:
        children: The children of every directory by name (:func:`_tree`).
        below: The number of files below every directory.
        own: The pages of each file that has pages of its own.
        long: The paths whose pages are named with the whole hash (:func:`_long_names`).
    """
    specs: list[_Spec] = []
    digests: dict[str, str] = {}  # the digests of the pages of each directory
    for directory in sorted(children, key=_deepest_first):
        entries = []
        for name, child in sorted(children[directory].items()):
            path = f"{directory}/{name}" if directory else name
            if child is None:
                page = _page_name("dir", path, 1, path in long)
                entries.append(_Entry(f"{name}/", path, None, page, digests[path], below[path]))
            else:
                plans = own.get(path, [])
                page = plans[0].name if plans else ""
                digest = "".join(plan.digest for plan in plans) or f"{child.sha} {child.mode}"
                entries.append(_Entry(name, path, child, page, digest, 1))
        chunks = _dir_chunks(entries)
        parent = _parent(directory)
        above = _page_name("dir", parent, 1, parent in long) if directory else ""
        made = []
        for number, chunk in enumerate(chunks, start=1):
            digest = _digest(
                "dir", directory, f"{number}/{len(chunks)}", str(below[directory]), above,
                *(f"{entry.name}\0{entry.page}\0{entry.digest}" for entry in chunk),
            )
            part = f" (part {number} of {len(chunks)})" if len(chunks) > 1 else ""
            plan = PagePlan(
                _page_name("dir", directory, number, directory in long), "dir", directory,
                number, digest, f"{_dir_title(directory)}{part}",
            )
            made.append(_Spec(
                plan, len(chunks), entries=tuple(chunk), below=below[directory], above=above,
            ))
        digests[directory] = "".join(spec.plan.digest for spec in made)
        specs.extend(made)
    return specs


def _layout(store: KnowledgeStore) -> _Layout:
    """Plan every page of the source in *store*: the pages of the files and of the
    history, then the directories, each before the directory it is in.

    What the pages of the files are planned from is read in one pass each over the
    tables, the changes, the imports and the definitions of the store, never per file.
    """
    rows = store.file_rows()
    tables: dict[str, list[str]] = {}
    for table in store.data_tables():
        tables.setdefault(table.path, []).append(table.name)
    commits = _commits(store)
    paged = [row for row in rows if _has_own_page(row, tables)]
    recent = _last_commits(store, commits, {row.path for row in paged})
    importers = store.importers()
    symbols: dict[str, list[Symbol]] = {row.path: [] for row in paged if _is_long(row)}
    for symbol in store.symbols():
        if symbol.path in symbols:
            symbols[symbol.path].append(symbol)
    children, below = _tree(rows)
    long = _long_names("file", (row.path for row in paged)) | _long_names("dir", children)
    specs: list[_Spec] = []
    own: dict[str, list[PagePlan]] = {}
    for row in paged:
        made = _file_specs(
            row, tables.get(row.path, []), symbols.get(row.path, []),
            _importers(importers, row), recent.get(row.path, ()), long,
        )
        own[row.path] = [spec.plan for spec in made]
        specs.extend(made)
    specs.extend(_history_specs(commits))
    covering = {path: plans[0].name for path, plans in own.items()}
    for spec in _dir_specs(children, below, own, long):
        specs.append(spec)
        covering.update(
            (entry.path, spec.plan.name) for entry in spec.entries if entry.row and not entry.page
        )
    return _Layout(specs, covering, long)


def plan_pages(store: KnowledgeStore) -> list[PagePlan]:
    """Return every page that the source in *store* needs, children first.

    The plan depends on the store alone: the pages of the files in path order, the
    history pages by month, then the directory pages, a directory before the one it
    is in (the root last).  Nothing is read from the memory and nothing is written.

    Args:
        store: The store of the source.
    """
    return [spec.plan for spec in _layout(store).specs]


# ----- what a page says --------------------------------------------------------------


def _span(symbol: Symbol) -> str:
    """The lines of *symbol* as the pages write them: ``L10-L42``, or ``L10`` for one line."""
    if symbol.end_line <= symbol.line:
        return f"L{symbol.line}"
    return f"L{symbol.line}-L{symbol.end_line}"


def _symbol_lines(symbols: list[Symbol]) -> list[str]:
    """One bullet per outermost definition among *symbols* with its lines, followed on
    the same line by the definitions inside it."""
    lines: list[str] = []
    members = 0
    for symbol, depth in zip(symbols, _depths(symbols)):
        span = _span(symbol)
        if depth:
            lines[-1] += f"{',' if members else ':'} `{symbol.name}` {span}"
            members += 1
        else:
            lines.append(f"- `{symbol.qualname}` {symbol.kind} {span}")
            members = 0
    return [_clip(line, 500) for line in lines]


def _outline_lines(symbols: list[Symbol]) -> list[str]:
    """One bullet per definition: its qualified name, kind, lines, signature and the
    first line of its docstring."""
    lines = []
    for symbol in symbols:
        line = f"- `{symbol.qualname}` {symbol.kind} {_span(symbol)}"
        if symbol.signature:
            line += f": `{_clip(symbol.signature, 160)}`"
        if symbol.doc:
            line += f". {_clip(symbol.doc, 200)}"
        lines.append(line)
    return lines


def _sql_name(name: str) -> str:
    """*name* as a quoted sql identifier."""
    return '"' + name.replace('"', '""') + '"'


def _value(value: object) -> str:
    """*value* of an sql row on one line, cut to 60 characters."""
    return "NULL" if value is None else _clip(str(value), 60)


def _profile(store: KnowledgeStore, table: DataTable) -> list[str]:
    """Describe the data *table* in bullets: its size; of each of its first
    :data:`PROFILE_COLUMNS` columns the type, the number of values and of distinct
    values, the smallest and the largest; its first :data:`SAMPLE_ROWS` rows."""
    cut = "; the sql table holds only the first rows or columns" if table.truncated else ""
    lines = [
        f"- sql table `{table.name}` (`{table.label}`): {_count(table.rows, 'row', 'rows')}, "
        f"{_count(len(table.columns), 'column', 'columns')}{cut}"
    ]
    columns = table.columns[:PROFILE_COLUMNS]
    names = [_sql_name(column) for column, _ in columns]
    aggregates = ", ".join(
        f"COUNT({name}), COUNT(DISTINCT {name}), MIN({name}), MAX({name})" for name in names
    )
    source = _sql_name(table.name)
    try:
        stats = store.select(f"SELECT {aggregates} FROM {source}", 1, PROFILE_SECONDS)[1]
        sample = store.select(f"SELECT * FROM {source}", SAMPLE_ROWS, PROFILE_SECONDS)[1]
    except sqlite3.Error as error:  # too slow to profile: its columns are named all the same
        described = ", ".join(f"`{column}` {kind}" for column, kind in columns)
        return [*lines, f"  - columns: {described}; no profile ({error})"]
    for position, (column, kind) in enumerate(columns):
        count, distinct, low, high = stats[0][4 * position:4 * position + 4]
        lines.append(
            f"  - `{column}` {kind}: {_count(count, 'value', 'values')}, {distinct} distinct, "
            f"min {_value(low)}, max {_value(high)}"
        )
    if len(table.columns) > len(columns):
        more = _count(len(table.columns) - len(columns), "more column", "more columns")
        lines.append(f"  - … {more}: `{lookup_hint('outline', table.path)}`")
    for row in sample:
        cells = ", ".join(
            f"{column}={_value(value)}" for (column, _), value in zip(table.columns, row)
        )
        lines.append(f"  - row: {_clip(cells, 400)}")
    return lines


def _content(lines: list[str], first: int, last: int) -> str:
    """Lines *first* to *last* of *lines* as a prompt quotes them: at most
    :data:`PART_LINES` lines and :data:`PROMPT_CHARS` characters, each line after its
    number and cut at :data:`MAX_LINE_CHARS`; a last line says how many lines are left
    out."""
    chunk = lines[first - 1:last]
    shown: list[str] = []
    used = 0
    for offset, line in enumerate(chunk[:PART_LINES]):
        text = f"{first + offset}| {line[:MAX_LINE_CHARS]}"
        used += len(text) + 1
        if used > PROMPT_CHARS:
            break
        shown.append(text)
    if len(shown) < len(chunk):
        shown.append(f"[{len(chunk) - len(shown)} more lines are not shown]")
    return "\n".join(shown)


def _prompt(
    store: KnowledgeStore, subject: str, summary_of: str, sections: str, header: str,
    content: str,
) -> str:
    """The prompt of a page about *subject* whose body begins with *header*."""
    folder = store.get_meta("kind") == "folder"
    return PROMPT.format(
        origin="a folder of files" if folder else "a git repository",
        subject=subject,
        summary_of=summary_of,
        sections=sections,
        budget=max(500, MAX_BODY_BYTES - len(header.encode()) - 200),
        facts=header,
        content=content[:PROMPT_CHARS + OUTLINE_CHARS],
    )


def _file_summary(
    row: FileRow, spec: _Spec, symbols: list[Symbol], tables: list[DataTable], lines: list[str],
) -> str:
    """The summary of a file page written by code: what the file is and what it holds
    (its tables, else its outermost definitions and, when there is one only, the
    definitions in it, else its first line of text)."""
    first, last = spec.ranges[spec.plan.part - 1]
    kind = _kind(row)
    what = f"{kind[:1].upper()}{kind[1:]}{_lines_of(row)}"
    if spec.plan.part > 1:
        what = f"Lines {first}-{last} of `{row.path}`"
    depths = _depths(symbols)
    if tables:
        holds = "tables " + ", ".join(
            f"{table.label} ({table.rows} rows: {', '.join(name for name, _ in table.columns)})"
            for table in tables
        )
    elif symbols:
        outer = [symbol.name for symbol, depth in zip(symbols, depths) if depth == 0]
        inner = [symbol.name for symbol, depth in zip(symbols, depths) if depth == 1]
        holds = ", ".join(outer) + (f": {', '.join(inner)}" if len(outer) == 1 and inner else "")
    else:
        holds = next((line.strip() for line in lines[first - 1:last] if line.strip()), "")
    return _clip(f"{what}: {holds}" if holds else what, SUMMARY_CHARS)


def _file_draft(store: KnowledgeStore, spec: _Spec, row: FileRow, long: set[str]) -> _Draft:
    """Draft a page of the file *row*: the page of the whole file, or of one part of it.

    The header gives the facts of the file, its data tables with their profile or
    the definitions of the part with their lines, on the first page what the file
    imports, what imports it and its last commits, and the lookup commands.  The
    prompt quotes the outline (on the first page that of the whole file, which the
    summary is about) and the numbered lines of the part, which are those of the
    text extracted from a document or a notebook; of a data file its first lines.
    The pages of the paths in *long* are named with the whole hash.
    """
    plan = spec.plan
    first, last = spec.ranges[plan.part - 1]
    tables = store.data_tables(row.path)
    lines = split_lines(store.text_of(row) or "")
    every = store.symbols_of(row.path)
    symbols = [symbol for symbol in every if first <= symbol.line <= last]
    shown = _shown(row.path)
    intro = [
        f"`{shown}`: {_kind(row)}{_lines_of(row)}, {row.size} bytes, blob `{row.sha[:12]}`.",
        *_whole_path(row.path),
    ]
    whole = _page_name("file", row.path, 1, row.path in long)
    if spec.parts > 1 and plan.part == 1:
        spans = ", ".join(f"{n}: L{a}-L{b}" for n, (a, b) in enumerate(spec.ranges, start=1))
        intro.append(
            f"This page is part 1 of {spec.parts}; part N from 2 on is the page "
            f"`{whole}-pN`. Lines of the parts: {spans}."
        )
    elif spec.parts > 1:
        intro.append(
            f"This page is part {plan.part} of {spec.parts}: lines {first}-{last}. "
            f"The file as a whole: page `{whole}`."
        )
    if row.reason:
        intro.append(f"Note of the indexer: {row.reason}.")
    intro.append(f"Directory page: `{spec.above}`.")
    blocks = [" ".join(intro)]
    outline_hint = lookup_hint("outline", shown)
    if tables:
        profile = [line for table in tables for line in _profile(store, table)]
        blocks.append("## Tables\n" + "\n".join(_listing(profile, LISTING_BYTES, outline_hint)))
    elif symbols:
        listed = _listing(_symbol_lines(symbols), LISTING_BYTES, outline_hint)
        blocks.append("## Definitions\n" + "\n".join(listed))
    if plan.part == 1:
        imports = store.imports_of(row.path)
        if imports:
            blocks.append("Imports: " + _clip(", ".join(imports), 400))
        if spec.users:
            users = _clip(", ".join(spec.users), 400)
            blocks.append(f"Imported by ({len(spec.users)}): {users}")
        touched = [
            f"- `{_short(commit.sha)}` {commit.day} {commit.author}: "
            f"{_clip(commit.subject, 100)}"
            for commit in spec.commits
        ]
        if touched:  # a file that is staged and in no commit has none
            blocks.append("## Last changes\n" + "\n".join(touched))
    hints = [
        lookup_hint("read-file", shown, f"{first}-{last}" if spec.parts > 1 else ""),
        outline_hint, lookup_hint("grep", shown), lookup_hint("history", shown),
        *(lookup_hint("sql", f"SELECT * FROM {table.name} LIMIT 20") for table in tables[:3]),
    ]
    blocks.append(_exact(hints))
    header = "\n\n".join(blocks)

    plain = []
    defined = [symbol for symbol in symbols if symbol.kind != "heading"]  # a heading is its line
    if defined:
        outline = _listing(_outline_lines(defined), LISTING_BYTES, outline_hint)
        plain.append("## Outline\n" + "\n".join(outline))
    head = [line[:200] for line in lines[first - 1:last][:FIRST_LINES]]
    if head:
        plain.append("## First lines\n````\n" + "\n".join(head) + "\n````")

    quoted = []
    outlined = every if plan.part == 1 else symbols
    if outlined:
        scope = "the whole file" if spec.parts > 1 and plan.part == 1 else "these lines"
        quoted.append(
            f"Outline of {scope} (each definition with its lines, signature and first "
            "docstring line):\n" + "\n".join(_outline_lines(outlined))[:OUTLINE_CHARS]
        )
    source = f"the text extracted from `{row.path}`" if row.extracted else f"`{row.path}`"
    if tables and lines:
        quoted.append(
            f"First lines of {source}, each after its number:\n"
            + _content(lines, 1, FIRST_LINES)
        )
    elif lines:
        quoted.append(
            f"Lines {first}-{last} of {source}, each after its number:\n"
            + _content(lines, first, last)
        )
    sections = (
        DATA_SECTIONS if tables else TEST_SECTIONS if row.file_class == "test" else FILE_SECTIONS
    )
    subject = f"the file `{row.path}`"
    summary_of = "what data this file holds" if tables else "what this file is and does"
    if plan.part > 1:
        subject += f", lines {first}-{last} (part {plan.part} of {spec.parts})"
        summary_of = f"what lines {first}-{last} of the file hold"
    elif spec.parts > 1:
        subject += (
            f"; the page is part 1 of {spec.parts} and quotes lines {first}-{last}, "
            "but its summary is about the whole file"
        )
    prompt = _prompt(store, subject, summary_of, sections, header, "\n\n".join(quoted))
    summary = _file_summary(row, spec, symbols, tables, lines)
    return _Draft(spec, header, "\n\n".join(plain), summary, prompt)


def _entry_detail(store: KnowledgeStore, entry: _Entry, ledger: dict[str, Page]) -> str:
    """What the page of a directory says of its child *entry*: what it is and the
    summary of its page; of a file without a page of its own, why its content is not
    indexed (if so), what it defines and how it starts; of a file whose page is not
    written, what it is."""
    row = entry.row
    # the page of a child is written before the page of its directory, unless it failed
    written = ledger.get(entry.page)
    if row is None:
        files = _count(entry.files, "file", "files")
        return f"{files}. {written.summary}" if written else f"{files}."
    if written:
        return written.summary
    notes = [f"{_kind(row)}{_lines_of(row)}, {row.size} bytes"]
    if row.reason and row.reason != row.file_class:
        notes.append(row.reason)
    if entry.page:  # a page of its own that is not written: its content is not read here
        return ". ".join(notes)
    text = (store.text_of(row) or "").strip()
    if row.mode == SYMLINK_MODE:
        notes.append(f"symbolic link to {text}")
    elif text:
        names = [symbol.name for symbol in store.symbols_of(row.path)][:12]
        if names:
            notes.append("defines " + ", ".join(names))
        notes.append("starts: " + _clip(" / ".join(text.split("\n")[:3]), 160))
    return ". ".join(notes)


def _dir_draft(store: KnowledgeStore, spec: _Spec, ledger: dict[str, Page]) -> _Draft:
    """Draft a page of a directory: its children with what each is, and the lookup
    commands; the prompt quotes the children uncut."""
    plan = spec.plan
    directory = plan.source
    entries = spec.entries
    details = [_entry_detail(store, entry, ledger) for entry in entries]
    directories = sum(entry.row is None for entry in entries)
    listed = (
        f"{_count(directories, 'directory', 'directories')} and "
        f"{_count(len(entries) - directories, 'file', 'files')}"
    )
    what = "directory"
    if not directory:
        kind = "folder" if store.get_meta("kind") == "folder" else "git repository"
        what = f"root directory of the {kind} `{_cut(store.get_meta('repo'), 4 * PATH_BYTES)}`"
    shown = _shown(directory)
    intro = [
        f"`{shown or '.'}/`: {what}, {_count(spec.below, 'file', 'files')} below it. "
        f"This page lists {listed} directly in it.",
        *_whole_path(directory),
    ]
    if spec.parts > 1:
        intro.append(
            f"It is part {plan.part} of {spec.parts} of the directory, in name order: "
            f"`{_cut(entries[0].name, 40)}` to `{_cut(entries[-1].name, 40)}`."
        )
    if directory:
        intro.append(f"Parent directory page: `{spec.above}`.")
    labels = [f"`{entry.name}`" for entry in entries]
    listing = ["The source holds no file."]
    if entries:  # only the root of a source without a file has no child
        listing = _shared(labels, details, ENTRIES_BYTES)
    hints = [lookup_hint("tree", shown), lookup_hint("grep", shown), lookup_hint("history", shown)]
    header = "\n\n".join([
        " ".join(intro),
        "## Entries\n" + "\n".join(listing),
        _exact(hints) + " `tree` names the page that covers each file.",
    ])
    children = "\n".join(f"- {label}: {detail}" for label, detail in zip(labels, details))
    subject = f"the directory `{_dir_title(directory)}`"
    if spec.parts > 1:
        subject += f", part {plan.part} of {spec.parts} of its children"
    prompt = _prompt(
        store, subject, "what this directory holds", DIR_SECTIONS, header,
        f"Children, one per line (name: what it is):\n{children}",
    )
    names = ", ".join(entry.name for entry in entries) or "the source holds no file"
    part = f" (part {plan.part} of {spec.parts})" if spec.parts > 1 else ""
    summary = _clip(f"Directory {directory or '.'}/{part} with {listed}: {names}", SUMMARY_CHARS)
    return _Draft(spec, header, "", summary, prompt)


def _history_draft(store: KnowledgeStore, spec: _Spec) -> _Draft:
    """Draft a history page: the commits of its month with date, author and subject,
    and the lookup commands; the prompt quotes each commit with its message and the
    files it changed."""
    plan = spec.plan
    commits = spec.commits
    what = "snapshots" if store.get_meta("kind") == "folder" else "commits"
    counted = _count(len(commits), what[:-1], what)
    authors = Counter(commit.author for commit in commits)
    by = ", ".join(f"{author} ({count})" for author, count in authors.most_common(8))
    first, last = commits[0].day, commits[-1].day
    days = f"on {first}" if first == last else f"from {first} to {last}"
    intro = f"`{plan.title}`: {counted} {days} (UTC) by {by}."
    labels = [f"`{_short(commit.sha)}` {commit.day}" for commit in commits]
    details = [f"{commit.subject} ({commit.author})" for commit in commits]
    hints = [lookup_hint("history"), lookup_hint("read", f"commit:{commits[-1].sha}")]
    header = "\n\n".join([
        intro,
        f"## {what.capitalize()}\n" + "\n".join(_shared(labels, details, ENTRIES_BYTES)),
        _exact(hints) + " `read <repo> change:<commit>:<path>` returns the patch of a file.",
    ])
    blocks = [store.get(f"commit:{commit.sha}") for commit in commits]
    quoted = "\n\n".join(_whole_lines(block.text, COMMIT_CHARS) for block in blocks if block)
    subject = f"the {what} of {plan.source}"
    if spec.parts > 1:
        subject += f", part {plan.part} of {spec.parts} (oldest first)"
    prompt = _prompt(
        store, subject, "what changed in this period", HISTORY_SECTIONS, header,
        f"The {what}, oldest first:\n{quoted}",
    )
    subjects = "; ".join(commit.subject for commit in reversed(commits))
    summary = _clip(f"{counted} in {plan.source}: {subjects}", SUMMARY_CHARS)
    return _Draft(spec, header, "", summary, prompt)


def _draft(
    store: KnowledgeStore, spec: _Spec, long: set[str], ledger: dict[str, Page],
) -> _Draft:
    """Draft the page of *spec* from the store; runs in the calling thread."""
    if spec.row is not None:
        return _file_draft(store, spec, spec.row, long)
    if spec.plan.family == "dir":
        return _dir_draft(store, spec, ledger)
    return _history_draft(store, spec)


# ----- a run -------------------------------------------------------------------------


def _over_budget(spent: Callable[[], float] | None, max_budget: float) -> bool:
    """Whether the model calls of the caller have cost *max_budget* dollars or more
    (never without *spent*, or with a budget of 0, which sets no limit)."""
    return spent is not None and 0 < max_budget <= spent()


def _why(failure: Exception) -> str:
    """*failure* on one line of at most 300 characters: its type and its message."""
    return _clip(f"{type(failure).__name__}: {failure}", 300)


def _fail(state: _State, line: str) -> None:
    """Count one page of the run *state* as failed; *line* names it and says why."""
    state.failed += 1
    state.errors.append(line)


def _ask_twice(
    ask: Callable[[str], str], prompt: str, spent: Callable[[], float] | None,
    max_budget: float,
) -> tuple[str, str, str] | None:
    """Ask the model for a page, a second time when the first call fails.  No call is made
    once the budget (:func:`_over_budget`) is reached.

    Returns:
        ``(summary, sections, '')`` of the first reply that has a summary on a
        ``SUMMARY:`` line; ``('', '', why)`` when no call gave one; None when the budget
        was reached before the first call, so that the model was not asked.
    """
    error = ""
    for attempt in range(2):
        if _over_budget(spent, max_budget):
            return ("", "", "budget reached before the retry") if attempt else None
        try:
            # a page is a UTF-8 file: what UTF-8 cannot encode (a lone surrogate) is replaced
            reply = ask(prompt).encode("utf-8", "replace").decode()
        except Exception as failure:  # whatever the model layer raises, code writes the page
            error = _why(failure)
            continue
        found = _SUMMARY_RE.search(reply)
        summary = _clip(found[1].strip(" *_`"), SUMMARY_CHARS) if found else ""
        if found and summary:
            return summary, reply[found.end():].strip(), ""
        error = "the reply has no SUMMARY line"
    return "", "", error


def _is_current(spec: _Spec, state: _State, with_model: bool) -> bool:
    """Whether the page of *spec* needs no writing: it exists, it was generated from the
    same digest, by a model when the run has one, and, a directory page, not before
    the page of one of its children."""
    name = spec.plan.name
    entry = state.ledger.get(name)
    if entry is None or entry.digest != spec.plan.digest or name not in state.existing:
        return False
    if with_model and not entry.model:
        return False
    children = [state.ledger.get(child.page) for child in spec.entries if child.page]
    return all(child is None or child.written <= entry.written for child in children)


def _publish(
    store: KnowledgeStore, memory: MemoryDir, state: _State, draft: _Draft,
    reply: tuple[str, str, str], model: str,
) -> None:
    """Write the page of *draft* and record it in the ledger.

    The page is written once, into a file of at most ``MAX_PAGE_BYTES`` bytes: its body
    gets the bytes that the frontmatter of the file leaves.  It replaces the page that
    the run read (``draft.stored``) and no other: a page that another writer stored
    since stays as it is, and so does one whose bytes are not UTF-8, which are never the
    text that was read.  The ledger entry of the page is taken back, by an empty digest,
    before the file is touched, and the new entry is stored after it, so that no entry
    vouches for a file that it does not describe.  A page that cannot be written or
    recorded is counted as failed, and the next run writes it.

    Args:
        store: The store of the source.
        memory: The memory of the source.
        state: The run, which counts the page as written or as failed.
        draft: The page.
        reply: ``(summary, sections, error)`` of the model (:func:`_ask_twice`); all
            empty when the run has no model.  What the model did not write, code did.
        model: The model that wrote the reply; ``''`` records a page written by code,
            which a later run with a model writes again.
    """
    summary, sections, error = reply
    plan = draft.spec.plan
    summary = _cut(summary or draft.summary, SUMMARY_BYTES)
    entry = Page(
        plan.name, plan.family, plan.source, plan.part, plan.digest, summary,
        "" if error else model, _now(),
    )
    old = state.ledger.get(plan.name)
    now = now_iso()
    extra = {"writer": WRITER, "sources": _shown(plan.source) or ".", "verified": now}
    try:
        # the frontmatter that ``MemoryDir.write`` will store: the keys of the stored page,
        # then those of this write.  A uuid and this time stand in, byte for byte, for the
        # uuid and the time of creation that it gives a new page and for the time of the write
        frontmatter = {
            "uuid": str(uuid4()), "created": now, **split_frontmatter(draft.stored)[0], **extra,
            "title": plan.title, "summary": summary, "updated": now,
        }
        room = MAX_PAGE_BYTES - len(render_page(frontmatter, "").encode())
        if room < len(_CUT_MARK.encode()):
            raise ValueError(
                "the frontmatter of the stored page leaves no room for a body; delete the page"
            )
        body = _fit(draft.header, sections or draft.plain, min(MAX_BODY_BYTES, room))
        if old:
            store.put_page(replace(old, digest=""))
        memory.write(
            plan.name, body, title=plan.title, summary=summary, extra=extra,
            expected=draft.stored,
        )
        store.put_page(entry)
    except PageChangedError:
        _fail(
            state, f"{plan.name} changed while it was being written (or is not UTF-8: then "
            "delete it); the next run looks at it again",
        )
        return
    except Exception as failure:  # this page alone fails: the run goes on
        _fail(state, f"{plan.name}: {_why(failure)}")
        return
    state.ledger[plan.name] = entry
    state.existing.add(plan.name)
    if error:
        _fail(state, f"{plan.name}: {error}")
    else:
        state.written += 1


def _ask_and_tell(
    ask: Callable[[str], str], draft: _Draft, spent: Callable[[], float] | None,
    max_budget: float, ended: SimpleQueue[_Draft],
) -> tuple[str, str, str] | None:
    """Ask the model for the page of *draft* (:func:`_ask_twice`); runs in a worker of the
    pool.  When the call has ended, with a reply or with an exception, the worker puts
    *draft* into *ended*, which so holds the pages in the order in which their calls
    ended."""
    try:
        return _ask_twice(ask, draft.prompt, spent, max_budget)
    finally:
        ended.put(draft)


def _publish_ended(
    store: KnowledgeStore, memory: MemoryDir, state: _State,
    running: dict[str, Future[tuple[str, str, str] | None]], ended: SimpleQueue[_Draft],
    model: str, least: int,
) -> None:
    """Publish the pages whose model calls have ended, in the order in which the calls
    ended (*ended*, :func:`_ask_and_tell`): the run waits until *least* of the *running*
    calls have ended, and takes every other call that has ended by then.

    A page whose call was not made, because the budget was reached, waits for the next
    run, and the run starts no other page.  A call that gave no usable reply adds one to
    the pages that failed in a row, and a usable reply ends the row, whether or not its
    page could be stored.  At :data:`FAILED_IN_A_ROW` the model is taken to be down: the
    run starts no other page, whatever the calls that are still in flight give.
    """
    while True:
        try:
            draft = ended.get(block=least > 0)
        except Empty:
            return
        least -= 1
        reply = running.pop(draft.spec.plan.name).result()
        if reply is None:
            state.pending += 1
            state.stopped = True
            continue
        _publish(store, memory, state, draft, reply, model)
        state.misses = state.misses + 1 if reply[2] else 0
        if state.misses >= FAILED_IN_A_ROW:
            state.stopped = state.down = True


def _ours(memory: MemoryDir, name: str) -> str:
    """The text of the page *name* of *memory* when the generator wrote it, which the
    writer in its frontmatter tells; ``''`` for the page of another writer."""
    page = memory.read(name)
    return page.raw if page.frontmatter.get("writer") == WRITER else ""


def _remove(memory: MemoryDir, name: str) -> bool:
    """Delete the page *name* of *memory* when the generator wrote it.  Nothing is deleted
    where no page file is (nothing has the name, or a directory or a link has it; or
    another writer deleted the page after it was read here), and the page of another
    writer stays.

    Returns:
        Whether the page was deleted.

    Raises:
        PageChangedError: When the bytes of the page are not UTF-8: they are no text
            whose writer can be told, wherever the damage is.  And when another writer
            stored a page after the page of the generator was read here.  The page
            stays.
    """
    try:
        stored = read_page_bytes(memory.page_path(name)).decode()
    except UnicodeDecodeError as damage:
        raise PageChangedError(f"Page {name} is not UTF-8.") from damage
    except (OSError, ValueError):  # no page file has the name
        return False
    if split_frontmatter(stored)[0].get("writer") != WRITER:
        return False
    try:
        memory.delete(name, expected=stored)
    except FileNotFoundError:  # nor does one now: the page was deleted meanwhile
        return False
    return True


def _delete_gone(
    store: KnowledgeStore, memory: MemoryDir, state: _State, wanted: set[str],
) -> int:
    """Delete the generated pages that no plan wants any more, because their source is
    gone: the page from the memory first, then its entry from the ledger.  A page is a
    generated one by its ledger entry, else by its name.  What happens to it is decided
    on what the memory holds when its turn comes, not when the run began
    (:func:`_remove`): a page that is not there, and one that another writer wrote, is
    not deleted and loses its ledger entry all the same.  So does a page whose bytes are
    not UTF-8, and a page of the generator that another writer stores again while it is
    deleted; these the run counts as failed: it says that the page is to be deleted by
    hand when its bytes are not UTF-8, and so does every later run.

    Returns:
        The number of pages that this run deleted from the memory.
    """
    deleted = 0
    for name in sorted((state.existing | state.ledger.keys()) - wanted):
        entry = state.ledger.get(name)
        if not (entry.family in FAMILIES if entry else is_generated(name)):
            continue  # a hand-written page, or the ledger entry of one
        try:
            deleted += _remove(memory, name)
        except PageChangedError:
            _fail(
                state, f"{name} changed while it was being deleted (or is not UTF-8: then "
                "delete it); the next run looks at it again",
            )
        if entry:
            del state.ledger[name]
            store.delete_page(name)
    return deleted


def _cover(store: KnowledgeStore, layout: _Layout, ledger: dict[str, Page]) -> None:
    """Record for every file the page that covers it, once that page is written."""
    files: dict[str, list[str]] = {}
    for row in store.file_rows():
        page = layout.covering.get(row.path, "")
        if page in ledger and row.page != page:
            files.setdefault(page, []).append(row.path)
    for page, paths in files.items():
        store.set_file_page(page, paths)


def _wave(spec: _Spec) -> int:
    """The wave in which the page of *spec* is written: the pages of the files and of
    the history are one wave (-1), the directories of one depth the next ones."""
    source = spec.plan.source
    if spec.plan.family != "dir":
        return -1
    return source.count("/") + 1 if source else 0


def generate(
    store: KnowledgeStore,
    memory: MemoryDir,
    ask: Callable[[str], str] | None,
    *,
    model: str = "",
    workers: int = PAGE_WORKERS,
    limit: int = 0,
    spent: Callable[[], float] | None = None,
    max_budget: float = 0.0,
) -> PageRun:
    """Write the pages of the source in *store* into *memory* and bring the ledger up to date.

    Plans the pages (:func:`plan_pages`), deletes the generated pages whose source
    is gone, leaves alone the pages whose ledger entry has the digest of the plan,
    and writes the others: the pages of the files and of the history first, then the
    directories from the deepest up, since a directory page quotes the summaries of
    its children.  A directory page is also written again when the page of one of
    its children was written after it.  Last, every file is given the page that
    covers it (``files.page``).

    The prompts are built and the pages and ledger entries are written in the
    calling thread; only the model calls run in a pool of *workers* threads, so
    *ask* must be safe to call from several threads.  An interrupted run loses the
    calls in flight and nothing else: the next run goes on from the ledger.

    The last thing that the run does before it starts the model call of a page is to
    publish the pages of the calls that have ended by then, in the order in which they
    ended: also of those that ended while it drafted the page.  Once
    :data:`FAILED_IN_A_ROW` calls in a row, in that order, have given no usable reply,
    the model is taken to be down: the run starts no other page and leaves them
    ``pending``.  The calls in flight then end and their pages are published; a reply
    among them does not start the run again.

    Args:
        store: The store of the source, indexed.
        memory: The memory directory of the source.
        ask: One model call, prompt to reply; None writes every page from the store
            alone (facts, outline, first lines, children), and such a page is written
            again by a later run that has a model.  A call that raises, or whose
            reply has no summary on a ``SUMMARY:`` line, is made once more unless the
            budget is reached; after a second failure the page is written by code and
            counted in ``failed``.
        model: The name of the model behind *ask*, recorded in the ledger.
        workers: Model calls that run at once.
        limit: Most pages to write in this run; 0 writes all.
        spent: The dollars that the model calls of the caller cost so far; called from
            the calling thread and, before every call, from the workers.
        max_budget: With *spent*: no call is started once ``spent()`` has reached it;
            0 sets no limit.  The call that reaches it may go beyond it, and the calls
            that are in flight then, at most ``workers - 1``, end and their pages are
            written: the run can cost more than *max_budget* by what these cost.  The
            other pages are ``pending``.

    Returns:
        What the run did.
    """
    started = time.monotonic()
    before = spent() if spent else 0.0
    layout = _layout(store)
    state = _State({page.name: page for page in store.pages()}, set(memory.page_names()))
    deleted = _delete_gone(store, memory, state, {spec.plan.name for spec in layout.specs})
    name = (model or "model") if ask else ""
    ended: SimpleQueue[_Draft] = SimpleQueue()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for _, wave in groupby(layout.specs, key=_wave):
            running: dict[str, Future[tuple[str, str, str] | None]] = {}
            for spec in wave:
                if _is_current(spec, state, ask is not None):
                    state.unchanged += 1
                    continue
                if len(running) >= max(1, workers):  # the cost of a call that ended counts
                    _publish_ended(store, memory, state, running, ended, name, 1)
                state.stopped = (
                    state.stopped or 0 < limit <= state.started
                    or _over_budget(spent, max_budget)
                )
                if state.stopped:
                    state.pending += 1
                    continue
                page = spec.plan.name
                try:
                    stored = _ours(memory, page) if page in state.existing else ""
                    if page in state.existing and not stored:
                        _fail(
                            state, f"{page} exists and was not written by the generator; "
                            "rename or delete it",
                        )
                        continue
                    draft = replace(
                        _draft(store, spec, layout.long, state.ledger), stored=stored,
                    )
                except Exception as failure:  # this page alone fails: the run goes on
                    _fail(state, f"{page}: {_why(failure)}")
                    continue
                # every call that has ended by now counts, whether the pool is full or not,
                # and the run looks at them last of all, with the page drafted: the model
                # may be down
                _publish_ended(store, memory, state, running, ended, name, 0)
                if state.stopped:
                    state.pending += 1
                    continue
                state.started += 1
                if ask is None:
                    _publish(store, memory, state, draft, ("", "", ""), "")
                else:
                    running[page] = pool.submit(
                        _ask_and_tell, ask, draft, spent, max_budget, ended,
                    )
            _publish_ended(store, memory, state, running, ended, name, len(running))
    if state.down:
        state.errors.append(
            f"the model failed for {FAILED_IN_A_ROW} pages in a row: the run stopped "
            "asking and left the other pages pending"
        )
    _cover(store, layout, state.ledger)
    return PageRun(
        state.written, state.unchanged, deleted, state.failed, state.pending,
        (spent() - before) if spent else 0.0, time.monotonic() - started, name,
        tuple(state.errors),
    )


def format_run(run: PageRun) -> str:
    """Return the outcome of a :func:`generate` run as the text a tool hands to its caller.

    The failed pages are listed, a long list cut; the line that says that the run stopped
    because the model kept failing follows them, whatever their number.

    Args:
        run: The outcome.
    """
    lines = [
        f"pages written: {run.written}, unchanged: {run.unchanged}, deleted: {run.deleted}, "
        f"failed: {run.failed}, pending: {run.pending}",
        f"model: {run.model or 'none (pages written by code)'}; cost ${run.cost:.4f}; "
        f"{run.seconds:.1f} s",
    ]
    if run.failed:
        lines.append(
            "failed pages, which the next run tries again (one whose model call failed was "
            "written by code):"
        )
        lines.extend(_listed(list(run.errors[:run.failed])))
    lines.extend(f"  {line}" for line in run.errors[run.failed:])
    if run.pending:
        lines.append(
            "pending pages were not attempted (budget or limit reached, or the model kept "
            "failing): run again"
        )
    return "\n".join(lines)


# ----- hand-written pages -------------------------------------------------------------


def _sources_key(name: str) -> str:
    """The meta key under which the store keeps the files that the hand-written page
    *name* was written from, as JSON ``{path: 'blob id, a space, file mode'}``."""
    return f"page_sources:{name}"


def _declared_key(name: str) -> str:
    """The meta key under which the store keeps the ``sources`` that the hand-written
    page *name* declared when it was recorded, joined as :func:`_split` reads them."""
    return f"page_declared:{name}"


def is_recorded(store: KnowledgeStore, name: str, sources: str) -> bool:
    """Whether the ledger holds the hand-written page *name* as a page of these
    comma-separated *sources* (:func:`record_curated`): not a page that was never
    recorded, and not one whose record is of an earlier text that declared others."""
    declared = ", ".join(_split(sources))
    return store.page(name) is not None and store.get_meta(_declared_key(name)) == declared


def _fingerprint(store: KnowledgeStore, sources: str) -> dict[str, str]:
    """``{path: 'blob id, a space, file mode'}`` of the files that the comma-separated
    *sources* name now."""
    return {
        row.path: f"{row.sha} {row.mode}"
        for source in _split(sources) for row in select_files(store, source)
    }


def record_curated(store: KnowledgeStore, name: str, sources: str) -> str:
    """Record the hand-written page *name* in the ledger with the state of its sources.

    The ledger entry (family ``curated``) keeps the sources that name files and
    their digest (``git_knowledge_lookup.source_digest``); the store also keeps the
    blob id and the mode of every file they name, by which :func:`stale` tells later
    which files changed.  Nothing is recorded under the name of a generated page
    (:func:`is_generated`): those names are the generator's.

    Args:
        store: The store of the source.
        name: The page name.
        sources: Comma-separated: paths of files, directories or globs below the root
            of the source.  Anything else (a URL, a path that names no file) is not
            tracked.

    Returns:
        ``''``, or a warning: the sources that are not tracked, or that *name* is the
        name of a generated page.
    """
    if is_generated(name):
        return (
            f"warning: {name} is the name of a generated page ({PAGE_PREFIX}*) and is not "
            "recorded as hand-written"
        )
    declared = _split(sources)
    known = [source for source in declared if select_files(store, source)]
    tracked = ", ".join(known)
    digest = source_digest(store, tracked) if known else ""
    store.put_page(Page(name, "curated", tracked, 0, digest, "", "", _now()))
    store.set_meta(**{
        _sources_key(name): json.dumps(_fingerprint(store, tracked)),
        _declared_key(name): ", ".join(declared),
    })
    unknown = [source for source in declared if source not in known]
    if not unknown:
        return ""
    return (
        f"warning: these sources of {name} name no file of the source and are not tracked: "
        + ", ".join(unknown)
    )


def _changed_sources(store: KnowledgeStore, entry: Page) -> list[str]:
    """The files among the sources of the hand-written page *entry* that are not as they
    were when the page was recorded, each with what happened to it.  A file recorded by
    its blob id alone (before the modes were recorded) counts as it is when its blob is
    the same."""
    old: dict[str, str] = json.loads(store.get_meta(_sources_key(entry.name)) or "{}")
    new = _fingerprint(store, entry.source)
    changed = []
    for path in sorted(old.keys() | new.keys()):
        if path not in old:
            changed.append(f"{path} (added)")
        elif path not in new:
            changed.append(f"{path} (removed)")
        elif new[path] != old[path] and not new[path].startswith(f"{old[path]} "):
            changed.append(f"{path} (changed)")
    return changed


def stale(store: KnowledgeStore, memory: MemoryDir) -> str:
    """Report the pages of *memory* that no longer match the source in *store*.

    Four lists, each after its count:

    - the generated pages to write: plans without a ledger entry or with another
      digest (:func:`generate` writes them);
    - the hand-written pages whose sources changed since they were recorded
      (:func:`record_curated`), each with the files that changed, were added or
      were removed;
    - the hand-written pages seen for the first time that name ``sources`` in their
      frontmatter: their sources are recorded now, so a later change is reported;
    - the ledger entries whose page is no longer in the memory, which are removed
      from the ledger (a generated one is written again by the next run).

    Args:
        store: The store of the source.
        memory: The memory directory of the source.
    """
    names = set(memory.page_names())
    removed = [page.name for page in store.pages() if page.name not in names]
    for name in removed:
        store.delete_page(name)
    ledger = {page.name: page for page in store.pages()}
    pending = [
        f"{plan.name} ({plan.title})" for plan in plan_pages(store)
        if plan.name not in ledger or ledger[plan.name].digest != plan.digest
    ]
    changed = []
    recorded = []
    for name in sorted(names):
        if is_generated(name):
            continue
        entry = ledger.get(name)
        if entry is not None:
            files = _changed_sources(store, entry)
            if files:
                changed.append(f"{name}: " + ", ".join(_listed(files, "")))
            continue
        sources = str(memory.read(name).frontmatter.get("sources") or "")
        if sources:
            warning = record_curated(store, name, sources)
            recorded.append(f"{name} ({warning})" if warning else name)
    return "\n".join([
        f"generated pages to write: {len(pending)}",
        *_listed(pending),
        f"hand-written pages whose sources changed: {len(changed)}",
        *_listed(changed),
        f"hand-written pages whose sources are recorded from now on: {len(recorded)}",
        *_listed(recorded),
        f"ledger entries removed because their page is gone: {len(removed)}",
        *_listed(removed),
    ])


# ----- does a search find the pages ---------------------------------------------------


def check_memory(store: KnowledgeStore, tools: MemoryTools, slug: str, samples: int = 40) -> str:
    """Measure whether a search of the memory finds the page that covers a file.

    Takes *samples* files, the same ones for the same snapshot (the sample is seeded
    by the head of the store), and of each file one public definition if it has one.
    For each file three searches of the memory *slug* are made: its path, the name
    of the definition alone, and the first line of the docstring of the definition.
    A search finds the file when a page of the file (``files.page``, or another part
    of a file that has several pages) is among its first :data:`CHECK_TOP` results.

    Args:
        store: The store of the source.
        tools: The memory tools that hold the memory of the source.
        slug: The name of that memory in *tools*.
        samples: Files to check.

    Returns:
        The recall of each kind of search, the total, and every miss with the page
        that should have been found.

    Raises:
        ValueError: When *tools* holds no memory called *slug*.
    """
    rows = store.file_rows()
    rng = random.Random(store.get_meta("head"))
    chosen = rng.sample(rows, min(samples, len(rows)))
    parts: dict[str, set[str]] = {}
    for page in store.pages("file"):
        parts.setdefault(page.source, set()).add(page.name)
    asked: Counter[str] = Counter()
    found: Counter[str] = Counter()
    misses = []
    for row in chosen:
        probes = [("path", row.path)]
        public = [s for s in store.symbols_of(row.path) if not s.name.startswith("_")]
        if public:
            symbol = rng.choice(public)
            probes.append(("name", symbol.name))
            if symbol.doc:
                probes.append(("docstring", symbol.doc))
        pages = parts.get(row.path, set()) | {row.page}
        for kind, query in probes:
            hits = [hit.name.rpartition("/")[2] for hit in tools.search(query, CHECK_TOP, slug)]
            asked[kind] += 1
            if pages.intersection(hits):
                found[kind] += 1
            else:
                expected = row.page or "a page (no page covers the file yet)"
                misses.append(
                    f"{kind} {query!r} of {row.path}: expected {expected}, "
                    f"found {', '.join(hits) or 'nothing'}"
                )
    total = sum(asked.values())
    return "\n".join([
        f"checked {len(chosen)} of {len(rows)} files with {total} searches of the memory {slug}",
        *(
            f"{kind}: {found[kind]} of {count} found in the first {CHECK_TOP} results"
            for kind, count in asked.items()
        ),
        f"recall: {sum(found.values())} of {total}",
        f"misses: {len(misses)}",
        *_listed(misses),
    ])

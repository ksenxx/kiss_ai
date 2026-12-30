# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Agent tools over one or more memoryfields: search, pull, read, write, list, delete.

Pass the bound methods of :class:`MemoryTools` to ``KISSAgent.run(tools=...)``
and append :meth:`MemoryTools.protocol` to the system prompt. Every search
first runs an incremental index sync, so pages written by any process (the
agent, a human in an editor, a sync script) are searchable without a
separate reindex, and indexes again the pages it finds changed since (a
large memory is gone through only now and then).  A search waits for that
sync :data:`SYNC_SECONDS` at most: one that takes longer goes on in the
background, and the search finds what is indexed by then.  A write indexes
the page it wrote at once and names the pages that nearly duplicate it, and stamps
the page with its provenance (the writing task, the kind of writer, when an
agent last verified it); a delete removes the page's row at once.

A :class:`MemoryTools` serves a *general* memory (its ``root`` directory)
plus any number of *domain* memories, each a sub-directory ``root/<name>``
with its own pages and index -- for example the memory of the repository the
agent works in.  Page names carry the memory: ``<page>`` is a page of the
general memory, ``<memory>/<page>`` a page of that domain memory.
"""

import functools
import hashlib
import importlib
import logging
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from kiss.core import config as config_module
from kiss.core import guest, tool_interrupt, user_context
from kiss.core.memoryfield.index import Embedder, SearchHit, VectorIndex, embedding_text
from kiss.core.memoryfield.pages import (
    AGENT,
    MAX_PAGE_BYTES,
    MemoryDir,
    evidence_time,
    is_valid_page_name,
    read_page_bytes,
)
from kiss.core.memoryfield.rerank import (
    RERANK_POOL,
    Reranker,
    default_reranker,
    fused_order,
    fused_scores,
)
from kiss.core.memoryfield.statements import statement_text, statement_texts

logger = logging.getLogger(__name__)

MEMORY_PROTOCOL = """\
## Memory
You have a persistent memory: a directory of short Markdown pages with a semantic
search index. Follow this protocol:
1. The pages most relevant to the task are already listed at the end of the
   task message ("Memory pages relevant to this task", name, date last
   verified and summary): read the ones you need with `memory_pull` or
   `memory_read`; call `memory_search` only for a sub-topic that list does
   not cover. When a page verified within the last 30 days answers a factual
   question, re-verify only the facts that change (prices, versions, dates)
   on at most three sites.
2. While working, record durable knowledge with `memory_write`: facts you had to
   look up, user preferences, project conventions, root causes of bugs, what
   worked and what did not. One topic per page, under ~8 KB, with source URLs or
   file paths so the fact can be re-verified later. Prefer updating an existing
   page over creating a near-duplicate.
3. Do not store secrets, credentials or raw transcripts. Delete pages that turn
   out to be wrong or obsolete with `memory_delete`. Per-round or per-session
   working notes (review round N findings, fix lists, progress) are not durable
   knowledge: keep them in the `PROGRESS.md` of your scratch dir, not in memory.
4. When search results look redundant or outdated, call `memory_refresh`: it
   re-indexes pages edited outside the agent and lists near-duplicate and stale
   pages. Merge duplicates with `memory_write` + `memory_delete`, and re-verify
   or delete stale pages.
"""

DOMAINS_PROTOCOL = """\
5. You have several memories. A page of the general memory is named `<page>`; a
   page of a domain memory is named `<memory>/<page>`, and `memory_search`,
   `memory_pull`, `memory_list` and `memory_refresh` cover every memory unless
   `memory=` narrows them (`general` is the general memory). Domain memories:
{domains}
   Store what you learn about a domain in its memory (for a repository: its
   code, architecture, conventions, root causes of its bugs) and keep the
   general memory for user preferences and lessons that cross domains.
"""

GENERAL = "general"
"""The ``memory=`` value that narrows a tool to the general memory."""

WRITERS = (AGENT, "consolidation", "quiz")
"""Who writes pages through a :class:`MemoryTools` (the ``writer`` frontmatter
key): an agent, which holds the evidence for what it writes, or a
maintenance job, which rewrites pages without verifying their facts."""

# memory_write names up to DUPLICATE_PAGES pages of the same memory whose
# page embedding is at least this similar to the page it wrote (the default
# threshold of memory_refresh).
DUPLICATE_THRESHOLD = 0.9
DUPLICATE_PAGES = 3
# Longest memory_write waits for the embedding of the page it wrote.
WRITE_INDEX_SECONDS = 10.0

# Characters of the matching statement memory_search prints under a hit.
STATEMENT_CHARS = 240

# Longest the sync before a search spends, per memory, on pages that are
# indexed and only lack statement vectors (all of them right after an
# upgrade): the rest waits for later searches or a memory_refresh, and the
# search ranks by page embeddings meanwhile.
BACKFILL_SECONDS = 5.0

# Longest a search waits, per memory, for the sync before it.  A memory that
# got many pages at once (a copy from another machine, a first search with
# another embedding model) is embedded for minutes: 8 of them for 9,231 pages
# on 2026-12-29, before the first model call of a task.  Such a sync goes on
# in the background and the search finds what is indexed by then.
SYNC_SECONDS = 10.0
# What a search prints while a sync of one of its memories goes on.
INDEXING_NOTE = (
    "[The search index of these memories is still being built: {memories}. Pages it "
    "does not hold yet are missing here; search again in a few minutes.]"
)

# Times a search indexes the pages it found by a row that is no longer the
# page (rewritten or deleted since, between two passes over a large memory)
# and searches again, before it leaves out the hits that still are: a page
# saved again during each of its embedding requests never comes in line.
STALE_ROUNDS = 3

_MARKUP_RE = re.compile(r"</?(title|parameter|summary|invoke)\b", re.IGNORECASE)
"""Tool-call markup that leaked into a title or summary."""

_EPHEMERAL_NAME_RE = re.compile(r"(^|-)(round|session|iteration|pass)-?\d+(-|$)")
"""Page names such as ``muse-auth-round4-review`` or ``server-fixes-round-7``
are per-round working notes (36 of 260 pages in the 2026-09-19 audit)."""

# Cap on characters returned by memory_pull so a broad query cannot flood the context.
PULL_CHAR_LIMIT = 24_000

# Pages listed in the block :meth:`MemoryTools.recall` appends to a task.
RECALL_PAGES = 5
# Characters of the task text embedded as the recall query; a longer
# task keeps its head and its tail (a continuation puts the actual task
# after the previous session's summary).
RECALL_QUERY_CHARS = 4_000
RECALL_HEADING = "# Memory pages relevant to this task"
# Generated pages (``VectorIndex.search(generated=True)``) listed after those, apart.  A
# source that ``/git_extract_knowledge`` indexed has one per file and directory; in one
# list with the others, those of a repository of 21,326 files took 75 of the 400 places
# that 80 tasks gave to pages agents wrote (measured 2026-12-28, reranker on).
RECALL_GENERATED_PAGES = 3
RECALL_GENERATED_HEADING = (
    "Generated pages of the files, directories and history that match (facts read from the "
    "source by /git_extract_knowledge):"
)


def recall_query(task: str) -> str:
    """Return the part of *task* embedded as the recall query: all of it, or its head and tail."""
    if len(task) <= RECALL_QUERY_CHARS:
        return task
    half = RECALL_QUERY_CHARS // 2
    return task[:half] + "\n...\n" + task[-half:]


def _job_note(frontmatter: dict[str, Any]) -> str:
    """The mark of a page last written by a maintenance job, ``""`` for an agent's page."""
    writer = str(frontmatter.get("writer") or AGENT)
    return "" if writer == AGENT else f" [written by a {writer} job]"


def _recall_line(hit: SearchHit) -> str:
    """The line of *hit* in a recall block: name, date last verified, title and summary.

    One line whatever the frontmatter holds: a line break is written as a space,
    and one that ends the line is dropped (the title of a generated page may be
    a file's path with one in it, and a YAML block scalar may end with one).
    """
    verified = evidence_time(hit.frontmatter)[1][:10]
    line = f"- `{hit.name}`"
    if verified:
        line += f" ({verified})"
    line += f": {hit.title}"
    if hit.summary:
        line += f" — {hit.summary}"
    return " ".join((line + _job_note(hit.frontmatter)).splitlines())


def _utc_date(value: object) -> date | None:
    """The UTC day of a frontmatter date or timestamp (no zone: UTC), ``None`` for anything else.

    Anything else is a value that is no ISO 8601 date, or a time whose
    offset puts its UTC day outside the years 1 to 9999
    (``9999-12-31T23:30:00-02:00``), which the conversion cannot hold.
    """
    try:
        moment = datetime.fromisoformat(str(value or ""))
        return (moment if moment.tzinfo is None else moment.astimezone(UTC)).date()
    except (ValueError, OverflowError):
        return None


def _import_numpy() -> None:
    """Import numpy on the calling thread, whole, before a worker that needs it starts.

    The index imports numpy when it first writes a row or searches, and
    those run on worker threads that go on after their task thread was
    stopped.  An import still running in the background then shows the
    rest of the process a half-made ``numpy`` in ``sys.modules`` (code
    that looks there without the import lock fails on it), so the task
    thread imports it first.  A Stop is held back for the import: one
    that ended it half-way would leave extension modules that cannot be
    loaded a second time.
    """
    tool_interrupt.call_without_injection(importlib.import_module, "numpy")


_SYNCS: dict[Path, "_Sync"] = {}
"""The sync that the searches of this process wait for, of each index file, by the file's path."""
_SYNCS_LOCK = threading.Lock()
"""Held to change ``_SYNCS``, and for the ``waiters`` and the ``error`` of a :class:`_Sync`."""


class _Sync(threading.Thread):
    """The sync of one index before a search, on a thread of its own.

    A search waits for it :data:`SYNC_SECONDS` at most
    (:func:`_sync_for_search`).  After that the sync goes on in the
    background, on this daemon thread, which process exit does not wait
    for: a build that is cut keeps the batches it wrote.  The searches of
    several tasks wait for the same sync of an index file, so they embed a
    page once; beside it only cancelled syncs run, each to the end of its
    current batch.

    Args:
        index: The index to sync.
        cancel: The ``cancel`` of the search that starts the sync.  It is
            set when that search is stopped, or one of its workers fails,
            while it waits for them: the sync is cancelled then and
            starts no further embedding batch.
    """

    def __init__(self, index: VectorIndex, cancel: threading.Event) -> None:
        super().__init__(name="memory-sync", daemon=True)
        self.index = index
        self.cancel = cancel
        self.started = time.monotonic()
        self.waiters: list[threading.Event] = []  # the ``cancel`` of each search that waits now
        self.error: Exception | None = None
        self.in_background = False  # a search went on without it (:func:`_sync_for_search`)

    def run(self) -> None:
        """Sync the index as far as that is cheap, keep what that raised and leave ``_SYNCS``.

        The pass over the whole directory, which finds the pages changed by
        something other than the memory tools, is made when
        :meth:`VectorIndex.full_pass_due` says so: before every search of a
        small memory, now and then in one of a million pages.  A failure
        is raised to the searches that wait for the sync
        (:func:`_sync_for_search`).  When none of them has a reader left
        (no search waits, or each one that does was stopped by then) it
        is logged instead, for a guest without the text of the error
        (:func:`kiss.core.user_context.log_failure`).  The next search
        starts a sync again.
        """
        index = self.index
        try:
            names = None if index.full_pass_due() else ()
            index.sync(cancel=self.cancel, names=names, backfill_seconds=BACKFILL_SECONDS)
        except Exception as error:
            with _SYNCS_LOCK:
                self.error = error
                heard = not all(cancel.is_set() for cancel in self.waiters)
            if not heard:
                user_context.log_failure(
                    logger, "The index of the memory %s was not brought up to date",
                    index.memory.root,
                )
        finally:
            with _SYNCS_LOCK:
                if _SYNCS.get(index.path) is self:
                    del _SYNCS[index.path]


def _syncing(index: VectorIndex) -> bool:
    """Whether a sync of the file of *index* goes on in the background in this process.

    That is a sync a search went on without (:func:`_sync_for_search`), whose
    pages that search may lack.  A sync that every search which found it still
    waits for is none: the search of another task, which started it a moment
    ago, hides no page from a search that waited for the sync before it (three
    sub-agents started together were each told that the index of an empty
    memory was still being built).
    """
    sync = _SYNCS.get(index.path)
    return sync is not None and sync.in_background and sync.is_alive()


def _sync_for_search(index: VectorIndex, cancel: threading.Event) -> None:
    """Bring *index* in line with its pages before a search, in :data:`SYNC_SECONDS` at most.

    The search waits for the sync under way of the index file
    (:class:`_Sync`), which is started here when there is none, until that
    sync is ``SYNC_SECONDS`` old, and then goes on without it: a sync that
    old is in the background, and a search that finds it there does not
    wait at all.  The search that leaves a sync marks it so
    (``in_background``, what :func:`_syncing` tells).  A cancelled sync
    (:class:`_Sync`) brought the index in line for nobody: a search that
    finds it, or that waited for it, starts its own.

    Args:
        index: The index to sync.
        cancel: The ``cancel`` of the calling search (see :class:`_Sync`);
            once it is set no sync is started.

    Raises:
        Exception: What the sync raised, when it failed before the search left it.
    """
    deadline = time.monotonic() + SYNC_SECONDS
    while not cancel.is_set():
        with _SYNCS_LOCK:
            sync = _SYNCS.get(index.path)
            if sync is None or sync.cancel.is_set():
                sync = _Sync(index, cancel)
                sync.start()
                _SYNCS[index.path] = sync
            sync.waiters.append(cancel)
        sync.join(max(0.0, min(deadline, sync.started + SYNC_SECONDS) - time.monotonic()))
        with _SYNCS_LOCK:
            sync.waiters.remove(cancel)
            error = sync.error
        if error is not None:
            raise error
        if sync.is_alive():
            sync.in_background = True
            return
        if not sync.cancel.is_set():
            return


def _index_and_compare(index: VectorIndex, name: str, compare: bool) -> list[tuple[str, float]]:
    """Index page *name* now; with *compare*, return the pages of *index* that nearly duplicate it.

    Only *name* is synced (the row of a page that was deleted goes), so
    another page deleted since the last search still has its row: the
    pages returned are the closest that still exist, out of the
    ``4 * DUPLICATE_PAGES`` most similar rows.
    """
    index.sync(names={name})
    if not compare:
        return []
    similar = index.similar_pages(name, DUPLICATE_THRESHOLD, k=4 * DUPLICATE_PAGES)
    with guest.store_open(index.memory.store):
        existing = [pair for pair in similar if index.memory.page_stat(pair[0]) is not None]
    return existing[:DUPLICATE_PAGES]


def _current(index: VectorIndex, hits: list[SearchHit]) -> list[SearchHit]:
    """The hits of *hits* whose page still holds the text *index* found them in."""
    stale = index.stale(hits)
    return [hit for hit in hits if hit.name not in stale]


def _qualified(memory: str, name: str) -> str:
    """The page name an agent sees: ``name`` in the general memory, else ``memory/name``."""
    return name if memory == GENERAL else f"{memory}/{name}"


def _rerank_document(hit: SearchHit, raw: str | None) -> str:
    """What the reranker reads of *hit*'s page: its title, then its statements nearest to the query.

    The statements stand in the order of the page, one after the other on
    lines of their own.  A page without statements, and one whose text is
    no longer the text that was indexed (*raw* is ``None``), is shown by
    its title and summary.
    """
    if raw is None or not hit.statements:
        return "\n".join(filter(None, (hit.title, hit.summary)))
    return "\n".join([hit.title, *statement_texts(raw, sorted(hit.statements))])


def rerank_hits(
    query: str,
    hits: list[SearchHit],
    rerank: Reranker,
    page_text: Callable[[SearchHit], str | None],
) -> list[SearchHit]:
    """Reorder the best of *hits* by what *rerank* makes of their pages, read beside the query.

    The second stage of :meth:`MemoryTools.search`.  The first
    :data:`~kiss.core.memoryfield.rerank.RERANK_POOL` hits are the pool.
    The reranker is shown all of them in one call
    (:func:`_rerank_document`), made on a worker thread: the calling
    thread waits in short slices, so a Stop injected into it propagates at
    once, and the worker ends with its request, whose answer nobody reads.
    The pool is then ordered by its first-stage scores and the relevances
    together (:func:`~kiss.core.memoryfield.rerank.fused_order`) and
    scored on the first-stage scale
    (:func:`~kiss.core.memoryfield.rerank.fused_scores`).  The hits after
    the pool follow in their order, none scored above the pool's last.

    The hits are returned as they are when there is nothing to reorder
    (fewer than two), when the pool was ranked by page embedding alone
    (such hits name no statement), and, with a warning in the log, when
    the reranker raises or does not return one finite relevance for each
    document.  The warning names the error by its type and, after an HTTP
    error status, the status: an error's text may quote the key or the
    reply.

    Args:
        query: The search query.
        hits: The hits of the first stage, best first.
        rerank: The reranker.
        page_text: Returns the text of a hit's page, ``None`` when that is
            no longer the text that was indexed.

    Returns:
        The hits, best first.
    """
    pool = hits[:RERANK_POOL]
    if len(pool) < 2 or any(hit.by_page for hit in pool):
        return hits
    documents = [_rerank_document(hit, page_text(hit)) for hit in pool]
    scores = [hit.score for hit in pool]
    worker = ThreadPoolExecutor(max_workers=1)
    try:
        # ``submit`` starts a thread and takes the pool's semaphore:
        # a Stop raised as either takes its lock would strand the worker.
        relevances = tool_interrupt.result_interruptible(
            tool_interrupt.call_without_injection(worker.submit, rerank, query, documents)
        )
        order = fused_order(scores, relevances)
        fused = fused_scores(scores, relevances)
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        named = type(error).__name__ + (f" (HTTP {status:d})" if isinstance(status, int) else "")
        logger.warning("Memory rerank failed, the search keeps its first-stage order: %s", named)
        return hits
    finally:
        worker.shutdown(wait=False)
    reranked = [replace(pool[position], score=fused[position]) for position in order]
    last = reranked[-1].score
    return reranked + [replace(hit, score=min(hit.score, last)) for hit in hits[RERANK_POOL:]]


class MemoryTools:
    """Tool set giving an agent read/write access to a general memory and its domain memories.

    Args:
        root: The general memory directory (created on first write).
        embed: Embedding function; defaults to
            :func:`kiss.core.memoryfield.index.default_embedder` — the
            framework's ``text-embedding-3-small`` model when an
            ``OPENAI_API_KEY`` is available, else the fully offline
            :func:`kiss.core.memoryfield.index.hashed_embedding`.
        model_code: Overrides the embedding-model identifier used to name the
            index files.
        domains: Domain memories to attach, ``{name: description}``; each
            lives in the sub-directory ``root/<name>`` and its pages are
            addressed as ``<name>/<page>``.  A name must follow the page
            naming rules and must not be ``"general"``.
        task_id: Id of the task these tools serve, stored as ``task`` in
            every page it writes (its events are in events.db, or in
            events.old.db once its chat is archived); empty when the
            caller is no task.
        writer: One of :data:`WRITERS`, stored as ``writer`` in every page
            written.  Only an ``"agent"`` write sets the page's
            ``verified`` time (see :meth:`MemoryDir.write`).
        rerank: Second stage of :meth:`search`: ``(query, documents) ->
            the relevance of each document`` (see :func:`rerank_hits`).
            Defaults to what
            :func:`kiss.core.memoryfield.rerank.default_reranker` gives at
            the first search: a cross-encoder hosted by OpenRouter when an
            ``OPENROUTER_API_KEY`` is available and the stage is not
            switched off, else none.

    Raises:
        ValueError: On an invalid domain name or writer.
    """

    def __init__(
        self,
        root: str | Path,
        embed: Embedder | None = None,
        model_code: str | None = None,
        domains: dict[str, str] | None = None,
        task_id: str = "",
        writer: str = AGENT,
        rerank: Reranker | None = None,
    ) -> None:
        if writer not in WRITERS:
            raise ValueError(f"Invalid writer {writer!r}: use one of {', '.join(WRITERS)}.")
        self.task_id = task_id
        self.writer = writer
        self._rerank = rerank
        self.memory = MemoryDir(root)
        self.index = VectorIndex(self.memory, embed=embed, model_code=model_code)
        self.domains: dict[str, str] = dict(domains or {})
        self.indexes: dict[str, VectorIndex] = {GENERAL: self.index}
        for name in self.domains:
            if name == GENERAL or not is_valid_page_name(name):
                raise ValueError(
                    f"Invalid memory name {name!r}: use lowercase letters, digits and "
                    f"hyphens, starting and ending with a letter or digit, not {GENERAL!r}."
                )
            self.indexes[name] = VectorIndex(
                MemoryDir(self.memory.root / name),
                embed=self.index.embed,
                model_code=self.index.model_code,
            )

    @functools.cached_property
    def rerank(self) -> Reranker | None:
        """The second stage of :meth:`search`: the reranker given, else the default one.

        The default is looked up at the first search, not when the tools
        are made: :func:`~kiss.core.memoryfield.rerank.default_reranker`
        reads the settings and looks for the caller's OpenRouter key.
        """
        if self._rerank is not None:
            return self._rerank
        return default_reranker()

    def tools(self) -> list:
        """The callables to register with ``KISSAgent.run(tools=...)``."""
        return [
            self.memory_search,
            self.memory_pull,
            self.memory_read,
            self.memory_write,
            self.memory_list,
            self.memory_delete,
            self.memory_refresh,
        ]

    def protocol(self) -> str:
        """The system-prompt block governing these tools.

        :data:`MEMORY_PROTOCOL`, followed by a description of the attached
        domain memories and how their pages are named when there are any.
        """
        if not self.domains:
            return MEMORY_PROTOCOL
        lines = "\n".join(
            f"   - `{name}/`: {description}" for name, description in self.domains.items()
        )
        return MEMORY_PROTOCOL + DOMAINS_PROTOCOL.format(domains=lines)

    def _selected(self, memory: str) -> dict[str, VectorIndex]:
        """The indexes a ``memory=`` argument selects: all when empty, else that one.

        Raises:
            ValueError: If *memory* names no attached memory.
        """
        if not memory:
            return self.indexes
        if memory not in self.indexes:
            raise ValueError(f"unknown memory {memory!r}; memories: {', '.join(self.indexes)}.")
        return {memory: self.indexes[memory]}

    def _locate(self, name: str) -> tuple[str, MemoryDir, str]:
        """Split a page name into ``(memory, its MemoryDir, bare page name)``.

        Raises:
            ValueError: If the name's memory prefix names no attached memory.
        """
        memory, sep, page = name.partition("/")
        if not sep or not is_valid_page_name(memory):
            # No prefix, or a prefix (such as "..") that cannot name a memory:
            # the general MemoryDir validates the whole name.
            return GENERAL, self.memory, name
        if memory not in self.indexes:
            raise ValueError(
                f"unknown memory {memory!r} in page name {name!r}; "
                f"memories: {', '.join(self.indexes)}."
            )
        return memory, self.indexes[memory].memory, page

    @staticmethod
    def _search_one(
        index: VectorIndex, query: str, k: int, cancel: threading.Event,
        generated: bool | None = None, synced: bool = False, by_page: bool = False,
    ) -> list[SearchHit]:
        """Sync one index and search it, embedding the query during the sync.

        The query's embedding request runs on a worker thread while the
        sync scans the directory (and embeds any changed pages), so the
        call costs about one embedding round trip instead of two.  The
        sync is waited for :data:`SYNC_SECONDS` at most
        (:func:`_sync_for_search`); the search is then made in the index
        as far as it is built.
        With *synced* (and a *k* above zero) neither is made here: the
        caller's search before this one synced the index and left it
        the query's vector (:meth:`recall`, :meth:`_merged`), which the
        index asks for again only once it no longer keeps it.  With
        *by_page* the pages are ranked by page embedding alone.
        Once *cancel* is set the sync that was started for this search
        starts no further embedding batch and the search is skipped:
        nobody reads an abandoned worker's hits (see :meth:`search`), and
        the search would otherwise load the index's codes on this thread,
        in the background, long after the task thread has moved on.

        The sync of a large memory looks at no page file between two
        passes over its directory, so the hits are compared with their
        pages (:meth:`VectorIndex.stale`): those rewritten or deleted
        since they were indexed, by an editor or a script, are indexed
        again and the search is repeated, up to :data:`STALE_ROUNDS`
        times and not once *cancel* is set.  That repair embeds the hits
        alone and is waited for, as the query's embedding is:
        :data:`SYNC_SECONDS` bounds the sync of the memory.  A hit that
        is still not its page then is left out, and so are those of a
        sync that failed, with a warning in the log: a changed page that
        cannot be embedded must not fail a search that has its other hits.
        """
        if k <= 0:
            _sync_for_search(index, cancel)
            return []
        if not synced:
            with ThreadPoolExecutor(max_workers=1) as pool:
                query_vector = pool.submit(index.embed_query, query)
                _sync_for_search(index, cancel)
                query_vector.result()  # re-raises an embedding failure
        if cancel.is_set():
            return []
        hits = index.search(query, k=k, by_page=by_page, generated=generated)
        for _ in range(STALE_ROUNDS):
            stale = index.stale(hits)
            if not stale:
                return hits
            try:
                index.sync(names=stale, cancel=cancel)
            except Exception as error:
                logger.warning(
                    "Memory pages %s changed and could not be indexed again, the search "
                    "leaves them out: %r", ", ".join(stale), error,
                )
                break
            if cancel.is_set():
                return []
            hits = index.search(query, k=k, by_page=by_page, generated=generated)
        return _current(index, hits)

    def search(
        self, query: str, k: int, memory: str = "", generated: bool | None = None
    ) -> list[SearchHit]:
        """Search the selected memories concurrently and merge the best *k* hits.

        What ``memory_search`` prints and ``memory_pull`` reads, as hits:
        for a caller that works with the pages found (the self-quiz job
        reads them to a judge).

        Each memory's sync-and-search runs on its own worker thread; the
        task thread waits in short slices
        (:func:`~kiss.core.tool_interrupt.result_interruptible`) and does not
        join the pool, so a Stop injected into it propagates at once.  The
        worker waits for the memory's sync, which runs on a thread of its
        own (:class:`_Sync`), :data:`SYNC_SECONDS` at most: a sync that
        takes longer (a memory that got thousands of pages at once) goes
        on in the background, the search is made in what is indexed by
        then, and the tools say that pages are missing
        (:data:`INDEXING_NOTE`).  A Stop that lands while the search waits
        for its workers, like the failure of one of them, cancels the
        syncs that were started for it: such a sync finishes only its
        current embedding batch (safe: the index writes each batch in its
        own transaction) and then stops.  A worker ends once its wait for
        the sync is over (with that batch, or when a sync that another
        search started is :data:`SYNC_SECONDS` old) and the query's own
        embedding request has answered; process exit, which joins pool
        threads, waits for that.  A sync that has outlived the wait
        belongs to no search: a Stop that lands later, during the
        reranking or in the rest of the task, does not end it, and the
        next search finds its pages indexed.  A sync holds
        no store of a guest, which may be sealed by then: the pages are
        listed and read, the index and the memory's lock opened, and the
        guest's key of the embedding model looked up, only in a store
        that is open, held open for that long
        (:func:`kiss.core.guest.store_open`), so in a sealed one the
        sync's next step there raises: it reads nothing and makes no
        file.  The batch it was about to embed still goes to the
        model's provider, with text read before, where the model's
        client was made before (none is made in a sealed store); its
        vectors are written only if the store is open again when the
        sync goes to write them, for a page that has not changed.

        Hit names come back qualified with the memory they were found in.
        A memory whose statement vectors are still being written ranks by
        page embedding (see :meth:`VectorIndex.search`), and those scores
        are lower than scores made with a statement: unless the memories
        agree, all of them are searched again by page embedding.
        A hit whose page was rewritten or deleted since it was indexed is
        not returned: each worker indexes such pages again
        (:meth:`_search_one`), and the second search by page embedding
        leaves them out (see :meth:`_merged` for the generated pages).

        With a reranker (:attr:`rerank`), each memory is asked for at
        least :data:`~kiss.core.memoryfield.rerank.RERANK_POOL` hits, and
        the best of the merged hits are reordered by it before the cut to
        *k* (:func:`rerank_hits`); a reranker that fails leaves them in
        their first-stage order.

        Args:
            query: What to look for, as a question or topic.
            k: Maximum number of hits.
            memory: Search only this memory; empty searches every memory.
            generated: ``None`` searches every page; ``False`` leaves the
                generated pages out and ``True`` searches them alone
                (see :meth:`VectorIndex.search`).

        Returns:
            The hits, best first.

        Raises:
            ValueError: If *memory* names no attached memory.
            OSError: If a memory is a guest's whose store is closed (a
                ``FileNotFoundError``; see :meth:`VectorIndex.sync`).
        """
        selected = self._selected(memory)
        rerank = self.rerank if k > 0 else None
        depth = k if rerank is None else max(k, RERANK_POOL)
        found = self._found(selected, query, depth, generated)
        hits = self._merged(selected, found, query, depth, generated)
        if rerank is not None:
            hits = rerank_hits(query, hits, rerank, self._hit_text)
        return hits[:k]

    def _found(
        self, selected: dict[str, VectorIndex], query: str, k: int, generated: bool | None,
        synced: bool = False, by_page: bool = False,
    ) -> list[list[SearchHit]]:
        """The *k* best hits of each *selected* memory, each found on a worker thread of its own.

        See :meth:`search` for the threads, :meth:`_search_one` for *synced* and *by_page*.
        """
        _import_numpy()
        cancel = threading.Event()
        pool = ThreadPoolExecutor(max_workers=len(selected))
        try:
            # ``submit`` starts a thread and takes the pool's semaphore:
            # a Stop raised as either takes its lock would strand a worker.
            futures = [
                tool_interrupt.call_without_injection(
                    pool.submit, self._search_one, index, query, k, cancel, generated, synced,
                    by_page,
                )
                for index in selected.values()
            ]
            return [tool_interrupt.result_interruptible(future) for future in futures]
        except BaseException:
            # A Stop, or the failure of a worker: the other workers search no more, and
            # the syncs started for them begin no further batch.  A search that leaves
            # with its hits sets nothing: a sync that outlived its wait goes on.
            cancel.set()
            raise
        finally:
            pool.shutdown(wait=False)

    def _merged(
        self, selected: dict[str, VectorIndex], found: list[list[SearchHit]], query: str, k: int,
        generated: bool | None,
    ) -> list[SearchHit]:
        """The hits *found* in the *selected* memories as one list, best first, names qualified.

        Memories that did not all rank the same way (by statement, or by page
        embedding: see :meth:`search`) are searched again by page embedding, for
        *k* hits each, and a hit that is no longer its page is left out.  The
        generated pages alone are searched again as they were the first time
        (:meth:`_found`), which indexes such a page again: :meth:`recall` finds
        them after the reranker's request, without a sync of its own.
        """
        if len({memory_hits[0].by_page for memory_hits in found if memory_hits}) > 1:
            if generated:
                found = self._found(selected, query, k, True, synced=True, by_page=True)
            else:
                found = [
                    _current(index, index.search(query, k=k, by_page=True, generated=generated))
                    for index in selected.values()
                ]
        hits = [
            replace(hit, name=_qualified(name, hit.name))
            for name, memory_hits in zip(selected, found, strict=True)
            for hit in memory_hits
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.name))
        return hits

    def _format_hits(self, hits: list[SearchHit]) -> str:
        """One line per hit (score, name, title, summary), then the statement that matched."""
        lines = []
        for hit in hits:
            line = f"{hit.score:.3f}  {hit.name}  —  {hit.title}"
            if hit.summary:
                line += f": {hit.summary}"
            lines.append(line + _job_note(hit.frontmatter))
            statement = self._statement(hit)
            if statement:
                lines.append(f"       > {statement}")
        return "\n".join(lines)

    def _hit_text(self, hit: SearchHit) -> str | None:
        """The text of *hit*'s page, or ``None`` when it is no longer the text that was indexed.

        The hit's score and statement position are those of the indexed
        text: they say nothing of a page another process has rewritten,
        deleted or replaced by something that is no page, since.
        """
        _, memory_dir, page = self._locate(hit.name)
        try:
            data = read_page_bytes(memory_dir.page_path(page))
        except (OSError, ValueError):
            return None  # deleted since the search, or a directory, a pipe or a symlink now
        if hashlib.sha256(data).digest() != hit.digest:
            return None  # rewritten since it was indexed
        return data.decode("utf-8", errors="replace")

    def _statement(self, hit: SearchHit) -> str:
        """The statement of *hit*'s page that matched the query, on one line, or ``""``.

        ``""`` too for a page rewritten since it was indexed: the hit's
        position is one in the indexed text, and another sentence, or
        none, in the page as it is now.
        """
        if hit.statement is None:
            return ""
        raw = self._hit_text(hit)
        if raw is None:
            return ""
        text = " ".join(statement_text(raw, hit.statement).split())
        return text if len(text) <= STATEMENT_CHARS else text[: STATEMENT_CHARS - 3] + "..."

    def _no_hits(self, memory: str) -> str:
        return (
            "No memory pages yet."
            if all(
                index.count() == 0 and not _syncing(index)
                for index in self._selected(memory).values()
            )
            else "No matches."
        )

    def _indexing(self, memory: str = "") -> str:
        """What a search adds to its output while a sync of a selected memory goes on, else ``""``.

        :data:`INDEXING_NOTE` with the names of those memories, after a blank line.
        """
        names = [name for name, index in self._selected(memory).items() if _syncing(index)]
        return "\n\n" + INDEXING_NOTE.format(memories=", ".join(names)) if names else ""

    def recall(self, task: str, k: int = RECALL_PAGES) -> str:
        """Return the block of pages relevant to *task* that is appended to the task message.

        The search the memory protocol used to ask the model to make
        as its first turn, made here instead: the full task text is the
        query (a paraphrase missed the relevant page), and the result is
        one line per page — name, the date an agent last verified it (its
        last update for a page without one) and summary — so the
        model reads a body only when it wants one.

        The *k* pages are the best of those that are not generated: a
        source's generated pages, however many, take none of their
        places.  The best :data:`RECALL_GENERATED_PAGES` of those follow
        under :data:`RECALL_GENERATED_HEADING`, found as the hits of a
        search are (:meth:`_search_one`) but without a second sync of
        the memories and without the reranker; when their search fails,
        the block is that of the first.

        Args:
            task: The task text (clipped to :data:`RECALL_QUERY_CHARS`).
            k: Maximum pages listed, apart from the generated ones.

        Returns:
            The Markdown block headed :data:`RECALL_HEADING`, or ``""``
            when nothing matches or the search fails (an embedding
            outage must not block the task).  While a sync of a memory
            goes on (:meth:`search`) the block ends with
            :data:`INDEXING_NOTE`, and is the heading and that note when
            nothing matches yet.
        """
        if k <= 0:
            return ""
        query = recall_query(task)
        try:
            hits = self.search(query, k, generated=False)
        except Exception:
            return ""
        # That search synced the memories and embedded the query, whose vector each index
        # keeps (its last ``QUERY_CACHE_SIZE`` queries).  A page rewritten between the two
        # searches is listed once, where it was first: each memory is asked for as many
        # more generated pages as that can leave out.
        selected = self._selected("")
        wanted = RECALL_GENERATED_PAGES + len(hits)
        listed = {hit.name for hit in hits}
        try:
            found = self._found(selected, query, wanted, True, synced=True)
            generated = [
                hit
                for hit in self._merged(selected, found, query, wanted, True)
                if hit.name not in listed
            ][:RECALL_GENERATED_PAGES]
        except Exception:
            generated = []
        indexing = self._indexing()
        if not hits and not generated:
            return RECALL_HEADING + indexing if indexing else ""
        lines = [RECALL_HEADING, *map(_recall_line, hits)]
        if generated:
            lines += [RECALL_GENERATED_HEADING, *map(_recall_line, generated)]
        lines.append("Read a page with memory_read(name) or several with memory_pull(query).")
        return "\n".join(lines) + indexing

    def memory_search(self, query: str, k: int = 5, memory: str = "") -> str:
        """Semantic search over memory pages; returns the best-matching page names with scores.

        Args:
            query: What you want to recall, phrased as a question or topic.
            k: Maximum number of pages to return (default 5).
            memory: Search only this memory ('general' or a domain memory's
                name); empty (default) searches every memory.
        """
        try:
            hits = self.search(query, k, memory)
        except ValueError as e:
            return f"Error: {e}"
        found = self._format_hits(hits) if hits else self._no_hits(memory)
        return found + self._indexing(memory)

    def memory_pull(self, query: str, k: int = 3, memory: str = "") -> str:
        """Semantic search that returns the full contents of the matching pages in one call.

        Args:
            query: What you want to recall, phrased as a question or topic.
            k: Maximum number of pages to return (default 3).
            memory: Search only this memory ('general' or a domain memory's
                name); empty (default) searches every memory.
        """
        try:
            hits = self.search(query, k, memory)
        except ValueError as e:
            return f"Error: {e}"
        indexing = self._indexing(memory)
        if not hits:
            return self._no_hits(memory) + indexing
        chunks: list[str] = []
        used = 0
        vanished = 0
        for hit in hits:
            raw = self._hit_text(hit)
            if raw is None:
                # Another process deleted or rewrote the page after sync()
                # indexed it: the score is not the present text's.
                vanished += 1
                continue
            chunk = f"### {hit.name}.md  (score {hit.score:.3f})\n{raw}"
            if used + len(chunk) > PULL_CHAR_LIMIT:
                if not chunks:
                    chunk = (
                        chunk[:PULL_CHAR_LIMIT] + "\n[page truncated; use memory_read for the rest]"
                    )
                    chunks.append(chunk)
                omitted = len(hits) - vanished - len(chunks)
                if omitted:
                    chunks.append(f"[{omitted} more page(s) omitted; lower k or refine the query]")
                break
            chunks.append(chunk)
            used += len(chunk)
        if not chunks:
            return "No matches." + indexing
        return "\n\n".join(chunks) + indexing

    def memory_read(self, name: str) -> str:
        """Return the full text of one memory page.

        Args:
            name: Page name as shown by memory_search or memory_list (with or
                without .md); '<memory>/<page>' for a page of a domain memory.
        """
        try:
            _, memory_dir, page = self._locate(name)
            return memory_dir.read(page).raw
        except FileNotFoundError:
            return f"Error: no memory page named {name!r}."
        except ValueError as e:
            return f"Error: {e}"

    def memory_write(
        self,
        name: str,
        content: str,
        title: str = "",
        summary: str = "",
        sources: str = "",
        review_after: str = "",
    ) -> str:
        """Create or replace a memory page (Markdown body; frontmatter is generated for you).

        Args:
            name: Page name: lowercase letters, digits and hyphens, e.g.
                'postgres-agent-auth-flow'; prefix it with '<memory>/' to write
                into a domain memory.
            content: Markdown body. Keep it under ~8 KB; one topic per page; cite sources.
            title: Human-readable title (defaults to the name on first write).
            summary: One-sentence summary shown in search results.
            sources: Where the page's facts come from (URLs, file paths),
                comma-separated; empty keeps the stored value.
            review_after: Date (YYYY-MM-DD) after which the facts need
                re-verifying, for facts known to expire (prices, versions,
                deadlines); empty keeps the stored value.
        """
        # Who writes; the page's ``verified`` time follows from it in the write.
        extra = {"task": self.task_id, "writer": self.writer}
        if sources:
            extra["sources"] = sources
        try:
            if review_after:
                extra["review_after"] = date.fromisoformat(review_after).isoformat()
        except ValueError:
            return f"Error: review_after must be a date (YYYY-MM-DD), not {review_after!r}."
        try:
            memory, memory_dir, page_name = self._locate(name)
            page = memory_dir.write(page_name, content, title=title, summary=summary, extra=extra)
        except (ValueError, TimeoutError) as e:
            return f"Error: {e}"
        size = len(page.raw.encode("utf-8"))
        embedded = len(embedding_text(page.raw).encode("utf-8"))
        note = ""
        if _EPHEMERAL_NAME_RE.search(page.name):
            note = (
                " Warning: the name looks like a per-round/per-session note; such "
                "notes belong in the PROGRESS.md of the scratch dir, not in durable "
                "memory. Consider memory_delete once the task is over."
            )
        if embedded > MAX_PAGE_BYTES:
            note += (
                f" Warning: the page's searchable text (title, summary and body) is "
                f"{embedded} bytes; only the first {MAX_PAGE_BYTES} bytes are embedded. "
                "Split it into several pages."
            )
        if _MARKUP_RE.search(f"{page.title}\n{page.summary}"):
            note += (
                " Warning: the title or summary contains tool-call markup (such as "
                "</summary>); write the page again with a clean title and summary."
            )
        similar = self._index_page(memory, page.name, compare=True)
        if similar:
            listed = ", ".join(
                f"{_qualified(memory, other)} ({score:.2f})" for other, score in similar
            )
            note += (
                f" Similar pages: {listed}. If this page replaces or extends one of them, "
                "write to that name or memory_delete it; pages about different dates or "
                "different occurrences of the same thing stay separate."
            )
        return f"Wrote {_qualified(memory, page.name)}.md ({size} bytes).{note}"

    def _index_page(self, memory: str, name: str, compare: bool) -> list[tuple[str, float]]:
        """Index the page just written or deleted; with *compare*, return its near-duplicates.

        The row of a page that was written is stored at once, so the next
        search has nothing to embed for it; that of a page that was
        deleted is removed, so the next search does not find it.  This
        runs on a worker thread and is given :data:`WRITE_INDEX_SECONDS`:
        a failed or slow embedding request costs the notice, never the
        write, and the page is then indexed by the next search that goes
        through the whole memory or that finds it by the row it had.  A
        worker that is left behind, by a slow request or a Stop, stores
        the row only while the store of the guest whose page it is lies
        open, as in :meth:`search`.

        Returns:
            Up to :data:`DUPLICATE_PAGES` ``(page name, similarity)`` pairs
            of pages of its memory at :data:`DUPLICATE_THRESHOLD` or above,
            best first; none without *compare*.
        """
        _import_numpy()
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            future = tool_interrupt.call_without_injection(
                pool.submit, _index_and_compare, self.indexes[memory], name, compare,
            )
            return tool_interrupt.result_interruptible(future, WRITE_INDEX_SECONDS)
        except Exception:
            return []
        finally:
            pool.shutdown(wait=False)

    def memory_list(self, memory: str = "", max_output_chars: int = 0) -> str:
        """List every memory page with its title and summary.

        Args:
            memory: List only this memory ('general' or a domain memory's
                name); empty (default) lists every memory.
            max_output_chars: Characters of listing kept (0 = the
                configured default budget, 8,000); a longer listing is
                cut and says how many pages it holds.  Capped at the
                configured ceiling.
        """
        try:
            selected = self._selected(memory)
        except ValueError as e:
            return f"Error: {e}"
        config = config_module.DEFAULT_CONFIG
        budget = max_output_chars or config.tool_output_default_chars
        budget = max(1, min(int(budget), config.tool_output_max_chars))
        lines = []
        pages = 0  # in the memories selected
        used = -1  # characters of the listing so far
        for memory_name, index in selected.items():
            names = index.memory.page_names()
            pages += len(names)
            for name in names:
                if used >= budget:
                    break  # the budget is used up: no further page is read
                try:
                    page = index.memory.read(name)
                except FileNotFoundError:
                    # Deleted by another process after page_names() listed it.
                    pages -= 1
                    continue
                line = f"{_qualified(memory_name, name)}  —  {page.title}"
                if page.summary:
                    line += f": {page.summary}"
                # One physical line per page: the cut below counts pages
                # by newlines, and a title or summary may contain some.
                lines.append(" ".join(line.split("\n")))
                used += len(lines[-1]) + 1
        if not lines:
            return "No memory pages yet."
        listing = "\n".join(lines)
        if len(lines) == pages and len(listing) <= budget:
            return listing
        # The last line read is dropped where it crosses the budget, and
        # kept where it ends at the budget, before the pages left unread.
        kept = listing if len(listing) <= budget else listing[:budget].rsplit("\n", 1)[0]
        shown = kept.count("\n") + 1
        return (
            f"{kept}\n... [{pages - shown} more pages not shown: pass memory=<name> "
            f"to list one memory, memory_search(query) to find a page, or "
            f"max_output_chars up to {config.tool_output_max_chars}]"
        )

    def memory_refresh(
        self, stale_days: int = 30, duplicate_threshold: float = 0.9, memory: str = ""
    ) -> str:
        """Re-index the memory and report pages that need maintenance.

        Re-embeds pages changed on disk by any process (the agent, a human in
        an editor, a sync script), drops index rows for deleted pages, and
        lists pages past their ``review_after`` date, near-duplicate page
        pairs and pages not verified (or, without a ``verified`` time,
        updated) for long, so they can be merged, re-verified, or deleted.

        Args:
            stale_days: Pages not verified or updated in this many days are
                listed as stale (default 30).
            duplicate_threshold: Cosine similarity at or above which two pages
                are reported as near-duplicates (default 0.9).
            memory: Refresh only this memory ('general' or a domain memory's
                name); empty (default) refreshes every memory.
        """
        try:
            selected = self._selected(memory)
        except ValueError as e:
            return f"Error: {e}"
        lines = []
        for memory_name, index in selected.items():
            report = index.sync(verify=True)
            label = (
                "Index"
                if memory_name == GENERAL and len(selected) == 1
                else (f"Index of {memory_name}")
            )
            lines.append(
                f"{label} refreshed: {report.added} added, {report.updated} updated, "
                f"{report.removed} removed, {report.unchanged} unchanged."
            )
            frontmatters = index.frontmatters()  # decoded once, for both listings
            due = self._review_due(frontmatters)
            if due:
                lines.append(
                    "Pages past their review_after date (re-verify and rewrite, or delete):"
                )
                lines.extend(
                    f"  {_qualified(memory_name, name)}  (review after {review_after})"
                    for name, review_after in due[:20]
                )
            duplicates = index.near_duplicates(duplicate_threshold)
            if duplicates:
                lines.append(
                    "Near-duplicate pages (merge with memory_write, then memory_delete the loser):"
                )
                lines.extend(
                    f"  {_qualified(memory_name, a)} ~ {_qualified(memory_name, b)}  "
                    f"(similarity {score:.3f})"
                    for a, b, score in duplicates[:20]
                )
            stale = self._stale_pages(frontmatters, stale_days)
            if stale:
                lines.append(
                    f"Pages not verified or updated in {stale_days} days (re-verify or delete):"
                )
                lines.extend(
                    f"  {_qualified(memory_name, name)}  ({key} {value})"
                    for name, key, value in stale[:20]
                )
            if not due and not duplicates and not stale:
                lines.append("No near-duplicate or stale pages.")
        return "\n".join(lines)

    @staticmethod
    def _review_due(frontmatters: dict[str, dict[str, Any]]) -> list[tuple[str, str]]:
        """Return ``(name, review_after)`` of the pages due for review, earliest date first.

        A page is due once its ``review_after`` date has passed, unless an
        agent verified it after that date (both taken as UTC days).  A
        ``review_after`` that is no date is skipped, like an unparseable
        time in :meth:`_stale_pages`.
        """
        today = datetime.now(UTC).date()
        due: list[tuple[str, str]] = []
        for name, frontmatter in frontmatters.items():
            review_after = _utc_date(frontmatter.get("review_after"))
            if review_after is None or review_after >= today:
                continue
            verified = _utc_date(frontmatter.get("verified"))
            if verified is None or verified <= review_after:
                due.append((name, review_after.isoformat()))
        due.sort(key=lambda entry: (entry[1], entry[0]))
        return due

    @staticmethod
    def _stale_pages(
        frontmatters: dict[str, dict[str, Any]], stale_days: int
    ) -> list[tuple[str, str, str]]:
        """Return ``(name, key, time)`` for pages older than *stale_days* days, oldest first.

        A page's age runs from its evidence time
        (:func:`~kiss.core.memoryfield.pages.evidence_time`):
        ``verified``, when an agent that held the evidence last wrote it,
        or ``updated`` on a page from before provenance; *key* names the
        one used.  A maintenance job's rewrite refreshes ``updated`` only
        and keeps the evidence time as ``verified``, so it does not make a
        page look verified.

        Reads *frontmatters*, what the just-finished sync stored in the
        index, rather than every page file again.  The time is the spec's
        quoted ``YYYY-MM-DDTHH:MM:SSZ`` or, on a hand-written page, an
        unquoted YAML timestamp (stored by the index as ``str(datetime)``,
        ``2000-01-01 00:00:00+00:00``); both are ISO 8601, a value without
        a zone is taken as UTC.  Pages whose time is
        missing or unparseable are skipped: staleness cannot be
        established for them, and reporting them would train the agent to
        "fix" pages that may be fresh.
        """
        cutoff = datetime.now(UTC) - timedelta(days=stale_days)
        stale: list[tuple[datetime, str, str, str]] = []
        for name, frontmatter in frontmatters.items():
            key, raw_time = evidence_time(frontmatter)
            try:
                moment = datetime.fromisoformat(raw_time)
            except ValueError:
                continue
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=UTC)
            if moment < cutoff:
                stale.append((moment, name, key, raw_time))
        # By the instant, then the name: the text of a time does not order
        # times written with different offsets.
        stale.sort()
        return [entry[1:] for entry in stale]

    def memory_delete(self, name: str) -> str:
        """Delete a memory page that is wrong or obsolete.

        Args:
            name: Page name (with or without .md); '<memory>/<page>' for a
                page of a domain memory.
        """
        try:
            memory, memory_dir, page = self._locate(name)
            memory_dir.delete(page)
        except FileNotFoundError:
            return f"Error: no memory page named {name!r}."
        except (ValueError, TimeoutError) as e:
            return f"Error: {e}"
        # The row goes now: a search of a large memory would find the page until its next pass.
        self._index_page(memory, page.removesuffix(".md"), compare=False)
        return f"Deleted {name}."

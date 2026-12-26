# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Autocomplete mixin for the backend server.

Implements the ghost-text autocomplete pipeline and the file-path
autocomplete feature.  Split out of ``server.py`` for organisation.
"""

from __future__ import annotations

import functools
import logging
import os
import queue
import re
import stat
import threading
from typing import TYPE_CHECKING, Any

from kiss.agents.sorcar.persistence import (
    _load_chat_context_text,
    _load_file_usage,
    _prefix_match_tasks,
)
from kiss.core import guest, user_context
from kiss.core.models.model_info import (
    ModelInfo,
    _callers_entry,
    _guests_registry,
    get_available_models,
)
from kiss.server import access
from kiss.server.file_index import Picker
from kiss.server.helpers import SUGGESTION_LIMIT as _COMPLETIONS_LIMIT
from kiss.server.helpers import clip_autocomplete_suggestion, model_vendor
from kiss.server.prompt_vocabulary import vocabulary_matches
from kiss.server.tricks import (
    current_sentence_partial,
    prefix_match_tricks,
)

if TYPE_CHECKING:
    from kiss.server.file_index import FileIndexRegistry
    from kiss.server.json_printer import JsonPrinter

logger = logging.getLogger(__name__)

_ACTIVE_FILE_READ_CAP = 50000


def _is_ident_char(ch: str) -> bool:
    """True for the ``[\\w.]`` class: word characters (``str.isalnum``
    or underscore, as ``re`` defines ``\\w`` for str patterns) and dots."""
    return ch == "." or ch == "_" or ch.isalnum()


def _trailing_ident_token(query: str) -> str:
    """Return the trailing ``[\\w][\\w.]*`` run of *query* (may be empty).

    Scans backwards from the end, so the cost is the token's length.
    The former ``re.search(r"([\\w][\\w.]*)\\Z")`` tried a match at
    every character of a long unbroken run and backtracked to its end
    each time — quadratic, tens of seconds for a pasted 64k-char blob —
    on the server's event-loop thread, on every keystroke.
    """
    end = len(query)
    start = end
    while start > 0 and _is_ident_char(query[start - 1]):
        start -= 1
    # The run must begin with a word character, not a dot.
    while start < end and query[start] == ".":
        start += 1
    return query[start:end]


def trailing_identifier(query: str) -> str:
    """Return the trailing identifier token of *query*, or ``""``.

    The token is the trailing word / dot-chain (``[\\w][\\w.]*``) of
    *query*; tokens shorter than 2 characters are rejected so a lone
    letter never triggers identifier completion.

    Args:
        query: The input text being completed.

    Returns:
        The trailing token, or ``""`` when *query* does not end in a
        completable identifier prefix.
    """
    token = _trailing_ident_token(query)
    return token if len(token) >= 2 else ""


def _file_usage() -> dict[str, int]:
    """Return how often each file was mentioned, for the picker of whoever is current.

    The counts are one table of the machine, written by its owner's
    picks: a guest's picker ranks without them.
    """
    return {} if user_context.current() is not None else _load_file_usage()


def read_active_file_head(path: str, work_dir: str = "") -> str:
    """Return up to the first 50 000 characters of *path*.

    Unreadable or non-UTF-8 files yield ``""`` (best effort — the
    active file is only a suggestion source).

    ``path`` is client-supplied and this function runs on the single
    autocomplete worker shared by every connection, so it must never
    block: the file is opened with ``O_NONBLOCK`` (a plain ``open``
    of a writer-less FIFO blocks forever) and anything that is not a
    regular file — FIFOs, device nodes, sockets — is rejected via
    ``fstat`` before any read.  For regular files ``O_NONBLOCK`` is a
    no-op, so normal behaviour is unchanged.  Windows has no
    ``O_NONBLOCK`` (and no FIFO open-blocking hazard); the flag
    degrades to 0 there instead of raising ``AttributeError``.

    A guest's file is read only where a guest may read
    (:func:`kiss.core.guest.readable`): in the work folder and in the
    guest's own home.  And nobody's is read that the doors do not show
    them (:func:`kiss.core.guest.open_shown`): a system file for a
    guest, a file of another user of the machine.  What was opened
    decides, so a link to such a file that a program of another user
    put in the place of *path* a moment ago is not read either.

    Args:
        path: Path of the active editor file.
        work_dir: The work folder of the tab the request came from,
            which a guest may read in.

    Returns:
        The capped file content, or ``""`` on any read failure, when
        *path* is not a regular file or when it is not the asker's to
        read.
    """
    full = os.path.join(work_dir, path)
    try:
        if guest.readable(full, work_dir):
            return ""
        fd = guest.open_shown(full, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except (OSError, ValueError, guest.Refused):  # ValueError: a NUL byte in the path
        return ""
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            return ""
        f = os.fdopen(fd, encoding="utf-8")
    except OSError:
        os.close(fd)
        return ""
    try:
        with f:
            return f.read(_ACTIVE_FILE_READ_CAP)
    except (OSError, UnicodeDecodeError):
        return ""


def identifier_prefix_matches(content: str, partial: str) -> list[str]:
    """Return identifiers in *content* that strictly extend *partial*.

    Harvests single-word identifiers and dot-chained identifiers
    (e.g. ``self.method``, ``os.path.join``) from *content* and keeps
    those that case-sensitively start with *partial* and are longer
    than it.  Used by the daemon's ghost-text completion.

    Args:
        content: Text to harvest identifiers from.
        partial: The typed identifier prefix (may contain dots).

    Returns:
        The matching full identifier strings, in no particular order.
    """
    words = set(re.findall(r"\b[A-Za-z_]\w{2,}\b", content))
    chains = set(re.findall(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b", content))
    return [
        c for c in (words | chains)
        if c.startswith(partial) and len(c) > len(partial)
    ]


def model_picker_sort_key(
    name: str, registered: dict[str, Any] | None = None
) -> tuple[int, float]:
    """Return the model picker's canonical sort key for *name*.

    Models are grouped by vendor (see
    :func:`~kiss.server.helpers.model_vendor`) with the most
    expensive model first within each vendor.  Used by the daemon's ``getModels`` reply.
    The prices are those whoever is current is charged
    (:func:`~kiss.core.models.model_info._callers_entry`); a custom
    model they are kept from ranks at nothing.

    Args:
        name: A model name present in ``MODEL_INFO``.
        registered: The registry (``MY_MODELS.json``) as read by a caller
            that ranks many names by one reading of it
            (:func:`~kiss.core.models.model_info._guests_registry`);
            read when the name needs it, if omitted.

    Returns:
        ``(vendor_order, -total_price_per_1M)``.
    """
    return _entry_sort_key(name, _callers_entry(name, registered))


def _entry_sort_key(name: str, info: ModelInfo | None) -> tuple[int, float]:
    """Return :func:`model_picker_sort_key` of *name* for a caller that reads the entry *info*."""
    price = 0.0
    if info is not None:
        price = float(info.input_price_per_1M) + float(info.output_price_per_1M)
    return (model_vendor(name)[1], -price)


def ranked_function_calling_models() -> list[str]:
    """Return the available function-calling models in picker order.

    Candidates are the currently-runnable models (a provider credential
    is configured) that support function calling, sorted by
    :func:`model_picker_sort_key` — the single business rule behind
    the model picker.  The entry a model is kept by is the one it is
    ranked by: each name is looked up once.

    Returns:
        Model names, best-vendor-first, most expensive first per vendor.
    """
    registered = _guests_registry()
    keys: dict[str, tuple[int, float]] = {}
    for name in get_available_models():
        info = _callers_entry(name, registered)
        if info is not None and info.is_function_calling_supported:
            keys[name] = _entry_sort_key(name, info)
    return sorted(keys, key=keys.__getitem__)


def _accepted_suffix(query: str, text: str) -> str:
    """Return what accepting *text* in the picker appends to *query*.

    The page's ``acceptCompletion`` replaces the longest tail of the
    input that *text* starts with, so this is *text* without that
    tail (all of *text* when the two do not overlap).
    """
    overlap = min(len(query), len(text))
    while overlap and not query.endswith(text[:overlap]):
        overlap -= 1
    return text[overlap:]


def _ghost_suffix(query: str, completions: list[dict[str, str]]) -> str:
    """Return the ghost-text suffix for the top completion.

    Completions carry raw suggestion text (no head splicing), so the
    ghost overlay's suffix depends on which prefix of ``query`` the
    top item actually completes:

    * ``task`` — the full query (``_prefix_match_tasks`` guarantees
      the task string starts with ``query``).
    * ``trick`` — the current sentence's leading partial as computed
      by :func:`current_sentence_partial`.
    * ``identifier`` — the trailing word/dot-chain token of ``query``.
    * ``word`` — the symbol being typed or its last word, whichever
      the entry extends: the tail :func:`_accepted_suffix` finds.

    Returns an empty string when the top completion does not start
    with the expected prefix (e.g. an identifier candidate that
    doesn't start with the trailing token, which can only happen when
    the suggestion source disagrees with the ranker).
    """
    if not completions:
        return ""
    top = completions[0]
    text = top["text"]
    kind = top["type"]
    if kind == "word":
        return _accepted_suffix(query, text)
    if kind == "task":
        prefix = query
    elif kind == "trick":
        prefix = current_sentence_partial(query)
    else:
        prefix = _trailing_ident_token(query)
    if not prefix or not text.startswith(prefix):
        return ""
    return text[len(prefix):]


class _AutocompleteMixin:
    """Ghost-text + file-path autocomplete methods."""

    if TYPE_CHECKING:
        printer: JsonPrinter
        work_dir: str
        _state_lock: threading.RLock
        _complete_queue: (
            queue.Queue[tuple[str, int, str, str | None, str, str, str] | None]
            | None
        )
        _complete_worker: threading.Thread | None
        _complete_stopped: bool
        _complete_seq_latest: dict[str, int]
        _file_index: FileIndexRegistry
        _files_latest_request: dict[str, object]

        def _tab_work_dir(self, tab_id: str) -> str: ...

    def _active_file_identifier_matches(
        self,
        query: str,
        snapshot_file: str = "",
        snapshot_content: str | None = None,
        chat_id: str = "",
        tab_id: str = "",
        viewer: access.Viewer | None = None,
    ) -> list[str]:
        """Return every identifier from the active file/chat context.

        Extracts single-word identifiers and dot-chained identifiers
        (e.g. ``self.method``, ``os.path.join``) from the active
        editor buffer (or the on-disk fallback) plus the chat context
        — when *chat_id* is non-empty, the ``task``/``result`` text of
        every prior task in that chat session — and returns those that
        case-sensitively prefix-match the trailing token of *query*
        (which may contain dots).  The result is sorted longest-first
        so the dropdown shows the most informative completion at the
        top.

        Returns the *full identifier strings* (not the suffix) so the
        caller can build the textarea-replacement text by combining
        the leading non-token portion of the query with each
        identifier.

        What is read is the asker's to read (*viewer*; whoever the
        calling thread runs for when not given): a guest's file on disk
        only in the work folder of the tab *tab_id* or in the guest's
        home, and the chat only for somebody who may read all of it (a
        chat of which single tasks were shared gives none).
        """
        partial = trailing_identifier(query)
        if not partial:
            return []
        if snapshot_content is not None:
            # A live editor snapshot was supplied — honour it verbatim,
            # INCLUDING the empty string (an open but empty document).
            # Falling back to the on-disk file here would resurrect
            # identifiers the user has deleted from the unsaved buffer.
            content = snapshot_content
        elif snapshot_file:
            # The owner's file is read wherever it is, a guest's in the
            # folder the guest may work in from that tab.
            work_dir = (
                guest.work_dir(self._tab_work_dir(tab_id))
                if user_context.current() is not None else ""
            )
            content = read_active_file_head(snapshot_file, work_dir)
        else:
            content = ""
        chat_text = ""
        if chat_id:
            if viewer is None:
                viewer = access._caller()
            # Every row of a machine that never had a guest is its owner's:
            # answered without a read, at every keystroke.
            if (viewer.owner and not viewer.others) or access.chat_mode(viewer, chat_id):
                chat_text = _load_chat_context_text(chat_id)
        if not content and not chat_text:
            return []
        combined = content + ("\n" + chat_text if chat_text else "")
        matches = identifier_prefix_matches(combined, partial)
        matches.sort(key=lambda c: (-len(c), c))
        return matches

    def _complete_worker_loop(self) -> None:
        """Persistent worker that drains the complete queue.

        Every queued item is handed to :meth:`_complete`, which drops
        stale requests via the per-connection sequence check before
        doing any real work.  The loop must NOT blindly collapse the
        queue to its newest item: requests from *different*
        connections (browser tabs) are interleaved on this one
        queue, and discarding everything but the newest would let one
        tab's keystroke swallow another tab's still-fresh
        request.  A ``None`` item is :meth:`_stop_complete_worker`'s
        sentinel: the loop returns on it.
        """
        assert self._complete_queue is not None
        q = self._complete_queue
        while True:
            item = q.get()
            if item is None:
                return
            (
                query, seq, snapshot_file, snapshot_content, chat_id,
                conn_id, tab_id,
            ) = item
            try:
                self._complete(
                    query, seq, snapshot_file, snapshot_content, chat_id,
                    conn_id, tab_id,
                )
            except Exception:
                logger.debug("autocomplete request failed", exc_info=True)

    def _complete(
        self,
        query: str,
        seq: int,
        snapshot_file: str = "",
        snapshot_content: str | None = None,
        chat_id: str = "",
        conn_id: str = "",
        tab_id: str = "",
    ) -> None:
        """Ghost text autocomplete via fast local prefix matching.

        Args:
            query: Raw query text from the chat input.
            seq: Sequence number for this request. If a newer request
                has been issued *on the same connection* (``seq`` no
                longer matches that connection's latest counter), this
                call exits early to avoid broadcasting stale results.
            snapshot_file: Atomically-captured active file path.
            snapshot_content: Atomically-captured active file content.
            chat_id: Current chat session id; passed through to the
                active-file completion so previous tasks in the same
                chat contribute identifier candidates.
            conn_id: Connection id the request arrived on (``""`` for
                direct callers).  Staleness is judged per connection so
                concurrent typing in another browser tab never
                cancels this request.
            tab_id: Chat tab the request came from (``""`` for direct
                callers).  Echoed on both replies so the page can
                tell whether the suggestion still belongs to the
                conversation on screen.
        """
        with self._state_lock:
            if seq != self._complete_seq_latest.get(conn_id, -1):
                return
        # A query under two characters has no completions; its empty
        # replies are published below like any other, under the lock.
        completions: list[dict[str, str]] = []
        if len(query) >= 2:
            completions = self._complete_many(
                query, snapshot_file, snapshot_content, chat_id, tab_id,
            )
        # Re-check freshness AFTER the (potentially slow) computation:
        # a newer request on the same connection may have advanced the
        # sequence while this one was doing file/DB work, and emitting
        # now would overwrite the newer request's result with a stale
        # one (the frontend only compares the echoed query text, which
        # can be identical across the two requests).
        fast = _ghost_suffix(query, completions)
        fast = clip_autocomplete_suggestion(query, fast)
        # Publish while still holding the lock: invalidators
        # (``setWorkDir``, disconnect) also take ``_state_lock``,
        # so once they return no stale event can be broadcast —
        # a check-then-emit outside the lock would leave a window
        # in which an already-checked stale result still escapes.
        # Nothing in the broadcast path acquires ``_state_lock``
        # (an RLock in any case), so this cannot deadlock.  A
        # completion that finishes after the worker was stopped
        # (daemon shutdown) is dropped the same way.
        with self._state_lock:
            if (
                self._complete_stopped
                or seq != self._complete_seq_latest.get(conn_id, -1)
            ):
                return
            self._emit_ghost(fast, query, conn_id, tab_id)
            self._emit_completions(completions, query, conn_id, tab_id)

    def _complete_many(
        self,
        query: str,
        snapshot_file: str = "",
        snapshot_content: str | None = None,
        chat_id: str = "",
        tab_id: str = "",
    ) -> list[dict[str, str]]:
        """Gather every fast-complete candidate for *query*.

        Returns up to :data:`_COMPLETIONS_LIMIT` ranked candidates, each
        a ``{"type": <kind>, "text": <raw suggestion>}`` dict.  The
        ``text`` field is the raw suggestion for the piece of the
        query being completed (whole query for tasks, current sentence
        partial for tricks, trailing token for identifiers); the
        frontend's ``acceptCompletion`` splices it into the input by
        replacing the longest input suffix that prefixes ``text``, so
        text the user typed before that piece is preserved.

        Sources, in dropdown order:

        * ``task`` — full task strings from ``_prefix_match_tasks``
          (most recent first).
        * ``trick`` — INJECTIONS.md trick bodies from
          ``prefix_match_tricks``, emitted verbatim.
        * ``identifier`` — single-word / dot-chained identifiers
          harvested from the active editor and chat context by
          :meth:`_active_file_identifier_matches`, emitted verbatim.
        * ``word`` — words and symbols of the user's task prompts and
          of the messages the input history keeps, from
          :func:`~kiss.server.prompt_vocabulary.vocabulary_matches`
          (most frequent first; answered from its index in memory).

        Emitted texts are the raw suggestion — never a head-spliced
        whole-input replacement.  Ghost-text and accept behaviour work
        naturally when the query is exactly the piece being completed
        (a single sentence for tricks, the trailing token for
        identifiers).

        Duplicates (same ``text``) are removed while preserving the
        earlier source's ordering so e.g. a history task that
        happens to equal a trick body never appears twice.

        Every source is the asker's own (the guest whose context the
        calling thread is in, else the owner): the tasks and messages
        that user sent, that user's tricks, and what that user may read
        of the active file and the chat.
        """
        viewer = access._caller()
        out: list[dict[str, str]] = []
        seen: set[str] = set()

        def _add(kind: str, text: str) -> None:
            if not text or text == query:
                return
            if text in seen:
                return
            seen.add(text)
            out.append({"type": kind, "text": text})

        for task in _prefix_match_tasks(
            query, limit=_COMPLETIONS_LIMIT, own=access.own_rows_sql(viewer),
        ):
            _add("task", task)
            if len(out) >= _COMPLETIONS_LIMIT:
                return out

        for trick in prefix_match_tricks(query):
            _add("trick", trick)
            if len(out) >= _COMPLETIONS_LIMIT:
                return out

        for ident in self._active_file_identifier_matches(
            query, snapshot_file, snapshot_content, chat_id, tab_id, viewer,
        ):
            _add("identifier", ident)
            if len(out) >= _COMPLETIONS_LIMIT:
                return out

        for word in vocabulary_matches(query, _COMPLETIONS_LIMIT, viewer):
            _add("word", word)
            if len(out) >= _COMPLETIONS_LIMIT:
                return out
        return out

    def _emit_completions(
        self,
        completions: list[dict[str, str]],
        query: str,
        conn_id: str,
        tab_id: str = "",
    ) -> None:
        """Emit one ``completions`` event for the fast-complete picker.

        Mirrors :meth:`_emit_ghost`'s connection scoping (the
        suggestion is delivered only to the typing connection when
        ``conn_id`` is non-empty) and echoes ``query`` so the page
        can drop stale replies for an input the user has
        since edited.

        Args:
            completions: List of ``{"type", "text"}`` items.
            query: The query string this list answers.
            conn_id: Requesting connection id (``""`` for direct callers).
            tab_id: Requesting chat tab (``""`` for direct callers).
        """
        self._emit_scoped(
            {"type": "completions", "completions": completions, "query": query},
            conn_id, tab_id,
        )

    def _emit_scoped(self, event: dict[str, Any], conn_id: str, tab_id: str) -> None:
        """Broadcast *event*, stamped with the *conn_id* and *tab_id* that are non-empty."""
        if conn_id:
            event["connId"] = conn_id
        if tab_id:
            event["tabId"] = tab_id
        self.printer.broadcast(event)

    def _emit_ghost(
        self, suggestion: str, query: str, conn_id: str, tab_id: str = "",
    ) -> None:
        """Emit one ``ghost`` autocomplete event.

        Stamped with the requesting connection's ``conn_id`` (when
        non-empty) so the suggestion is delivered only to the browser
        tab that is typing — never to a sibling whose input happens
        to hold the same text.  ``tab_id`` narrows that one connection
        down to the chat tab that typed: the page keeps a
        single ghost overlay and a single picker, so a reply with no
        tab of its own would render over whichever conversation the
        user has since switched to.

        Args:
            suggestion: The ghost-text suffix to suggest (may be ``""``).
            query: The query string this suggestion answers.
            conn_id: Requesting connection id (``""`` for direct callers).
            tab_id: Requesting chat tab (``""`` for direct callers).
        """
        self._emit_scoped(
            {"type": "ghost", "suggestion": suggestion, "query": query}, conn_id, tab_id,
        )

    def _ensure_complete_worker(self) -> None:
        """Lazily start the autocomplete worker thread on first use.

        Task processes never receive ``complete`` commands, so the
        worker thread and queue are only created for service processes
        that actually need autocomplete.

        The check-then-init is performed under ``_state_lock`` so two
        concurrent callers cannot both observe ``None`` and spawn
        duplicate worker threads (which would leak an orphan thread
        consuming from an unreferenced queue).

        The worker is published only after ``start()`` succeeded: a
        failed start (``RuntimeError: can't start new thread`` under
        thread exhaustion) used to leave a dead thread object in
        :attr:`_complete_worker`, so every later call returned early
        and requests queued forever with no consumer.

        Nothing is started once :meth:`_stop_complete_worker` ran;
        :meth:`_cmd_complete` checks the same flag before enqueueing.
        """
        with self._state_lock:
            if self._complete_worker is not None or self._complete_stopped:
                return
            self._complete_queue = queue.Queue()
            worker = threading.Thread(
                target=self._complete_worker_loop, daemon=True
            )
            worker.start()
            self._complete_worker = worker

    def _stop_complete_worker(self) -> None:
        """Stop the autocomplete worker thread; later requests are dropped.

        Run by the daemon's shutdown (``_shutdown_children``), idempotent
        and bounded.  Under ``_state_lock`` the worker is marked stopped
        (:meth:`_cmd_complete` enqueues nothing from then on, a
        completion still computing publishes nothing and no worker is
        started again), the requests still queued are dropped and the
        ``None`` sentinel :meth:`_complete_worker_loop` returns on is
        queued.  The join runs outside the lock, which the worker takes
        to publish, and gives up after five seconds: the thread is a
        daemon one, so a wedged completion cannot hold the shutdown.
        """
        with self._state_lock:
            self._complete_stopped = True
            worker, q = self._complete_worker, self._complete_queue
            if q is not None:
                while True:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break
                q.put(None)
        if worker is not None:
            worker.join(timeout=5.0)

    def _refresh_files_after_task(self, work_dir: str = "") -> None:
        """Rescan the ``@``-mention index covering *work_dir* after a task.

        Invoked by :meth:`_TaskRunnerMixin._run_task_inner` at the tail
        of every task's cleanup ``finally``: an agent creates and
        deletes files during its turn, and the picker should list the
        new ones (and drop the deleted ones) on the very next ``@``
        rather than after the index's next staleness refresh.  The
        rescan runs on the registry's worker thread and re-lists only
        directories whose mtime changed.

        No ``files`` event is broadcast: an unsolicited reply stamped
        ``conn_id="", prefix=""`` would be accepted by every client
        whose picker shows a bare ``@`` — including pages whose tab
        roots at a DIFFERENT work_dir — overwriting their picker with
        files from this task's workspace (fixer-5 F5-03/R5-03).

        A work_dir whose covering root was never indexed is left
        alone: the first ``getFiles`` there scans it from scratch.  An
        empty *work_dir* is the daemon-wide one (a task always names
        the folder it ran in, a guest's too).
        A guest's task ends in that guest's context: the index is the
        one of the guest's own registry
        (:meth:`FileIndexRegistry.of_current`).
        """
        self._file_index.of_current().refresh(work_dir or self.work_dir)

    def _picker(self, work_dir: str) -> Picker | None:
        """Return what the ``@``-mention picker of whoever is current searches in *work_dir*.

        The owner's lists the work dir and the rest of the home
        directory.  A guest's lists the work dir alone, from the
        guest's own registry (:meth:`FileIndexRegistry.of_current`):
        the home directory is the owner's.  ``None`` while the folder
        is not indexed yet.
        """
        picker = self._file_index.of_current().picker_for(work_dir)
        if picker is None or user_context.current() is None:
            return picker
        return Picker(picker.local, None, None)

    def _emit_files(
        self,
        ranked: list[dict[str, Any]],
        conn_id: str,
        loading: bool = False,
        prefix: str = "",
        tab_id: str = "",
        work_dir: str = "",
    ) -> None:
        """Emit one ``files`` event for the ``@``-mention picker.

        Stamped with the requesting connection's ``conn_id`` (when
        non-empty) so the file list pops the picker only on the
        connection that typed ``@`` — never on a sibling connection.

        Every event also echoes the ``prefix`` it was ranked for —
        the picker's analogue of the ``ghost`` event's echoed
        ``query``.  The populated reply for a cache miss arrives
        asynchronously after a background directory scan, so the
        frontend needs the prefix to drop late replies for an
        ``@``-mention the user has since edited or abandoned (a
        prefix-less reply used to re-open the picker over the input
        and swallow the next Enter keystroke).  The directory the
        request resolved to is stamped the same way (the daemon-wide
        one for a request that named none, spelled as ``configData``
        reports it): the page drops a reply for a directory its tab no
        longer browses, so a workspace pick on another surface that
        lands while a cold index builds cannot leave the old
        workspace's files in the picker (A16-3).

        Args:
            ranked: Ranked file suggestion dicts to send.
            conn_id: Requesting connection id (``""`` for direct callers).
            loading: True for the immediate empty reply sent while a
                background directory scan is still running.
            prefix: The ``@``-mention query this reply was ranked for.
            tab_id: Requesting chat tab (``""`` for direct callers).  A
                page can show several chat tabs over one connection,
                and they share a single picker element, so the tab is
                what actually identifies the owner of the reply.
            work_dir: The directory the ``getFiles`` command resolved to.
        """
        event: dict[str, Any] = {
            "type": "files", "files": ranked, "prefix": prefix, "workDir": work_dir,
        }
        if loading:
            event["loading"] = True
        self._emit_scoped(event, conn_id, tab_id)

    def _get_files(
        self,
        prefix: str,
        work_dir: str = "",
        conn_id: str = "",
        tab_id: str = "",
    ) -> None:
        """Send file list for the ``@``-mention picker, scoped to *work_dir*.

        ``work_dir`` selects the directory the picker is rooted at.  An
        empty value falls back to ``self.work_dir`` for the owner: the
        chat page stamps the active tab's ``workDir`` on the
        ``getFiles`` command so tabs with different working directories
        see their own files, independent of the daemon-wide default.
        Each item's ``text`` is the mention to insert verbatim:
        ``./path`` for entries of the work dir, ``~/path`` for entries
        elsewhere below the home directory (see
        :class:`kiss.server.file_index.Picker`).

        Must not block the message-handling thread (H9).  When the
        index covering the work_dir is ready the reply is a few
        milliseconds of substring search and is emitted synchronously.
        Otherwise an empty ``loading=true`` list is emitted at once and
        :meth:`FileIndexRegistry.ensure` builds the index on its worker
        thread, which then runs :meth:`_emit_indexed_files` to deliver
        the populated reply.

        Replies are guarded by a per-connection request token
        (``_files_latest_request``): a newer ``getFiles`` from the
        same connection (a later keystroke, or the same prefix typed in
        a tab rooted elsewhere) supersedes this one, so a slow build's
        reply is dropped instead of overwriting the newer picker
        contents.  The token is removed once the request is answered
        or abandoned, so the map only ever holds connections with a
        build in flight.

        A guest's picker is rooted where the guest may work: *work_dir*
        when it is such a folder, else the work folder of the guest's
        home (:func:`kiss.core.guest.work_dir`).  An empty value is
        that work folder too: the daemon-wide folder is the owner's
        choice, and the root of a guest's picker only when the guest
        names it and may work there.  The picker lists its folder
        alone (:meth:`_picker`) and ranks without the usage counts,
        which are the owner's (:func:`_file_usage`).  The index is built
        by the worker of the asker's own registry
        (:meth:`FileIndexRegistry.of_current`); the reply of a cold
        index is then sent in the asker's context.

        A folder the doors do not show the asker
        (:func:`kiss.core.guest.browsable`: a folder of another user of
        the machine, also one whose share has ended) is answered with
        an empty list at once, and what the asker's registry listed of
        it before, in this run of the daemon or an earlier one, is
        dropped by the build queued here.
        """
        wd = guest.work_dir(work_dir) or self.work_dir
        token: object = object()
        with self._state_lock:
            self._files_latest_request[conn_id] = token
        if not guest.browsable(wd):
            self._file_index.of_current().ensure(wd)
            self._emit_files([], conn_id, prefix=prefix, tab_id=tab_id, work_dir=wd)
            self._release_files_token(conn_id, token)
            return
        picker = self._picker(wd)
        if picker is None:
            # The placeholder must be emitted BEFORE the build is
            # requested.  Both events belong to the same request and
            # carry the same prefix, so the client cannot tell a stale
            # one from a fresh one; starting the producer first lets a
            # quick build's populated reply be overwritten by the empty
            # placeholder that follows it (R09-3).
            self._emit_files(
                [], conn_id, loading=True, prefix=prefix, tab_id=tab_id, work_dir=wd,
            )
            on_ready = functools.partial(
                user_context.run_in, user_context.current(),
                self._emit_indexed_files, prefix, wd, conn_id, tab_id, token,
            )
            if not self._file_index.of_current().ensure(wd, on_ready):
                # Registry stopped or its worker could not start: nobody
                # will answer, so do not leave the token behind.
                self._release_files_token(conn_id, token)
            return
        try:
            ranked = picker.search(prefix, _file_usage())
            self._emit_files(ranked, conn_id, prefix=prefix, tab_id=tab_id, work_dir=wd)
        finally:
            # This request is answered (or has failed for good — e.g.
            # ``_load_file_usage`` hit an unopenable database, which
            # used to strand the token and wedge the picker;
            # gpt-5.6-sol conc review, finding 9); drop its token
            # either way.  The identity check keeps a newer request's
            # token intact.
            self._release_files_token(conn_id, token)

    def _emit_indexed_files(
        self,
        prefix: str,
        work_dir: str,
        conn_id: str,
        tab_id: str,
        token: object,
    ) -> None:
        """Deliver the populated reply of a ``getFiles`` that hit a cold index.

        *work_dir* is the resolved root, stamped on the reply.  Runs on
        the :class:`FileIndexRegistry` worker thread once the root it
        built is ready.  The picker is resolved again: a work_dir
        below the home directory is served by the home index unless the
        home scan turned out to skip it (gitignored, collapsed bulk
        data), in which case the work_dir becomes a root of its own and
        one more build round is requested with the same callback.  A
        request that is no longer the connection's latest (``token``)
        when its turn comes is dropped at once: every keystroke of a
        cold picker queues one, and neither the usage read nor the
        ranking is done for nobody.  The reply is emitted only while
        ``token`` is still the latest; ranking happens outside
        ``_state_lock`` (the usage read is a database query) and the
        token check plus emission happen under it, so a superseding
        request's own emission can never be followed by this stale one
        (audit0903 F5).
        """
        try:
            if not self._files_is_latest(conn_id, token):
                return  # superseded before the worker came to it: nothing looked up
            picker = self._picker(work_dir)
            if not self._files_is_latest(conn_id, token):
                return  # superseded meanwhile: neither ranked nor given a second round
            if picker is None:
                on_ready = functools.partial(
                    user_context.run_in, user_context.current(),
                    self._emit_indexed_files, prefix, work_dir, conn_id, tab_id, token,
                )
                if not self._file_index.of_current().ensure(work_dir, on_ready):
                    self._release_files_token(conn_id, token)
                return
            ranked = picker.search(prefix, _file_usage())
            with self._state_lock:
                reqs = self._files_latest_request
                if reqs.get(conn_id) is not token:
                    return
                self._emit_files(
                    ranked, conn_id, prefix=prefix, tab_id=tab_id, work_dir=work_dir,
                )
                reqs.pop(conn_id, None)
        except Exception:
            # ``_load_file_usage`` hitting a corrupt ``history.db`` must
            # not strand the token: the connection's next ``getFiles``
            # has to complete normally (A-C1).
            logger.exception("indexed file-picker reply failed for %s", work_dir)
            self._release_files_token(conn_id, token)

    def _files_is_latest(self, conn_id: str, token: object) -> bool:
        """Whether *token* is still *conn_id*'s latest ``getFiles`` request."""
        with self._state_lock:
            return self._files_latest_request.get(conn_id) is token

    def _release_files_token(self, conn_id: str, token: object) -> None:
        """Forget *token* if it is still *conn_id*'s latest ``getFiles`` request."""
        with self._state_lock:
            reqs = self._files_latest_request
            if reqs.get(conn_id) is token:
                del reqs[conn_id]

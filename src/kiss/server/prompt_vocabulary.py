# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Every word and symbol of the prompts a user ran, for the composer's completion.

The chat composer completes the word or symbol being typed from the
history of whoever types: each user of the machine has an index of
their own prompts, and nobody is offered a word another user wrote:

* task prompts, all of them: the ``task_history`` rows that are not
  sub-agent tasks;
* messages typed into running tasks, as far as the input history keeps
  them: ``steer_inputs`` holds the newest 1,000 distinct ones
  (``persistence._MAX_STEER_INPUTS``), and the entries of an older
  message go when its row does.

The ``result`` column is never read.

An *entry* is a word or a symbol, cased as typed:

* a word starts with a letter of any script or an underscore and goes
  on with letters, digits and underscores (``_complete_many``,
  ``naïve``, ``数据库``), with the marks and joiners a script writes
  inside its words (``বাংলা``) and with single apostrophes between two
  of its characters, straight or typographic (``doesn't``, ``user’s``);
* a symbol is words joined by single dots or hyphens (``os.path.join``,
  ``user_config.py``, ``kiss-web``), or a command-line flag
  (``--read-only``).

Every other character separates, the slash included: a path is
completed one segment at a time, wherever it starts, because the
composer completes what follows the last separator.  The words of a
symbol are entries too.  What is not an entry:

* what begins with a digit (``2026-11-28``, ``404``, ``3rdParty``): a
  decimal digit of any script, ``\\d`` to ``re``.  Any other numeral
  (``½``, ``Ⅷ``, ``①``) is a letter to ``re``, and so to this module;
* what is shorter than 3 characters, or longer than 80: a pasted hash,
  a base64 blob.

Matching is case-sensitive, and what is offered is always longer than
what was typed.

A completion request never waits for the history.  It answers from the
index in hand, a sorted list searched by bisection, and at most wakes
the module's background thread: when the index is another database's,
or when SQLite says that something was committed since the request's
thread last asked (``PRAGMA data_version`` and the connection's own
change counter).  All reading is that thread's.  It counts each
table's rows, reads the rows added since its last pass, a batch at a
time, and merges their entries into a copy of the sorted list; rows
that went away (a deleted task) make it read the table again and merge
the difference; another database (its path, or the file at it) makes
it start over.  The new index then replaces the old one in one
assignment.  So the words of a prompt are offered a moment after it is
stored, not necessarily by the very next request, and the entries a
request gets are never half built and never another database's.
"""

from __future__ import annotations

import heapq
import logging
import re
import sqlite3
import threading
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Generator, Mapping
from contextlib import closing

from kiss.agents.sorcar.chat_summary import NOT_SUBAGENT
from kiss.agents.sorcar.persistence import (
    _EVERY_ROW,
    _close_thread_db,
    _get_db,
    _RowFilter,
    _rw_lock,
    _safe_str,
    _thread_local,
)
from kiss.server import access

logger = logging.getLogger(__name__)

#: Shortest and longest entry kept.  A shorter one cannot extend the two
#: characters a completion needs; a longer one is a pasted blob.
_MIN_ENTRY_CHARS = 3
_MAX_ENTRY_CHARS = 80

#: Shortest typed word or symbol that is completed, as for the editor's
#: identifiers (``autocomplete.trailing_identifier``).
_MIN_TYPED_CHARS = 2

#: Rows fetched per hold of the database's read lock.
_BATCH_ROWS = 256

#: Stretches of text whose entries are remembered while a table is read.
_REMEMBERED = 65536

# Not ASCII and no word character to ``re``: what may be a mark or a joiner.
_OUTSIDE = re.compile(r"[^\x00-\x7f\w]")
_JOIN_CONTROLS = "\u200c\u200d"
# What a word goes on with after its first character: word characters,
# and single apostrophes between them.  The quantifiers are possessive:
# a word is never cut short, and a run of any length is matched in
# linear time.
_REST = r"\w*+(?:['’]\w++)*+"
_WORD = re.compile(rf"(?<!\w)[^\W\d]{_REST}")
# A symbol does not begin after an apostrophe inside a word: the word
# was read from its start, and beginning again after each apostrophe of
# a long run (a'b'c'...) would read the rest of the run once more every
# time, in quadratic time.
_SYMBOL = re.compile(
    rf"(?<![\w.\-])-{{1,2}}[^\W\d]{_REST}(?:[.\-]\w{_REST})*+"  # a flag: --read-only
    rf"|(?<!\w)(?<!\w['’])[^\W\d]{_REST}(?:[.\-]\w{_REST})++"  # joined words: os.path.join
)
# What no symbol holds, and what no word holds: after one of these, what
# the pattern finds is the same whatever the text before it.
_NOT_OF_SYMBOL = re.compile(r"[^\w.\-'’]")
_NOT_OF_WORD = re.compile(r"[^\w'’]")
# Sorts after every character an entry can hold.
_LAST_CHAR = "\U0010ffff"


def _stand_in(outside: re.Match[str]) -> str:
    """Return a digit for a mark or a joiner, and any other character as it is."""
    char = outside.group()
    return "0" if char in _JOIN_CONTROLS or unicodedata.category(char)[0] == "M" else char


def _shadow(text: str) -> str:
    """Return *text* as the patterns read it: a digit for each mark and joiner.

    ``\\w`` matches letters and digits, not the combining marks
    (``বাংলা`` is letter, mark, mark, letter, mark) nor the zero-width
    joiners written inside the words of many scripts.  A digit is what
    they are to a word: it goes on with one and cannot begin with one.
    The result is as long as *text*, so what a pattern finds in it is
    cut from *text* at the same places.
    """
    return text if text.isascii() else _OUTSIDE.sub(_stand_in, text)


def _stretch_entries(stretch: str) -> tuple[str, ...]:
    """Return the words and symbols of one stretch of a text between white space."""
    shadow = _shadow(stretch)
    spans = [found.span() for pattern in (_WORD, _SYMBOL) for found in pattern.finditer(shadow)]
    return tuple(
        stretch[start:end]
        for start, end in spans
        if _MIN_ENTRY_CHARS <= end - start <= _MAX_ENTRY_CHARS
    )


def _text_entries(text: str, remembered: dict[str, tuple[str, ...]]) -> set[str]:
    """Return the distinct entries of one prompt.

    No entry holds white space, so each stretch between white space is
    read on its own, and once: prompts repeat their words, and
    *remembered* holds the entries of the stretches met while a table
    is read.  What it keeps is bounded: :data:`_REMEMBERED` stretches,
    none longer than an entry, so a pasted blob is parsed and forgotten.
    """
    entries: set[str] = set()
    for stretch in set(text.split()):
        found = remembered.get(stretch)
        if found is None:
            found = _stretch_entries(stretch)
            if len(stretch) <= _MAX_ENTRY_CHARS and len(remembered) < _REMEMBERED:
                remembered[stretch] = found
        entries.update(found)
    return entries


def _typed_prefixes(query: str) -> list[str]:
    """Return what the end of *query* is in the middle of: the symbol, then its last word.

    The end of the query is read as a prompt is, by the same patterns,
    and what they find ending where the query ends is being typed: so
    it begins where an entry would (``main..os.pa`` and
    ``2026-11-28-os.pa`` are in the middle of ``os.pa``).  Empty when
    the query does not end in a character of a word.

    Only the last 80 characters are read, as far back as the longest
    entry reaches.  Of a longer query, a symbol counts only after a
    character that no symbol holds, and a word after one that no word
    holds: what may go on from before those 80 characters is longer
    than any entry, or where it begins cannot be told, and it is not
    completed, while the last word of such a symbol is completed all
    the same.
    """
    tail = query[-_MAX_ENTRY_CHARS:]
    shadow = _shadow(tail)
    whole = len(tail) == len(query)
    return [
        tail[found.start():]
        for pattern, apart in ((_SYMBOL, _NOT_OF_SYMBOL), (_WORD, _NOT_OF_WORD))
        for found in pattern.finditer(shadow)
        if found.end() == len(tail)
        and len(tail) - found.start() >= _MIN_TYPED_CHARS
        and (whole or apart.search(shadow, 0, found.start()))
    ]


def _database() -> tuple[sqlite3.Connection, object]:
    """Return the calling thread's connection and the database it is open on.

    The database is named by its path and the identity of the file at
    it, as persistence recorded them when it opened the connection: a
    file put at the same path later is another database.

    Raises:
        sqlite3.Error: The database could not be opened.
    """
    db = _get_db()
    return db, (_thread_local.path, _thread_local.file_id)


def _home(database: object, own: _RowFilter) -> object:
    """Return what an index is of: *database*, and the rows of it that the filter *own* keeps."""
    return database, own[0], tuple(own[1])


def _batches(
    db: sqlite3.Connection, sql: str, params: tuple[object, ...],
) -> Generator[list[sqlite3.Row]]:
    """Yield the rows of *sql* run with *params*, :data:`_BATCH_ROWS` at a time, in any order.

    The database's read lock is held while a batch is fetched and
    released while the caller works on it, so indexing a large history
    never keeps this process's writers waiting.  That needs a statement
    whose rows come as they are found: one that sorts them reads the
    whole table before it hands over the first.
    """
    with _rw_lock.read_lock():
        cursor = db.execute(sql, params)
    try:
        while True:
            with _rw_lock.read_lock():
                batch = cursor.fetchmany(_BATCH_ROWS)
            if not batch:
                return
            yield batch
    finally:
        cursor.close()


def _difference(found: Mapping[str, int], counts: Mapping[str, int]) -> dict[str, int]:
    """Return what turns *counts* into *found*: each entry counted differently, and by how much."""
    change = {
        entry: count - counts.get(entry, 0)
        for entry, count in found.items()
        if count != counts.get(entry, 0)
    }
    change.update((entry, -count) for entry, count in counts.items() if entry not in found)
    return change


class _Source:
    """One table's texts, counted: in how many of them each entry occurs.

    The counts cover the ``_rows`` rows read so far.  ``_mark`` is the
    largest rowid among them and ``_mark_key`` that row's key; together
    with the number of rows they tell rows added later (a larger rowid)
    from rows that went away (fewer rows up to the mark, or another row
    at it: SQLite gives the rowid of a deleted last row to the next).
    Where a row can become another user's as it is (*changes_hands*),
    a user may get one row for each row they lose up to the mark, which
    leaves all three as they were: the rowids counted are kept too
    (``_listed``) and compared with the user's rows of now.

    Args:
        table: The table's name.
        key: The column whose value no two rows of the table share.
        text: The column of the text.
        where: The SQL condition of the rows that count.
        own: The filter that keeps the rows of the user the index is
            for, over the table's ``user`` column
            (``access.own_rows_sql``).
        changes_hands: Whether a row's ``user`` is ever written again.
    """

    def __init__(
        self, table: str, key: str, text: str, where: str, own: _RowFilter,
        changes_hands: bool = False,
    ) -> None:
        # Unfiltered, a row is the user's whoever typed it last: nothing to list.
        self._listing = (
            f"SELECT rowid FROM {table} WHERE {where} {own[0]} AND rowid <= ?"
            if changes_hands and own[0] else ""
        )
        self._listed: set[int] = set()
        where = f"{where} {own[0]}"
        self._own = tuple(own[1])
        self._census = (
            f"SELECT (SELECT COUNT(*) FROM {table} WHERE {where}), "
            f"(SELECT COUNT(*) FROM {table} WHERE {where} AND rowid > ?), "
            f"(SELECT {key} FROM {table} WHERE {where} AND rowid = ?)"
        )
        self._read = f"SELECT rowid, {key}, {text} FROM {table} WHERE {where} AND rowid > ?"
        self._counts: dict[str, int] = {}
        self._rows = 0
        self._mark = 0
        self._mark_key: object = None

    def sync(self, db: sqlite3.Connection) -> Mapping[str, int]:
        """Bring the counts up to date with the table.

        Rows added since the last call are read and counted in; when
        rows went away, the whole table is read again.

        Args:
            db: The calling thread's connection.

        Returns:
            What changed: for each entry, in how many more texts it
            occurs than before (negative: in fewer).  Empty when the
            counts were current.

        Raises:
            sqlite3.Error: The table could not be read; the counts are
                left as they were.
        """
        listed: set[int] = set()
        with _rw_lock.read_lock():
            total, fresh, mark_key = db.execute(
                self._census, (*self._own, *self._own, self._mark, *self._own, self._mark),
            ).fetchone()
            if self._listing:
                listed.update(r for (r,) in db.execute(self._listing, (*self._own, self._mark)))
        intact = (
            total - fresh == self._rows and mark_key == self._mark_key and listed == self._listed
        )
        if intact and not fresh:
            return {}
        rows, mark, key = (self._rows, self._mark, self._mark_key) if intact else (0, 0, None)
        if not intact:
            listed.clear()
        found: Counter[str] = Counter()
        remembered: dict[str, tuple[str, ...]] = {}
        with closing(_batches(db, self._read, (*self._own, mark))) as batches:
            for batch in batches:
                for rowid, row_key, raw in batch:
                    found.update(_text_entries(_safe_str(raw), remembered))
                    if rowid > mark:
                        mark, key = rowid, row_key
                rows += len(batch)
                if self._listing:
                    listed.update(rowid for rowid, _, _ in batch)
        change = found if intact else _difference(found, self._counts)
        # Entry by entry, so that the counts keep the strings they hold
        # and the index, which shares them, holds each entry once.
        for entry, more in change.items():
            count = self._counts.get(entry, 0) + more
            if count:
                self._counts[entry] = count
            else:
                del self._counts[entry]
        self._rows, self._mark, self._mark_key, self._listed = rows, mark, key, listed
        return change


def _new_sources(own: _RowFilter) -> tuple[_Source, ...]:
    """Return the two tables of user-typed text, nothing counted yet.

    Args:
        own: The filter that keeps the rows of the user the index is for.
    """
    return (
        _Source("task_history", key="id", text="task", where=NOT_SUBAGENT, own=own),
        # A message typed again is the row of whoever typed it last.
        _Source(
            "steer_inputs", key="text", text="text", where="TRUE", own=own, changes_hands=True,
        ),
    )


class _Snapshot:
    """The entries of one user in one database in sorted order; never changed once made.

    Args:
        home: What the entries are of: the database (its path and the
            identity of the file at it) and the filter that keeps the
            user's rows; ``None`` for no database.
        entries: The entries, sorted.
        ranks: For each entry, minus the number of texts it occurs in:
            the smallest pair of rank and entry is the most frequent
            entry and, among equally frequent ones, the first in
            sorted order.
    """

    def __init__(self, home: object, entries: list[str], ranks: list[int]) -> None:
        self.home = home
        self._entries = entries
        self._ranks = ranks

    def plus(self, change: Mapping[str, int]) -> _Snapshot:
        """Return the snapshot this one becomes when the counts change by *change*.

        One pass over the changed entries in sorted order; the
        stretches between them are copied as they are, so nothing but
        *change* is sorted.

        Args:
            change: For each entry to add, to drop or to count anew,
                the difference in the number of texts it occurs in.

        Returns:
            The new snapshot; this one when *change* is empty.
        """
        if not change:
            return self
        entries: list[str] = []
        ranks: list[int] = []
        done = 0
        for entry in sorted(change):
            at = bisect_left(self._entries, entry, done)
            entries += self._entries[done:at]
            ranks += self._ranks[done:at]
            rank = -change[entry]
            done = at
            if at < len(self._entries) and self._entries[at] == entry:
                # The string already held, not its equal.
                entry = self._entries[at]
                rank += self._ranks[at]
                done = at + 1
            if rank:
                entries.append(entry)
                ranks.append(rank)
        entries += self._entries[done:]
        ranks += self._ranks[done:]
        return _Snapshot(self.home, entries, ranks)

    def extending(self, prefix: str, limit: int) -> list[str]:
        """Return the entries that start with *prefix* and are longer than it.

        A binary search finds them, since they are neighbours in the
        sorted list; the *limit* most frequent are then picked in one
        pass over them.

        Args:
            prefix: The typed start of a word or symbol, cased as typed.
            limit: The most entries to return.

        Returns:
            The entries, most frequent first; equally frequent ones in
            sorted order.
        """
        low = bisect_right(self._entries, prefix)
        high = bisect_left(self._entries, prefix + _LAST_CHAR, low)
        best = heapq.nsmallest(limit, zip(self._ranks[low:high], self._entries[low:high]))
        return [entry for _, entry in best]


class PromptVocabulary:
    """The index of the words and symbols one user typed, kept in step with the database.

    Requests read the snapshot in hand and wake the background thread;
    that thread, one at a time, reads the database and replaces the
    snapshot.  Which rows are the user's is said by each request (the
    filter of ``access.own_rows_sql``): the owner's rows are all but
    the guests', so their index starts over when a guest is added.
    """

    def __init__(self) -> None:
        # Guards the two flags: whether a background thread is at work,
        # and whether a request asked for another look meanwhile.
        self._lock = threading.Lock()
        self._running = False
        self._again = False
        self._snapshot = _Snapshot(None, [], [])
        # Whose rows the background thread reads: the filter of the
        # request that woke it last.
        self._own: _RowFilter = _EVERY_ROW
        # The background thread's own: the counts the snapshot is made of.
        self._sources: tuple[_Source, ...] = ()
        # Per thread: the database state at which that thread last woke
        # the background thread (its connection, the connection's
        # ``data_version`` and its count of own changes).
        self._seen = threading.local()

    def current(self, own: _RowFilter = _EVERY_ROW) -> _Snapshot | None:
        """Return the index in hand if it is of the rows *own* keeps; never reads the history.

        Wakes the background thread first when the index is another
        database's or of other rows, or when anything was committed
        since the calling thread last asked.  A thread that cannot be
        started now is started by a later call.

        Args:
            own: The filter that keeps the user's rows.

        Returns:
            The index, or ``None`` while there is none of these rows of
            this database.

        Raises:
            sqlite3.Error: The database could not be opened.
        """
        db, database = _database()
        home = _home(database, own)
        # Read before the wake-up: a commit landing after it changes the
        # next call's stamp, which then wakes the thread again.
        with _rw_lock.read_lock():
            version = db.execute("PRAGMA data_version").fetchone()[0]
        stamp = (db, version, db.total_changes)
        seen = self._seen
        snapshot = self._snapshot
        if snapshot.home != home or getattr(seen, "stamp", None) != stamp:
            try:
                self._wake(own)
            except RuntimeError:
                logger.debug("No thread for the prompt vocabulary", exc_info=True)
            else:
                # Where the stamps were before the wake-up: a reading
                # that failed since then has put them aside, and this
                # thread's next request wakes a thread again.
                seen.stamp = stamp
        return snapshot if snapshot.home == home else None

    def _wake(self, own: _RowFilter) -> None:
        """Have the background thread look at the database: now, or once more after its pass.

        Args:
            own: The filter that keeps the user's rows, for that look.

        Raises:
            RuntimeError: No thread can be started now.
        """
        with self._lock:
            self._own = own
            if self._running:
                self._again = True
                return
            threading.Thread(target=self._build, name="prompt-vocabulary", daemon=True).start()
            # Set once the thread runs, and before it can clear it: it
            # takes this lock for that.
            self._running = True

    def _build(self) -> None:
        """Bring the index up to date, again for as long as requests ask; the thread's body."""
        try:
            while True:
                try:
                    self._sync()
                except Exception:
                    # Every thread's stamp is put aside: its next
                    # request starts another reading.
                    self._seen = threading.local()
                    logger.debug("Reading the history for its vocabulary failed", exc_info=True)
                with self._lock:
                    if not self._again:
                        self._running = False
                        return
                    self._again = False
        finally:
            _close_thread_db()

    def _sync(self) -> None:
        """Bring the index up to date with the database; only the background thread calls it.

        Starts over when the database is not the one the index was made
        from (its path changed, or the file at that path was replaced)
        and when the user's rows are others than they were.
        """
        db, database = _database()
        own = self._own
        home = _home(database, own)
        snapshot = self._snapshot
        if snapshot.home != home:
            snapshot = _Snapshot(home, [], [])
            self._sources = _new_sources(own)
        try:
            for source in self._sources:
                snapshot = snapshot.plus(source.sync(db))
        finally:
            # Also when a later source failed: the index never lags the
            # counts it was made from.
            self._snapshot = snapshot


_VOCABULARIES: dict[str, PromptVocabulary] = {}
"""The index of each user who asked: ``""`` for the owner, else the guest's address."""

_VOCABULARIES_LOCK = threading.Lock()


def _vocabulary(viewer: access.Viewer) -> PromptVocabulary:
    """Return the index of *viewer*'s own prompts, made at their first request."""
    user = "" if viewer.owner else viewer.user
    with _VOCABULARIES_LOCK:
        if user not in _VOCABULARIES:
            _VOCABULARIES[user] = PromptVocabulary()
        return _VOCABULARIES[user]


def vocabulary_matches(query: str, limit: int, viewer: access.Viewer | None = None) -> list[str]:
    """Return the words and symbols *viewer* typed that extend what *query* ends in.

    The entries that extend the whole symbol being typed
    (``os.path.jo`` gives ``os.path.join``) come before those that
    extend only its last word (``join``); within each group the entry
    found in the most prompts comes first, equally frequent ones in
    sorted order.  Matching is case-sensitive and an entry is always
    longer than what was typed, as for the editor's identifiers.

    The answer comes from the index in hand and never waits for the
    history: the call at most wakes the background thread that reads
    it, so the entries of a prompt follow a moment after it is stored.

    Args:
        query: The composer's text; the caret is at its end.
        limit: The most entries to return.
        viewer: Who types; the owner of the machine when not given.
            The entries are of the prompts and messages that user
            sent, never another user's.

    Returns:
        Up to *limit* entries.  Empty when the query does not end in two
        characters of a word or symbol, while the first index of this
        database is being built, and when the database cannot be opened.
    """
    if viewer is None:
        viewer = access.viewer_of({})
    try:
        # Asked whatever the query ends in: the index is then up to date
        # by the time a word is two characters long.
        snapshot = _vocabulary(viewer).current(access.own_rows_sql(viewer))
    except sqlite3.Error:
        logger.debug("The prompt vocabulary could not be read", exc_info=True)
        return []
    if snapshot is None:
        return []
    matches: list[str] = []
    for prefix in _typed_prefixes(query):
        matches += [entry for entry in snapshot.extending(prefix, limit) if entry not in matches]
    return matches[:limit]

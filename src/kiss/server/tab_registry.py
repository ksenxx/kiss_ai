# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The server-canonical shared tab registry.

Every connected client (every browser tab of the web app) mirrors
the chat tabs of its user.  The daemon owns the canonical,
ordered tab list; clients never persist a tab set of their own — they
reconcile against the full ``tabs_state`` snapshot of their user's
tabs that the daemon sends after every mutation.

A tab belongs to one user: the owner of the machine (``""``) or a
guest, a user the owner lets sign in, whose address the entry holds
as ``user``.  An entry of the owner has no such key, so a machine
nobody else signs in to keeps the file it always had.  A tab is the
user's who made it, which the registry learns from the commands that
name it (:meth:`TabRegistry.claim`, :meth:`TabRegistry.user_of`).
A daemon that has this machine registered makes tabs here for its own
users, over the owner's connection: those of its owner are the
owner's here, those of a guest of its own are kept under a user of
that guest alone (:func:`peer_user`), so each of them has a tab on a
chat of this machine, as each has on a chat of that one.

INVARIANT: a chat id is bound to AT MOST ONE tab of a user.  Binding
a chat to a tab atomically displaces (removes) any other tab of the
same user bound to the same chat — the newest bind wins — and loading
/ merging skips a user's duplicate chat bindings.  Because every
client mirrors its user's tabs verbatim, the invariant guarantees
that no client ever shows two open tabs for the same chat.

Only top-level chat tabs live here.  Sub-agent tabs are derived state
(recreated on every client from ``openSubagentTab`` broadcasts and
session replays) and content tabs (files, directories, terminals)
are client-local, so neither is registered.

A tab's entry also holds what the user picked for its chat (see
:data:`_PICK_KEYS`): the picks reach every client with the entry, are
saved with it and go when the tab is closed or comes to show another
chat.

The registry persists to ``KISS_HOME/tabs.json`` with atomic writes
(unique sibling temp file + ``os.replace``, via
:func:`kiss.core.utils.atomic_write_text`) so tabs survive daemon
restarts and a reader never sees a torn document.  The file has
exactly ONE owner: a registry loads it once and publishes its complete
in-memory list on every save, so a second live registry on the same
file would overwrite the first one's tabs with a stale snapshot.
Daemon startup guarantees one canonical daemon per ``KISS_HOME`` (the
WSS port bind), and a server embedded in another process that
shares the KISS home — the channel launcher's private-endpoint daemon —
owns a private registry file instead
(``AgentServer.use_private_tab_registry``).  A thread lock therefore
suffices for the registry's in-memory readers and writers; the unique
temp name is belt-and-braces for a sibling instance (a test next to a
live daemon) that the lock cannot see.
"""

from __future__ import annotations

import enum
import json
import logging
import threading
from pathlib import Path
from typing import Any

from kiss.core.locked import locked_call
from kiss.core.utils import atomic_write_text, is_root_dir

logger = logging.getLogger(__name__)


class OpenTabOutcome(enum.Enum):
    """Atomic result of :meth:`TabRegistry.open_tab`.

    The outcome is decided in ONE locked section so callers never
    need an unlocked follow-up probe (``has_tab``) to tell "already
    registered" apart from "registry full" — a concurrent ``closeTab``
    between two such calls used to turn a benign re-announce of an
    existing tab into a spurious "Tab limit reached" rejection.
    """

    OPENED = "opened"
    """A new tab was appended (and the registry persisted)."""

    EXISTS = "exists"
    """The tab id is already registered, or blank; nothing changed."""

    FULL = "full"
    """The registry is at its hard cap, or the id is no tab's and
    not blank (:func:`_no_tab`); the tab was refused."""

    REPLAYED = "replayed"
    """The open's ``ack`` token was already decided (a page's transport
    re-sent a batch whose confirmation was lost); nothing changed."""


_MAX_TITLE_CHARS = 200
"""Cap stored titles: clients clip for display, the wire stays small."""

_MAX_TABS = 512
"""Hard cap on the registered tabs of one user so a buggy client cannot
grow the registry (and its user's ``tabs_state`` snapshots) without
bound.  Per user: one user's tabs never keep another from opening one."""

_MAX_NOTED = 4096
"""How many tabs without an entry the registry remembers as one user's
(:meth:`TabRegistry.claim`): the tabs that user's pages made and never
announced, their views that are listed nowhere, and the tabs of theirs
that were closed.  Per user: nobody's tabs cost another user one.  Not
among them: the tabs that programs on this machine named for the
owner (*spare* at :meth:`TabRegistry.claim`), which have as much room
beside and are noted beyond it when they are all open."""

_MAX_TAB_ID_CHARS = 1024
"""How long the id of a tab may be.  A page's id is a few dozen
characters and every level of sub-agents adds as many: two dozen
levels fit.  A longer id is no tab's (:func:`_no_tab`): it is told
where an id comes in, so what an id costs to keep and to look up does
not grow with what a client sends."""

_MAX_DECIDED_ACKS = 4096
"""How many ``openTab`` ``ack`` tokens :meth:`TabRegistry.open_tab`
remembers (oldest forgotten first): a page re-sends an open whose
confirmation its connection lost on its next connection, so the
memory must span the opens every page makes between the two."""


_PICK_KEYS = ("pickedWorkDir", "pickedModel", "pickedModelMachine")
"""The keys an entry has only while its chat has that pick: the folder
of this machine picked in the chat's header, the model picked in its
composer, and the registered machine that model was picked for (none:
this machine).  An entry without picks is the six keys of
:func:`_entry`, and ``user`` when the tab is a guest's."""


def _clean_str(value: Any, max_len: int = 0) -> str:
    """Return *value* as a stripped string (``""`` for non-strings)."""
    if not isinstance(value, str):
        return ""
    out = value.strip()
    return out[:max_len] if max_len else out


def _entry(
    tab_id: str,
    chat_id: str = "",
    title: str = "",
    work_dir: str = "",
    scope_work_dir: str = "",
    task_id: str = "",
    user: str = "",
) -> dict[str, str]:
    """Return a registry entry (every field already cleaned; a blank title reads ``new chat``).

    The entry of a guest's tab names that guest (*user*); the owner's has no ``user``.
    """
    entry = {
        "tabId": tab_id,
        "chatId": chat_id,
        "title": title or "new chat",
        "workDir": work_dir,
        "scopeWorkDir": scope_work_dir,
        "taskId": task_id,
    }
    if user:
        entry["user"] = user
    return entry


def _user(entry: dict[str, str]) -> str:
    """Return the user the tab of *entry* belongs to: a guest's address, ``""`` for the owner."""
    return entry.get("user", "")


_PEER = "peer "
"""What the user of a tab starts with when the user is a guest of another daemon.

With its space the name is no address, so no guest of this machine has it.
"""


def peer_user(address: str) -> str:
    """Return the user a tab is kept under for *address*, a guest of another daemon.

    Such a user gets in to this machine through that daemon, which has
    this machine registered, and has no page here: no connection is
    told of the tab, and who may sign in to this machine does not
    close it (:meth:`TabRegistry.tabs_of_others`).

    Args:
        address: The guest's address there; ``""`` for that daemon's owner.

    Returns:
        The user; ``""``, the owner of this machine, for that daemon's owner.
    """
    return f"{_PEER}{address}" if address else ""


def _no_tab(tab_id: str) -> bool:
    """Whether *tab_id* is no tab's id: it is nobody's, and no entry or note is kept under it.

    The empty id.  ``task``, which every surface writes for the tab
    above when a sub-agent hangs under none (``task__sub_{task}``):
    whoever had it would have the tabs of all those sub-agents.  And an
    id longer than :data:`_MAX_TAB_ID_CHARS`.

    Such an id is nobody's to name (:meth:`TabRegistry.claim`) and, as
    any tab nobody named, the owner's to :meth:`TabRegistry.user_of`;
    no entry is made for it and no token of an open decided
    (:meth:`TabRegistry.open_tab`, :meth:`TabRegistry.update_tab`); no
    list brings it in, a page's or the one on disk
    (:func:`_sanitize_entries`); and no tab hangs under it
    (:func:`_lineage`).  Each of these tells such an id first: before
    an entry or a note is looked for under it, and before it is
    hashed.
    """
    return tab_id in ("", "task") or len(tab_id) > _MAX_TAB_ID_CHARS


def _lineage(tab_id: str) -> list[str]:
    """Return *tab_id* and the tabs it hangs under, the nearest first, its chat tab last.

    Every surface names a sub-agent's tab ``{parent tab}__sub_{task}``,
    the tab of a sub-agent's own sub-agent too: its parent is a
    sub-agent's tab then.  The tab above is what stands before the
    last ``__sub_``, as the server and the pages read an id: a task's
    id has no ``__sub_`` in it, and a tab's own id may end in
    ``__sub``.  What stands there may be no tab's id (:func:`_no_tab`:
    ``task``, or nothing): the tab hangs under no tab then, and is
    the last.
    """
    tabs = [tab_id]
    while "__sub_" in tabs[-1]:
        above = tabs[-1].rsplit("__sub_", 1)[0]
        if _no_tab(above):
            break
        tabs.append(above)
    return tabs


def _clean_work_dir(value: Any) -> str:
    """Return *value* as a work dir: stripped, ``""`` for roots.

    A filesystem root (``/``, ``C:\\`` — see
    :func:`kiss.core.utils.is_root_dir`) is never a legitimate tab
    work dir; one can only have been stamped by a client whose cwd
    degenerated to the root.  Mapping it to ``""`` both refuses to adopt new roots
    and HEALS entries already persisted in ``tabs.json`` on the next
    load, so an old poisoned tab stops rooting its tasks and
    ``@``-mention file scans at the whole disk.
    """
    out = _clean_str(value)
    return "" if is_root_dir(out) else out


def _stored_picks(entry: dict[str, Any]) -> dict[str, str]:
    """Return the cleaned picks of the stored *entry*: the :data:`_PICK_KEYS` that are set."""
    model = _clean_str(entry.get("pickedModel"))
    picks = {
        "pickedWorkDir": _clean_work_dir(entry.get("pickedWorkDir")),
        "pickedModel": model,
        "pickedModelMachine": _clean_str(entry.get("pickedModelMachine")) if model else "",
    }
    return {key: value for key, value in picks.items() if value}


def _sanitize_entries(
    entries: list[Any], *, persisted: bool, user: str = "",
) -> list[dict[str, str]]:
    """Return the registry entries worth adopting from raw *entries*.

    The ONE sanitising pass behind both :meth:`TabRegistry._load` (the
    on-disk ``tabs.json``) and :meth:`TabRegistry.merge_if_empty` (a
    legacy client's ``restoredTabs``): non-dict items, repeated tab
    ids, ids that are no tab's (:func:`_no_tab`, told before such an id
    is looked up or reserves a chat) and a user's later duplicates of
    an already-bound chat are dropped, every field is stripped, the
    title is capped and
    — like every other creation path — defaults to ``"new chat"``, and
    at most :data:`_MAX_TABS` entries of a user survive.

    Args:
        entries: Raw entry dicts (anything else is skipped).
        persisted: The entries are the persisted registry's: each
            entry's ``user``, ``taskId`` pin and picks are adopted.
            False for the tabs a client names, whose pin and picks are
            not its to give.
        user: The user the tabs a client names are adopted for.

    Returns:
        The sanitised entries, in input order.
    """
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    seen_chats: set[tuple[str, str]] = set()
    counts: dict[str, int] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        tab_id = _clean_str(entry.get("tabId"))
        whose = _clean_str(entry.get("user")) if persisted else user
        if _no_tab(tab_id):
            continue
        if tab_id in seen or counts.get(whose, 0) >= _MAX_TABS:
            continue
        chat_id = _clean_str(entry.get("chatId"))
        if chat_id:
            # One tab per chat for each user: drop later duplicates.
            if (whose, chat_id) in seen_chats:
                continue
            seen_chats.add((whose, chat_id))
        seen.add(tab_id)
        counts[whose] = counts.get(whose, 0) + 1
        row = _entry(
            tab_id,
            chat_id,
            _clean_str(entry.get("title"), _MAX_TITLE_CHARS),
            _clean_work_dir(entry.get("workDir")),
            _clean_work_dir(entry.get("scopeWorkDir")),
            user=whose,
        )
        if persisted:
            row["taskId"] = _clean_str(entry.get("taskId"))
            row.update(_stored_picks(entry))
        out.append(row)
    return out


class TabRegistry:
    """Ordered, persistent registry of the shared chat tabs.

    Every mutator reports whether it changed the registry (the caller
    then broadcasts a fresh ``tabs_state`` snapshot) and persists the
    new state before returning.  :meth:`update_tab` additionally
    reports the tabs it displaced to enforce the invariant of one tab
    per chat for each user.
    """

    def __init__(self, path: Path) -> None:
        """Load the registry from *path* (empty when missing/corrupt).

        Args:
            path: The JSON file backing the registry
                (``KISS_HOME/tabs.json``).
        """
        self._path = path
        # Re-entrant: task threads take it through ``locked_call``
        # (see ``kiss.core.locked``) so a Stop injection cannot leak it.
        self._lock = threading.RLock()
        self._tabs: list[dict[str, str]] = []
        self._persist_failed = False
        # In-memory (never persisted) per-tab publication tokens: every
        # ``open_tab`` / ``update_tab`` that touches a tab stamps it
        # with a fresh monotonically increasing generation.  A caller
        # that wants to undo ITS OWN publication captures the token and
        # removes through :meth:`close_tab_if_generation`, which no-ops
        # when anyone else has republished the tab since — see the
        # ``_cmd_run`` compensating close (gpt-5.6-sol review 2,
        # introduced bug 1).  Entries loaded from disk carry no token
        # (generation 0), which a live capture can never equal.
        self._generations: dict[str, int] = {}
        self._generation_counter = 0
        # The ``ack`` tokens of the opens already decided (insertion
        # ordered, so the oldest is forgotten first), see
        # :attr:`OpenTabOutcome.REPLAYED`.  Persisted with the tabs: a
        # page re-sends an unconfirmed open to the daemon that replaced
        # the one that took it (before it reloads for the new daemon),
        # when another surface may have closed the tab meanwhile.
        self._decided_acks: dict[str, None] = {}
        # Whether a client's legacy ``restoredTabs`` may seed the tabs of
        # its user (:meth:`merge_if_empty`): only while no tab list was
        # ever read from ``path`` (none there, or unreadable) and that
        # user never had a tab here (``_had_tabs``, the users this
        # instance made or seeded a tab for).  A user's tabs emptied by
        # closes, or loaded from an empty file, are canonical: a client's
        # list is what it showed before it lost the daemon, and the tabs
        # closed meanwhile must not come back.
        self._seedable = True
        self._had_tabs: set[str] = set()
        # The tabs WITHOUT an entry that are somebody's, the owner's
        # (``""``) as much as a guest's: (user, spare) -> {tab: the
        # connections that show it}, the oldest first; never persisted.
        # A tab no connection shows is a closed one, and the spare ones
        # are those that programs on this machine named, kept apart
        # from the tabs of that user's pages.  See :meth:`claim`.
        self._noted: dict[tuple[str, bool], dict[str, set[str]]] = {}
        # The file's text as this instance last wrote it, or as it loaded
        # it: :meth:`flush` writes when the state no longer matches, be it
        # after a write that failed or one a task's Stop cut short.
        self._saved = self._text()
        self._load()

    def _load(self) -> None:
        """Read the persisted tab list, tolerating a missing file."""
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError):
            logger.warning(
                "Unreadable tab registry %s; starting empty",
                self._path,
                exc_info=True,
            )
            return
        entries = raw.get("tabs") if isinstance(raw, dict) else None
        if not isinstance(entries, list):
            return
        self._tabs = _sanitize_entries(entries, persisted=True)
        self._seedable = False
        acks = raw.get("acks")
        if isinstance(acks, list):
            self._decided_acks = dict.fromkeys(
                a for a in acks[-_MAX_DECIDED_ACKS:] if isinstance(a, str)
            )
        # Sanitizing may change the entries — a dropped duplicate, a
        # clipped title, or a HEALED root work dir.  Do NOT write here:
        # construction alone must never touch the file, because a
        # non-owner also constructs on the canonical path (the embedded
        # launcher's server builds its ``AgentServer`` before swapping
        # in its private registry), and a load-time write from it would
        # race the owning daemon.  Remember the pending heal instead
        # (no state has the empty text); the owner persists it on its
        # first mutation or, failing that, at shutdown (:meth:`flush`).
        self._saved = self._text() if self._tabs == entries else ""

    def _text(self) -> str:
        """The file's content for the current state (caller holds the lock)."""
        return json.dumps({"tabs": self._tabs, "acks": list(self._decided_acks)}, indent=1)

    def _save_locked(self) -> None:
        """Atomically persist the tab list (caller holds the lock).

        A failed write never breaks live mirroring: the in-memory
        state stays authoritative, the failure is logged loudly ONCE
        per failure streak, and because every save writes the FULL
        state, the next successful mutation (or :meth:`flush`) heals
        the file.
        """
        text = self._text()
        try:
            # The shared unique-temp writer: a fixed ``tabs.json.tmp``
            # let a sibling registry instance (another daemon, a test
            # next to a live daemon) truncate the temp inode this one
            # was about to rename into place, publishing an empty file.
            atomic_write_text(self._path, text)
        except OSError:
            if not self._persist_failed:
                logger.error(
                    "Could not persist tab registry %s; serving the "
                    "in-memory tabs and retrying on the next mutation "
                    "and at shutdown",
                    self._path,
                    exc_info=True,
                )
            self._persist_failed = True
            return
        if self._persist_failed:
            logger.warning(
                "Tab registry %s persisted again after earlier failures",
                self._path,
            )
        self._persist_failed = False
        # Every save writes the FULL in-memory state, so any pending
        # load-time heal is on disk now.
        self._saved = text

    def flush(self) -> None:
        """Re-persist the registry if it has unsaved state.

        Called at daemon shutdown so that (a) tabs mutated while the
        disk was unwritable are not silently lost across a restart and
        (b) entries healed at load time (a sanitized root work dir)
        reach the disk even when no tab was ever mutated, and (c) a
        mutation whose save a task's Stop cut short is not lost either.
        A no-op when the file already matches the in-memory state.
        """
        locked_call(self._lock, self._flush_locked)

    def _flush_locked(self) -> None:
        """Under ``_lock``: the body of :meth:`flush`."""
        if self._text() != self._saved:
            self._save_locked()

    def _bump_generation_locked(self, tab_id: str) -> int:
        """Stamp *tab_id* with a fresh publication token (lock held).

        Args:
            tab_id: The shared tab identifier being (re)published.

        Returns:
            The tab's new generation token.
        """
        self._generation_counter += 1
        self._generations[tab_id] = self._generation_counter
        return self._generation_counter

    def _find_locked(self, tab_id: str) -> dict[str, str] | None:
        """Return the entry for *tab_id* (caller holds the lock)."""
        for entry in self._tabs:
            if entry["tabId"] == tab_id:
                return entry
        return None

    def snapshot(self, user: str | None = None) -> list[dict[str, str]]:
        """Return a deep copy of the ordered tab entries.

        Args:
            user: The user whose tabs are wanted (``""`` for the
                owner's); ``None`` for the tabs of every user.
        """
        return locked_call(self._lock, self._snapshot_locked, user)

    def user_of(self, tab_id: str) -> str:
        """Return the user *tab_id* belongs to: a guest's address, ``""`` for the owner.

        The tab's entry says whose it is; a tab without an entry is
        the user's noted for it (:meth:`claim`).  A sub-agent's tab
        that has neither is the user's of the nearest tab it hangs
        under that has one (:func:`_lineage`), and a tab nobody named
        is the owner's, as is an id that is no tab's (:func:`_no_tab`).

        Args:
            tab_id: A chat tab or a sub-agent's tab.
        """
        return locked_call(self._lock, self._user_of_locked, _clean_str(tab_id))

    def _user_of_locked(self, tab_id: str) -> str:
        """Under ``_lock``: the body of :meth:`user_of`."""
        return self._whose_locked(tab_id) or ""

    def _whose_locked(self, tab_id: str) -> str | None:
        """Under ``_lock``: whose *tab_id* is: ``None`` for nobody's, ``""`` for the owner's.

        What the tab itself has, an entry or a note, says first, then
        the tab right above it, and so on up to its chat tab: a tab
        that is somebody's is not taken with a tab it hangs under.  An
        id that is no tab's (:func:`_no_tab`) is nobody's, and nothing
        is looked up for it.
        """
        if _no_tab(tab_id):
            return None
        for tab in _lineage(tab_id):
            entry = self._find_locked(tab)
            if entry is not None:
                return _user(entry)
            noted = self._noted_for_locked(tab)
            if noted is not None:
                return noted[0]
        return None

    def _noted_for_locked(self, tab_id: str) -> tuple[str, bool] | None:
        """Under ``_lock``: the (user, spare) *tab_id* itself is noted for; ``None`` for nobody."""
        for noted, tabs in self._noted.items():
            if tab_id in tabs:
                return noted
        return None

    def claim(
        self, tab_id: str, user: str, conn: str = "", shows: bool = True, spare: bool = False,
    ) -> bool:
        """Report whether *tab_id* is *user*'s to name, making it theirs when it is nobody's yet.

        What a connection's command goes through before it acts on a
        tab, so that no user steers, closes or takes over the tab of
        another.  A tab is the user's who made it, and a page names a
        tab in a command before the registry has an entry for it: a
        tab that has an entry is that entry's user's, whoever names
        it, and one without is the user's who named it first; a
        sub-agent's tab that has neither is the user's of the nearest
        tab it hangs under that has one (:meth:`user_of`).  A tab that
        is nobody's, as are the tabs it hangs under, becomes
        *user*'s and is noted, the owner's as a guest's: a view of the
        owner's that no entry lists (a sub-agent's row opened from the
        history, a run a program reconnects to) is no tab for a guest
        to name, and so to close.  The entry a tab gets is made for
        its user and takes the note (:meth:`open_tab`,
        :meth:`update_tab`).

        A noted tab is open while a connection that named it shows
        it: until the server closes the tab or the last of those
        connections ends (:meth:`left`).  It stays its user's whatever
        anybody names, lists or closes meanwhile.  A closed one (its
        entry was removed, its close went through:
        :meth:`finalize_removal`, :meth:`retire_unregistered`, or the
        connections that showed it are gone) stays its user's too,
        for the task that may still run in it and for the page that
        comes back to it, while that user has room for it
        (:data:`_MAX_NOTED`), and is open again once they name it; a
        tab under it that they name leaves it closed.  A close counts
        when it goes through, not from when it began: the server then
        drops what the tab has, so a tab its user named while the
        close was under way is a closed one all the same (only a tab
        published again since makes the close stand down).  A user
        without room, whose noted tabs are all open, is refused the
        next tab they name, and so is anybody who names an id that is
        no tab's (:func:`_no_tab`).

        A program on this machine that acts for the owner (*spare*: an
        agent's dispatch, the command line) names a tab of its own,
        and is the daemon's own.  The tabs such programs name are
        noted apart from those of their user's pages, with as much
        room again.  One is noted whatever tabs those pages show, so
        it is never nobody's, for another user to name, and it costs
        those pages none, open or closed, whoever names it afterwards:
        a program that lost its connection comes back to the tab it
        left, where its task may still run.  It is not refused
        either: one more takes the place of the oldest closed one of
        the programs' tabs, and is noted all the same when they are
        all open, as is one of them that closes then.

        Args:
            tab_id: The tab the command names.
            user: The user of the connection that sent the command: a
                guest's address, ``""`` for the owner.
            conn: The id of that connection, which shows the tab from
                now on; ``""`` for a caller that is no connection and
                so never ends: what it names is open until the server
                closes it.
            shows: False for a connection that shows no tab: another
                daemon's link, which is sent the answers to what it
                asks and, of the events stamped with no tab, those for
                its user or for everybody save the list of projects
                (``WebPrinter._send_global``), never a copy of a task's
                events, and stays for as long as both daemons run.  A
                tab it names is a closed one from the start, and one
                it names again is left as it was.
            spare: True for a program on this machine that acts for
                the owner: a tab that was nobody's is noted among the
                tabs of such programs, apart from those of *user*'s
                pages.

        Returns:
            Whether the tab is *user*'s.
        """
        shown_by = {conn} if shows else set()
        return locked_call(
            self._lock, self._claim_locked, _clean_str(tab_id), user, shown_by, spare,
        )

    def _claim_locked(self, tab_id: str, user: str, shown_by: set[str], spare: bool) -> bool:
        """Under ``_lock``: the body of :meth:`claim`, for the connections *shown_by*."""
        whose = self._whose_locked(tab_id)
        if whose is None:
            return self._note_locked(tab_id, user, shown_by, spare)
        noted = self._noted_for_locked(tab_id)
        if whose == user and noted is not None:
            self._noted[noted][tab_id] |= shown_by  # its user names it: open (again)
        return whose == user

    def left(self, conn: str) -> None:
        """Record that the connection *conn* ended: what it alone showed is closed.

        Each tab without an entry that *conn* named (:meth:`claim`)
        and that no other connection shows becomes a closed one, the
        newest of its user's: still that user's while they have room,
        open again when they name it.  Nothing else of the tab
        changes: a replay under way in it, which another connection
        of the page that comes back may have asked for, goes on
        (unlike at :meth:`retire_unregistered`, the server's close).

        Args:
            conn: The id of the connection; ``""`` is none, and is
                ignored.
        """
        if conn:
            locked_call(self._lock, self._left_locked, conn)

    def _left_locked(self, conn: str) -> None:
        """Under ``_lock``: the body of :meth:`left`."""
        for noted, tabs in self._noted.items():
            for tab_id in [tab_id for tab_id, shown_by in tabs.items() if conn in shown_by]:
                tabs[tab_id].discard(conn)
                if not tabs[tab_id]:
                    self._close_note_locked(noted, tab_id)

    def _close_note_locked(self, noted: tuple[str, bool], tab_id: str) -> None:
        """Under ``_lock``: the open note of *tab_id*, one of *noted*, is a closed one from now on.

        It stays where it is noted, a page's or a program's, as the
        newest there: it makes room after the older ones
        (:meth:`_note_locked`), and its user has room for it.
        """
        del self._noted[noted][tab_id]
        self._note_locked(tab_id, noted[0], set(), noted[1])

    def _note_locked(
        self, tab_id: str, user: str, shown_by: set[str], spare: bool = False,
    ) -> bool:
        """Under ``_lock``: note *tab_id*, which is nobody's, as *user*'s; False without room.

        A user has room for :data:`_MAX_NOTED` noted tabs.  One more
        takes the place of the oldest closed one of that user's.  An
        open one is never forgotten, and no user's make room for
        another's: a user whose noted tabs are all open has no room,
        for a tab they name (the claim is refused) or for one that is
        closed (it is nobody's from then on).  The tabs of programs
        on this machine (*spare*, see :meth:`claim`) are noted apart,
        with as much room, and take none of that of the user's pages;
        one more is noted even when they are all open, be it one that
        a program names or one of them that closes (which stays until
        the next takes its place).  Nobody has room for an id that is
        no tab's (:func:`_no_tab`).

        Args:
            tab_id: The tab.
            user: Its user.
            shown_by: The connections that show it: the one that named
                it; none for a tab the server closed, or one that a
                connection which shows no tab named.
            spare: Whether the tab is noted among those of programs
                on this machine, and so never refused.
        """
        if _no_tab(tab_id):
            return False
        tabs = self._noted.setdefault((user, spare), {})
        if len(tabs) >= _MAX_NOTED:
            oldest = next((tab for tab, shown in tabs.items() if not shown), None)
            if oldest is not None:
                del tabs[oldest]
            elif not spare:
                return False
        tabs[tab_id] = shown_by
        return True

    def _forget_locked(self, tab_id: str) -> None:
        """Under ``_lock``: drop the note of *tab_id* itself, if it has one."""
        noted = self._noted_for_locked(tab_id)
        if noted is not None:
            del self._noted[noted][tab_id]
            if not self._noted[noted]:
                del self._noted[noted]

    def _closed_locked(self, tab_id: str) -> None:
        """Under ``_lock``: the server closed *tab_id*, which has no entry.

        A note of it that was open is a closed one from now on,
        whoever shows the tab, and the newest of its user's: it makes
        room after the older ones (:meth:`_note_locked`).
        """
        noted = self._noted_for_locked(tab_id)
        if noted is not None and self._noted[noted][tab_id]:
            self._close_note_locked(noted, tab_id)

    def _add_locked(self, entry: dict[str, str]) -> None:
        """Under ``_lock``: list *entry*, a tab made or seeded here, which takes the tab's note.

        Its user's tabs are canonical from now on, written or not:
        nothing a client shows seeds them any more
        (:meth:`merge_if_empty`).
        """
        self._tabs.append(entry)
        self._forget_locked(entry["tabId"])
        self._had_tabs.add(_user(entry))

    def _remove_locked(self, entry: dict[str, str]) -> None:
        """Under ``_lock``: take *entry* out of the list; its tab stays its user's, noted as closed.

        A task started in the tab may still run and send events stamped
        with it, and whatever registers the tab again registers it for
        the same user, while that user has room for the note
        (:meth:`_note_locked`).
        """
        self._tabs.remove(entry)
        self._generations.pop(entry["tabId"], None)
        self._note_locked(entry["tabId"], _user(entry), set())

    def _full_locked(self, user: str) -> bool:
        """Under ``_lock``: whether *user* has as many tabs as a user may (:data:`_MAX_TABS`)."""
        return sum(_user(entry) == user for entry in self._tabs) >= _MAX_TABS

    def tabs_of_others(self, users: set[str]) -> list[str]:
        """Return the tabs of the users of this machine that are none of *users*, in order.

        A guest of another daemon (:func:`peer_user`) is no user of this
        machine: their tabs are not among them.

        Args:
            users: The users that may have tabs (``""`` is the owner).
        """
        return [
            entry["tabId"] for entry in self.snapshot()
            if _user(entry) not in users and not _user(entry).startswith(_PEER)
        ]

    def work_dir_of(self, tab_id: str) -> str:
        """Return the work directory pinned to *tab_id*.

        Args:
            tab_id: The shared tab identifier.

        Returns:
            The tab's ``workDir``; ``""`` when the tab is not listed or
            has none pinned.
        """
        return locked_call(self._lock, self._work_dir_of_locked, tab_id)

    def _work_dir_of_locked(self, tab_id: str) -> str:
        """Under ``_lock``: the body of :meth:`work_dir_of`."""
        entry = self._find_locked(tab_id)
        return entry["workDir"] if entry is not None else ""

    def picks(self, tab_id: str, machine: str = "") -> tuple[str, str]:
        """Return the folder and the model picked for the chat *tab_id* shows.

        They are what a task of the tab runs with when its command
        names none.  The folder is one of this machine; the model is the
        one picked for *machine*, and a model picked for another machine
        (``pickedModelMachine``) reads as none.

        Args:
            tab_id: The shared tab identifier.
            machine: The registered machine the task runs on (``""``:
                this machine).

        Returns:
            ``(folder, model)``, each ``""`` when the tab has no such
            pick or is not listed.
        """
        return locked_call(self._lock, self._picks_locked, _clean_str(tab_id), machine)

    def _picks_locked(self, tab_id: str, machine: str) -> tuple[str, str]:
        """Under ``_lock``: the body of :meth:`picks`."""
        entry = self._find_locked(tab_id) or {}
        picked_for = entry.get("pickedModelMachine", "")
        model = entry.get("pickedModel", "") if picked_for == machine else ""
        return entry.get("pickedWorkDir", ""), model

    def pick(
        self,
        tab_id: str,
        *,
        work_dir: str | None = None,
        model: str | None = None,
        machine: str = "",
    ) -> bool:
        """Set or clear what the user picked for the chat *tab_id* shows.

        A tab that is not listed (a sub-agent's) gets no entry and keeps
        no pick.  A pick is no publication of the tab: its generation
        stays, so the undo of a run's own publication
        (:meth:`close_tab_if_generation`) still applies after it.

        Args:
            tab_id: The shared tab identifier.
            work_dir: The folder picked (``""`` or a file-system root
                clears the pick, ``None`` keeps it).
            model: The model picked (``""`` clears the pick, ``None``
                keeps it).
            machine: The registered machine *model* was picked for
                (``""``: this machine).

        Returns:
            Whether the registry changed (and was persisted).
        """
        return locked_call(
            self._lock, self._pick_locked, _clean_str(tab_id), work_dir, model, machine,
        )

    def _pick_locked(
        self, tab_id: str, work_dir: str | None, model: str | None, machine: str,
    ) -> bool:
        """Under ``_lock``: the body of :meth:`pick`."""
        entry = self._find_locked(tab_id)
        if entry is None:
            return False
        wanted: dict[str, Any] = dict(entry)
        if work_dir is not None:
            wanted["pickedWorkDir"] = work_dir
        if model is not None:
            wanted |= {"pickedModel": model, "pickedModelMachine": machine}
        picks = _stored_picks(wanted)
        if picks == _stored_picks(entry):
            return False
        for key in _PICK_KEYS:
            entry.pop(key, None)
        entry.update(picks)
        self._save_locked()
        return True

    def _snapshot_locked(self, user: str | None) -> list[dict[str, str]]:
        """Under ``_lock``: the body of :meth:`snapshot`."""
        return [dict(entry) for entry in self._tabs if user is None or _user(entry) == user]

    def bindings(self) -> dict[str, str]:
        """Return ``{tabId: chatId}`` for every chat-bound tab (:meth:`bound_tabs` as a map)."""
        return {tab_id: chat_id for tab_id, chat_id, _ in self.bound_tabs()}

    def bound_tabs(self, user: str | None = None) -> list[tuple[str, str, str]]:
        """Return ``(tabId, chatId, taskId)`` for every chat-bound tab.

        ``taskId`` is the specific historical task the tab was resumed
        to (``""`` when the tab tracks the chat's latest task) — the
        ready replay path passes it through so a reconnect never
        silently switches a tab to a different task.

        Args:
            user: The user whose tabs are wanted (``""`` for the
                owner's); ``None`` for the tabs of every user.
        """
        return [
            (
                entry["tabId"],
                entry["chatId"],
                entry["taskId"],
            )
            for entry in self.snapshot(user)
            if entry["chatId"]
        ]

    def has_tab(self, tab_id: str) -> bool:
        """Return whether *tab_id* is registered."""
        return locked_call(self._lock, self._has_tab_locked, tab_id)

    def _has_tab_locked(self, tab_id: str) -> bool:
        """Under ``_lock``: the body of :meth:`has_tab`."""
        return self._find_locked(_clean_str(tab_id)) is not None

    def generation(self, tab_id: str) -> int:
        """Return *tab_id*'s current publication token.

        Args:
            tab_id: The shared tab identifier.

        Returns:
            The token of the tab's latest publication, or ``0`` when
            the tab is unknown or was never published by this process
            (an entry loaded from disk).
        """
        return locked_call(self._lock, self._generation_locked, tab_id)

    def _generation_locked(self, tab_id: str) -> int:
        """Under ``_lock``: the body of :meth:`generation`."""
        return self._generations.get(_clean_str(tab_id), 0)

    def stamp_unregistered(self, tab_id: str) -> int:
        """Stamp a publication token for a tab that has NO registry row.

        The ownership mechanism for tabs the registry cannot admit:
        ``_replay_session`` calls this BEFORE ``update_tab(...,
        create=True)``.  When the registry is at capacity the creation
        fails (publication ``0``, no row), so the row-based ownership
        checks cannot qualify the replay's backend commit against a
        concurrent close — this rowless token can: the commit proceeds
        only while :meth:`generation` still equals it, and a token-0
        close's cleanup tail invalidates it via
        :meth:`retire_unregistered` (gpt-5.6-sol round-2 review,
        finding 1).  When the tab HAS a row, nothing is stamped
        (``0``): the row's own publication token is the ownership
        mechanism, and overstamping it would invalidate its owner's
        pending ``close_tab_if_generation`` undo.  A follow-up
        ``update_tab`` that does create the row simply re-stamps the
        tab with a newer token, superseding this one.

        Args:
            tab_id: The shared tab identifier.

        Returns:
            The fresh rowless publication token (positive), or ``0``
            when the tab already has a row (or the id is blank).
        """
        tab_id = _clean_str(tab_id)
        if not tab_id:
            return 0
        return locked_call(self._lock, self._stamp_unregistered_locked, tab_id)

    def _stamp_unregistered_locked(self, tab_id: str) -> int:
        """Under ``_lock``: the body of :meth:`stamp_unregistered`."""
        if self._find_locked(tab_id) is not None:
            return 0
        return self._bump_generation_locked(tab_id)

    def retire_unregistered(self, tab_id: str) -> None:
        """Invalidate a rowless publication token on tab close.

        The close-side half of :meth:`stamp_unregistered`: a close
        that found no registry row for *tab_id* drops the tab's
        rowless token (if any) so a capacity replay's pending backend
        commit — qualified by ``generation(tab_id) ==
        stamped_token`` — stands down.  A no-op when the tab has a
        row: that generation belongs to the row's publisher, and the
        close of a row goes through :meth:`close_tab`, which pops the
        token itself.  A tab without a row that is noted as a user's
        (:meth:`claim`) is a closed one from then on.

        Args:
            tab_id: The shared tab identifier being closed.
        """
        tab_id = _clean_str(tab_id)
        if not tab_id:
            return
        locked_call(self._lock, self._retire_unregistered_locked, tab_id)

    def _retire_unregistered_locked(self, tab_id: str) -> None:
        """Under ``_lock``: the body of :meth:`retire_unregistered`."""
        if self._find_locked(tab_id) is None:
            self._generations.pop(tab_id, None)
            self._closed_locked(tab_id)

    def retire_unregistered_and_observe(self, tab_id: str) -> int:
        """Retire a rowless token AND read the clock, atomically.

        The linearization step of the DEFERRED close disposal
        (``AgentServer._dispose_if_closed``): its claim must both
        retire any pending capacity-replay stamp (exactly as the
        immediate busy close does, so a replay stamped before the
        claim stands down at its commit) and draw a clock observation
        that orders the claim's out-of-lock teardown against later
        publications (a replay stamped after the claim owns the tab —
        the teardown stands down via :meth:`reopened_since` in
        ``AgentServer._drop_tab_state_locked``).  Doing both in ONE
        locked section closes the seam a two-call sequence would
        leave: a stamp landing between a separate retire and clock
        read would be neither retired nor newer than the observation,
        and the stale teardown could erase its committed reopen
        (gpt-5.6-sol round-4 review, finding 1).

        Args:
            tab_id: The shared tab identifier being disposed.

        Returns:
            The clock observation: every later publication of any tab
            stamps a strictly larger generation.
        """
        tab_id = _clean_str(tab_id)
        return locked_call(self._lock, self._retire_unregistered_and_observe_locked, tab_id)

    def _retire_unregistered_and_observe_locked(self, tab_id: str) -> int:
        """Under ``_lock``: the body of :meth:`retire_unregistered_and_observe`."""
        self._retire_unregistered_locked(tab_id)
        return self._clock_locked()

    def open_tab(
        self, tab_id: str, title: str = "", work_dir: str = "", ack: str = "",
    ) -> OpenTabOutcome:
        """Register a new tab (no-op when it already exists).

        The tab is listed for the user it is (:meth:`user_of`): who
        named it first (:meth:`claim`), for a sub-agent's tab nobody
        named the user of the nearest tab it hangs under that is
        somebody's, else the owner.

        Args:
            tab_id: The shared tab identifier.
            title: Initial tab title.
            work_dir: The tab's pinned working directory, if any.
            ack: The client command's acknowledgment token, if it sent
                one.  An open is decided once per token: a second open
                carrying a token already decided is the page's transport
                re-sending a batch whose confirmation it lost, not a new
                open, so it must not bring back a tab another surface
                closed in between.

        Returns:
            The :class:`OpenTabOutcome`, decided atomically under the
            registry lock: :attr:`~OpenTabOutcome.OPENED` when a new
            tab was appended, :attr:`~OpenTabOutcome.EXISTS`
            when the id is already registered (also returned for a
            blank id — nothing to open, nothing to reject),
            :attr:`~OpenTabOutcome.FULL` when the tab's user has as many
            tabs as a user may or the id is another that is no tab's
            (:func:`_no_tab`: told first, the registry is not read and
            *ack* not decided),
            and :attr:`~OpenTabOutcome.REPLAYED`
            when *ack* was already decided (the registry is left as it
            is).
        """
        tab_id = _clean_str(tab_id)
        if not tab_id:
            return OpenTabOutcome.EXISTS
        if _no_tab(tab_id):
            return OpenTabOutcome.FULL
        return locked_call(self._lock, self._open_tab_locked, tab_id, title, work_dir, ack)

    def _open_tab_locked(
        self, tab_id: str, title: str, work_dir: str, ack: str,
    ) -> OpenTabOutcome:
        """Under ``_lock``: the body of :meth:`open_tab`."""
        if ack:
            if ack in self._decided_acks:
                return OpenTabOutcome.REPLAYED
            self._decided_acks[ack] = None
            if len(self._decided_acks) > _MAX_DECIDED_ACKS:
                del self._decided_acks[next(iter(self._decided_acks))]
        entry = self._find_locked(tab_id)
        user = self._whose_locked(tab_id) or ""
        if entry is not None:
            outcome = OpenTabOutcome.EXISTS
        elif self._full_locked(user):
            logger.warning(
                "Tab registry full (%d tabs of %r); refusing to open %r",
                _MAX_TABS, user, tab_id,
            )
            outcome = OpenTabOutcome.FULL
        else:
            self._add_locked(_entry(
                tab_id,
                title=_clean_str(title, _MAX_TITLE_CHARS),
                work_dir=_clean_work_dir(work_dir),
                user=user,
            ))
            self._bump_generation_locked(tab_id)
            outcome = OpenTabOutcome.OPENED
        # A newly decided ack is persistent state whatever was decided:
        # unsaved, the page's re-send of this open to the next daemon
        # would be a fresh open, reopening a tab closed in between.
        if ack or outcome is OpenTabOutcome.OPENED:
            self._save_locked()
        return outcome

    def _removal_token_locked(self) -> int:
        """Draw a removal token from the shared generation clock.

        Called with the registry lock held, in the same critical
        section as the removal it stamps.  The token orders the
        removal against every publication: any LATER ``update_tab`` /
        ``open_tab`` publication of the same tab id receives a larger
        generation, so :meth:`reopened_since` and
        :meth:`finalize_removal` can tell the removal's out-of-lock
        cleanup tail whether the tab has been legitimately reopened
        since.

        Returns:
            The removal's clock token (always positive).
        """
        self._generation_counter += 1
        return self._generation_counter

    def republished_since(self, tab_id: str, token: int) -> bool:
        """Return whether *tab_id* was published again after *token*.

        Args:
            tab_id: The shared tab identifier.
            token: A removal token from :meth:`close_tab` or an
                ``update_tab`` displacement, or a publication
                generation.

        Returns:
            ``True`` when a publication newer than *token* stamped the
            tab — its current owner is that later publisher, so any
            cleanup keyed to *token* must not touch it.
        """
        return locked_call(self._lock, self._republished_since_locked, tab_id, token)

    def _republished_since_locked(self, tab_id: str, token: int) -> bool:
        """Under ``_lock``: the body of :meth:`republished_since`."""
        return self._generations.get(_clean_str(tab_id), 0) > token

    def _reopened_since_locked(self, tab_id: str, token: int) -> bool:
        """Locked body of :meth:`reopened_since` (*tab_id* pre-cleaned)."""
        return (
            self._republished_since_locked(tab_id, token)
            or self._find_locked(tab_id) is not None
        )

    def reopened_since(self, tab_id: str, token: int) -> bool:
        """Return whether *tab_id* was legitimately reopened after *token*.

        One atomic registry observation combining
        :meth:`republished_since` (a publication stamped a newer
        generation) with row presence (a token-0 duplicate close's
        observation gap).
        Two separate calls would leave a seam: a rowless publication
        landing between them is neither newer than the split
        generation read nor visible as a row, so a stale cleanup could
        treat a freshly reopened tab as its own (gpt-5.6-sol round-6
        review, finding 1).

        Args:
            tab_id: The shared tab identifier.
            token: A removal token or clock observation.

        Returns:
            ``True`` when a later publication owns the tab.
        """
        tab_id = _clean_str(tab_id)
        return locked_call(self._lock, self._reopened_since_locked, tab_id, token)

    def finalize_removal(self, tab_id: str, token: int) -> bool:
        """Atomically confirm a teardown's ownership and retire the stamp.

        The linearization point of a close/disposal cleanup tail
        against rowless capacity-replay publications
        (:meth:`stamp_unregistered`): in ONE registry-locked section it
        re-verifies that nobody reopened *tab_id* after *token* (no
        newer publication, no registry row) and, only then, retires
        the tab's rowless generation entry.  Because every stamp takes
        this same lock, a stamp lands strictly before this call (the
        generation is then newer than *token* — the teardown stands
        down and the replay's pending commit wins) or strictly after
        it (the fresh stamp survives untouched — the replay commits
        into a fully torn-down tab, the serial "closed, then reopened"
        order).  A check-then-retire split across two lock
        acquisitions left a seam where a replay stamped between them
        was erased by a stale teardown (gpt-5.6-sol round-6 review,
        finding 1).  A tab the teardown still owns that is noted as a
        user's (:meth:`claim`) is a closed one from then on.

        Args:
            tab_id: The shared tab identifier being torn down.
            token: The teardown's removal token or claim observation.

        Returns:
            ``True`` when the teardown still owns the tab (its
            destructive steps may proceed); ``False`` when a later
            publication reopened it (every cleanup keyed to *token*
            must stand down).
        """
        tab_id = _clean_str(tab_id)
        return locked_call(self._lock, self._finalize_removal_locked, tab_id, token)

    def _finalize_removal_locked(self, tab_id: str, token: int) -> bool:
        """Under ``_lock``: the body of :meth:`finalize_removal`."""
        if self._reopened_since_locked(tab_id, token):
            return False
        # No row exists (just checked), so this only drops a
        # rowless stamp at or below *token* — never a row owner's
        # publication token.
        self._generations.pop(tab_id, None)
        self._closed_locked(tab_id)
        return True

    def close_tab(self, tab_id: str) -> int:
        """Remove a tab.

        Args:
            tab_id: The shared tab identifier.

        Returns:
            The removal's clock token (positive, truthy) when the tab
            existed and was removed, ``0`` (falsy) otherwise.  The
            caller hands the token to its out-of-lock cleanup tail,
            which uses :meth:`reopened_since` / :meth:`finalize_removal`
            to stand down when a later publication has legitimately
            reopened the tab.
        """
        return locked_call(self._lock, self._close_tab_locked, tab_id)

    def _close_tab_locked(self, tab_id: str) -> int:
        """Under ``_lock``: the body of :meth:`close_tab`."""
        tab_id = _clean_str(tab_id)
        entry = self._find_locked(tab_id)
        if entry is None:
            return 0
        self._remove_locked(entry)
        token = self._removal_token_locked()
        self._save_locked()
        return token

    def clock(self) -> int:
        """Return the publication clock's current reading.

        A cleanup tail whose removal found the tab ABSENT (a token-0
        duplicate close) has no removal token to order itself against
        later publications; it reads the clock instead — any
        publication of any tab after this call stamps a strictly
        larger generation, so ``reopened_since(tab_id, clock())``
        is ``True`` when someone republished *tab_id* after the
        observation.  The reading is taken in its own locked section,
        so a publication landing between the caller's ``close_tab``
        and this read can stamp a generation ``<=`` the reading;
        :meth:`reopened_since` closes that gap by also answering
        ``True`` while the tab is PRESENT in the registry (presence
        after an absent-close is always a later republication).

        Returns:
            The current generation counter (``0`` on a registry that
            never published).
        """
        return locked_call(self._lock, self._clock_locked)

    def _clock_locked(self) -> int:
        """Under ``_lock``: the body of :meth:`clock`."""
        return self._generation_counter

    def close_tab_if_generation(self, tab_id: str, generation: int) -> bool:
        """Remove a tab only if nobody republished it since *generation*.

        The conditional twin of :meth:`close_tab` for compensating
        closes: a caller undoing its OWN ``update_tab`` publication
        passes the token that publication returned; when a later
        legitimate publication (e.g. a ``resumeSession`` reopen)
        stamped the tab with a newer token, the stale undo no-ops
        instead of deleting the newer owner's tab (gpt-5.6-sol
        review 2, introduced bug 1).  The token comparison and the
        removal are one atomic operation under the registry lock.

        Args:
            tab_id: The shared tab identifier.
            generation: The token returned by the publication being
                undone.

        Returns:
            ``True`` when the tab still carried *generation* and was
            removed.
        """
        tab_id = _clean_str(tab_id)
        if generation <= 0:
            # A loaded/adopted row has no stamped generation (reads as
            # 0); a caller could otherwise capture that 0 and "match"
            # it here.  A real publication token is always positive.
            return False
        return locked_call(self._lock, self._close_tab_if_generation_locked, tab_id, generation)

    def _close_tab_if_generation_locked(self, tab_id: str, generation: int) -> bool:
        """Under ``_lock``: the body of :meth:`close_tab_if_generation`."""
        entry = self._find_locked(tab_id)
        if entry is None or self._generations.get(tab_id, 0) != generation:
            return False
        self._remove_locked(entry)
        self._save_locked()
        return True

    def retitle_if_generation(self, tab_id: str, title: str, generation: int) -> bool:
        """Set *tab_id*'s title only if nobody republished it since *generation*.

        The conditional twin of a title-only :meth:`update_tab` for a
        caller taking back the title its OWN publication replaced (a
        submit of a bound tab that turned out to open a file, see
        :mod:`kiss.server.remote_tabs`): when a later publication
        stamped the tab with a newer token, the stale restore no-ops
        instead of overwriting the newer owner's title.  The token
        comparison and the update are one atomic operation under the
        registry lock; a restore that applies is a publication of its
        own (it re-stamps the tab).

        Args:
            tab_id: The shared tab identifier.
            title: The title to put back.
            generation: The token returned by the publication being
                undone.

        Returns:
            ``True`` when the tab still carried *generation* and its
            title changed.
        """
        tab_id = _clean_str(tab_id)
        if generation <= 0:
            return False
        return locked_call(
            self._lock, self._retitle_if_generation_locked, tab_id, title, generation,
        )

    def _retitle_if_generation_locked(self, tab_id: str, title: str, generation: int) -> bool:
        """Under ``_lock``: the body of :meth:`retitle_if_generation`."""
        if self._generations.get(tab_id, 0) != generation:
            return False
        changed, _, _ = self._update_tab_locked(tab_id, None, title, None, None, None, False)
        return changed

    def unpin_task(self, tab_id: str, task_id: str) -> bool:
        """Clear *tab_id*'s task pin only if it still names *task_id*.

        The conditional twin of a pin-clearing :meth:`update_tab` for
        a caller that found the pin void (a finished task of a chat
        that runs, ``AgentServer._unpin_past_of_running_chat``): a tab
        another surface resumed to another task meanwhile keeps that
        pin.  The comparison and the update are one atomic operation
        under the registry lock; an unpin that applies is a
        publication of its own (it re-stamps the tab).

        Args:
            tab_id: The shared tab identifier.
            task_id: The task the pin is expected to name.

        Returns:
            ``True`` when the tab was pinned to *task_id* and no longer
            is.
        """
        return locked_call(
            self._lock, self._unpin_task_locked, _clean_str(tab_id), _clean_str(task_id),
        )

    def _unpin_task_locked(self, tab_id: str, task_id: str) -> bool:
        """Under ``_lock``: the body of :meth:`unpin_task`."""
        entry = self._find_locked(tab_id)
        if entry is None or entry["taskId"] != task_id:
            return False
        changed, _, _ = self._update_tab_locked(tab_id, None, None, None, None, "", False)
        return changed

    def update_tab(
        self,
        tab_id: str,
        *,
        chat_id: str | None = None,
        title: str | None = None,
        work_dir: str | None = None,
        scope_work_dir: str | None = None,
        task_id: str | None = None,
        create: bool = False,
        by_run: bool = False,
    ) -> tuple[bool, list[tuple[str, int]], int]:
        """Update (or create) a tab's binding, title, work dir or task.

        Binding a non-empty *chat_id* atomically DISPLACES (removes)
        any other tab of the same user bound to the same chat — the
        invariant of one tab per chat for each user — and reports the
        displaced tabs so the caller can
        release their server-side per-tab state.  Each displaced tab
        is paired with a removal token, and the caller's own
        publication generation is returned from the SAME critical
        section that stamped it (a separate post-hoc ``generation()``
        lookup could observe a later publisher's stamp — gpt-5.6-sol
        review 3, introduced bug 1).

        The tab's picks (:meth:`pick`) were made for the chat it
        showed: a binding to another chat drops them.  Only the first
        task of a new chat keeps them (*by_run* binding a tab that
        showed no chat): they were picked for that task.

        Args:
            tab_id: The shared tab identifier.  One that is no tab's
                (:func:`_no_tab`) changes nothing: it is told first,
                and the registry is not read.
            chat_id: New chat binding (``None`` keeps the current one).
            title: New title (``None``/empty keeps the current one).
            work_dir: New working directory (``None``/empty keeps it).
            scope_work_dir: The workspace a standalone API dispatch
                (``sorcar.run``'s ``scope_work_dir``)
                was issued from, distinct from *work_dir* (the
                channel/cron scratch directory it executes in).
                Informational: every client shows every registry tab
                whatever folder it runs in, so this field no longer
                decides where a tab is visible.  ``None``/empty keeps
                the current value.
            task_id: The specific historical task the tab shows.
                ``None`` keeps the current value; ``""`` clears it (the
                tab tracks the chat's latest task again).
            create: Register the tab first when it is unknown, for the
                user it is (:meth:`user_of`, as :meth:`open_tab`
                does); not when that user has as many tabs as a user
                may, nor under an id that is no tab's (:func:`_no_tab`).
            by_run: The binding is that of a task started in the tab
                (``_cmd_run``), not of a chat opened in it.

        Returns:
            ``(changed, displaced, generation)``: whether the registry
            changed, ``(tab_id, removal_token)`` pairs for the tabs
            removed because *chat_id* was bound to them (see
            :meth:`republished_since`), and this publication's own
            generation token (``0`` when nothing was published).
        """
        tab_id = _clean_str(tab_id)
        if _no_tab(tab_id):
            return False, [], 0
        return locked_call(
            self._lock, self._update_tab_locked,
            tab_id, chat_id, title, work_dir, scope_work_dir, task_id, create, by_run,
        )

    def _update_tab_locked(
        self,
        tab_id: str,
        chat_id: str | None,
        title: str | None,
        work_dir: str | None,
        scope_work_dir: str | None,
        task_id: str | None,
        create: bool,
        by_run: bool = False,
    ) -> tuple[bool, list[tuple[str, int]], int]:
        """Under ``_lock``: the body of :meth:`update_tab`."""
        entry = self._find_locked(tab_id)
        changed = False
        displaced: list[tuple[str, int]] = []
        if entry is None:
            user = self._whose_locked(tab_id) or ""
            if not create or self._full_locked(user):
                return False, [], 0
            entry = _entry(tab_id, user=user)
            self._add_locked(entry)
            changed = True
        # Every publication — even one that changes no field —
        # re-stamps the tab: a reopen (``resumeSession``) may
        # write values identical to the current ones, yet it must
        # still invalidate any older caller's pending
        # ``close_tab_if_generation`` undo.
        generation = self._bump_generation_locked(tab_id)
        if chat_id is not None:
            chat_id = _clean_str(chat_id)
            if chat_id:
                for other in [
                    t for t in self._tabs
                    if t is not entry and t["chatId"] == chat_id and _user(t) == _user(entry)
                ]:
                    self._remove_locked(other)
                    displaced.append(
                        (other["tabId"], self._removal_token_locked())
                    )
                    changed = True
            if entry["chatId"] != chat_id:
                if entry["chatId"] or not by_run:
                    for key in _PICK_KEYS:
                        entry.pop(key, None)
                entry["chatId"] = chat_id
                changed = True
        if task_id is not None:
            task_id = _clean_str(task_id)
            if entry["taskId"] != task_id:
                entry["taskId"] = task_id
                changed = True
        new_title = _clean_str(title, _MAX_TITLE_CHARS)
        if new_title and entry["title"] != new_title:
            entry["title"] = new_title
            changed = True
        new_wd = _clean_work_dir(work_dir)
        if new_wd and entry["workDir"] != new_wd:
            entry["workDir"] = new_wd
            changed = True
        new_scope = _clean_work_dir(scope_work_dir)
        if new_scope and entry["scopeWorkDir"] != new_scope:
            entry["scopeWorkDir"] = new_scope
            changed = True
        if changed:
            self._save_locked()
        return changed, displaced, generation

    def merge_if_empty(self, entries: list[dict[str, str]], user: str = "") -> bool:
        """Adopt a legacy client's persisted tabs as the tabs of *user*, who has none.

        One-time migration path: clients that predate the shared
        registry persisted their tab set locally and announce it via
        ``ready.restoredTabs`` (the current client announces its chat
        tabs the same way, which recovers a lost ``tabs.json``).  The
        first such client of a user seeds that user's tabs in a
        registry that never had a tab list on disk; once the registry
        has been read from disk, or the user has had a tab here, their
        tabs are canonical, empty or not, and later announcements are
        ignored.  An id that is another user's tab, listed or noted
        (:meth:`claim`), is never adopted, and neither is one that is
        no tab's (:func:`_no_tab`); a row that is not adopted takes
        nothing, the chat it names, from the user's own rows after it.

        Args:
            entries: Sanitized ``restoredTabs`` entries
                (``tabId``/``chatId`` plus optional ``title`` /
                ``workDir``).
            user: The user of the client that announced them (``""``
                for the owner).

        Returns:
            ``True`` when the registry adopted the entries.
        """
        return locked_call(self._lock, self._merge_if_empty_locked, entries, user)

    def _merge_if_empty_locked(self, entries: list[dict[str, str]], user: str) -> bool:
        """Under ``_lock``: the body of :meth:`merge_if_empty`."""
        if not self._seedable or user in self._had_tabs:
            return False
        # A tab id is one tab: the id of another user's tab is not adopted, be it
        # listed or noted only (a view no entry lists, a closed tab whose task runs).
        # Its row is left out before the rows are sifted: it reserves no chat.
        free = [
            entry for entry in entries
            if isinstance(entry, dict)
            and self._whose_locked(_clean_str(entry.get("tabId"))) in (None, user)
        ]
        adopted = _sanitize_entries(free, persisted=False, user=user)
        if not adopted:
            return False
        for entry in adopted:
            self._add_locked(entry)
        self._save_locked()
        return True

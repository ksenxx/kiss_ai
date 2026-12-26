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
chat of this machine, as each has on a chat of that one.  This
machine carries out such a guest's commands only for an address it
lets sign in, so what the tab tells is the work of that guest of this
machine: it is kept from the file with what the guest's own tabs tell
while the guest is away (:meth:`TabRegistry.blank`).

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
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast

from kiss.core.file_lock import exclusive_file_lock
from kiss.core.locked import locked_call
from kiss.core.tool_interrupt import call_without_injection
from kiss.core.utils import atomic_write_text, is_root_dir, read_bytes_waiting_for_writer
from kiss.server.users import owner_now

logger = logging.getLogger(__name__)

# The tabs files a registry of this process holds the lock of (:meth:`TabRegistry.take_over`).
_SERVED_HERE: set[Path] = set()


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
of this machine picked for it in the bottom strip, the model picked in its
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


_FOLDER_KEYS = ("workDir", "scopeWorkDir", "pickedWorkDir")
"""The keys of an entry that name a folder of its user."""


def _told(entry: dict[str, Any]) -> dict[str, str]:
    """Return what *entry* tells of its user's work: its title and its folders, those it has."""
    told = {key: str(entry[key]) for key in _FOLDER_KEYS if entry.get(key)}
    if entry.get("title") not in (None, "", "new chat"):
        told["title"] = str(entry["title"])
    return told


def _untell(entry: dict[str, Any]) -> None:
    """Take the title and the folders off *entry*: it is the entry of a new tab on its chat."""
    entry["title"] = "new chat"
    entry["workDir"] = entry["scopeWorkDir"] = ""
    entry.pop("pickedWorkDir", None)


def _own_view(item: dict[str, Any]) -> dict[str, Any]:
    """Return what the tab of a registry that does not write the file told in *item*.

    Its ``unsaved`` part with the tab's id, where :meth:`TabRegistry.told`
    kept that apart from what the tab's entry in the file told; else *item*.
    """
    unsaved = item.get("unsaved")
    return {"tabId": item.get("tabId"), **unsaved} if isinstance(unsaved, dict) else item


def _texts(kept: list[dict[str, Any]]) -> dict[tuple[Any, Any], dict[str, Any]]:
    """Return the title and the folders that each item of *kept* has, by its tab and its chat."""
    return {
        (item.get("tabId"), item.get("chatId")): {
            key: value for key, value in item.items() if key not in ("tabId", "chatId", "unsaved")
        }
        for item in kept
    }


_PEER = "peer "
"""What the user of a tab starts with when the user is a guest of another daemon.

With its space the name is no address, so no guest of this machine has it.
"""


NO_USER = _PEER
"""The user of no tab: whom a command of another daemon names a tab for when it is not the
owner's of this machine and that daemon gives no address for its user.

Such a command is refused, and no tab is its sender's: not the owner's either.
"""


def peer_user(address: str) -> str:
    """Return the user a tab is kept under for *address*, a user of another daemon.

    Such a user gets in to this machine through that daemon, which has
    this machine registered, and has no page here: no connection is
    told of the tab.  The tab is closed when this machine lets the
    address sign in no longer (:meth:`TabRegistry.tabs_of_others`).
    What it tells is the work of that address on this machine: it is
    told, taken off and given back with what the tabs of that guest's
    own pages tell (:meth:`TabRegistry.told`, :meth:`TabRegistry.blank`,
    :meth:`TabRegistry.fill`).

    Args:
        address: The user's address there; ``""`` for a user who is
            the owner of this machine.

    Returns:
        The user; ``""``, the owner of this machine, without an address.
    """
    return f"{_PEER}{address}" if address else ""


def address_of(user: str) -> str:
    """Return the address that the user *user* of a tab acts under on this machine.

    A guest's is the user itself.  A user of another daemon
    (:func:`peer_user`) acts here under their address there: the
    commands that daemon forwards for them are stamped with it, and
    this machine carries them out only for an address it lets sign
    in.

    Args:
        user: The user of a tab, as its entry has it.

    Returns:
        The address; ``""`` for the owner of this machine, and for
        the user of no tab (:data:`NO_USER`).
    """
    return user.rpartition(" ")[2]


def _users_of(*guests: str) -> set[str]:
    """Return the users whose tabs tell of the work of the *guests* of this machine.

    Each guest, and the user that the tab of another daemon is kept
    under for them (:func:`peer_user`).  The task in such a tab is the
    guest's of this machine, as the one in a tab of their own page:
    its text is the tab's title, and the folder it works in is the
    guest's.

    Not so for the address of the owner of this machine
    (:func:`~kiss.server.users.owner_now`): what another daemon
    forwards for that address runs here as the owner's, and the tab it
    keeps for it is the owner's (:meth:`TabRegistry.tabs_of_others`),
    also while a store is left of the time the address was a guest's.
    What was taken off such a tab while the address was a guest's is
    sealed with that guest's rows and is given back to no tab of the
    owner's (:func:`_give_back`), as to no tab that was closed since:
    the owner's tab gets no title and no folder of a guest's store.
    """
    owner = owner_now()
    return {*guests, *(peer_user(guest) for guest in guests if guest != owner)}


def _close_token(tab_id: str, ack: str) -> str:
    """What a ``closeTab`` command *ack* of *tab_id* is remembered as, among the decided acks."""
    return f"close {_clean_str(tab_id)} {ack}"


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


def _give_back(entries: list[dict[str, Any]], user: str, kept: list[dict[str, str]]) -> bool:
    """Give the tabs of *user* among *entries* the titles and folders *kept*.

    Their own, and those another daemon keeps here for them
    (:func:`_users_of`).  A tab that is not there, is another user's,
    shows another chat or tells something by now is left as it is.

    Args:
        entries: The entries of a tab list: the registry's, or a file's.
        user: The guest's address.
        kept: What :meth:`TabRegistry.told` returned for *user*; for
            the tabs of a registry that does not write the file, what
            those told of it (:func:`_own_view`).

    Returns:
        Whether an entry changed.
    """
    changed = False
    theirs = _users_of(user)
    for item in kept:
        tab = _clean_str(item.get("tabId"))
        entry = next((entry for entry in entries if entry.get("tabId") == tab), None)
        if (
            entry is None
            or _user(entry) not in theirs
            or entry.get("chatId") != item.get("chatId")
            or _told(entry)
        ):
            continue
        entry["title"] = _clean_str(item.get("title"), _MAX_TITLE_CHARS) or "new chat"
        entry["workDir"] = _clean_work_dir(item.get("workDir"))
        entry["scopeWorkDir"] = _clean_work_dir(item.get("scopeWorkDir"))
        picked = _clean_work_dir(item.get("pickedWorkDir"))
        if picked:
            entry["pickedWorkDir"] = picked
        changed = True
    return changed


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
        # The file's one writer at a time, and what is known of the file
        # (``_saved``, ``_persist_failed``).  Taken before ``_lock`` and
        # never inside it: the file is written with ``_lock`` free
        # (:meth:`_persist`).
        self._file = threading.RLock()
        # Whether a change waits to be written (:meth:`_save_locked`).
        self._unwritten = False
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
        # The guests who are away: their tabs, and those another daemon
        # keeps here for them (``_users_of``), keep no title and no folder
        # (:meth:`blank`).
        self._away: set[str] = set()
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
        # The lock a serving daemon holds on the file, see :meth:`take_over`.
        self._ownership = ExitStack()
        self._owned = False
        # Set for a registry that must not write the file: a serving
        # daemon's that did not get the lock, or has let it go.
        self._fenced = False
        self._load()

    def _load(self) -> None:
        """Read the persisted tab list, tolerating a missing file.

        A path that is no regular file is unreadable: a named pipe put
        there has no writer, and the daemon's start would wait on it.
        """
        try:
            raw = json.loads(read_bytes_waiting_for_writer(self._path, regular_only=True))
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
        """Leave the state for :meth:`_persist` to write (caller holds the lock).

        The file is never written with the lock held.  A thread that
        takes the lock inside another one would wait there for another
        thread's write, and with it everything that waits for that
        other lock: a run's close and a new chat change their tab's row
        inside the daemon's state lock, which every tab's commands
        take, a Stop included.  The tabs of a user who is away
        (:meth:`blank`) are left without what the change told.
        """
        if self._away:
            away = _users_of(*self._away)
            for entry in self._tabs:
                if _user(entry) in away:
                    _untell(entry)
        self._unwritten = True

    def _change[T](self, save: bool, body: Callable[..., T], *args: Any) -> T:
        """Run the mutator *body* under the lock and, with *save*, write what it left to write.

        Returns what *body* returns.
        """
        result = locked_call(self._lock, body, *args)
        if save:
            self._persist()
        return result

    def _persist(self) -> None:
        """Write the file if a change waits for it, unless this thread holds the lock.

        A thread that holds the lock around several calls, which are
        one step for it (:mod:`kiss.server.remote_tabs`), calls
        :meth:`flush` once it has let go.
        """
        if not cast(Any, self._lock)._is_owned():
            locked_call(self._file, self._write_file)

    def _text_to_write_locked(self) -> str | None:
        """Under ``_lock``: the state as text if a change waits to be written here, else ``None``.

        A registry that is not the file's writer (:meth:`take_over`,
        :meth:`release`) keeps its tabs in memory.
        """
        unwritten, self._unwritten = self._unwritten, False
        return self._text() if unwritten and not self._fenced else None

    def _write_file(self) -> None:
        """Holding ``_file`` and not ``_lock``: atomically persist the state left to write.

        The text is the state when the write starts, so the file never
        goes back to an older one.  A failed write never breaks live
        mirroring: the in-memory state stays authoritative, the failure
        is logged loudly ONCE per failure streak, and because every
        save writes the FULL state, the next successful mutation (or
        :meth:`flush`) heals the file.
        """
        text = locked_call(self._lock, self._text_to_write_locked)
        if text is None or text == self._saved:
            return
        # What the file holds is not known until the write has returned: a
        # task's Stop can land once the file is replaced, and a state changed
        # back meanwhile to the text noted last would count as saved.
        self._saved = ""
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
        Also the write of a caller that changed the registry inside a
        lock of its own (``save=False``, or the registry's lock held
        around several calls), once it has let that lock go.
        """
        locked_call(self._lock, self._flush_locked)
        self._persist()

    def _flush_locked(self) -> None:
        """Under ``_lock``: the body of :meth:`flush`.

        ``_saved`` is the writer's: a write under way reads as unsaved
        here, and :meth:`_write_file` then finds the state written.
        """
        if self._text() != self._saved:
            self._save_locked()

    def _write_now(self) -> None:
        """Holding ``_file`` and not ``_lock``, as the file's writer: write what waits for it.

        For a caller that gives something up once the file holds the
        tabs (:meth:`blank`, :meth:`fill`): a write that failed keeps
        them in memory alone.  A change that another thread makes
        meanwhile is that thread's to write.

        Raises:
            OSError: The file could not be written.
        """
        locked_call(self._lock, self._flush_locked)
        self._write_file()
        # Not ``_persist_failed``: that is of the last write, which may be older than
        # what was read from the file since (:meth:`take_over`).
        if not self._saved:
            raise OSError(f"the tab registry {self._path} cannot be written")

    def take_over(self, timeout: float) -> bool:
        """Become the file's one writer and read again what the last one left in it.

        A daemon builds its registry before it has the port, while the
        daemon it replaces still takes commands; that one then stops its
        tasks and writes the file a last time (:meth:`flush`).  The rows
        read at construction are stale by then, and the first save here
        would publish them over the newer ones.  So the daemon serving
        the file holds a lock next to it until its last write
        (:meth:`release`), and its successor waits here for that.  The
        file has no second writer: a registry that does not get the lock
        (the holder neither exits nor lets go within *timeout*, the lock
        file cannot be opened) still serves the tabs read now, so its
        daemon comes up, but keeps them in memory and writes none.  A
        registry nobody takes over (a private one, a test's) reads and
        writes as before.

        Args:
            timeout: The most seconds to wait for the daemon of another
                process that holds the file.  One of this process is
                not waited for: it serves on, as the writer.

        Returns:
            Whether the tabs or the decided acks differ from those held
            before the call: what the caller derived from them is stale.
        """
        owned = self._owned
        if not owned:
            # An attempt that gets no lock closes the lock file it opened here.
            with ExitStack() as attempt:
                try:
                    owned = attempt.enter_context(
                        exclusive_file_lock(
                            self._path.with_name(self._path.name + ".lock"),
                            blocking=self._path not in _SERVED_HERE,
                            timeout=timeout,
                        )
                    )
                except OSError:
                    logger.warning("No lock on tab registry %s", self._path, exc_info=True)
                if owned:
                    _SERVED_HERE.add(self._path)
                    attempt.callback(_SERVED_HERE.discard, self._path)
                    self._ownership = attempt.pop_all()
                else:
                    logger.warning(
                        "Tab registry %s is another daemon's to write; keeping the tabs in memory",
                        self._path,
                    )
        changed: bool = locked_call(
            self._file, locked_call, self._lock, self._serve_locked, owned,
        )
        return changed

    def _serve_locked(self, owned: bool) -> bool:
        """Under ``_file`` and ``_lock``: be the file's writer or fenced, and read the file again.

        Returns whether the state changed.
        """
        self._owned = owned
        self._fenced = not owned
        before = self._text()
        self._load()
        return self._text() != before

    def release(self) -> None:
        """Let the next daemon take the file over: this one has written its last.

        A worker that outlives the shutdown's bounded wait may still
        change a tab afterwards; that change stays in memory, it is not
        written over the rows of the daemon serving the file by then.
        Does nothing for a registry that was not taken over, or was let go already.
        """
        locked_call(self._file, locked_call, self._lock, self._release_locked)

    def _release_locked(self) -> None:
        """Under ``_file`` and ``_lock`` (no write is under way): stop writing, then let go."""
        if self._owned:
            self._owned = False
            self._fenced = True
            self._ownership.close()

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
        return locked_call(self._lock, self._whose_locked, _clean_str(tab_id)) or ""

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
        """Return the tabs of everybody whose address is none of *users*, in order.

        A user of another daemon (:func:`peer_user`) is one of *users*
        by the address that daemon names: this machine carries out
        their commands only while it lets that address sign in.  Its
        owner, whom it knows by address
        (:func:`~kiss.server.users.owner_now`), is one whichever daemon
        the owner comes through.

        Args:
            users: The users that may have tabs (``""`` is the owner).
        """
        kept = {*users, *map(peer_user, users), peer_user(owner_now())}
        return [entry["tabId"] for entry in self.snapshot() if _user(entry) not in kept]

    def addresses(self) -> set[str]:
        """Return the addresses that the users of the tabs act under on this machine.

        A guest's own, and the address of a user whom another daemon
        keeps a tab here for (:func:`address_of`): what either tab
        tells is the work of that address here (:meth:`told`).  Not
        the owner of this machine: the tabs under no address are the
        owner's, and so is the tab that another daemon keeps here for
        the owner's address (:func:`_users_of`).
        """
        owners = peer_user(owner_now())
        found = {address_of(user) for entry in self.snapshot() if (user := _user(entry)) != owners}
        return found - {""}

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
        save: bool = True,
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
            save: ``False`` leaves the write of the file to the caller's
                :meth:`flush`: a caller holding a lock that every tab's
                commands take must not write the file under it.

        Returns:
            Whether the registry changed (and, with *save*, was persisted).
        """
        return self._change(
            save, self._pick_locked, _clean_str(tab_id), work_dir, model, machine,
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
        return locked_call(self._lock, self._find_locked, _clean_str(tab_id)) is not None

    def generation(self, tab_id: str) -> int:
        """Return *tab_id*'s current publication token.

        Args:
            tab_id: The shared tab identifier.

        Returns:
            The token of the tab's latest publication, or ``0`` when
            the tab is unknown or was never published by this process
            (an entry loaded from disk).
        """
        return locked_call(self._lock, self._generation_locked, _clean_str(tab_id))

    def _generation_locked(self, tab_id: str) -> int:
        """Under ``_lock``: the body of :meth:`generation`."""
        return self._generations.get(tab_id, 0)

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
        return self._change(True, self._open_tab_locked, tab_id, title, work_dir, ack)

    def _open_tab_locked(
        self, tab_id: str, title: str, work_dir: str, ack: str,
    ) -> OpenTabOutcome:
        """Under ``_lock``: the body of :meth:`open_tab`."""
        if ack and not self._decide_locked(ack):
            return OpenTabOutcome.REPLAYED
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

    def _reopened_since_locked(self, tab_id: str, token: int, any_row: bool = False) -> bool:
        """Locked body of :meth:`reopened_since` (*tab_id* pre-cleaned)."""
        entry = self._find_locked(tab_id)
        if entry is None:
            return self._republished_since_locked(tab_id, token)
        return any_row or bool(entry["chatId"])

    def reopened_since(self, tab_id: str, token: int, any_row: bool = False) -> bool:
        """Return whether *tab_id* was legitimately reopened after *token*.

        One atomic registry observation, for the cleanup of a removal
        that runs outside this lock.  A listed tab is reopened when its
        row names a chat: a run or a replay published it, and binds the
        tab's state for itself.  A row that names no chat takes over
        nothing of the tab that was closed (a page's ``openTab`` lists
        the tab and binds nothing, a remote bind keeps nothing here):
        the cleanup still drops what that tab had, or the tab opened
        again would show and follow it.  The row is asked whatever its
        generation: one published between a duplicate close that found
        the tab absent and its reading of the clock is stamped at or
        below *token*.  A tab without a row is reopened by a rowless
        publication (:meth:`stamp_unregistered`) newer than *token*.
        Two separate calls would leave a seam: a rowless publication
        landing between them is neither newer than the split
        generation read nor visible as a row, so a stale cleanup could
        treat a freshly reopened tab as its own (gpt-5.6-sol round-6
        review, finding 1).

        Args:
            tab_id: The shared tab identifier.
            token: A removal token or clock observation.
            any_row: A row counts whatever it names: the tab has a run
                admitted since the removal, which names its chat on
                the row next.

        Returns:
            ``True`` when a later publication owns the tab's state.
        """
        tab_id = _clean_str(tab_id)
        return locked_call(self._lock, self._reopened_since_locked, tab_id, token, any_row)

    def owns_row(self, tab_id: str, token: int) -> bool:
        """Return whether the publication *token* still owns *tab_id*'s row.

        One atomic registry observation: the row is listed and *token*
        is its generation, so nobody removed or republished the tab
        since that publication.  A removal (:meth:`close_tab`) can
        land between any two calls of the registry and drops the
        generation with the row, so asked in two steps,
        :meth:`has_tab` and then :meth:`republished_since`, the
        question had a seam: a removal between them read as a row
        that nobody republished, whoever had published it last
        (gpt-6.3-astra-max round-4 review).

        Args:
            tab_id: The shared tab identifier.
            token: The generation a publication of the tab returned,
                which is positive (a row this process never
                published, one loaded from disk, has generation ``0``).

        Returns:
            ``True`` when the row is listed and its latest publication
            is *token*.
        """
        tab_id = _clean_str(tab_id)
        return locked_call(self._lock, self._owns_row_locked, tab_id, token)

    def _owns_row_locked(self, tab_id: str, token: int) -> bool:
        """Under ``_lock``: the body of :meth:`owns_row` (*tab_id* pre-cleaned)."""
        return self._find_locked(tab_id) is not None and self._generations.get(tab_id, 0) == token

    def finalize_removal(self, tab_id: str, token: int, any_row: bool = False) -> bool:
        """Atomically confirm a teardown's ownership and retire the stamp.

        The linearization point of a close/disposal cleanup tail
        against rowless capacity-replay publications
        (:meth:`stamp_unregistered`): in ONE registry-locked section it
        re-verifies that nobody reopened *tab_id* after *token*
        (:meth:`reopened_since`) and, only then, retires the tab's
        rowless generation entry; a row that names no chat keeps its
        own token, for its publisher.  Because every stamp takes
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
            any_row: As for :meth:`reopened_since`.

        Returns:
            ``True`` when the teardown still owns the tab (its
            destructive steps may proceed); ``False`` when a later
            publication reopened it (every cleanup keyed to *token*
            must stand down).
        """
        tab_id = _clean_str(tab_id)
        return locked_call(self._lock, self._finalize_removal_locked, tab_id, token, any_row)

    def _finalize_removal_locked(self, tab_id: str, token: int, any_row: bool = False) -> bool:
        """Under ``_lock``: the body of :meth:`finalize_removal`."""
        if self._reopened_since_locked(tab_id, token, any_row):
            return False
        if self._find_locked(tab_id) is None:
            # Only a rowless stamp at or below *token* is dropped —
            # never a row owner's publication token.
            self._generations.pop(tab_id, None)
            self._closed_locked(tab_id)
        return True

    def _decide_locked(self, token: str) -> bool:
        """Under ``_lock``: note the command *token* as decided; False when it was before."""
        if token in self._decided_acks:
            return False
        self._decided_acks[token] = None
        if len(self._decided_acks) > _MAX_DECIDED_ACKS:
            del self._decided_acks[next(iter(self._decided_acks))]
        return True

    def close_decided(self, tab_id: str, ack: str) -> bool:
        """Return whether the ``closeTab`` command *ack* of *tab_id* was decided before.

        For what a close does before the registry is asked to remove
        the tab (its state is marked, a remote binding ended): a
        command sent again does none of it, see :meth:`close_tab_once`.
        """
        return locked_call(self._lock, self._decided_acks.__contains__, _close_token(tab_id, ack))

    def close_tab_once(self, tab_id: str, ack: str) -> int | None:
        """Remove a tab for the ``closeTab`` command *ack*, unless that command was decided before.

        A page sends its close again when the connection it sent it on
        was lost before the answer.  The second one is the close the
        daemon has decided, not another: the tab may have been opened
        again since, on another surface.  So the command's *ack* is
        remembered with the tokens of the opens (:meth:`open_tab`),
        apart from them.  The decision, the removal and their save are
        one step: the file never names a close as decided with its tab
        still there, and a close that found no tab is decided (and
        saved) all the same, so a daemon started from the file takes
        the command sent again for the one decided, and no other.

        Args:
            tab_id: The tab the command closes.
            ack: The command's ``ack`` token (not empty).

        Returns:
            ``None`` when the command was decided before: nothing was
            removed.  Otherwise what :meth:`close_tab` returns.
        """
        return self._change(True, self._close_tab_locked, tab_id, ack)

    def close_tab(self, tab_id: str, save: bool = True, chat_id: str = "") -> int:
        """Remove a tab.

        Args:
            tab_id: The shared tab identifier.
            save: ``False`` leaves the write of the file to the caller's
                :meth:`flush` (see :meth:`pick`).
            chat_id: When non-empty, remove the tab only if it still
                shows this chat: a close decided from an earlier
                :meth:`bound_tabs` (the tabs on a deleted chat) leaves
                a tab another chat was opened in since.  The comparison
                and the removal are one step under the lock.

        Returns:
            The removal's clock token (positive, truthy) when the tab
            existed and was removed, ``0`` (falsy) otherwise.  The
            caller hands the token to its out-of-lock cleanup tail,
            which uses :meth:`reopened_since` / :meth:`finalize_removal`
            to stand down when a later publication has legitimately
            reopened the tab.
        """
        return self._change(save, self._close_tab_locked, tab_id, "", chat_id) or 0

    def _close_tab_locked(self, tab_id: str, ack: str = "", chat_id: str = "") -> int | None:
        """Under ``_lock``: the body of :meth:`close_tab` and (with *ack*) :meth:`close_tab_once`.

        Returns what they return.
        """
        tab_id = _clean_str(tab_id)
        if ack and not self._decide_locked(_close_token(tab_id, ack)):
            return None
        entry = self._find_locked(tab_id)
        if entry is None or chat_id and entry["chatId"] != chat_id:
            if ack:
                self._save_locked()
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
        ``True`` while the tab is listed with a chat (such a row
        after an absent-close is always a later republication).

        Returns:
            The current generation counter (``0`` on a registry that
            never published).
        """
        return locked_call(self._lock, self._clock_locked)

    def _clock_locked(self) -> int:
        """Under ``_lock``: the body of :meth:`clock`."""
        return self._generation_counter

    def close_tab_if_generation(self, tab_id: str, generation: int, save: bool = True) -> bool:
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
            save: ``False`` leaves the write of the file to the caller's
                :meth:`flush` (see :meth:`pick`).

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
        return self._change(save, self._close_tab_if_generation_locked, tab_id, generation)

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
        return self._change(True, self._retitle_if_generation_locked, tab_id, title, generation)

    def _retitle_if_generation_locked(self, tab_id: str, title: str, generation: int) -> bool:
        """Under ``_lock``: the body of :meth:`retitle_if_generation`."""
        if self._generations.get(tab_id, 0) != generation:
            return False
        changed, _, _ = self._update_tab_locked(tab_id, None, title, None, None, None, False)
        return changed

    def unpin_task(self, tab_id: str, task_id: str, save: bool = True) -> bool:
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
            save: ``False`` leaves the write of the file to the caller's
                :meth:`flush` (see :meth:`pick`).

        Returns:
            ``True`` when the tab was pinned to *task_id* and no longer
            is.
        """
        return self._change(
            save, self._unpin_task_locked, _clean_str(tab_id), _clean_str(task_id),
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
        if_generation: int | None = None,
        displaced: list[tuple[str, int]] | None = None,
        published: list[int] | None = None,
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

        The rows change in one step a task's Stop cannot split (the
        displaced tabs removed, the chat bound): a Stop injected
        meanwhile is raised once they have, before the save.  The file
        is then behind until the next save or :meth:`flush`, what was
        displaced is in *displaced* and the publication's generation
        in *published*.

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
            if_generation: The publication the tab must still be at for
                anything to be published (``None``: whichever).  For a
                run that names its tab again after its start, with the
                token of its own publication: a tab published again
                since (another chat opened in it, the same chat
                replayed, the tab closed and opened again), or closed,
                is no longer its to name.
            displaced: The list the displaced tabs are added to as the
                rows change, for a caller a Stop can reach: it then
                holds them even when this call raises.
            published: The list this publication's generation is added
                to as the rows change, for the same caller: nothing
                is added when nothing is published.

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
        return self._change(
            True, self._update_tab_locked,
            tab_id, chat_id, title, work_dir, scope_work_dir, task_id, create, by_run,
            if_generation, displaced, published,
        )

    def _update_tab_locked(self, *update: Any) -> tuple[bool, list[tuple[str, int]], int]:
        """Under ``_lock``: the body of :meth:`update_tab`, the rows first and then the file."""
        changed, displaced, generation = call_without_injection(self._set_tab_locked, *update)
        if changed:
            self._save_locked()
        return changed, displaced, generation

    def _set_tab_locked(
        self,
        tab_id: str,
        chat_id: str | None,
        title: str | None,
        work_dir: str | None,
        scope_work_dir: str | None,
        task_id: str | None,
        create: bool,
        by_run: bool = False,
        if_generation: int | None = None,
        displaced: list[tuple[str, int]] | None = None,
        published: list[int] | None = None,
    ) -> tuple[bool, list[tuple[str, int]], int]:
        """Under ``_lock``, no Stop injected meanwhile: what :meth:`update_tab` does to the rows."""
        entry = self._find_locked(tab_id)
        changed = False
        if displaced is None:
            displaced = []
        if if_generation is not None and (
            entry is None or self._generations.get(tab_id, 0) != if_generation
        ):
            return False, displaced, 0
        if entry is None:
            user = self._whose_locked(tab_id) or ""
            if not create or self._full_locked(user):
                return False, displaced, 0
            entry = _entry(tab_id, user=user)
            self._add_locked(entry)
            changed = True
        # Every publication — even one that changes no field —
        # re-stamps the tab: a reopen (``resumeSession``) may
        # write values identical to the current ones, yet it must
        # still invalidate any older caller's pending
        # ``close_tab_if_generation`` undo.
        generation = self._bump_generation_locked(tab_id)
        if published is not None:
            published.append(generation)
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
        return self._change(True, self._merge_if_empty_locked, entries, user)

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

    def told(self, user: str) -> list[dict[str, Any]]:
        """Return what the tabs of *user* tell of that user's work: their titles and folders.

        The tabs of the user's pages, and the tabs that another daemon
        keeps here for the user (:func:`peer_user`): that daemon, which
        has this machine registered, sends the commands of a user whom
        this machine lets sign in, and the task in such a tab is that
        user's of this machine.  So for :meth:`blank` and :meth:`fill`.

        A registry that does not write the file (:meth:`take_over`,
        :meth:`release`) tells what the user's entries in the file
        tell as well, while no daemon serves it: :meth:`blank` takes
        that off the file, and the daemon that served it may have
        saved there what this registry never read.  A daemon that
        serves the file tells its entries itself.  Not for a thread
        that holds the registry's lock.

        Args:
            user: A guest's address.

        Returns:
            For each tab of *user* that has a title or a folder: its
            ``tabId``, its ``chatId`` and those of ``title``,
            ``workDir``, ``scopeWorkDir`` and ``pickedWorkDir`` it has.
            A registry that does not write the file tells the user's
            entries of the file first, as the file has them, then its
            own tabs that the file tells nothing of.  Where its own
            tab tells something else than the tab's entry in the file,
            or shows another chat, the item has that under
            ``unsaved``: the ``chatId``, the title and the folders.
        """
        return locked_call(self._file, self._told_holding_file, user)

    def _told_holding_file(self, user: str) -> list[dict[str, Any]]:
        """Holding ``_file``: the body of :meth:`told`.

        A lock file that cannot be opened is as one that a daemon
        holds (:meth:`take_over`), and a file that cannot be read
        tells nothing here: :meth:`blank` fails on it.
        """
        own: list[dict[str, Any]] = locked_call(self._lock, self._told_locked, user)
        if not self._fenced:
            return own
        lock = exclusive_file_lock(self._path.with_name(self._path.name + ".lock"), blocking=False)
        try:
            with lock as free:
                entries = self._read_let_go_file()[1] if free else []
        except OSError:
            return own
        users = _users_of(user)
        unsaved = {item["tabId"]: item for item in own}
        told: list[dict[str, Any]] = []
        for entry in entries:
            text = _told(entry) if entry.get("user") in users else {}
            if not text:
                continue
            item: dict[str, Any] = {
                "tabId": _clean_str(entry.get("tabId")),
                "chatId": _clean_str(entry.get("chatId")),
                **text,
            }
            mine = unsaved.pop(item["tabId"], item)
            if mine != item:
                item["unsaved"] = {key: value for key, value in mine.items() if key != "tabId"}
            told.append(item)
        return told + list(unsaved.values())

    def _told_locked(self, user: str) -> list[dict[str, str]]:
        """Under ``_lock``: what the registry's own tabs of *user* tell (:meth:`told`)."""
        theirs = _users_of(user)
        return [
            {"tabId": entry["tabId"], "chatId": entry["chatId"], **text}
            for entry in self._tabs
            if _user(entry) in theirs and (text := _told(entry))
        ]

    def blank(self, user: str, kept: list[dict[str, Any]]) -> bool:
        """Take the titles and folders *kept* elsewhere off the tabs of *user*, who is away.

        For a guest whose work is kept where only that guest reads it
        while they are away (the history vault of an installation with
        guests): *kept* is what :meth:`told` returned and was put
        there.  A tab that tells something else by now keeps it, and
        the user is not away yet: the caller keeps that too and calls
        again.  From the call that finds nothing else until
        :meth:`fill`, the tabs of the user have no title and no
        folder, whatever is sent for them, in memory and in the file.
        A registry that does not write the file (:meth:`take_over`,
        :meth:`release`) blanks in the file itself, while no daemon
        serves it, the user's entries that tell what *kept* has.  An
        entry that tells something else stays as it is, and this
        fails: nothing would give that back, and :meth:`told` has it
        for the caller to keep.  A daemon that serves the file has
        read its entries and blanks them when it is asked to: until
        then the file tells them, and this fails.  The file does not
        change hands meanwhile (:meth:`take_over`, :meth:`release`).
        Not for a thread that holds the registry's lock.

        Args:
            user: The guest's address.
            kept: What :meth:`told` returned for *user*.

        Returns:
            Whether the user is away: no tab of theirs tells anything.

        Raises:
            OSError: The file could not be written, by its writer or,
                once that let it go, in the file itself: it may tell
                still what the tabs no longer do.  Or a daemon serves
                it, or its lock file cannot be opened, and it tells
                something of the user still.  Or no daemon serves it
                and it tells of the user what *kept* does not have.
                Or a registry that does not write the file cannot
                read it.
        """
        away: bool = locked_call(self._file, self._blank_holding_file, user, kept)
        return away

    def _blank_holding_file(self, user: str, kept: list[dict[str, Any]]) -> bool:
        """Holding ``_file``: the body of :meth:`blank`."""
        away: bool = locked_call(self._lock, self._blank_locked, user, kept)
        if not self._fenced:
            self._write_now()
        elif away:
            self._blank_let_go_file(user, kept)
        return away

    def _told_by_own_tabs(self, kept: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Under ``_lock``: *kept* as the tabs of this registry told it.

        The tabs of the file's writer are the entries of the file.  A
        registry that does not write it kept apart what a tab of its
        own told beside the tab's entry there (:func:`_own_view`).
        """
        return [_own_view(item) for item in kept] if self._fenced else kept

    def _blank_locked(self, user: str, kept: list[dict[str, Any]]) -> bool:
        """Under ``_lock``: blank the tabs of *user* that tell what *kept* has; whether all are."""
        texts = _texts(self._told_by_own_tabs(kept))
        away = True
        theirs = _users_of(user)
        for entry in self._tabs:
            text = _told(entry) if _user(entry) in theirs else {}
            if text and texts.get((entry["tabId"], entry["chatId"])) != text:
                away = False
            elif text:
                _untell(entry)
        if away:
            self._away.add(user)
        self._save_locked()
        return away

    def _blank_let_go_file(self, user: str, kept: list[dict[str, Any]]) -> None:
        """Holding ``_file``: blank what *kept* has of *user* in a file the registry does not write.

        An entry of the user that tells something else is left as it
        is, and the call fails: what the daemon that served the file
        saved there since :meth:`told` is in no *kept*.  A lock file
        that cannot be opened is as one that a daemon holds
        (:meth:`take_over`).
        """
        with ExitStack() as attempt:
            try:
                free = attempt.enter_context(
                    exclusive_file_lock(
                        self._path.with_name(self._path.name + ".lock"), blocking=False
                    )
                )
            except OSError:
                free = False
            raw, entries = self._read_let_go_file()
            users = _users_of(user)
            theirs = [
                entry for entry in entries if entry.get("user") in users and _told(entry)
            ]
            if not theirs:
                return
            if not free:
                raise OSError(f"{self._path} is another daemon's to write")
            texts = _texts(kept)
            sealed = [
                entry for entry in theirs
                if texts.get((_clean_str(entry.get("tabId")), _clean_str(entry.get("chatId"))))
                == _told(entry)
            ]
            for entry in sealed:
                _untell(entry)
            if sealed:
                atomic_write_text(self._path, json.dumps(raw, indent=1))
            if len(sealed) < len(theirs):
                raise OSError(f"{self._path} tells of {user} what was not kept")

    def _read_let_go_file(self) -> tuple[Any, list[dict[str, Any]]]:
        """Read the file as it is on disk: what it holds, and the entries of its tab list.

        For a registry that does not write it: with the file's lock
        held, or as the daemon that serves it last wrote it (also
        when the lock file cannot be opened: nothing is written
        then).  A file that is missing or is no JSON has no tabs; one
        that cannot be read raises ``OSError``.
        """
        try:
            raw = json.loads(read_bytes_waiting_for_writer(self._path, regular_only=True))
        except (FileNotFoundError, ValueError):
            return None, []
        entries = raw.get("tabs") if isinstance(raw, dict) else None
        if not isinstance(entries, list):
            return raw, []
        return raw, [entry for entry in entries if isinstance(entry, dict)]

    def fill(self, user: str, kept: list[dict[str, Any]]) -> bool:
        """Give the tabs of *user* the titles and folders *kept* back: the user is here again.

        The other half of :meth:`blank`.  A tab that was closed since,
        shows another chat or tells something by now is left as it is.
        A registry that does not write the file (:meth:`take_over`,
        :meth:`release`) gives them back to the user's entries in the
        file itself while no daemon serves it: the daemon that reads
        the file next has them.  A tab of such a registry gets what
        the tab itself told (``unsaved``, where its entry in the file
        told something else), and one that is not in the file gets
        its title in memory alone, where the tab itself is: both end
        with the registry, as they would have without :meth:`blank`.
        The file does not change hands meanwhile (:meth:`take_over`,
        :meth:`release`).  Not for a thread that holds the registry's
        lock.

        Args:
            user: The guest's address.
            kept: What :meth:`told` returned for *user* before :meth:`blank`.

        Returns:
            Whether a tab changed.

        Raises:
            OSError: The file does not hold what was given back: it
                could not be written, by its writer or, once that let
                it go, in the file itself; or a daemon serves it,
                whose tabs do not have what was kept.  The caller
                keeps it.
        """
        changed: bool = locked_call(self._file, self._fill_holding_file, user, kept)
        return changed

    def _fill_holding_file(self, user: str, kept: list[dict[str, Any]]) -> bool:
        """Holding ``_file``: the body of :meth:`fill`."""
        changed: bool = locked_call(self._lock, self._fill_locked, user, kept)
        if self._fenced:
            self._fill_let_go_file(user, kept)
        else:
            self._write_now()
        return changed

    def _fill_locked(self, user: str, kept: list[dict[str, Any]]) -> bool:
        """Under ``_lock``: the body of :meth:`fill`."""
        self._away.discard(user)
        changed = _give_back(self._tabs, user, self._told_by_own_tabs(kept))
        if changed:
            self._save_locked()
        return changed

    def _fill_let_go_file(self, user: str, kept: list[dict[str, Any]]) -> None:
        """Holding ``_file``: give *kept* back in a file this registry does not write.

        Where nothing was kept the file is left alone, whoever serves it: it lacks nothing.
        """
        if not kept:
            return
        lock = exclusive_file_lock(self._path.with_name(self._path.name + ".lock"), blocking=False)
        with lock as free:
            if not free:
                raise OSError(f"{self._path} is another daemon's to write")
            raw, entries = self._read_let_go_file()
            if _give_back(entries, user, kept):
                atomic_write_text(self._path, json.dumps(raw, indent=1))

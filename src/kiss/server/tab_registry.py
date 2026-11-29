# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The server-canonical shared tab registry.

Every connected client (every browser tab of the web app) mirrors
the same set of chat tabs.  The daemon owns the canonical,
ordered tab list; clients never persist a tab set of their own — they
reconcile against the full ``tabs_state`` snapshot the daemon
broadcasts after every mutation.

INVARIANT: a chat id is bound to AT MOST ONE tab.  Binding a chat to
a tab atomically displaces (removes) any other tab bound to the same
chat — the newest bind wins — and loading / merging skips duplicate
chat bindings.  Because every client mirrors this registry verbatim,
the invariant guarantees that no client ever shows two open tabs for
the same chat.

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
    """The tab id is already registered; nothing changed."""

    FULL = "full"
    """The registry is at its hard cap; the tab was refused."""

    REPLAYED = "replayed"
    """The open's ``ack`` token was already decided (a page's transport
    re-sent a batch whose confirmation was lost); nothing changed."""


_MAX_TITLE_CHARS = 200
"""Cap stored titles: clients clip for display, the wire stays small."""

_MAX_TABS = 512
"""Hard cap on registered tabs so a buggy client cannot grow the
registry (and every ``tabs_state`` broadcast) without bound."""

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
:func:`_entry`."""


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
) -> dict[str, str]:
    """Return a registry entry (every field already cleaned; a blank title reads ``new chat``)."""
    return {
        "tabId": tab_id,
        "chatId": chat_id,
        "title": title or "new chat",
        "workDir": work_dir,
        "scopeWorkDir": scope_work_dir,
        "taskId": task_id,
    }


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
    entries: list[Any], *, persisted: bool,
) -> list[dict[str, str]]:
    """Return the registry entries worth adopting from raw *entries*.

    The ONE sanitising pass behind both :meth:`TabRegistry._load` (the
    on-disk ``tabs.json``) and :meth:`TabRegistry.merge_if_empty` (a
    legacy client's ``restoredTabs``): non-dict items, blank or
    repeated tab ids and later duplicates of an already-bound chat are
    dropped, every field is stripped, the title is capped and — like
    every other creation path — defaults to ``"new chat"``, and at
    most :data:`_MAX_TABS` entries survive.

    Args:
        entries: Raw entry dicts (anything else is skipped).
        persisted: The entries are the persisted registry's: each
            entry's ``taskId`` pin and picks are adopted.  False for
            the tabs a client names, whose pin and picks are not its
            to give.

    Returns:
        The sanitised entries, in input order.
    """
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    seen_chats: set[str] = set()
    for entry in entries[:_MAX_TABS]:
        if not isinstance(entry, dict):
            continue
        tab_id = _clean_str(entry.get("tabId"))
        if not tab_id or tab_id in seen:
            continue
        chat_id = _clean_str(entry.get("chatId"))
        if chat_id:
            # One tab per chat: drop later duplicates.
            if chat_id in seen_chats:
                continue
            seen_chats.add(chat_id)
        seen.add(tab_id)
        row = _entry(
            tab_id,
            chat_id,
            _clean_str(entry.get("title"), _MAX_TITLE_CHARS),
            _clean_work_dir(entry.get("workDir")),
            _clean_work_dir(entry.get("scopeWorkDir")),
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
    reports the tabs it displaced to enforce the one-tab-per-chat
    invariant.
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
        # Whether a client's legacy ``restoredTabs`` may seed the registry
        # (:meth:`merge_if_empty`): only while no tab list was ever read
        # from ``path`` (none there, or unreadable) and none written.  A
        # registry emptied by closes, or loaded from an empty file, is
        # canonical: a client's list is what it showed before it lost
        # the daemon, and the tabs closed meanwhile must not come back.
        self._seedable = True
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
        self._seedable = False  # mutated: canonical from now on, written or not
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

    def snapshot(self) -> list[dict[str, str]]:
        """Return a deep copy of the ordered tab entries."""
        return locked_call(self._lock, self._snapshot_locked)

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

    def _snapshot_locked(self) -> list[dict[str, str]]:
        """Under ``_lock``: the body of :meth:`snapshot`."""
        return [dict(entry) for entry in self._tabs]

    def bindings(self) -> dict[str, str]:
        """Return ``{tabId: chatId}`` for every chat-bound tab (:meth:`bound_tabs` as a map)."""
        return {tab_id: chat_id for tab_id, chat_id, _ in self.bound_tabs()}

    def bound_tabs(self) -> list[tuple[str, str, str]]:
        """Return ``(tabId, chatId, taskId)`` for every chat-bound tab.

        ``taskId`` is the specific historical task the tab was resumed
        to (``""`` when the tab tracks the chat's latest task) — the
        ready replay path passes it through so a reconnect never
        silently switches a tab to a different task.
        """
        return locked_call(self._lock, self._bound_tabs_locked)

    def _bound_tabs_locked(self) -> list[tuple[str, str, str]]:
        """Under ``_lock``: the body of :meth:`bound_tabs`."""
        return [
            (
                entry["tabId"],
                entry["chatId"],
                entry["taskId"],
            )
            for entry in self._tabs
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
        token itself.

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
            :attr:`~OpenTabOutcome.FULL` when the hard cap refused it,
            and :attr:`~OpenTabOutcome.REPLAYED` when *ack* was already
            decided (the registry is left as it is).
        """
        tab_id = _clean_str(tab_id)
        if not tab_id:
            return OpenTabOutcome.EXISTS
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
        if self._find_locked(tab_id) is not None:
            outcome = OpenTabOutcome.EXISTS
        elif len(self._tabs) >= _MAX_TABS:
            logger.warning(
                "Tab registry full (%d); refusing to open %r",
                _MAX_TABS, tab_id,
            )
            outcome = OpenTabOutcome.FULL
        else:
            self._tabs.append(_entry(
                tab_id,
                title=_clean_str(title, _MAX_TITLE_CHARS),
                work_dir=_clean_work_dir(work_dir),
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
        finding 1).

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
        self._tabs.remove(entry)
        self._generations.pop(tab_id, None)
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
        self._tabs.remove(entry)
        self._generations.pop(tab_id, None)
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
        any other tab bound to the same chat — the one-tab-per-chat
        invariant — and reports the displaced tabs so the caller can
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
            tab_id: The shared tab identifier.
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
            create: Register the tab first when it is unknown.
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
        if not tab_id:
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
            if not create or len(self._tabs) >= _MAX_TABS:
                return False, [], 0
            entry = _entry(tab_id)
            self._tabs.append(entry)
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
                    if t is not entry and t["chatId"] == chat_id
                ]:
                    self._tabs.remove(other)
                    self._generations.pop(other["tabId"], None)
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

    def merge_if_empty(self, entries: list[dict[str, str]]) -> bool:
        """Adopt a legacy client's persisted tabs into an EMPTY registry.

        One-time migration path: clients that predate the shared
        registry persisted their tab set locally and announce it via
        ``ready.restoredTabs`` (the current client announces its chat
        tabs the same way, which recovers a lost ``tabs.json``).  The
        first such client seeds a registry that never had a tab list
        on disk; once the registry has been written or read from disk
        it is canonical, empty or not, and later announcements are
        ignored.

        Args:
            entries: Sanitized ``restoredTabs`` entries
                (``tabId``/``chatId`` plus optional ``title`` /
                ``workDir``).

        Returns:
            ``True`` when the registry adopted the entries.
        """
        return locked_call(self._lock, self._merge_if_empty_locked, entries)

    def _merge_if_empty_locked(self, entries: list[dict[str, str]]) -> bool:
        """Under ``_lock``: the body of :meth:`merge_if_empty`."""
        if self._tabs or not self._seedable:
            return False
        adopted = _sanitize_entries(entries, persisted=False)
        if not adopted:
            return False
        self._tabs = adopted
        self._save_locked()
        return True

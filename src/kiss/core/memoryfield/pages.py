# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Memory pages: Markdown files with YAML frontmatter in a flat directory.

This module implements the *data* half of the memoryfield pattern
(https://github.com/calpaterson/memoryfield-spec): a memory is a flat
directory of short Markdown "pages". Each page may start with a YAML
frontmatter block carrying ``title``, ``uuid``, ``summary``, ``created`` and
``updated``, followed by the page's provenance (:data:`PROVENANCE_KEYS`).
The pages are the canonical data; the vector index built by
:mod:`kiss.core.memoryfield.index` is a regenerable cache.

Deleting a page leaves a *tombstone*, ``<memory>/.tombstones/<name>``,
holding the time of the deletion.  Tombstones are not pages -- no listing
shows them -- but they travel with the memory when two machines are synced
(``scripts/sync-memory.sh``), so that a page deleted here is deleted there
too instead of coming back from the other copy.  Writing the page again
removes its tombstone.

Only the standard library plus PyYAML (already a project dependency) is used.
"""

import os
import re
import stat
import uuid
from collections.abc import Generator, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from kiss.core import guest, user_context
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.utils import (
    atomic_write_text,
    read_bytes_waiting_for_writer,
    replace_waiting_for_readers,
    unlink_waiting_for_holders,
)

# Page filenames: ASCII lowercase letters, digits and hyphens, starting and
# ending with a letter or digit (memoryfield spec, "Pages").
PAGE_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$")

# Pages SHOULD NOT exceed this many bytes; indexers only embed this prefix.
MAX_PAGE_BYTES = 8192

# Sub-directory of a memory holding one file per deleted page (see the
# module docstring); its name is not a valid page name, so no listing --
# and no sync -- takes it for a page or a domain memory.
TOMBSTONES_DIR = ".tombstones"

# Longest wait for another holder of ``<root>.lock``.  A write or delete
# holds it for milliseconds, so a wait this long means the holder is
# wedged (a sync script stuck on a network filesystem, a daemon paused
# in a debugger): the mutation fails with ``TimeoutError`` instead of
# blocking in C where the task's Stop cannot reach it.
MUTATION_LOCK_TIMEOUT = 60.0

FRONTMATTER_KEYS = ("title", "uuid", "summary", "created", "updated")

# Who wrote a page and on what evidence: ``task`` is the task that last
# wrote it (its events are in events.db, or in events.old.db once its chat
# is archived), ``writer`` is ``agent`` or the kind of maintenance job,
# ``verified`` is when an agent holding the evidence last wrote it (unlike
# ``updated``, a job's rewrite does not move it: see :func:`evidence_time`),
# ``sources`` is where its facts come from and ``review_after`` is the date
# after which they need re-verifying.
PROVENANCE_KEYS = ("task", "writer", "verified", "sources", "review_after")

# Provenance set by the writing code alone (``MemoryDir.write(extra=...)``):
# a value for these in a page body is ignored, so a page copied with its
# frontmatter into a new body cannot pass as verified.
CODE_SET_KEYS = frozenset({"task", "writer", "verified"})

# The ``writer`` that holds the evidence for what it writes, and so verifies
# a page by writing it.  Any other writer is a maintenance job, which
# rewrites pages without verifying their facts.
AGENT = "agent"

# The ``writer`` of a generated page: one that ``/git_extract_knowledge`` derives from a
# file, a directory or a month of a source and writes again when the source changes.
# A source has thousands of them, so a search can leave them out or take them alone
# (``VectorIndex.search(generated=...)``) and a task is shown them apart from the pages
# that agents wrote (``MemoryTools.recall``).
KNOWLEDGE = "knowledge"


def is_generated(frontmatter: dict[str, Any]) -> bool:
    """Whether *frontmatter* is that of a generated page (:data:`KNOWLEDGE`)."""
    return frontmatter.get("writer") == KNOWLEDGE


class PageChangedError(Exception):
    """A page is no longer the text a conditional write or delete expected; nothing was done."""


def page_title(frontmatter: dict[str, Any], name: str) -> str:
    """The page title from *frontmatter*, falling back to the page *name*."""
    title = frontmatter.get("title")
    return str(title) if title else name


def page_summary(frontmatter: dict[str, Any]) -> str:
    """The one-line summary from *frontmatter*, or an empty string."""
    summary = frontmatter.get("summary")
    return str(summary) if summary else ""


def evidence_time(frontmatter: dict[str, Any]) -> tuple[str, str]:
    """The frontmatter key and time of a page's last write by an agent, which held the evidence.

    Args:
        frontmatter: The page's frontmatter.

    Returns:
        ``("verified", time)``; without a ``verified`` time,
        ``("updated", time)`` when an agent wrote the page last (as on every
        page from before provenance, which has no ``writer``); else
        ``("", "")``, for a page that only a maintenance job has written.
    """
    if frontmatter.get("verified"):
        return "verified", str(frontmatter["verified"])
    if str(frontmatter.get("writer") or AGENT) != AGENT:
        return "", ""
    return "updated", str(frontmatter.get("updated") or "")


@dataclass(frozen=True)
class Page:
    """One memory page loaded from disk.

    Attributes:
        name: The page name without the ``.md`` extension.
        frontmatter: Parsed YAML frontmatter (empty when absent or malformed).
        body: The Markdown body after the frontmatter block.
        raw: The complete file text, frontmatter included.
    """

    name: str
    frontmatter: dict[str, Any]
    body: str
    raw: str

    @property
    def title(self) -> str:
        """The page title from frontmatter, falling back to the page name."""
        return page_title(self.frontmatter, self.name)

    @property
    def summary(self) -> str:
        """The one-line summary from frontmatter, or an empty string."""
        return page_summary(self.frontmatter)


def read_page_bytes(path: Path) -> bytes:
    """Read the bytes of a page file.

    Pages are shared between agents and rewritten atomically, so the read
    waits out a concurrent ``os.replace`` on Windows instead of failing.
    Only a regular file is read: a named pipe at a page's name has no
    writer, and a plain ``open`` of it never returns (with the memory's
    lock held, when a write or a sync reads the stored page).

    Args:
        path: The page file.

    Raises:
        FileNotFoundError: If *path* does not exist.
        OSError: (``EINVAL``) If *path* is a pipe, a device or a socket.
    """
    return read_bytes_waiting_for_writer(path, regular_only=True)


def read_page_text(path: Path) -> str:
    """Read a page as UTF-8, replacing undecodable bytes so a damaged page stays usable.

    Args:
        path: The page file (read by :func:`read_page_bytes`).
    """
    return read_page_bytes(path).decode("utf-8", errors="replace")


def now_iso() -> str:
    """Return the current UTC time as a quoted-safe ISO 8601 string (``...Z``)."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_valid_page_name(name: str) -> bool:
    """Return True when *name* satisfies the spec's page filename rules.

    Args:
        name: A page name without the ``.md`` extension.
    """
    # fullmatch: the pattern's ``$`` would also accept a trailing newline.
    return bool(PAGE_NAME_RE.fullmatch(name))


def slugify(text: str, max_length: int = 60) -> str:
    """Turn free text into a valid page name.

    Lowercases, replaces every run of non-alphanumeric characters with a
    single hyphen, trims hyphens from both ends and truncates at a word
    boundary. Falls back to ``"page"`` when nothing survives.

    Args:
        text: Free text such as a title.
        max_length: Maximum length of the returned slug.

    Returns:
        A page name satisfying :data:`PAGE_NAME_RE`.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if len(slug) > max_length:
        slug = (
            slug[:max_length].rsplit("-", 1)[0] if "-" in slug[:max_length] else slug[:max_length]
        )
        slug = slug.strip("-")
    return slug or "page"


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split a page into its frontmatter mapping and Markdown body.

    A frontmatter block is a leading ``---`` line, YAML, and a closing
    ``---`` line. Malformed YAML, or YAML that is not a mapping, is treated
    as "no frontmatter" so that the whole text becomes the body (pages
    without frontmatter are valid pages).

    Args:
        text: The complete page text.

    Returns:
        ``(frontmatter, body)``.
    """
    if not text.startswith("---\n") and not text.startswith("---\r\n"):
        return {}, text
    match = re.match(r"^---\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)", text, re.DOTALL)
    if match is None:
        return {}, text
    try:
        data = yaml.safe_load(match.group(1))
    except (yaml.YAMLError, ValueError):
        # ValueError: an unquoted timestamp whose value no datetime accepts
        # (``updated: 2026-13-01``) escapes PyYAML's constructor as is.
        return {}, text
    if not isinstance(data, dict):
        return {}, text
    return {str(k): v for k, v in data.items()}, text[match.end() :]


def render_page(frontmatter: dict[str, Any], body: str) -> str:
    """Serialise frontmatter and body back into page text.

    Known keys are emitted first in the spec's order, then the provenance
    keys, then any extra keys.  Values are stringified so timestamps stay
    quoted strings (YAML 1.1 parsers would otherwise coerce them to
    ``datetime``); a key with an empty value is left out.

    Args:
        frontmatter: Frontmatter mapping; may be empty.
        body: The Markdown body.

    Returns:
        The page text, ending in a single newline.
    """
    text = body.rstrip("\n") + "\n"
    if not frontmatter:
        return text
    ordered: dict[str, Any] = {}
    for key in FRONTMATTER_KEYS + PROVENANCE_KEYS:
        if key in frontmatter and frontmatter[key] not in (None, ""):
            ordered[key] = str(frontmatter[key])
    for key, value in frontmatter.items():
        if key not in ordered and value not in (None, ""):
            ordered[key] = str(value)
    # Literal NEL (U+0085) is folded to a space by YAML readers; escape it.
    yaml_text = yaml.safe_dump(
        ordered, default_flow_style=False, sort_keys=False, allow_unicode=False
    )
    return f"---\n{yaml_text}---\n{text}"


@contextmanager
def _lock_in_store(store: Path | None, lock_path: Path) -> Iterator[bool]:
    """Hold the lock file *lock_path* of a memory, with the store the memory is in held open.

    The lock file of a guest's memory is a file of the guest's store,
    and taking it makes it, with the folders above it.  The store is
    held first, for as long as the lock is (:func:`kiss.core.guest.store_open`):
    one that is closed is left as it is, and the block does not run.
    The lock file is closed before the store is let go, whatever ends
    the block: a Stop of the thread that arrives as the lock is taken
    or given back too.  One case is left: a Stop that arrives just as
    the ``with`` of this very block is entered or left ends nothing of
    it.  The lock stays held and the store too until the Stop is
    dropped, and a later writer of the memory waits for the lock
    meanwhile (:data:`MUTATION_LOCK_TIMEOUT` at most).  A Stop that is
    kept for longer than its thread lives leaves the lock file open
    after the store was let go: a seal of the store meanwhile deletes
    the file, which holds no text.
    For the owner's memory (*store* is ``None``) there is no store to hold.

    Args:
        store: The store the memory is in (:attr:`MemoryDir.store`).
        lock_path: The lock file of the memory.

    Yields:
        ``True``, as :func:`~kiss.core.file_lock.exclusive_file_lock` does.

    Raises:
        TimeoutError: The lock is still held after :data:`MUTATION_LOCK_TIMEOUT`.
        OSError: *store* is closed (a ``FileNotFoundError``) or cannot be held.
    """
    with guest.store_open(store):
        lock = exclusive_file_lock(lock_path, timeout=MUTATION_LOCK_TIMEOUT)
        try:
            with lock as locked:
                yield locked
        finally:
            # A Stop that arrived as the lock was entered or left skipped its
            # ``with``: the lock is still held then, and is given back here.
            lock.gen.close()


class MemoryDir:
    """A flat directory of memory pages with safe, validated file access.

    ``store`` is the store of the guest whose memory this is, ``None``
    for the owner's: the one of the context the directory is made in.
    A guest's store is sealed while nobody uses it, so whatever makes
    or changes a file of the memory later holds that store open
    meanwhile, on whichever thread (:func:`kiss.core.guest.store_open`),
    and so does the index while it lists the pages and reads one
    (:meth:`VectorIndex.sync <kiss.core.memoryfield.index.VectorIndex.sync>`).

    Args:
        root: Directory that holds the pages. Created on first write.

    Raises:
        ValueError: In a guest context (:mod:`kiss.core.user_context`),
            when *root*, with every symbolic link in it followed, is not
            a directory inside the guest's own store: a guest's memory
            is never the owner's or another guest's.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        ctx = user_context.current()
        if ctx is not None and ctx.store.resolve() not in self.root.parents:
            raise ValueError(
                f"Memory directory {self.root} is not inside the store of {ctx.user}: "
                "a guest's memory is kept in their own store."
            )
        self.store = None if ctx is None else ctx.store

    def page_path(self, name: str) -> Path:
        """Return the on-disk path of page *name*, validating the name.

        Args:
            name: Page name, with or without a trailing ``.md``.

        Raises:
            ValueError: If the name violates the page filename rules, the
                entry is a symlink, or the path would escape the memory
                directory.
        """
        if name.endswith(".md"):
            name = name[:-3]
        if not is_valid_page_name(name):
            raise ValueError(
                f"Invalid page name {name!r}: use lowercase letters, digits and hyphens, "
                "starting and ending with a letter or digit (e.g. 'carbon-fibre-woks')."
            )
        path = self.root / f"{name}.md"
        if path.is_symlink():
            raise ValueError(f"Page {path.name} is a symlink; symlinked pages are not allowed.")
        if path.resolve().parent != self.root:
            raise ValueError(f"Page path {path} escapes the memory directory {self.root}.")
        return path

    def page_stats(self) -> dict[str, os.stat_result]:
        """Map the name of every page in the directory to its ``lstat`` result.

        One ``os.scandir`` pass: sub-directories, symlinks, non-``.md``
        files and invalid names are skipped, and no page is opened.  The
        files that sync tools, editors and operating systems leave behind,
        which the spec requires to be ignored, are among them: ``.DS_Store``,
        ``desktop.ini``, ``Thumbs.db`` and ``notes.md~`` do not end in
        ``.md``, and the dot in ``notes.sync-conflict-1.md`` is in no page
        name.  A page deleted during the scan is left out.
        """
        return dict(self.iter_page_stats())

    def iter_page_stats(self) -> Generator[tuple[str, os.stat_result]]:
        """Yield the name and ``lstat`` result of every page, in directory order.

        What :meth:`page_stats` maps, one page at a time, so that a
        caller can go through a directory of millions of pages without
        holding them all (:meth:`VectorIndex.sync
        <kiss.core.memoryfield.index.VectorIndex.sync>` takes them in
        blocks).  The directory stays open until the iterator is
        exhausted or closed.
        """
        try:
            entries = os.scandir(self.root)
        except (FileNotFoundError, NotADirectoryError):
            return
        with entries:
            for entry in entries:
                stem = entry.name[:-3]
                if (
                    not entry.name.endswith(".md")
                    or not is_valid_page_name(stem)
                    or not entry.is_file(follow_symlinks=False)
                ):
                    continue
                try:
                    yield stem, entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue  # deleted since the directory was listed

    def page_stat(self, name: str) -> os.stat_result | None:
        """Return the ``lstat`` result of page *name*, ``None`` when there is no such page.

        The entry :meth:`page_stats` holds for *name*, without listing
        the directory: ``None`` for a name that is no page name, for a
        missing file and for anything that is not a regular file (a
        directory, a symlink).

        Args:
            name: Page name (without ``.md``).
        """
        if not is_valid_page_name(name):
            return None
        try:
            st = os.lstat(self.root / f"{name}.md")
        except (FileNotFoundError, NotADirectoryError):
            return None
        return st if stat.S_ISREG(st.st_mode) else None

    def page_names(self) -> list[str]:
        """Return the sorted names of every page in the directory.

        Sub-directories, symlinks, non-``.md`` files and debris files are skipped.
        """
        return sorted(self.page_stats())

    def read(self, name: str) -> Page:
        """Load page *name* from disk.

        Args:
            name: Page name, with or without ``.md``.

        Raises:
            FileNotFoundError: If the page does not exist.
            ValueError: If the name is invalid.
        """
        path = self.page_path(name)
        raw = read_page_text(path)
        frontmatter, body = split_frontmatter(raw)
        return Page(name=path.stem, frontmatter=frontmatter, body=body, raw=raw)

    def write(
        self,
        name: str,
        body: str,
        title: str = "",
        summary: str = "",
        extra: dict[str, Any] | None = None,
        expected: str | None = None,
    ) -> Page:
        """Create or replace page *name* with generated frontmatter.

        On create, ``uuid`` and ``created`` are generated. On update, the
        stored ``uuid`` and ``created`` are always preserved (values for
        them in *body* or *extra* are ignored), ``title`` and ``summary``
        are kept unless overridden, and ``updated`` is refreshed. If *body*
        itself starts with a frontmatter block, its remaining values are
        merged in, except the :data:`CODE_SET_KEYS`, which only *extra*
        sets; every other stored key is kept.

        A write whose *extra* names its ``writer`` also settles the page's
        ``verified`` time, from the page as stored and under the memory's
        lock: an :data:`AGENT` has verified the page at the time of this
        write; any other writer, a maintenance job, keeps the stored
        page's :func:`evidence_time` (none for a page only jobs have
        written).  A ``verified`` in *extra* is stored as given instead.

        Args:
            name: Page name (``.md`` optional).
            body: Markdown body, optionally with its own frontmatter.
            title: Human-readable title; defaults to the name on create.
            summary: One-sentence summary for search listings.
            extra: Additional frontmatter keys to store (e.g. ``source``);
                an empty value removes the key from the page.
            expected: Write only if the page's bytes are still this text
                (the :attr:`Page.raw` the caller read; ``""`` for a page
                that must not exist, an empty file included), compared
                under the memory's lock: a maintenance job that read a
                page long before it writes never overwrites what another
                task stored meanwhile.  A page that is not UTF-8 never
                compares equal: the text read from it does not tell its
                bytes.  ``None`` writes whatever is stored.

        Returns:
            The page as written.

        Raises:
            ValueError: If the name is invalid, the body is empty or the
                tombstone directory is a symlink.
            TimeoutError: If another process holds the memory's lock past
                :data:`MUTATION_LOCK_TIMEOUT`; nothing is written.
            PageChangedError: If the page is not *expected*; nothing is written.
            OSError: If the memory is a guest's whose store is closed (a
                ``FileNotFoundError``) or cannot be held; nothing is
                written (:func:`_lock_in_store`).
        """
        path = self.page_path(name)
        tombstone = self._tombstone_dir() / path.stem
        incoming, body = split_frontmatter(body)
        if not body.strip():
            raise ValueError("Refusing to write an empty page.")
        frontmatter: dict[str, Any] = {}
        with self._mutation_lock():
            now = now_iso()  # the one time of this write
            try:
                stored: bytes | None = read_page_bytes(path)
            except FileNotFoundError:
                stored = None  # create semantics
            if expected is not None and stored != (expected.encode("utf-8") or None):
                raise PageChangedError(f"Page {path.name} changed since it was read.")
            existing = (stored or b"").decode("utf-8", errors="replace")
            if existing:
                frontmatter = split_frontmatter(existing)[0]
            # The stored identity outlives both incoming and extra values.
            identity: dict[str, Any] = {
                k: frontmatter[k] for k in ("uuid", "created") if k in frontmatter
            }
            # What the writing code sets.  The ``verified`` time is settled
            # here, from the page as stored (before *incoming* is merged: a
            # body's ``updated`` is no evidence) and under the lock: a time
            # read any earlier could undo a verification that another
            # writer has committed since.
            stamp = dict(extra or {})
            if stamp.get("writer") and "verified" not in stamp:
                stamp["verified"] = (
                    now if stamp["writer"] == AGENT else evidence_time(frontmatter)[1]
                )
            frontmatter.update(
                {
                    k: v
                    for k, v in incoming.items()
                    if v not in (None, "") and k not in CODE_SET_KEYS
                }
            )
            frontmatter.update(stamp)
            frontmatter.update(identity)
            if title:
                frontmatter["title"] = title
            if summary:
                frontmatter["summary"] = summary
            frontmatter.setdefault("title", path.stem.replace("-", " "))
            frontmatter.setdefault("uuid", str(uuid.uuid4()))
            frontmatter.setdefault("created", now)
            frontmatter["updated"] = now
            raw = render_page(frontmatter, body)
            # Atomic publish (stage + os.replace): the memory directory is
            # shared by parallel sub-agents and other daemon processes, whose
            # memory_read / memory_pull / index sync would otherwise observe
            # the empty or half-written file a plain truncate-then-write
            # exposes.  create_mode=0o666: pages are deliberately plain
            # documents — a new page gets Path.write_text's umask-derived bits
            # (helper default 0o600 is for secret-bearing files); an existing
            # page keeps its mode.  follow_symlink=False: a link put at the
            # path since it was validated is replaced, never written through.
            atomic_write_text(path, raw, create_mode=0o666, follow_symlink=False)
            # The page is back: a tombstone left by an earlier deletion would
            # otherwise delete it again on the next sync with another machine.
            # Cleared only AFTER the page is published: a write that fails or
            # is interrupted in between leaves the page beside a stale
            # tombstone, which the merge resolves in favour of the page --
            # never a deleted page with no tombstone, the one state a sync
            # cannot tell from "never existed" and undoes by bringing the
            # old page back from the other machine.
            tombstone.unlink(missing_ok=True)
        return Page(name=path.stem, frontmatter=frontmatter, body=body, raw=raw)

    def _mutation_lock(self) -> AbstractContextManager[bool]:
        """Hold the lock that serialises :meth:`write` and :meth:`delete` on this memory.

        An inter-process file lock, ``<root>.lock`` beside the memory
        directory (the convention of the Chromium profile lock; inside the
        directory it would show up in listings of the memory's files),
        since the memory is shared by every task thread of the daemon,
        other daemon processes and the sync script.  Without it a write
        and a delete of the same page could interleave into a deleted page
        with no tombstone (W publishes the page, D unlinks it and writes
        the tombstone, W unlinks the tombstone), and two writes of one page
        could lose an update between reading the old frontmatter and
        publishing the new page.  Entering raises ``TimeoutError`` when
        the lock is still held after :data:`MUTATION_LOCK_TIMEOUT`, and
        an ``OSError`` when the memory is a guest's whose store is
        closed or cannot be held (:func:`_lock_in_store`).
        """
        return _lock_in_store(self.store, Path(f"{self.root}.lock"))

    def _tombstone_dir(self) -> Path:
        """Return the tombstone directory, refusing one that is a symlink."""
        directory = self.root / TOMBSTONES_DIR
        if directory.is_symlink():
            raise ValueError(f"{directory} is a symlink; the tombstone directory must not be.")
        return directory

    def delete(
        self,
        name: str,
        expected: str | None = None,
        moved_to: Path | None = None,
    ) -> None:
        """Delete page *name*, leaving a tombstone that records when.

        The tombstone, ``.tombstones/<name>`` holding the deletion time as
        ``updated`` is written, lets a sync with another machine delete the
        page there too rather than bring it back (see the module docstring).

        Args:
            name: Page name (``.md`` optional).
            expected: Delete only if the page's bytes are still this text
                (see :meth:`write`); ``None`` deletes whatever is stored.
            moved_to: Move the page to this path instead of unlinking it.
                The move is what takes the page out of the memory, with
                the memory's lock held: the file there is the receipt of
                a deletion no other task can have made (a merge keeps its
                members' in its archive).

        Raises:
            FileNotFoundError: If the page does not exist, or the memory
                is a guest's whose store is closed (:func:`_lock_in_store`).
            ValueError: If the name is invalid, or the tombstone directory is
                a symlink -- a write through it would land outside the
                memory; the page is then kept.
            TimeoutError: If another process holds the memory's lock past
                :data:`MUTATION_LOCK_TIMEOUT`; the page is then kept.
            PageChangedError: If the page is not *expected*; it is then kept.
            OSError: If the memory is a guest's whose store cannot be
                held; the page is then kept (:func:`_lock_in_store`).
        """
        path = self.page_path(name)
        tombstone = self._tombstone_dir() / path.stem
        with self._mutation_lock():
            if not path.is_file():
                raise FileNotFoundError(f"Page {path.name} does not exist.")
            if expected is not None and read_page_bytes(path) != expected.encode("utf-8"):
                raise PageChangedError(f"Page {path.name} changed since it was read.")
            # Tombstone first, page second: a delete that fails or is
            # interrupted in between leaves the page beside a stale
            # tombstone, which the merge resolves in favour of the page
            # (see :meth:`write`) -- never a vanished page with no record
            # of the deletion.  A symlinked tombstone is replaced: written
            # through, the time would land outside the memory.
            atomic_write_text(
                tombstone, now_iso() + "\n", create_mode=0o666, follow_symlink=False
            )
            if moved_to is None:
                unlink_waiting_for_holders(path)
            else:
                replace_waiting_for_readers(path, moved_to)

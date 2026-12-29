# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Merging near-duplicate pages: which pages, and how a merge is committed and undone.

The part of the consolidation job that needs no language model (the job
itself, :mod:`kiss.agents.seas.memory_consolidate.memory_consolidate_sea`,
has a model write the merged page and checks it against the originals).

Pages whose embeddings are near-duplicates
(:meth:`~kiss.core.memoryfield.index.VectorIndex.near_duplicates`) form a
*family*: a connected group of such pairs.  A family is merged only when
its pages fit in one page as they are (:data:`FIT_BYTES`), so that a merge
drops repetition and never has to shorten anything; only when none of its
pages is itself a merged page, since rewriting a rewrite erodes it; only
when all of them are UTF-8, since no other page can be archived as it
is; and never again once a merge of its pages was undone.  A family the job
examined and did not merge is recorded (:func:`leave_alone`) and not
examined again until one of its pages changes, so a scheduled job works
its way through a memory instead of asking about the same pages each run.

A merge (:func:`commit`) first copies every member, byte for byte, into
``<memory>/.archive/<time>-<page>/``, a directory no page listing, index
or machine sync reads; then writes the merged page under the newest
member's name and records what it wrote; then deletes the other members,
which leaves tombstones.  Each of the two steps happens only while its
page is still the text the job read, so a page another task rewrote
during the merge is neither overwritten nor deleted.  :func:`restore`
writes the archived pages back through
:meth:`~kiss.core.memoryfield.pages.MemoryDir.write`: a file copied back
by hand keeps its old ``updated`` time, which the tombstone that already
travelled to another machine outlives at the next sync.  (A sync treats
a page and a deletion of the same moment, within the difference it
measures between the two clocks, as a conflict it names and leaves to a
person: so it does a restore made that soon after its merge.)

A merge can be undone from its first write on: it records the page it is
about to write before it writes it and each member before it deletes it,
and a restore waits for a merge of its memory that is being committed
(:func:`_merge_lock`).  An undo counts from its first page on: a restore
records that it is under way before it writes a page back, and a merge
looks for an undo of its pages under that lock, so a job that read a
family before the undo, or while it ran, does not merge it again.  Each
page a restore writes back names the merge (:data:`RESTORED_FROM`), in
the one atomic write that publishes it, and keeps that key through later
edits; the next restore of a restore that was stopped settles it: an
undo once a page that names the merge is found, no undo when none is.
"""

import hashlib
import json
import re
import shutil
import tempfile
from collections.abc import Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kiss.core.file_lock import exclusive_file_lock
from kiss.core.memoryfield.index import VectorIndex
from kiss.core.memoryfield.pages import (
    MAX_PAGE_BYTES,
    MUTATION_LOCK_TIMEOUT,
    MemoryDir,
    Page,
    PageChangedError,
    evidence_time,
    is_generated,
    now_iso,
    read_page_bytes,
    read_page_text,
    split_frontmatter,
)
from kiss.core.utils import atomic_write_text

# The ``writer`` of a merged page (see ``MemoryDir.write``).
CONSOLIDATION = "consolidation"
# The ``writer`` of a page :func:`restore` brought back that names no time of its
# evidence: no agent, whose page counts as verified when it was last updated.
RESTORE = "restore"
# The frontmatter key, of a page :func:`restore` wrote back, that names the merge
# it undid: the receipt of that write, which a write of the page by anyone else
# keeps (``MemoryDir.write`` keeps every stored key) and no other write makes.
RESTORED_FROM = "restored_from"

# Sub-directory of a memory that holds the pages merges replaced; the
# leading dot keeps it out of page names and domain-memory names.
ARCHIVE_DIR = ".archive"
RECORD_FILE = "merge.json"
# In the archive folder of a merge: the members it deleted, each moved there
# by the delete itself (see ``_removed``).
REMOVED_DIR = "removed"
# In the archive: the families examined and not merged, with the reason.
LEFT_ALONE_FILE = "left-alone.json"

# Most bytes the bodies of a family may hold together to be merged: one
# page, less room for its title and summary.
FIT_BYTES = MAX_PAGE_BYTES - 700


def _moment(value: object) -> datetime | None:
    """The time a frontmatter timestamp names (no zone: UTC), ``None`` for anything else."""
    try:
        moment = datetime.fromisoformat(str(value or ""))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _age_key(page: Page) -> tuple[datetime, str]:
    """Sort key that puts the page updated last at the end (no ``updated``: oldest)."""
    return _moment(page.frontmatter.get("updated")) or datetime.min.replace(tzinfo=UTC), page.name


@dataclass(frozen=True)
class Family:
    """Near-duplicate pages of one memory that a merge would turn into one page.

    Attributes:
        pages: The members as read from disk, oldest first by ``updated``.
        score: The highest similarity between two of them.
        skip: Why the job leaves the family as it is; empty for a family
            it may merge.
    """

    pages: tuple[Page, ...]
    score: float
    skip: str = ""

    @property
    def target(self) -> Page:
        """The newest member: the merged page takes its name."""
        return self.pages[-1]


def _family_key(pages: Iterable[Page]) -> str:
    """Identify a family by its pages and their text: once one changes it is another family."""
    texts = sorted(f"{page.name}\0{page.raw}" for page in pages)
    return hashlib.sha256("\0\0".join(texts).encode("utf-8")).hexdigest()


def _read_json(file: Path) -> Any:
    """Return what the JSON file *file* of an archive holds.

    Read as a page is (:func:`~kiss.core.memoryfield.pages.read_page_bytes`):
    a named pipe at its name, put there before or after a caller looked,
    is refused with an ``OSError``.  A plain ``open`` of it waits for a
    writer that never comes, with the lock of the job or of the merges held.
    """
    return json.loads(read_page_bytes(file).decode("utf-8"))


def _left_alone(memory: MemoryDir) -> dict[str, str]:
    """Return the families of *memory* recorded as examined and not merged: key to reason."""
    file = _archive_dir(memory) / LEFT_ALONE_FILE
    if not file.is_file():
        return {}
    recorded: dict[str, str] = _read_json(file)
    return recorded


def _undone(memory: MemoryDir) -> list[set[str]]:
    """Return the members of each merge of *memory* undone, or being undone (:func:`restore`)."""
    return [set(record["members"]) for record in merges(memory)
            if "restored" in record or "restoring" in record]


def _taken_apart(pages: Iterable[Page], undone: list[set[str]]) -> bool:
    """Whether one of the merges *undone* (:func:`_undone`) had merged two of *pages*."""
    names = {page.name for page in pages}
    return any(len(names & members) > 1 for members in undone)


def _skip_reason(pages: list[Page], undone: list[set[str]], left: dict[str, str]) -> str:
    """Why *pages* are not merged.

    Args:
        pages: The pages of a family.
        undone: The members of each merge that was restored (:func:`_undone`).
        left: The families examined and not merged (:func:`_left_alone`).
    """
    # ``/git_extract_knowledge`` writes one such page per file, directory and month of a
    # source and writes it again when the source changes.
    generated = [page.name for page in pages if is_generated(page.frontmatter)]
    if generated:
        return (
            f"holds a generated knowledge page ({', '.join(generated)}), "
            "which its generator maintains"
        )
    merged = [page.name for page in pages if page.frontmatter.get("writer") == CONSOLIDATION]
    if merged:
        return f"holds a page a merge wrote ({', '.join(merged)}), which is not merged again"
    # Read with a replacement character where its bytes are no text.
    damaged = [page.name for page in pages if "\ufffd" in page.raw]
    if damaged:
        return f"holds a page that is not UTF-8 ({', '.join(damaged)})"
    if _taken_apart(pages, undone):
        return "a merge of these pages was undone"
    size = sum(len(page.body.encode("utf-8")) for page in pages)
    if size > FIT_BYTES:
        return f"does not fit in one page ({size} bytes of {FIT_BYTES})"
    reason = left.get(_family_key(pages))
    return f"left alone before: {reason}" if reason else ""


def _read_existing(memory: MemoryDir, names: list[str]) -> list[Page]:
    """Read the pages *names* that still exist (one may be deleted after the index listed it)."""
    pages = []
    for name in names:
        try:
            pages.append(memory.read(name))
        except FileNotFoundError:
            continue
    return pages


def families(index: VectorIndex, threshold: float = 0.9) -> list[Family]:
    """Return the near-duplicate families of *index*'s memory, the most similar first.

    Syncs the index, then groups the pairs at or above *threshold* into
    connected groups: a page belongs to the family of every page it
    nearly duplicates.  A family is marked as one to leave alone
    (:attr:`Family.skip`) when it holds a page a merge wrote or a page
    that is not UTF-8, when a merge of two of its pages was undone
    (:func:`restore`), when its pages do
    not fit in one page, or when it was examined before as it is now and
    not merged (:func:`leave_alone`).

    Args:
        index: The index of the memory.
        threshold: Cosine similarity at or above which two pages are
            near-duplicates (the default of ``memory_refresh``).
    """
    index.sync()
    pairs = index.near_duplicates(threshold)
    undone = _undone(index.memory)
    left = _left_alone(index.memory)
    neighbours: dict[str, set[str]] = {}
    for a, b, _ in pairs:
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)
    found: list[Family] = []
    seen: set[str] = set()
    # Pairs come best first, so the first pair of a group carries its best score.
    for start, _, score in pairs:
        if start in seen:
            continue
        seen.add(start)
        group, stack = [], [start]
        while stack:
            name = stack.pop()
            group.append(name)
            reached = neighbours[name] - seen
            seen |= reached
            stack.extend(sorted(reached))
        pages = sorted(_read_existing(index.memory, group), key=_age_key)
        if len(pages) > 1:
            found.append(Family(tuple(pages), score, _skip_reason(pages, undone, left)))
    return found


def leave_alone(memory: MemoryDir, family: Family, reason: str) -> None:
    """Record that *family* was examined and not merged, so the job does not examine it again.

    The record holds while the family's pages stay as they are: with a
    page changed, added or gone it is another family.

    Args:
        memory: The memory that holds the family.
        family: The family, as :func:`families` read it.
        reason: Why it was not merged, in a few words.
    """
    recorded = _left_alone(memory) | {_family_key(family.pages): reason}
    file = _archive_dir(memory) / LEFT_ALONE_FILE
    file.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(file, json.dumps(recorded, indent=2), create_mode=0o666)


def merged_provenance(family: Family, task_id: str = "") -> dict[str, str]:
    """Return the provenance of the page that replaces *family*.

    Nobody verifies anything in a merge, so the page is as verified as its
    least verified member: ``verified`` is the oldest evidence time
    (:func:`~kiss.core.memoryfield.pages.evidence_time`) of the members,
    and empty when one of them has none.  ``sources`` are those of all
    members, ``review_after`` is the earliest of theirs.

    Args:
        family: The pages being merged.
        task_id: The task that runs the merge, stored as ``task``.
    """
    times = [evidence_time(page.frontmatter)[1] for page in family.pages]
    dated = [(moment, time) for time in times if (moment := _moment(time)) is not None]
    verified = min(dated)[1] if len(dated) == len(times) else ""
    sources: list[str] = []
    for page in family.pages:
        for source in str(page.frontmatter.get("sources") or "").split(","):
            if source.strip() and source.strip() not in sources:
                sources.append(source.strip())
    reviews = sorted(str(p.frontmatter["review_after"]) for p in family.pages
                     if p.frontmatter.get("review_after"))
    return {
        "task": task_id,
        "writer": CONSOLIDATION,
        "verified": verified,
        "sources": ", ".join(sources),
        "review_after": reviews[0] if reviews else "",
    }


@dataclass(frozen=True)
class Merge:
    """A committed merge.

    Attributes:
        id: Name of its folder in the memory's archive; :func:`restore` takes it.
        page: The merged page as written.
        deleted: The members that were deleted.
        kept: The members left in place because another task rewrote or
            deleted them while the merge was being made.
    """

    id: str
    page: Page
    deleted: list[str]
    kept: list[str]


def _archive_dir(memory: MemoryDir) -> Path:
    """Return the archive directory of *memory*, refusing one that is a symlink."""
    directory = memory.root / ARCHIVE_DIR
    if directory.is_symlink():
        raise ValueError(f"{directory} is a symlink; the archive directory must not be.")
    return directory


def _merge_lock(memory: MemoryDir) -> AbstractContextManager[bool]:
    """Hold the lock under which the merges of *memory* are committed and restored, one at a time.

    An inter-process file lock beside the memory directory, like the lock
    of its writes (which a merge takes inside this one, for each page it
    writes or deletes), held for the whole of :func:`commit` and of
    :func:`restore`.  A restore that ran while its merge was still
    deleting the older members found them in place and left them out; the
    merge then deleted them, and its last record replaced the restore's.
    Entering raises ``TimeoutError`` when the lock is still held after
    :data:`~kiss.core.memoryfield.pages.MUTATION_LOCK_TIMEOUT`.
    """
    return exclusive_file_lock(Path(f"{memory.root}.merge.lock"), timeout=MUTATION_LOCK_TIMEOUT)


def _save(folder: Path, record: dict[str, Any]) -> None:
    """Write *record* as the record of the merge archived in *folder*."""
    atomic_write_text(folder / RECORD_FILE, json.dumps(record, indent=2), create_mode=0o666)


def _undated(raw: str) -> str:
    """Return a SHA-256 of page text *raw* that is the same at any ``updated`` time.

    It is of the text before and after the line of that time, as every
    write renders it, byte for byte.  The page is not parsed: with a
    comment added to its frontmatter, or a blank line to its end, it is
    another page.
    """
    around = re.split(r"(?m)^updated: '\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ'$", raw, maxsplit=1)
    return hashlib.sha256(json.dumps(around).encode()).hexdigest()


def _draft(family: Family, body: str, title: str, summary: str, extra: dict[str, str]) -> Page:
    """Return the page that is to replace *family*, as a write renders it, in no memory.

    Written over a copy of the newest member in a directory of its own.
    :func:`commit` records it before it writes the page for real, and
    that write, of this page, makes it again, but for the ``updated`` time.
    """
    with tempfile.TemporaryDirectory(prefix="kiss-merge-") as scratch:
        memory = MemoryDir(Path(scratch) / "memory")
        copy = memory.page_path(family.target.name)
        atomic_write_text(copy, family.target.raw, create_mode=0o666)
        return memory.write(family.target.name, body, title=title, summary=summary, extra=extra)


def commit(
    memory: MemoryDir, family: Family, body: str, title: str, summary: str, task_id: str = ""
) -> Merge:
    """Replace the pages of *family* by one page, keeping the originals in the archive.

    Args:
        memory: The memory that holds the family.
        family: The pages to replace, as :func:`families` read them.
        body: Markdown body of the merged page.
        title: Its title.
        summary: Its one-sentence summary.
        task_id: The task that runs the merge.

    Returns:
        The merge, with the archive folder that undoes it.

    Raises:
        PageChangedError: If the newest member is no longer the text
            that was read, or a merge of two of the pages was undone
            since; no page is written or deleted.
        ValueError: If *body* is empty or the archive directory is a symlink.
        TimeoutError: If the memory's lock, or the lock of its merges,
            stays held; as above.
    """
    with _merge_lock(memory):
        # Looked for again, under the lock a restore holds: an undo since the
        # family was read can have left each of its pages the text that was read.
        if _taken_apart(family.pages, _undone(memory)):
            raise PageChangedError("a merge of these pages was undone since they were read")
        extra = merged_provenance(family, task_id)
        draft = _draft(family, body, title, summary, extra)
        time = datetime.now(UTC)
        folder = _archive_dir(memory) / f"{time:%Y%m%dT%H%M%SZ}-{family.target.name}"
        folder.mkdir(parents=True)
        (folder / REMOVED_DIR).mkdir()
        names = [page.name for page in family.pages]
        for page in family.pages:
            atomic_write_text(folder / f"{page.name}.md", page.raw, create_mode=0o666)
        record: dict[str, Any] = {
            "target": family.target.name,
            "members": names,
            "time": f"{time:%Y-%m-%dT%H:%M:%SZ}",
            "task": task_id,
            # Recorded before the page is written: a Stop that lands between
            # the write and the record of it leaves a merge restore can undo.
            "draft": _undated(draft.raw),
        }
        _save(folder, record)
        try:
            # The draft with its frontmatter: a page that had no ``uuid`` or
            # ``created`` takes the draft's, not others this write would make.
            merged = memory.write(
                family.target.name, draft.raw, extra=extra, expected=family.target.raw
            )
        except (PageChangedError, ValueError, TimeoutError):
            # The failures of a write that has written nothing: no merge, no
            # record of one.  After any other (a Stop landing in the write) the
            # archive stays, since the page may have been replaced.
            shutil.rmtree(folder)
            raise
        # What restore may replace: the page as long as it is this text.
        record["written"] = hashlib.sha256(merged.raw.encode("utf-8")).hexdigest()
        _save(folder, record)
        deleted: list[str] = []
        kept: list[str] = []
        for page in family.pages[:-1]:
            # The delete moves the member into the archive, under the lock no
            # other task deletes it in: the moved page is the receipt of this
            # merge's deletion, and no Stop parts the two.  A member another
            # task deleted (or changed), before or after a Stop, is not this
            # merge's to restore.
            receipt = folder / REMOVED_DIR / f"{page.name}.md"
            try:
                memory.delete(page.name, expected=page.raw, moved_to=receipt)
            except (FileNotFoundError, PageChangedError):
                kept.append(page.name)
            else:
                deleted.append(page.name)
        return Merge(folder.name, merged, deleted, kept)


def _removed(folder: Path, record: dict[str, Any]) -> list[str]:
    """Return the members the merge of *record* deleted, oldest first.

    Those it moved into ``removed/`` of its archive *folder*.  A merge of an
    earlier version has no such folder: its record lists them (the last may
    be one it was about to delete), or lists none when it was interrupted,
    which stands for every member.
    """
    receipts = folder / REMOVED_DIR
    if receipts.is_dir():
        return [name for name in record["members"][:-1] if (receipts / f"{name}.md").is_file()]
    return list(record.get("deleted", record["members"][:-1]))


def merges(memory: MemoryDir) -> list[dict[str, Any]]:
    """Return the records of the merges in *memory*'s archive, newest first.

    Each record holds ``id`` (the folder :func:`restore` takes),
    ``target``, ``members``, ``time``, ``task``, ``draft`` (a SHA-256 of
    the merged page as the merge set out to write it, the same at any
    ``updated`` time), ``written`` (the SHA-256 of the merged page as
    written; absent when the merge was interrupted before it had recorded
    its write),
    ``deleted`` (the members the merge deleted, read from its archive; in
    the record of an earlier version the last of them may be one an
    interrupted merge was about to delete, and the key is absent when that
    version was interrupted before it had recorded any) and,
    once undone, ``restored`` (the time its restore set out to write the
    first page back); while a restore is under way, or after one that was
    stopped, ``restoring`` instead, that time.
    A merge that is being committed is listed
    from its first record on; one withdrawn since the archive was listed
    (its write failed, so nothing was merged) is left out.

    Raises:
        OSError: A record cannot be read: (``EINVAL``) it is a pipe, a
            device or a socket.
    """
    records = []
    for file in sorted(_archive_dir(memory).glob(f"*/{RECORD_FILE}"), reverse=True):
        try:
            record = _read_json(file)
        except FileNotFoundError:
            continue
        if (file.parent / REMOVED_DIR).is_dir():
            record["deleted"] = _removed(file.parent, record)
        records.append({"id": file.parent.name} | record)
    return records


def _wrote(record: dict[str, Any], stored: str) -> bool:
    """Whether page text *stored* is the merged page as the merge of *record* wrote it.

    To the byte, by the digest the merge recorded after its write.  A
    merge stopped before that goes by the page it had set out to write,
    whatever the time of its writing.
    """
    written: str | None = record.get("written")
    if written is None:
        return _undated(stored) == record.get("draft")
    return hashlib.sha256(stored.encode("utf-8")).hexdigest() == written


def restore(memory: MemoryDir, merge_id: str) -> tuple[list[str], dict[str, str]]:
    """Bring back the pages the merge *merge_id* replaced.

    Each archived page is written back with its own frontmatter and a
    fresh ``updated`` time, so it outlives the tombstone of its deletion
    on every machine; its ``verified`` time is the evidence time it had,
    so a page from before provenance does not pass as verified now.
    Only the pages the merge deleted and the page it replaced come back,
    and nothing written since the merge is touched: a deleted page comes
    back only where no page of its name exists, and the merged page gives
    way to the page it replaced only while it is, byte for byte, what the
    merge wrote (a line added to it by hand is in no archive, and deleted
    since, it stays deleted).  After a
    merge that was stopped before it had recorded what it wrote, that is
    the page the merge had set out to write, whatever its ``updated`` time.
    A page that named no time of its evidence (one written by hand,
    without frontmatter) comes back as the page of a job, :data:`RESTORE`:
    its fresh ``updated`` time is not when an agent verified it.
    A merge of the memory that is being committed is waited for.

    Before the first page is written back the restore records that it is
    under way (``restoring``, see :func:`merges`), so a restore that is
    stopped leaves a merge that counts as undone (:func:`families` does not
    merge its pages again) and that another restore finishes.  Each page
    written back names the merge (:data:`RESTORED_FROM`).  Once done, the
    restore records the undo (``restored``) when it wrote a page back, or a
    page of the stopped restore before it is found (one that names the
    merge, edited since or not), and no undo otherwise.

    Args:
        memory: The memory the merge was made in.
        merge_id: The ``id`` of a record of :func:`merges`.

    Returns:
        The names restored, and for every other member why it was left out.

    Raises:
        ValueError: If the archive holds no such merge.
        TimeoutError: If the lock of the memory's merges stays held;
            nothing is restored.
    """
    with _merge_lock(memory):
        folder = _archive_dir(memory) / merge_id
        if Path(merge_id).name != merge_id or not (folder / RECORD_FILE).is_file():
            raise ValueError(f"no merge {merge_id!r} in {_archive_dir(memory)}")
        record = _read_json(folder / RECORD_FILE)
        # Whether a page a stopped restore wrote back is there (RESTORED_FROM).
        published = False
        skipped: dict[str, str] = {}
        # The pages to write back: name, archived text, ``extra``, text in its place.
        writes: list[tuple[str, str, dict[str, Any], str]] = []
        # Members come oldest first, the target last.
        for name in [*_removed(folder, record), record["target"]]:
            archived = read_page_text(folder / f"{name}.md")
            current = _read_existing(memory, [name])
            stored = current[0].raw if current else ""
            target = name == record["target"]
            if target and not stored:
                skipped[name] = "the page was deleted since the merge"
                continue
            if stored and not (target and _wrote(record, stored)):
                skipped[name] = "a page of this name exists that the merge did not write"
                published = published or current[0].frontmatter.get(RESTORED_FROM) == merge_id
                continue
            frontmatter = split_frontmatter(archived)[0]
            # Every key the page had, and none of the merged page's: an empty
            # value removes a key, and ``updated`` is the time of the write.
            extra: dict[str, Any] = dict.fromkeys(current[0].frontmatter if current else (), "")
            extra |= {key: value for key, value in frontmatter.items() if key != "updated"}
            dated, extra["verified"] = evidence_time(frontmatter)
            if dated and not extra["verified"]:
                extra["writer"] = RESTORE  # an agent's page would count as verified now
            extra[RESTORED_FROM] = merge_id
            writes.append((name, archived, extra, stored))
        # Recorded before a page comes back: a Stop that lands in or after a
        # write leaves a merge that counts as undone.
        if writes and "restored" not in record:
            record["restoring"] = record.get("restoring", now_iso())
            _save(folder, record)
        restored: list[str] = []
        for name, archived, extra, stored in writes:
            try:
                # The archived page as it is: its frontmatter is taken off once,
                # by the write, and a body that starts like one stays whole.
                memory.write(name, archived, extra=extra, expected=stored)
            except (PageChangedError, ValueError, TimeoutError) as error:
                skipped[name] = str(error)
            else:
                restored.append(name)
        if "restoring" in record:
            # An undo once a page came back, by this restore or a stopped one;
            # none when each write failed as one that writes nothing and no page
            # of a stopped restore is found.
            started = record.pop("restoring")
            if restored or published:
                record["restored"] = started
            _save(folder, record)
    return restored, skipped

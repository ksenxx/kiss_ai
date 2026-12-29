# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of merging near-duplicate pages: families, commit, archive and restore."""

import errno
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import FrameType

import pytest

from kiss.agents.seas.memory_consolidate.memory_consolidate_sea import list_merges
from kiss.core.memoryfield import consolidate
from kiss.core.memoryfield.index import VectorIndex, hashed_embedding
from kiss.core.memoryfield.pages import (
    MemoryDir,
    PageChangedError,
    evidence_time,
    read_page_bytes,
)
from kiss.core.memoryfield.tools import MemoryTools
from kiss.core.utils import replace_waiting_for_readers
from kiss.tests.core.memoryfield.support import assert_not_waited_on, profiled, set_stamp

PG = (
    "The staging Postgres listens on port 6433 and the replica on 6434. "
    "Backups run nightly at 02:00 UTC to the bucket pg-backups. "
)


def make_tools(root: Path, writer: str = "agent") -> MemoryTools:
    return MemoryTools(root, embed=hashed_embedding, task_id="task-1", writer=writer)


def pg_family(tools: MemoryTools) -> None:
    """Three near-duplicate pages about one database, written by an agent."""
    tools.memory_write("pg-a", PG + "Owner is the platform team.", title="Staging Postgres",
                       sources="runbook.md", review_after="2027-03-01")
    tools.memory_write("pg-b", PG + "Owner is the platform team since March.",
                       title="Staging Postgres", sources="runbook.md, wiki/pg")
    tools.memory_write("pg-c", PG + "The owner is the platform team; pager is #pg.",
                       title="Staging Postgres", summary="ports", review_after="2027-01-15")


class _DeletesAfterListing:
    """Profile hook: deletes page *name* as the index hands out its near-duplicate pairs.

    A page another task deletes between the listing of the pairs and the
    reading of the pages, made at that exact place.
    """

    def __init__(self, memory: MemoryDir, name: str) -> None:
        self.memory = memory
        self.name = name

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if event == "return" and frame.f_code is VectorIndex.near_duplicates.__code__:
            self.memory.delete(self.name)


class _StopsAtDelete:
    """Profile hook: a Stop (``KeyboardInterrupt``) that lands as a merge removes a member.

    The delete has found the member to be the page it expects, and the page is still there.
    """

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if (event == "call" and frame.f_code is replace_waiting_for_readers.__code__
                and frame.f_locals["target"].parent.name == consolidate.REMOVED_DIR):
            raise KeyboardInterrupt


class _DeletesFirst:
    """Profile hook of a merge: another task deletes a member as the merge starts to delete
    it, and a Stop lands before the merge has run another line."""

    def __init__(self, memory: MemoryDir) -> None:
        self.memory = memory

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is MemoryDir.delete.__code__:
            self.memory.delete(frame.f_locals["name"])
            raise KeyboardInterrupt


class _StopsAfterWrite:
    """Profile hook: a Stop that lands as the write of page *name* of *memory* returns.

    The page is published, and its writer (a merge, a restore) has not run a line since.
    With *event* ``"call"``: as the write starts, which publishes nothing.
    """

    def __init__(self, memory: MemoryDir, name: str, event: str = "return") -> None:
        self.memory = memory
        self.name = name
        self.event = event

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if (event == self.event and frame.f_code is MemoryDir.write.__code__
                and frame.f_locals["self"] is self.memory
                and frame.f_locals["name"] == self.name):
            raise KeyboardInterrupt


class _RestoresDuringMerge:
    """Profile hook of a merge: another thread restores it as it starts to delete the older members.

    The merge goes on once the restore has returned, or sleeps: between
    two tries for a lock that the merge holds.
    """

    def __init__(self, memory: MemoryDir) -> None:
        self.memory = memory
        self.settled = threading.Event()
        self.thread = threading.Thread(target=self._restore)
        self.result: tuple[list[str], dict[str, str]] = ([], {})

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if (event == "call" and frame.f_code is MemoryDir.delete.__code__
                and self.thread.ident is None):
            self.thread.start()
            assert self.settled.wait(60)

    def _restore(self) -> None:
        sys.setprofile(self._sleeps)
        try:
            (record,) = consolidate.merges(self.memory)
            self.result = consolidate.restore(self.memory, record["id"])
        finally:
            sys.setprofile(None)
            self.settled.set()

    def _sleeps(self, frame: FrameType, event: str, arg: object) -> None:
        if event == "c_call" and arg is time.sleep:
            self.settled.set()


class _ListsDuringMerge:
    """Profile hook of a merge: another thread lists the merges as the merged page is written.

    The listing has found the record the merge wrote first, and reads it once ``withdrawn``
    is set.
    """

    def __init__(self, memory: MemoryDir) -> None:
        self.memory = memory
        self.found = threading.Event()
        self.withdrawn = threading.Event()
        self.thread = threading.Thread(target=self._list)
        self.listed: list[dict[str, object]] | None = None

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if (
            event == "call"
            and frame.f_code is MemoryDir.write.__code__
            and frame.f_locals["self"] is self.memory
        ):
            self.thread.start()
            assert self.found.wait(60)

    def _list(self) -> None:
        sys.setprofile(self._reads)
        try:
            self.listed = consolidate.merges(self.memory)
        finally:
            sys.setprofile(None)

    def _reads(self, frame: FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is read_page_bytes.__code__:
            self.found.set()
            assert self.withdrawn.wait(60)


UNTOUCHED = "a page of this name exists that the merge did not write"


def test_families_are_connected_groups_and_say_why_one_is_left_alone(tmp_path: Path) -> None:
    tools = make_tools(tmp_path / "memory")
    memory, index = tools.memory, tools.index
    pg_family(tools)
    tools.memory_write("wok", "Season carbon steel woks with flaxseed oil at 250C.")
    # Too large to merge without shortening: two pages of about 4.5 KB each.
    for name in ("big-a", "big-b"):
        tools.memory_write(name, "Deploy checklist of the billing service. " * 110 + name)
    set_stamp(memory, "pg-b", "updated", "2026-01-01T00:00:00Z")
    set_stamp(memory, "pg-a", "updated", "2026-02-01T00:00:00Z")

    # pg-b and pg-c are each close to pg-a only: one family through it, the best pair first.
    assert [(a, b) for a, b, _ in index.near_duplicates(0.9)] == [
        ("big-a", "big-b"), ("pg-a", "pg-b"), ("pg-a", "pg-c")]
    big, pg = consolidate.families(index)
    assert [page.name for page in pg.pages] == ["pg-b", "pg-a", "pg-c"]  # oldest first
    assert pg.target.name == "pg-c" and pg.skip == "" and 0.9 < pg.score < big.score
    assert [page.name for page in big.pages] == ["big-a", "big-b"]
    assert big.skip.startswith("does not fit in one page (")
    assert consolidate.families(index, threshold=0.9999) == []

    # A family examined and not merged is not examined again until one of its pages changes.
    consolidate.leave_alone(memory, big, "separate records")
    consolidate.leave_alone(memory, pg, "2 of 9 facts not kept")
    assert consolidate.families(index)[1].skip == "left alone before: 2 of 9 facts not kept"
    assert consolidate.families(index)[0].skip.startswith("does not fit")
    tools.memory_write("pg-b", PG + "Owner is the platform team since March.")  # a new stamp
    assert consolidate.families(index)[1].skip == ""

    # A page that is not UTF-8 is not merged: what is read from it cannot be archived as it is.
    path = memory.page_path("pg-c")
    path.write_bytes(path.read_bytes() + b"Pager \xff.\n")
    assert consolidate.families(index)[1].skip == "holds a page that is not UTF-8 (pg-c)"
    tools.memory_write("pg-c", PG + "The owner is the platform team; pager is #pg.")
    assert consolidate.families(index)[1].skip == ""

    # A page a merge wrote is not merged again.
    make_tools(tmp_path / "memory", writer="consolidation").memory_write(
        "pg-a", PG + "Owner is the platform team.")
    assert consolidate.families(index)[1].skip == (
        "holds a page a merge wrote (pg-a), which is not merged again")

    # Nor is a page that /git_extract_knowledge generated: it is written again from its source.
    memory.write("pg-b", PG + "Owner is the platform team since March.",
                 extra={"writer": "knowledge"})
    assert consolidate.families(index)[1].skip == (
        "holds a generated knowledge page (pg-b), which its generator maintains")

    # A member deleted while the families are read: the pair that is left is no family.
    tools.memory_delete("pg-b")
    tools.memory_delete("big-b")
    tools.memory_write("pg-a", PG + "Owner is the platform team.")
    hook = _DeletesAfterListing(memory, "pg-a")
    with profiled(hook):
        assert consolidate.families(index) == []


def test_commit_keeps_the_originals_and_restore_brings_them_back(tmp_path: Path) -> None:
    tools = make_tools(tmp_path / "memory")
    memory, index = tools.memory, tools.index
    pg_family(tools)
    # pg-a is from before provenance (no writer, no verified): its evidence is its last update.
    path = memory.page_path("pg-a")
    lines = [line for line in path.read_text(encoding="utf-8").splitlines()
             if not line.startswith(("task:", "writer:", "verified:", "updated:"))]
    lines.insert(1, "updated: '2026-03-01T00:00:00Z'")
    # newline: a page is stored with "\n" on every OS, and read back byte for byte.
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (family,) = consolidate.families(index)
    originals = {page.name: page for page in family.pages}
    assert [page.name for page in family.pages] == ["pg-a", "pg-b", "pg-c"]

    merge = consolidate.commit(memory, family, PG + "Owner: platform team; pager #pg.",
                               "Staging Postgres (merged)", "ports, backups, owner", "task-9")

    assert memory.page_names() == ["pg-c"] and merge.deleted == ["pg-a", "pg-b"]
    assert merge.kept == [] and merge.id.endswith("-pg-c")
    merged = memory.read("pg-c").frontmatter
    assert merged == merge.page.frontmatter
    assert (merged["writer"], merged["task"]) == ("consolidation", "task-9")
    assert (merged["title"], merged["summary"]) == ("Staging Postgres (merged)",
                                                    "ports, backups, owner")
    # As verified as the least verified member; every source; the earliest review date.
    assert merged["verified"] == "2026-03-01T00:00:00Z"
    assert merged["sources"] == "runbook.md, wiki/pg" and merged["review_after"] == "2027-01-15"
    assert (merged["uuid"], merged["created"]) == (
        originals["pg-c"].frontmatter["uuid"], originals["pg-c"].frontmatter["created"])
    archive = tmp_path / "memory" / ".archive" / merge.id
    assert {f.name: f.read_text() for f in archive.glob("*.md")} == {
        f"{name}.md": page.raw for name, page in originals.items()}
    assert sorted(p.name for p in (tmp_path / "memory" / ".tombstones").iterdir()) == [
        "pg-a", "pg-b"]
    (record,) = consolidate.merges(memory)
    assert record["id"] == merge.id and record["members"] == ["pg-a", "pg-b", "pg-c"]
    assert (record["target"], record["task"]) == ("pg-c", "task-9") and "restored" not in record
    assert record["deleted"] == ["pg-a", "pg-b"]
    assert record["written"] == hashlib.sha256(
        memory.page_path("pg-c").read_bytes()).hexdigest()
    assert consolidate.families(index) == []  # also: the archive holds no pages

    restored, skipped = consolidate.restore(memory, merge.id)

    assert (restored, skipped) == (["pg-a", "pg-b", "pg-c"], {})
    assert not list((tmp_path / "memory" / ".tombstones").iterdir())
    for name, original in originals.items():
        page = memory.read(name)
        assert page.body == original.body
        changed = {k for k in page.frontmatter.keys() | original.frontmatter.keys()
                   if page.frontmatter.get(k) != original.frontmatter.get(k)}
        assert changed <= {"updated", "verified", consolidate.RESTORED_FROM}, (name, changed)
        assert page.frontmatter[consolidate.RESTORED_FROM] == merge.id
        assert page.frontmatter["updated"] >= record["time"]
    # A fresh ``updated`` does not make the page from before provenance look verified now.
    assert memory.read("pg-a").frontmatter["verified"] == "2026-03-01T00:00:00Z"
    assert memory.read("pg-b").frontmatter["verified"] == originals["pg-b"].frontmatter["verified"]
    assert "restored" in consolidate.merges(memory)[0]
    # The job does not merge again what the user took apart.
    (again,) = consolidate.families(index)
    assert again.skip == "a merge of these pages was undone"
    # A second restore finds every page in place and touches none.
    assert consolidate.restore(memory, merge.id) == (
        [], dict.fromkeys(["pg-a", "pg-b", "pg-c"], UNTOUCHED))
    for bad in ("no-such-merge", "../" + merge.id, ""):
        with pytest.raises(ValueError, match="no merge"):
            consolidate.restore(memory, bad)


def test_a_merge_never_destroys_what_another_task_wrote_meanwhile(tmp_path: Path) -> None:
    tools = make_tools(tmp_path / "memory")
    memory, index = tools.memory, tools.index
    pg_family(tools)
    tools.memory_write("pg-d", PG + "Owner is the platform team since April.",
                       title="Staging Postgres")
    (family,) = consolidate.families(index)
    assert family.target.name == "pg-d" and len(family.pages) == 4

    # The newest member was rewritten while the merged page was being made: nothing happens.
    tools.memory_write("pg-d", PG + "Owner is the platform team since May.")
    with pytest.raises(PageChangedError):
        consolidate.commit(memory, family, "merged", "t", "s")
    assert memory.page_names() == ["pg-a", "pg-b", "pg-c", "pg-d"]
    assert consolidate.merges(memory) == []
    assert not list((tmp_path / "memory" / ".archive").iterdir())

    # Other members rewritten or deleted meanwhile are left as they are.
    (family,) = consolidate.families(index)
    tools.memory_write("pg-a", PG + "Owner is the platform team. Pager rota: weekly.")
    tools.memory_delete("pg-b")
    merge = consolidate.commit(memory, family, "merged", "", "")
    assert (merge.deleted, merge.kept) == (["pg-c"], ["pg-a", "pg-b"])
    assert memory.page_names() == ["pg-a", "pg-d"]
    assert "Pager rota: weekly." in memory.read("pg-a").body
    # A merge that names no title keeps the page's; without a task id it stores none.
    assert merge.page.title == "Staging Postgres" and "task" not in memory.read("pg-d").frontmatter

    # Restore brings back what the merge deleted and gives way to what was written since:
    # a line added to the merged page by hand, which leaves its frontmatter as the merge
    # wrote it, is in no archive.
    with memory.page_path("pg-d").open("a", encoding="utf-8", newline="\n") as file:
        file.write("Added by hand: the pager rota is weekly.\n")
    assert memory.read("pg-d").frontmatter["writer"] == "consolidation"
    assert consolidate.restore(memory, merge.id) == (["pg-c"], {"pg-d": UNTOUCHED})
    assert memory.page_names() == ["pg-a", "pg-c", "pg-d"]  # pg-b: deleted by the other task
    assert memory.read("pg-d").body == "merged\nAdded by hand: the pager rota is weekly.\n"


@pytest.mark.parametrize("stopped_first", [False, True])
def test_a_member_another_task_deletes_as_the_merge_does_is_not_restored(
    tmp_path: Path, stopped_first: bool
) -> None:
    """Round 2 (C2-R2): the merge recorded a member as deleted before its delete held the
    memory's lock, so a member another task deleted in between, with the merge stopped
    there, came back at the undo and its tombstone went.  Round 3 (C2-RR2): so did a member
    the merge had recorded and was stopped before removing (*stopped_first*), which another
    task deleted afterwards.  The delete now moves the member into the merge's archive
    under that lock, and only a member moved there is the merge's to restore."""
    tools = make_tools(tmp_path / "memory")
    memory = tools.memory
    pg_family(tools)
    (family,) = consolidate.families(tools.index)
    hook = _StopsAtDelete() if stopped_first else _DeletesFirst(memory)
    with profiled(hook), pytest.raises(KeyboardInterrupt):
        consolidate.commit(memory, family, "merged", "", "")
    if stopped_first:
        memory.delete("pg-a")  # by another task, after the Stop
    (record,) = consolidate.merges(memory)
    assert record["deleted"] == []
    assert consolidate.restore(memory, record["id"]) == (["pg-c"], {})
    assert memory.page_names() == ["pg-b", "pg-c"]  # pg-a: deleted by the other task
    assert (tmp_path / "memory" / ".tombstones" / "pg-a").is_file()


@pytest.mark.parametrize("recorded", [True, False])
def test_a_merge_stopped_halfway_can_still_be_undone(tmp_path: Path, recorded: bool) -> None:
    """Stopped as it removes a member it has recorded, or as the write of the merged page
    returns, before the merge has recorded what it wrote (*recorded* false)."""
    tools = make_tools(tmp_path / "memory")
    memory = tools.memory
    pg_family(tools)
    (family,) = consolidate.families(tools.index)
    memory.delete("pg-a")  # by another task, since the family was read
    hook = _StopsAtDelete() if recorded else _StopsAfterWrite(memory, "pg-c")
    with profiled(hook), pytest.raises(KeyboardInterrupt):
        consolidate.commit(memory, family, "merged", "", "")
    # The merged page is written, the merge has deleted no member, and the archive is
    # complete.  The member the merge was about to delete is not listed as deleted.
    assert memory.page_names() == ["pg-b", "pg-c"]
    merged = memory.read("pg-c")
    assert merged.body == "merged\n"
    (record,) = consolidate.merges(memory)
    assert record["deleted"] == []
    assert ("written" in record) is recorded
    left = dict.fromkeys(record["deleted"], UNTOUCHED)
    # Edited by hand since, the page stays: a line added to its body, a comment added to its
    # frontmatter or to the line of its time, a blank line added at its end is in no archive.
    path = memory.page_path("pg-c")
    stamp = f"updated: '{merged.frontmatter['updated']}'"
    for edited in (
        merged.raw + "Added by hand.\n",
        merged.raw.replace("---\n", "---\n# Added by hand.\n", 1),
        merged.raw.replace(stamp, stamp + "  # Added by hand.", 1),
        merged.raw + "\n",
    ):
        path.write_text(edited, encoding="utf-8", newline="\n")
        assert consolidate.restore(memory, record["id"]) == ([], left | {"pg-c": UNTOUCHED})
        assert memory.read("pg-c").raw == edited
    assert "restored" not in consolidate.merges(memory)[0]  # nothing came back: no undo
    path.write_text(merged.raw, encoding="utf-8", newline="\n")
    if not recorded:
        # All the stopped merge could not tell of its page: the time of the write.
        set_stamp(memory, "pg-c", "updated", "2026-01-01T00:00:00Z")
    assert consolidate.restore(memory, record["id"]) == (["pg-c"], left)
    assert memory.read("pg-c").body == family.target.body
    assert memory.page_names() == ["pg-b", "pg-c"]  # pg-a: deleted by the other task
    # The record of a merge that an earlier version left interrupted names no member as
    # deleted: every member that is gone comes back.
    file = tmp_path / "memory" / ".archive" / record["id"] / "merge.json"
    file.write_text(json.dumps({k: v for k, v in record.items() if k not in ("id", "deleted")}))
    (file.parent / consolidate.REMOVED_DIR).rmdir()  # that version's archive has none
    assert consolidate.restore(memory, record["id"]) == (
        ["pg-a"],
        dict.fromkeys(["pg-b", "pg-c"], UNTOUCHED),
    )


def test_restore_leaves_the_merged_page_deleted_once_another_task_deleted_it(
    tmp_path: Path,
) -> None:
    tools = make_tools(tmp_path / "memory")
    memory = tools.memory
    pg_family(tools)
    (family,) = consolidate.families(tools.index)
    merge = consolidate.commit(memory, family, "merged", "", "")
    memory.delete("pg-c")
    assert consolidate.restore(memory, merge.id) == (
        ["pg-a", "pg-b"],
        {"pg-c": "the page was deleted since the merge"},
    )
    assert memory.page_names() == ["pg-a", "pg-b"]
    assert [p.name for p in (tmp_path / "memory" / ".tombstones").iterdir()] == ["pg-c"]


def test_a_family_read_before_an_undo_is_not_merged_after_it(tmp_path: Path) -> None:
    """A merge checked the text of its pages and not whether a merge of them had been undone
    since the family was read: an undo that left two of them as they were (both written
    again since their merge) did not stop the job from merging them once more."""
    tools = make_tools(tmp_path / "memory")
    memory = tools.memory
    pg_family(tools)
    (family,) = consolidate.families(tools.index)
    merge = consolidate.commit(memory, family, "merged", "", "")
    tools.memory_write("pg-a", PG + "Owner is the platform team.", title="Staging Postgres")
    tools.memory_write("pg-c", PG + "The owner is the platform team; pager is #pg.")
    (stale,) = consolidate.families(tools.index)
    assert [page.name for page in stale.pages] == ["pg-a", "pg-c"] and stale.skip == ""
    assert consolidate.restore(memory, merge.id) == (
        ["pg-b"], dict.fromkeys(["pg-a", "pg-c"], UNTOUCHED))
    with pytest.raises(PageChangedError, match="a merge of these pages was undone"):
        consolidate.commit(memory, stale, "merged again", "", "")
    assert memory.page_names() == ["pg-a", "pg-b", "pg-c"]
    assert [record["id"] for record in consolidate.merges(memory)] == [merge.id]


def test_a_restore_stopped_after_its_last_page_is_still_an_undo(tmp_path: Path) -> None:
    """The undo was recorded once the last page was back: a Stop that landed before left
    every page restored and the merge listed as in place, for good (another restore finds
    every page there and brings none back), and the job merged the pages again.  Pages
    edited before that restore still name the merge they were brought back from."""
    tools = make_tools(tmp_path / "memory")
    memory = tools.memory
    pg_family(tools)
    (family,) = consolidate.families(tools.index)
    merge = consolidate.commit(memory, family, "merged", "", "")
    with profiled(_StopsAfterWrite(memory, "pg-c")), pytest.raises(KeyboardInterrupt):
        consolidate.restore(memory, merge.id)
    assert memory.page_names() == ["pg-a", "pg-b", "pg-c"]
    for name in memory.page_names():
        tools.memory_write(name, memory.read(name).body + " New note.")
        assert memory.read(name).frontmatter[consolidate.RESTORED_FROM] == merge.id
    assert consolidate.restore(memory, merge.id) == (
        [], dict.fromkeys(["pg-a", "pg-b", "pg-c"], UNTOUCHED))
    assert "restored" in consolidate.merges(memory)[0]
    (again,) = consolidate.families(tools.index)
    assert again.skip == "a merge of these pages was undone"


def test_a_restore_stopped_before_its_first_page_is_no_undo_once_none_came_back(
    tmp_path: Path,
) -> None:
    """The undo was recorded before the first write: a Stop as that write started left the
    merge listed as restored with no page back and, once other tasks had written the pages
    again, a retry brought none back and the job never merged them again.  Written by a
    job, so that writing them again can match what the restore was to write."""
    tools = make_tools(tmp_path / "memory", writer="quiz")
    memory = tools.memory
    pg_family(tools)
    (family,) = consolidate.families(tools.index)
    merge = consolidate.commit(memory, family, "merged", "", "")
    with profiled(_StopsAfterWrite(memory, "pg-a", "call")), pytest.raises(KeyboardInterrupt):
        consolidate.restore(memory, merge.id)
    assert memory.page_names() == ["pg-c"]
    (record,) = consolidate.merges(memory)
    assert "restored" not in record
    listing = list_merges({"general": tools.index})
    assert listing.endswith(f"(restore started {record['restoring']}, not finished)")
    pg_family(tools)  # under way, it may have written a page: no merge of them yet
    (pending,) = consolidate.families(tools.index)
    assert pending.skip == "a merge of these pages was undone"

    assert consolidate.restore(memory, merge.id) == (
        [], dict.fromkeys(["pg-a", "pg-b", "pg-c"], UNTOUCHED))
    (record,) = consolidate.merges(memory)
    assert "restored" not in record and "restoring" not in record
    assert list_merges({"general": tools.index}).endswith("(in place)")
    (again,) = consolidate.families(tools.index)
    assert again.skip == ""


SNIPPET = "---\nexample: a YAML snippet\n---\n"


def test_restore_writes_back_the_archived_page_and_nothing_of_the_merged_one(
    tmp_path: Path,
) -> None:
    """What a restore got wrong about the page it wrote back: a body that starts with a
    block like frontmatter lost it to the page's metadata, a key that only the merged page
    had stayed, and a hand-written page (no frontmatter: nobody knows when it was verified)
    passed as verified at the time of the restore."""
    tools = make_tools(tmp_path / "memory")
    memory = tools.memory
    pg_family(tools)
    page = memory.read("pg-b")
    for name, text in (
        ("pg-a", PG + "Owner is the platform team.\n"),
        ("pg-b", page.raw.removesuffix(page.body) + SNIPPET + page.body),
    ):
        memory.page_path(name).write_text(text, encoding="utf-8", newline="\n")
    (family,) = consolidate.families(tools.index, threshold=0.5)
    bodies = {page.name: page.body for page in family.pages}
    assert bodies["pg-b"].startswith(SNIPPET) and family.pages[0].frontmatter == {}

    merge = consolidate.commit(memory, family, "---\ntags: merged\n---\nmerged", "", "")
    assert merge.page.frontmatter["tags"] == "merged"
    # Stopped after its last write: each page names the merge, the hand-written one too.
    with profiled(_StopsAfterWrite(memory, "pg-c")), pytest.raises(KeyboardInterrupt):
        consolidate.restore(memory, merge.id)
    assert "restoring" in consolidate.merges(memory)[0]
    assert {memory.read(name).frontmatter[consolidate.RESTORED_FROM] for name in bodies} == {
        merge.id}

    assert {name: memory.read(name).body for name in bodies} == bodies
    assert "tags" not in memory.read("pg-c").frontmatter
    assert evidence_time(memory.read("pg-a").frontmatter) == ("", "")


def _list_merges(memory: MemoryDir, seen: list[object]) -> None:
    """Record what a listing of the merges of *memory* raises."""
    try:
        consolidate.merges(memory)
    except OSError as error:
        seen.append(error.errno)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="a named pipe is made with os.mkfifo")
def test_a_named_pipe_in_the_place_of_a_merge_record_is_refused_not_waited_on(
    tmp_path: Path,
) -> None:
    """A pipe nobody writes to held a listing of the merges in ``open`` for good: the
    ``--list`` of the job, and every run of it, which lists them with its lock taken."""
    memory = MemoryDir(tmp_path / "memory")
    pipe = tmp_path / "memory" / ".archive" / "old" / "merge.json"
    pipe.parent.mkdir(parents=True)
    os.mkfifo(pipe)
    seen: list[object] = []
    caller = threading.Thread(target=_list_merges, args=(memory, seen), daemon=True)
    caller.start()
    assert_not_waited_on(caller, pipe)
    assert seen == [errno.EINVAL]
    with pytest.raises(ValueError, match="no merge 'old'"):
        consolidate.restore(memory, "old")


def test_a_listing_leaves_out_a_merge_withdrawn_while_it_reads(tmp_path: Path) -> None:
    """A merge whose write fails (the newest member was rewritten meanwhile) removes the
    record it wrote first: a listing that found the record must not fail on reading it."""
    tools = make_tools(tmp_path / "memory")
    memory = tools.memory
    pg_family(tools)
    (family,) = consolidate.families(tools.index)
    tools.memory_write("pg-c", PG + "Rewritten by another task.")
    hook = _ListsDuringMerge(memory)
    try:
        with profiled(hook), pytest.raises(PageChangedError):
            consolidate.commit(memory, family, "merged", "", "")
    finally:
        hook.withdrawn.set()
    hook.thread.join(60)
    assert hook.listed == []


def test_a_restore_waits_for_its_merge_to_be_committed(tmp_path: Path) -> None:
    """A restore that ran between the merge's write and its deletions found the older
    members in place and left them out; the merge then deleted them, and its last
    record replaced the restore's."""
    tools = make_tools(tmp_path / "memory")
    memory = tools.memory
    pg_family(tools)
    (family,) = consolidate.families(tools.index)
    hook = _RestoresDuringMerge(memory)
    with profiled(hook):
        merge = consolidate.commit(memory, family, "merged", "", "")
    hook.thread.join(60)
    assert not hook.thread.is_alive()
    assert merge.deleted == ["pg-a", "pg-b"]
    assert hook.result == (["pg-a", "pg-b", "pg-c"], {})
    assert {name: memory.read(name).body for name in memory.page_names()} == {
        page.name: page.body for page in family.pages}
    (record,) = consolidate.merges(memory)
    assert record["deleted"] == ["pg-a", "pg-b"] and "restored" in record


def test_restore_reports_a_page_it_cannot_write_back_and_merged_pages_claim_no_evidence(
    tmp_path: Path,
) -> None:
    root = tmp_path / "memory"
    jobs = make_tools(root, writer="quiz")
    memory = jobs.memory
    # Two pages only a job has written (no evidence), one of them with an empty body.
    jobs.memory_write("note-a", "Shared note about the release train.", title="Release train")
    jobs.memory_write("note-b", "Shared note about the release train.", title="Release train")
    path = memory.page_path("note-a")
    path.write_text(path.read_text().replace("Shared note about the release train.\n", ""))
    (family,) = consolidate.families(jobs.index, threshold=0.5)
    assert [page.name for page in family.pages] == ["note-a", "note-b"]
    assert consolidate.merged_provenance(family) == {
        "task": "", "writer": "consolidation", "verified": "", "sources": "", "review_after": ""}

    merge = consolidate.commit(memory, family, "One note about the release train.", "", "")
    assert "verified" not in memory.read("note-b").frontmatter
    # With the merged page edited by hand, the one page to write back is the empty one:
    # a restore that brings no page back is no undo.
    merged = memory.page_path("note-b").read_bytes()
    memory.page_path("note-b").write_bytes(merged + b"Added by hand.\n")
    assert consolidate.restore(memory, merge.id) == (
        [], {"note-a": "Refusing to write an empty page.", "note-b": UNTOUCHED})
    assert "restored" not in consolidate.merges(memory)[0]
    memory.page_path("note-b").write_bytes(merged)
    assert consolidate.restore(memory, merge.id) == (
        ["note-b"], {"note-a": "Refusing to write an empty page."})
    assert memory.read("note-b").frontmatter["writer"] == "quiz"
    assert "verified" not in memory.read("note-b").frontmatter
    assert "restored" in json.loads((root / ".archive" / merge.id / "merge.json").read_text())

    # The archive is never written through a link out of the memory.
    (root / ".archive").rename(root / "elsewhere")
    (root / ".archive").symlink_to(root / "elsewhere")
    with pytest.raises(ValueError, match="archive directory must not be"):
        consolidate.merges(memory)

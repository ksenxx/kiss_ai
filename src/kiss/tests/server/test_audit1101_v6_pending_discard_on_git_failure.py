# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end: a pending worktree whose changes git cannot enumerate is never auto-discarded.

``_present_pending_worktree`` auto-discards a pending worktree whose
changed-file listing is empty.  ``_changed_files_of`` answered ``[]``
both for a verified clean worktree and for a comparison git could not
make, so two real repository states lost work:

* the worktree directory was removed (branch-only pending work) and
  the original branch renamed: neither the base nor the branch diff
  resolved, the listing was ``[]`` and the still-existing task branch
  was force-deleted;
* the base commit object is missing while the index and files are
  readable: ``diff``, ``status`` and ``log`` all fail, and the
  directory holding a modified tracked file is deleted.

A failed query now keeps the worktree pending and presents it to the
user instead.  Real pieces throughout: real git repositories and
worktrees, the production ``AgentServer`` presentation and discard
paths, the real agent-state registry.
"""

from __future__ import annotations

import dataclasses
import subprocess
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktree, GitWorktreeOps, _late_files
from kiss.agents.sorcar.git_worktree import _git as _worktree_git
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.conftest import seed_worktree
from kiss.tests.server.conftest import run_git
from kiss.tests.server.pause import Pause
from kiss.tests.server.worktree_helpers import worktree_changed_files

# The states :func:`_server_with_pending` registered, unregistered by identity after each test.
_REGISTERED: list[agent_state.AgentState] = []


@pytest.fixture(autouse=True)
def _clean_agent_registry() -> Any:
    """Unregister the agent states the test's helper registered, pass or fail; keep the others."""
    yield
    while _REGISTERED:
        state = _REGISTERED.pop()
        agent_state.unregister(state.task_id, state)


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = run_git(repo, *args)
    if check:
        result.check_returncode()
    return result


def _repo_with_worktree(root: Path) -> GitWorktree:
    """A repository on ``main`` with one commit and a worktree on branch ``task-work``."""
    repo = root / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "tracked.txt").write_text("base\n")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-m", "base")
    wt_dir = root / "worktree"
    _git(repo, "worktree", "add", "-b", "task-work", str(wt_dir))
    return GitWorktree(
        repo_root=repo, branch="task-work", original_branch="main",
        wt_dir=wt_dir, work_dir=wt_dir,
    )


def _server_with_pending(wt: GitWorktree, tab_id: str) -> tuple[AgentServer, list[dict[str, Any]]]:
    """A server whose *tab_id* holds the pending worktree *wt*; returns it with its events."""
    server = AgentServer()
    events: list[dict[str, Any]] = []
    server.printer.broadcast = events.append  # type: ignore[assignment]
    agent = ChatSorcarAgent("pending-worktree")
    seed_worktree(agent, wt)
    agent.work_dir = str(wt.work_dir)
    state = agent_state.AgentState(f"task-{tab_id}", agent=agent, tab_id=tab_id, server_owned=True)
    agent_state.register(state)
    _REGISTERED.append(state)
    return server, events


def _branch_exists(repo: Path, branch: str) -> bool:
    return _git(repo, "show-ref", "--verify", f"refs/heads/{branch}", check=False).returncode == 0


def test_branch_only_work_survives_a_renamed_base_branch(tmp_path: Path) -> None:
    """Removed directory + renamed original branch: the committed task branch is kept."""
    wt = _repo_with_worktree(tmp_path)
    (wt.wt_dir / "only-task-copy.txt").write_text("COMMITTED TASK WORK\n")
    _git(wt.wt_dir, "add", "only-task-copy.txt")
    _git(wt.wt_dir, "commit", "-m", "task work")
    _git(wt.repo_root, "worktree", "remove", str(wt.wt_dir))
    _git(wt.repo_root, "branch", "-m", "main", "renamed-main")
    shown = _git(wt.repo_root, "show", "task-work:only-task-copy.txt").stdout
    assert shown == "COMMITTED TASK WORK\n"
    server, events = _server_with_pending(wt, "branch-only-tab")
    agent = agent_state.find_by_tab("branch-only-tab").agent  # type: ignore[union-attr]
    assert agent is not None

    presented = server._present_pending_worktree("branch-only-tab")

    assert _branch_exists(wt.repo_root, "task-work"), "the task branch was deleted"
    assert agent.worktrees == [wt], "the worktree is no longer pending"
    assert presented is True
    done = [e for e in events if e["type"] == "worktree_done"]
    assert len(done) == 1
    assert done[0]["tabId"] == "branch-only-tab"
    # The committed work is listed from the branch's own commits.
    assert worktree_changed_files(server, "branch-only-tab") == ["only-task-copy.txt"]


def test_unreadable_history_keeps_the_worktree_and_its_modified_file(tmp_path: Path) -> None:
    """Missing base commit object: diff/status/log fail; the directory and its edit stay."""
    wt = _repo_with_worktree(tmp_path)
    (wt.wt_dir / "tracked.txt").write_text("UNIQUE UNCOMMITTED WORK\n")
    base = _git(wt.repo_root, "rev-parse", "HEAD").stdout.strip()
    blob = wt.repo_root / ".git" / "objects" / base[:2] / base[2:]
    blob.chmod(0o600)  # git stores objects read-only; Windows refuses to unlink such a file
    blob.unlink()
    for args in (
        ["diff", "--name-only", "-z", "main"],
        ["status", "--porcelain", "-z"],
        ["log", "-z", "--pretty=format:", "--name-only", "HEAD"],
    ):
        assert _git(wt.wt_dir, *args, check=False).returncode != 0, args
    assert _git(
        wt.wt_dir, "ls-files", "--others", "--ignored", "--exclude-standard", "-z", check=False,
    ).returncode == 0
    server, events = _server_with_pending(wt, "missing-object-tab")
    agent = agent_state.find_by_tab("missing-object-tab").agent  # type: ignore[union-attr]
    assert agent is not None

    presented = server._present_pending_worktree("missing-object-tab")

    assert wt.wt_dir.exists(), "the worktree directory was deleted"
    assert (wt.wt_dir / "tracked.txt").read_text() == "UNIQUE UNCOMMITTED WORK\n"
    assert agent.worktrees == [wt], "the worktree is no longer pending"
    assert presented is True
    done = [e for e in events if e["type"] == "worktree_done"]
    assert len(done) == 1 and done[0]["tabId"] == "missing-object-tab"
    # After a task (a discard would be announced) it is presented too.
    assert server._present_pending_worktree("missing-object-tab", announce_discard=True) is True
    assert wt.wt_dir.exists()


def test_index_only_work_is_listed_and_kept(tmp_path: Path) -> None:
    """Staged text whose working file is back at the base (``MM``): listed, never discarded."""
    wt = _repo_with_worktree(tmp_path)
    (wt.wt_dir / "tracked.txt").write_text("UNIQUE STAGED WORK\n")
    _git(wt.wt_dir, "add", "tracked.txt")
    (wt.wt_dir / "tracked.txt").write_text("base\n")
    assert _git(wt.wt_dir, "status", "--porcelain").stdout == "MM tracked.txt\n"
    # The working tree equals the base: only the index holds the work.
    assert _git(wt.wt_dir, "diff", "--name-only", "main").stdout == ""
    server, events = _server_with_pending(wt, "staged-tab")
    agent = agent_state.find_by_tab("staged-tab").agent  # type: ignore[union-attr]
    assert agent is not None

    assert worktree_changed_files(server, "staged-tab") == ["tracked.txt"]
    # After a task (a discard would be announced), then on a resume.
    assert server._present_pending_worktree("staged-tab", announce_discard=True) is True
    presented = server._present_pending_worktree("staged-tab")

    assert presented is True
    assert wt.wt_dir.exists(), "the worktree directory was deleted"
    assert _git(wt.wt_dir, "show", ":tracked.txt").stdout == "UNIQUE STAGED WORK\n"
    assert _branch_exists(wt.repo_root, "task-work")
    assert agent.worktrees == [wt], "the worktree is no longer pending"
    done = [e for e in events if e["type"] == "worktree_done"]
    assert [e["tabId"] for e in done] == ["staged-tab", "staged-tab"]


def test_work_of_a_worktree_with_an_unknown_original_branch_is_kept(tmp_path: Path) -> None:
    """No original branch to compare with: the changes are unknown, the committed work stays."""
    known = _repo_with_worktree(tmp_path)
    (known.wt_dir / "only-task-copy.txt").write_text("COMMITTED TASK WORK\n")
    _git(known.wt_dir, "add", "only-task-copy.txt")
    _git(known.wt_dir, "commit", "-m", "task work")
    wt = dataclasses.replace(known, original_branch=None)
    server, events = _server_with_pending(wt, "unknown-base-tab")
    agent = agent_state.find_by_tab("unknown-base-tab").agent  # type: ignore[union-attr]
    assert agent is not None

    presented = server._present_pending_worktree("unknown-base-tab")

    assert (wt.wt_dir / "only-task-copy.txt").read_text() == "COMMITTED TASK WORK\n"
    assert _branch_exists(wt.repo_root, "task-work"), "the task branch was deleted"
    assert agent.worktrees == [wt], "the worktree is no longer pending"
    assert presented is True
    assert [e["tabId"] for e in events if e["type"] == "worktree_done"] == ["unknown-base-tab"]


def test_commit_left_by_the_checkout_survives_a_renamed_base_branch(tmp_path: Path) -> None:
    """Renamed original branch + a checkout detached off the task branch: its commit is kept.

    With no base to diff against, the listing falls back on the commits
    unique to the worktree.  Those of its ``HEAD`` alone are none once
    the checkout has left the task branch, and the discard that
    followed deleted the branch with the only copy of the commit.
    """
    wt = _repo_with_worktree(tmp_path)
    (wt.wt_dir / "only-task-copy.txt").write_text("COMMITTED TASK WORK\n")
    _git(wt.wt_dir, "add", "only-task-copy.txt")
    _git(wt.wt_dir, "commit", "-m", "task work")
    _git(wt.wt_dir, "checkout", "--detach", "main")
    _git(wt.repo_root, "branch", "-m", "main", "renamed-main")
    assert _git(wt.wt_dir, "status", "--porcelain").stdout == ""
    server, events = _server_with_pending(wt, "left-branch-tab")
    agent = agent_state.find_by_tab("left-branch-tab").agent  # type: ignore[union-attr]
    assert agent is not None

    presented = server._present_pending_worktree("left-branch-tab")

    assert _branch_exists(wt.repo_root, "task-work"), "the task branch was deleted"
    assert agent.worktrees == [wt], "the worktree is no longer pending"
    assert presented is True
    assert worktree_changed_files(server, "left-branch-tab") == ["only-task-copy.txt"]


def _assert_kept(server: AgentServer, wt: GitWorktree, tab_id: str) -> None:
    """Present *tab_id*'s pending *wt*: it must be kept, branch and pending state alike."""
    agent = agent_state.find_by_tab(tab_id).agent  # type: ignore[union-attr]
    assert agent is not None
    assert server._present_pending_worktree(tab_id, announce_discard=True) is True
    assert _branch_exists(wt.repo_root, "task-work"), "the task branch was deleted"
    assert agent.worktrees == [wt], "the worktree is no longer pending"


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_an_edit_of_a_file_git_was_told_not_to_compare_is_kept(tmp_path: Path, flag: str) -> None:
    """A tracked file marked assume-unchanged or skip-worktree is compared by no diff: kept."""
    wt = _repo_with_worktree(tmp_path)
    _git(wt.wt_dir, "update-index", flag, "tracked.txt")
    (wt.wt_dir / "tracked.txt").write_text("UNIQUE EDIT\n")
    assert _git(wt.wt_dir, "diff", "--name-only", "main").stdout == ""
    server, _events = _server_with_pending(wt, "marked-tab")

    _assert_kept(server, wt, "marked-tab")

    assert (wt.wt_dir / "tracked.txt").read_text() == "UNIQUE EDIT\n"


def test_a_tag_named_as_a_branch_hides_no_committed_work(tmp_path: Path) -> None:
    """A tag ``main`` (or ``task-work``) is read before the branch: the branches are compared."""
    wt = _repo_with_worktree(tmp_path)
    (wt.wt_dir / "tracked.txt").write_text("COMMITTED TASK WORK\n")
    _git(wt.wt_dir, "commit", "-am", "task work")
    _git(wt.repo_root, "tag", "main", "task-work")
    server, _events = _server_with_pending(wt, "tag-tab")
    assert worktree_changed_files(server, "tag-tab") == ["tracked.txt"]
    _assert_kept(server, wt, "tag-tab")
    # Without its checkout, a tag of the task branch's name at the base.
    _git(wt.repo_root, "tag", "-d", "main")
    _git(wt.repo_root, "worktree", "remove", str(wt.wt_dir))
    _git(wt.repo_root, "tag", "task-work", "main")

    _assert_kept(server, wt, "tag-tab")

    assert _git(wt.repo_root, "show", "refs/heads/task-work:tracked.txt").stdout == (
        "COMMITTED TASK WORK\n"
    )


def _worktree_with_submodule(tmp_path: Path, ignore: str) -> GitWorktree:
    """A pending worktree with the checked-out submodule ``lib``, its ``ignore`` set to *ignore*."""
    sub = tmp_path / "sub"
    sub.mkdir()
    _git(sub, "init", "-b", "main")
    (sub / "lib.txt").write_text("lib\n")
    _git(sub, "add", "lib.txt")
    _git(sub, "-c", "user.name=T", "-c", "user.email=t@e.invalid", "commit", "-m", "lib")
    wt = _repo_with_worktree(tmp_path)
    _git(wt.repo_root, "-c", "protocol.file.allow=always", "submodule", "add", str(sub), "lib")
    _git(wt.repo_root, "config", "-f", ".gitmodules", "submodule.lib.ignore", ignore)
    _git(wt.repo_root, "add", ".gitmodules")
    _git(wt.repo_root, "commit", "-m", "lib")
    _git(wt.wt_dir, "merge", "-q", "main")
    _git(wt.wt_dir, "-c", "protocol.file.allow=always", "submodule", "update", "--init")
    return wt


@pytest.mark.parametrize("ignore", ["dirty", "all"])
def test_a_submodule_edit_its_display_policy_hides_is_kept(tmp_path: Path, ignore: str) -> None:
    """``submodule.<name>.ignore`` hides the edit from ``git diff``; the listing still sees it."""
    wt = _worktree_with_submodule(tmp_path, ignore)
    (wt.wt_dir / "lib" / "lib.txt").write_text("ONLY COPY\n")
    assert _git(wt.wt_dir, "diff", "--name-only", "main").stdout == ""
    server, _events = _server_with_pending(wt, "submodule-tab")

    _assert_kept(server, wt, "submodule-tab")

    assert (wt.wt_dir / "lib" / "lib.txt").read_text() == "ONLY COPY\n"


@pytest.mark.parametrize("active", ["true", "false"])
@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_an_edit_of_a_marked_file_in_a_submodule_is_kept(
    tmp_path: Path, flag: str, active: str,
) -> None:
    """P191-4: the marks are looked for in the submodules on disk too, active or not."""
    wt = _worktree_with_submodule(tmp_path, "none")
    _git(wt.repo_root, "config", "submodule.lib.active", active)
    _git(wt.wt_dir / "lib", "update-index", flag, "lib.txt")
    (wt.wt_dir / "lib" / "lib.txt").write_text("ONLY COPY\n")
    assert _git(wt.wt_dir, "status", "--porcelain", "--ignore-submodules=none").stdout == ""
    server, _events = _server_with_pending(wt, "marked-submodule-tab")

    _assert_kept(server, wt, "marked-submodule-tab")

    assert (wt.wt_dir / "lib" / "lib.txt").read_text() == "ONLY COPY\n"


def _save_in_the_moved_submodule(wt_dir: Path, frame_locals: dict[str, Any]) -> bool:
    """Save ``lib/lib.txt`` of the moved-aside worktree as its last look begins."""
    if frame_locals["ignore_submodules"] == "--ignore-submodules=all":
        moved = wt_dir.with_name(f"{wt_dir.name}.removing")
        (moved / "lib" / "lib.txt").write_text("SAVED AFTER THE CLEAN PROBE\n")
    return False


def _commit_in_the_moved_submodule(wt_dir: Path, frame_locals: dict[str, Any]) -> bool:
    """Commit the save of ``lib/lib.txt`` in the moved-aside worktree as its last look begins."""
    moved = wt_dir.with_name(f"{wt_dir.name}.removing")
    if frame_locals["checkout"] == moved:
        _save_in_the_moved_submodule(wt_dir, frame_locals)
        _git(
            moved / "lib", "--work-tree=.", "-c", "user.name=T", "-c", "user.email=t@e.invalid",
            "commit", "-qam", "late",
        )
    return False


@pytest.mark.parametrize(
    "when", ["before the removal", "once moved aside", "committed once moved aside"],
)
def test_a_submodule_save_during_the_removal_is_kept(tmp_path: Path, when: str) -> None:
    """P191-13: the removal's own looks see a submodule's late save, whatever its ignore setting."""
    wt = _worktree_with_submodule(tmp_path, "all")
    server, _events = _server_with_pending(wt, "late-submodule-tab")
    saved = wt.wt_dir / "lib" / "lib.txt"
    if when == "before the removal":
        pause = Pause(GitWorktreeOps.remove_clean.__code__, partial(_save_in, saved))
    elif when == "once moved aside":
        pause = Pause(_late_files.__code__, partial(_save_in_the_moved_submodule, wt.wt_dir))
    else:  # a commit shows in no status of the submodule's, nor of its parent's that leaves it out
        pause = Pause(_late_files.__code__, partial(_commit_in_the_moved_submodule, wt.wt_dir))

    with pause:
        _assert_kept(server, wt, "late-submodule-tab")

    assert saved.read_text() == "SAVED AFTER THE CLEAN PROBE\n"
    if when.startswith("committed"):
        assert _git(saved.parent, "log", "-1", "--format=%s").stdout == "late\n"


def _save_in(path: Path, _frame_locals: dict[str, Any]) -> bool:
    """An editor's save, landing as the discard of a worktree found clean begins."""
    path.write_text("SAVED AFTER THE CLEAN PROBE\n")
    return False


def test_a_save_after_the_clean_probe_is_not_discarded(tmp_path: Path) -> None:
    """A file saved between the listing and the discard: the worktree is listed again and kept."""
    wt = _repo_with_worktree(tmp_path)
    server, _events = _server_with_pending(wt, "late-save-tab")
    saved = wt.wt_dir / "tracked.txt"

    with Pause(AgentServer._discard_if_clean.__code__, partial(_save_in, saved)):
        _assert_kept(server, wt, "late-save-tab")

    assert saved.read_text() == "SAVED AFTER THE CLEAN PROBE\n"


def _move_the_branch(repo: Path, how: str, _frame_locals: dict[str, Any]) -> bool:
    """Another git user's step as the branch of a worktree found clean is about to go."""
    if how == "commit":
        tree = _git(repo, "rev-parse", "task-work^{tree}").stdout.strip()
        late = _git(repo, "commit-tree", tree, "-p", "task-work", "-m", "late").stdout.strip()
        _git(repo, "update-ref", "refs/heads/task-work", late)
    elif how.startswith("checkout"):
        # "as it goes": between the deleter's look at the checkouts and its deletion.
        goes = tuple(_frame_locals.get("args", ())[:2]) == ("update-ref", "-d")
        if how == "checkout" or (goes and not (repo.parent / "again").exists()):
            _git(repo, "worktree", "add", str(repo.parent / "again"), "task-work")
    else:  # its ref is locked by a git process of the user's
        (repo / ".git" / "refs" / "heads" / "task-work.lock").write_text("")
    return False


@pytest.mark.parametrize("how", ["commit", "checkout", "checkout as it goes", "locked"])
def test_a_branch_that_moves_as_it_is_deleted_is_kept(tmp_path: Path, how: str) -> None:
    """P191-3: the branch is deleted only at the commit found clean, and only if nobody has it.

    The force-discard that followed the clean removal deleted a commit
    made meanwhile and a checkout made again, and on a branch it could
    not delete still retired the worktree, announcing success.
    """
    wt = _repo_with_worktree(tmp_path)
    server, events = _server_with_pending(wt, "moved-tab")
    before = _git(wt.repo_root, "rev-parse", "task-work").stdout

    code = _worktree_git if how == "checkout as it goes" else GitWorktreeOps.delete_branch
    with Pause(code.__code__, partial(_move_the_branch, wt.repo_root, how)):
        _assert_kept(server, wt, "moved-tab")
    if how.startswith("checkout"):
        _git(wt.repo_root.parent / "again", "rev-parse", "--verify", "HEAD")

    assert (_git(wt.repo_root, "rev-parse", "task-work").stdout != before) is (how == "commit")
    assert [e for e in events if e["type"] == "worktree_result"] == []


def test_a_verified_clean_worktree_is_still_auto_discarded(tmp_path: Path) -> None:
    """Control: a readable worktree without changes is discarded as before."""
    wt = _repo_with_worktree(tmp_path)
    server, events = _server_with_pending(wt, "clean-tab")
    agent = agent_state.find_by_tab("clean-tab").agent  # type: ignore[union-attr]
    assert agent is not None

    presented = server._present_pending_worktree("clean-tab")

    assert presented is False
    assert not wt.wt_dir.exists()
    assert not _branch_exists(wt.repo_root, "task-work")
    assert agent.worktrees == []
    assert [e["type"] for e in events if e["type"] == "worktree_done"] == []

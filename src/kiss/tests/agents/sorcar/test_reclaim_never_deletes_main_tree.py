# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: orphan reclaim must never touch the main tree.

Bug reproduced here (observed live on a machine provisioned by
``./sorcar-cloud``): the deployed checkout was on the branch
``kiss/wt-1785810724-29b4d878`` — a perfectly ordinary user branch that
happens to carry the agent-worktree prefix.  ``git worktree list``
reports the main working tree too, so
:meth:`GitWorktreeOps.reclaim_orphaned_worktrees` classified the *main*
checkout as an orphan agent worktree, squash-merged the branch into
itself and then called :meth:`GitWorktreeOps.remove`, whose fallback is
``shutil.rmtree`` when ``git worktree remove`` refuses.  The entire
project directory was deleted:

    worktree remove failed: fatal: '/home/ksen/kiss' is a main working
    tree; deleting directory directly

Both tests below fail before the fix (the directory is gone) and pass
after it.  Real git repositories are used throughout — no mocks.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pytest

from kiss.agents.sorcar.git_worktree import GitWorktreeOps


def _make_repo(path: Path, branch: str) -> Path:
    """Create a real git repo whose checked-out branch is *branch*.

    Args:
        path: Directory to initialize (created if missing).
        branch: Branch name to check out.

    Returns:
        The repository path.
    """
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "-b", branch, str(path)], capture_output=True, check=True
    )
    for key, value in (("user.email", "test@test.com"), ("user.name", "Test")):
        subprocess.run(
            ["git", "-C", str(path), "config", key, value],
            capture_output=True, check=True,
        )
    (path / "README.md").write_text("# Deployed project\n")
    subprocess.run(
        ["git", "-C", str(path), "add", "."], capture_output=True, check=True
    )
    subprocess.run(
        ["git", "-C", str(path), "commit", "-m", "initial"],
        capture_output=True, check=True,
    )
    return path


def test_reclaim_leaves_main_tree_on_worktree_named_branch() -> None:
    """A main checkout on a ``kiss/wt-*`` branch survives reclaim."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = _make_repo(Path(tmp) / "project", "kiss/wt-1785810724-29b4d878")

        reclaimed = GitWorktreeOps.reclaim_orphaned_worktrees(repo)

        assert reclaimed == 0
        assert repo.exists()
        assert (repo / "README.md").read_text() == "# Deployed project\n"
        assert (repo / ".git").exists()
        assert GitWorktreeOps.current_branch(repo) == (
            "kiss/wt-1785810724-29b4d878"
        )


def test_remove_refuses_to_delete_the_repo_root() -> None:
    """``remove`` never deletes the main working tree itself."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = _make_repo(Path(tmp) / "project", "kiss/wt-abc123")

        GitWorktreeOps.remove(repo, repo)

        assert repo.exists()
        assert (repo / "README.md").read_text() == "# Deployed project\n"


@pytest.mark.parametrize("separate_git_dir", [False, True])
def test_a_linked_checkout_never_deletes_the_primary_tree(separate_git_dir: bool) -> None:
    """Reclaim and ``remove`` run from a linked checkout spare the primary tree and its git dir.

    The task's repository is then the linked checkout, and git lists the
    primary tree beside it: as its own path, or as the git dir when the
    repository keeps that apart, and then the primary tree is listed
    nowhere.  Neither is an agent worktree, whatever its branch is called
    and wherever it lies (here inside a worktree of another repository),
    and no directory git does not list as a linked worktree is deleted by
    hand, but for the husk of one.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        primary = root / ".kiss-worktrees" / "kiss_wt-outer" / "nested" / "primary"
        git_dir = primary / ".git"
        if separate_git_dir:
            git_dir = root / "sep.git"
            subprocess.run(
                ["git", "init", "-b", "kiss/wt-ordinary", "--separate-git-dir", str(git_dir),
                 str(primary)],
                capture_output=True, check=True,
            )
        _make_repo(primary, "kiss/wt-ordinary")
        linked = root / "linked"
        subprocess.run(
            ["git", "-C", str(primary), "worktree", "add", "-b", "side", str(linked)],
            capture_output=True, check=True,
        )
        stray = root / "stray"
        stray.mkdir()
        clone = _make_repo(linked / ".kiss-worktrees" / "kiss_wt-clone", "main")

        assert GitWorktreeOps.reclaim_orphaned_worktrees(linked) == 0
        husk = linked / ".kiss-worktrees" / "kiss_wt-husk"  # made now: the reclaim deletes them too
        husk.mkdir()
        (husk / "leftover.txt").write_text("what a removal could not delete\n")
        GitWorktreeOps.remove(linked, primary)
        GitWorktreeOps.remove(root, stray)  # ``root`` is no repository: git cannot list
        GitWorktreeOps.remove(linked, clone)  # a repository of its own where worktrees go
        GitWorktreeOps.remove(linked, husk)

        assert (clone / "README.md").is_file()
        assert not husk.exists()
        assert (primary / "README.md").read_text() == "# Deployed project\n"
        assert (git_dir / "HEAD").is_file()
        assert (linked / "README.md").is_file()
        assert stray.is_dir()
        assert GitWorktreeOps.current_branch(primary) == "kiss/wt-ordinary"
        assert GitWorktreeOps.current_branch(linked) == "side"


def test_reclaim_spares_an_orphan_whose_settings_git_cannot_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed read of a branch's settings is not taken for "none recorded".

    No owner, no branch to merge onto and no baseline is what a legacy
    worktree has, and the reclaim then merges the whole branch into the
    current one.  It did so too when git merely failed to read them:
    work that was to go onto ``elsewhere`` was published on ``main``.
    """
    with tempfile.TemporaryDirectory() as tmp:
        repo = _make_repo(Path(tmp) / "project", "main")
        subprocess.run(["git", "-C", str(repo), "branch", "elsewhere"], check=True)
        branch = "kiss/wt-orphan"
        wt_dir = repo / ".kiss-worktrees" / "kiss_wt-orphan"
        assert GitWorktreeOps.create(repo, branch, wt_dir)
        assert GitWorktreeOps.save_original_branch(repo, branch, "elsewhere")
        (wt_dir / "work.txt").write_text("agent work\n")
        unparsable = Path(tmp) / "gitconfig"
        unparsable.write_text("[half a section\n")

        # ``GIT_CONFIG`` names the file ``git config`` reads, and no other
        # git command: only the reads of the settings fail.
        with monkeypatch.context() as patched:
            patched.setenv("GIT_CONFIG", str(unparsable))
            assert GitWorktreeOps.reclaim_orphaned_worktrees(repo) == 0
        assert (wt_dir / "work.txt").read_text() == "agent work\n"
        assert not (repo / "work.txt").exists()

        # Read again, the settings say where the work goes: not onto ``main``.
        assert GitWorktreeOps.reclaim_orphaned_worktrees(repo) == 0
        assert (wt_dir / "work.txt").read_text() == "agent work\n"


def test_reclaim_still_reclaims_a_real_orphan_worktree() -> None:
    """The guard does not stop genuine orphan worktrees from merging."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = _make_repo(Path(tmp) / "project", "main")
        branch = "kiss/wt-orphan"
        wt_dir = repo / ".kiss-worktrees" / "kiss_wt-orphan"
        assert GitWorktreeOps.create(repo, branch, wt_dir)
        assert GitWorktreeOps.save_original_branch(repo, branch, "main")
        (wt_dir / "work.txt").write_text("agent work\n")

        reclaimed = GitWorktreeOps.reclaim_orphaned_worktrees(repo)

        assert reclaimed == 1
        assert not wt_dir.exists()
        assert repo.exists()
        assert (repo / "work.txt").read_text() == "agent work\n"

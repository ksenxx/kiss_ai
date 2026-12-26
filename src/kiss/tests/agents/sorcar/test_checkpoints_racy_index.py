# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: a checkpoint sees a rewrite that kept a file's stat data.

``snapshot`` copies the real index so ``git add`` can trust the stat data
of the files that did not change.  Git compares mtimes at second
granularity, so a rewrite that keeps a file's size and lands in the same
second as the write the index recorded is invisible to that comparison;
git catches it anyway by re-reading every file whose recorded mtime is
in the same second as the index file's own ("racy git").  The copy used
to be stamped with the current time, which moved the index out of that
second: a same-size rewrite of a file written right after the real index
was, snapshotted a second or more later, was recorded with its indexed
content — ``rollback`` found nothing to roll back, and a ``checkpoint``
taken after the rewrite would have restored the old text.

The tests set the file's and the index's mtimes to one past second
(``os.utime``) instead of racing the clock, and take ctime out of git's
comparison (``core.trustctime``), as it is on Windows, where it is the
creation time.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Any

from kiss.agents.sorcar.useful_tools import UsefulTools
from kiss.tests.agents.sorcar.conftest import git
from kiss.tests.conftest import posix_only


def _git(repo: Path, *args: str) -> str:
    """Run git bounded (60 s) with the developer's global and system config hidden."""
    identity = ("-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false")
    return git(repo, *identity, *args)


def _repo_written_in_one_second(path: Path, second: int) -> Path:
    """A repository whose ``a.txt`` and index both carry the mtime *second*."""
    path.mkdir()
    _git(path, "init", "-q")
    _git(path, "config", "core.trustctime", "false")
    (path / "a.txt").write_text("v1\n")
    os.utime(path / "a.txt", (second, second))
    _git(path, "add", "-A")
    _git(path, "commit", "-qm", "init")
    os.utime(path / ".git" / "index", (second, second))
    return path


def _rewrite_in_place(path: Path, text: str, second: int) -> None:
    """Replace *path*'s content with the same-size *text*, keeping its mtime second."""
    assert len(text) == len(path.read_text())
    path.write_text(text)
    os.utime(path, (second, second))


def test_a_rollback_undoes_a_same_size_rewrite_in_the_index_second(tmp_path: Path) -> None:
    second = int(time.time()) - 10
    repo = _repo_written_in_one_second(tmp_path / "repo", second)
    tools = UsefulTools(work_dir=str(repo))
    assert tools.checkpoint("base").startswith("Saved")

    _rewrite_in_place(repo / "a.txt", "v2\n", second)

    out = tools.rollback("base")
    assert out.startswith("Rolled "), out
    assert (repo / "a.txt").read_text() == "v1\n"


def test_a_checkpoint_records_a_same_size_rewrite_in_the_index_second(tmp_path: Path) -> None:
    second = int(time.time()) - 10
    repo = _repo_written_in_one_second(tmp_path / "repo", second)
    tools = UsefulTools(work_dir=str(repo))
    assert tools.checkpoint("base").startswith("Saved")
    _rewrite_in_place(repo / "a.txt", "v2\n", second)
    assert tools.checkpoint("edited").startswith("Saved")

    assert tools.rollback("base").startswith("Rolled ")
    assert (repo / "a.txt").read_text() == "v1\n"
    out = tools.rollback("edited")
    assert out.startswith("Rolled "), out
    assert (repo / "a.txt").read_text() == "v2\n"


class _AsTheIndexIsCopied:
    """Trace function: run *step* once, as the copy of the real *index* has its content."""

    def __init__(self, index: Path, step: Callable[[], object]) -> None:
        self.index = index.resolve()
        self.step: Callable[[], object] | None = step

    def __call__(self, frame: FrameType, event: str, arg: object) -> Any:
        if frame.f_code is not shutil.copyfileobj.__code__:
            return None
        source = getattr(frame.f_locals["fsrc"], "name", None)
        copies_index = isinstance(source, (str, Path)) and Path(source).resolve() == self.index
        if self.step is not None and copies_index and event == "return":
            step, self.step = self.step, None
            step()
        return self


@posix_only("git renames no index over an open one on Windows: no git add lands in the copy")
def test_a_checkpoint_taken_as_git_rewrites_the_index_records_the_rewrite(
    tmp_path: Path,
) -> None:
    """Audit P152-1: the copy took its content and its mtime from two opens of the index.

    A ``git add`` that replaced the real index in between left the copy with the old
    entries under the new index's mtime, a later second: the racy re-read was off, and
    the same-size rewrite was saved as the indexed text.
    """
    second = int(time.time()) - 10
    repo = _repo_written_in_one_second(tmp_path / "repo", second)
    _rewrite_in_place(repo / "a.txt", "v2\n", second)
    tools = UsefulTools(work_dir=str(repo))
    hook = _AsTheIndexIsCopied(repo / ".git" / "index", partial(_git, repo, "add", "a.txt"))
    previous = sys.gettrace()
    sys.settrace(hook)
    try:
        assert tools.checkpoint("edited").startswith("Saved")
    finally:
        sys.settrace(previous)
    assert hook.step is None  # the git add replaced the index during its copy
    assert _git(repo, "show", ":a.txt") == "v2\n"
    (repo / "a.txt").write_text("v3\n")
    out = tools.rollback("edited")
    assert out.startswith("Rolled "), out
    assert (repo / "a.txt").read_text() == "v2\n"

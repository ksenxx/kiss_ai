# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-30, slice S7, F16: the host shell guards on Windows.

Host commands run in Git Bash there, which spells ``C:\\Users\\x`` as
``/c/Users/x`` and reads a ``C:/x`` word as that path.  The guards used
to resolve targets against ``C:/Users/x`` with POSIX path rules, so a
``C:/...`` target became ``<cwd>/C:/...`` and a ``/c/...`` target was
looked up on the current drive: the here-document guard let an
overwrite of an existing file through, and a ``cat`` of a file did not
count as a read.

These tests run only on a Windows host with Git Bash.  Elsewhere
``shell_scan.bash_path`` and ``host_path`` return their argument
unchanged, and the Windows branch cannot be reached without faking
``sys.platform``, which would be a test double; the POSIX behaviour is
pinned by test_heredoc_guard.py and test_edit_guards_sweep1030.py.
"""

from __future__ import annotations

import sys
from pathlib import Path
from shlex import quote

import pytest

from kiss.agents.sorcar.useful_tools import UsefulTools

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Git Bash paths of a Windows host")


def _work_dir(tmp_path: Path) -> Path:
    """A work dir whose name holds a space, as a ``C:/Users/First Last`` temp root does."""
    directory = tmp_path / "work dir"
    directory.mkdir()
    return directory


def _spellings(directory: Path) -> tuple[str, str]:
    """Return *directory* as a drive path (``C:/x``) and as Git Bash spells it (``/c/x``)."""
    drive = directory.resolve().as_posix()
    if drive[1:2] != ":":
        pytest.skip(f"the temp dir {drive} has no drive letter (a UNC path)")
    return drive, f"/{drive[0].lower()}{drive[2:]}"


def test_heredoc_guard_resolves_drive_and_git_bash_paths(tmp_path: Path) -> None:
    """An overwrite of an existing file is refused however its path is spelled."""
    work = _work_dir(tmp_path)
    (work / "notes.md").write_text("old\n")
    tools = UsefulTools(work_dir=str(work))
    drive, git_bash = _spellings(work)
    for command in [
        f"cat > {quote(drive + '/notes.md')} <<EOF\nnew\nEOF",
        f"cat > {quote(git_bash + '/notes.md')} <<EOF\nnew\nEOF",
        f"cd .. && cat > {quote(work.name + '/notes.md')} <<EOF\nnew\nEOF",
        f"cd {quote(git_bash)} && cat > notes.md <<EOF\nnew\nEOF",
    ]:
        assert tools.Bash(command, "overwrite").startswith("REFUSED"), command
    assert (work / "notes.md").read_text() == "old\n"
    create = f"cat > {quote(git_bash + '/new.md')} <<EOF\nnew\nEOF"
    assert not tools.Bash(create, "create").startswith("REFUSED")
    assert (work / "new.md").read_text() == "new\n"


def test_cat_of_a_git_bash_path_counts_as_a_read(tmp_path: Path) -> None:
    """``cat /c/.../a.py`` shows the file, so an Edit of it may follow."""
    work = _work_dir(tmp_path)
    (work / "a.py").write_text("x = 1\n")
    tools = UsefulTools(work_dir=str(work))
    _, git_bash = _spellings(work)
    out = tools.Bash(f"cat {quote(git_bash + '/a.py')}", "view")
    assert out.startswith("x = 1\n"), out  # (then the batching hint of a first short call)
    assert tools.Edit(str(work / "a.py"), "x = 1", "x = 2").startswith("Successfully")

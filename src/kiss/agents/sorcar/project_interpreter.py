# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The Python a project's commands run on, named in the Task Settings of every agent.

On 2026-11-11 twelve of fifty reviewers and 31 of 44 helpers reproduced
on the Python of a stray environment (3.14.7) what the fixers had tested
on the project's (3.13.5), and reported hangs the fixers could not see.
A fixer's result and its reviewer's are comparable only when both name
the interpreter they ran on: the harness names it to both.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from kiss.agents.sorcar import project_files
from kiss.agents.sorcar.useful_tools import _worktree_index
from kiss.core import user_context

#: How an interpreter is asked its version: on its own (``-I``) and without ``site``
#: (``-S``), so that it takes no module, at its start either, from the folder the daemon
#: runs in or from where the daemon's environment points it (``PYTHONPATH``).
_VERSION_PROBE = ("-I", "-S", "-c", "import sys; print(sys.version.split()[0])")

#: The version each interpreter answered with, by its path, beside the
#: revision its binary then had (:func:`_revision`).
_versions: dict[str, tuple[tuple[int, ...], str]] = {}


def project_interpreter(work_dir: str) -> str:
    """Return the Python of the project at *work_dir* as ``"<path> (Python X.Y.Z)"``.

    The project's Python is its environment's, else the ``python3`` (or
    ``python``) commands find on ``PATH``.  The environment of a work
    dir in a task worktree is the main checkout's ``.venv``, which the
    worktree shares; the worktree is the innermost one of the path, as
    :func:`~kiss.agents.sorcar.useful_tools.uv_in_worktree` reads it.
    Elsewhere, and where the main checkout has none (uv then builds
    the worktree its own), it is the nearest ``.venv`` at or above the
    work dir, no further up than the project's root (the nearest
    ``pyproject.toml``): the one a ``uv run`` typed there uses, unless
    the project is a member of a uv workspace, whose root is not
    looked for.

    A Python that another user of this machine can replace, the
    environment's or the one found on ``PATH``, is named and not run
    (:func:`_others_decide`): asking it for its version would start,
    for the owner, a program of somebody else's choosing.

    Args:
        work_dir: The work directory of the task.

    Returns:
        The interpreter's path and version, its path and why it was not
        run for its version, or ``""`` when no Python that runs is found.
    """
    here = Path(work_dir)
    real = here.resolve()
    i = _worktree_index(real.parts)
    projects = [] if i is None else [Path(*real.parts[:i])]
    for directory in (here, *real.parents):
        projects.append(directory)
        if (directory / "pyproject.toml").exists():
            break
    in_environment = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    pythons = {str(project / ".venv" / in_environment): project for project in projects}
    on_path = shutil.which("python3") or shutil.which("python")
    for python in dict.fromkeys((*pythons, on_path or "")):  # the main checkout's once
        if _others_decide(python):
            folder = pythons.get(python) or Path(python).parent
            why = project_files.OTHERS_WRITE.format(folder=folder)
            return f"{python} (not run for its version: {why})"
        version = _python_version(python)
        if version:
            return f"{python} (Python {version})"
    return ""


def _others_decide(python: str) -> bool:
    """Whether the binary *python* is there and another user's to replace.

    The daemon starts no program by itself that another user of this
    machine can write (:func:`kiss.agents.sorcar.project_files.others_write`).
    The question is the owner's: for a guest the daemon starts no
    program outside the sandbox at all, and this one is asked there as
    before, and refused.
    """
    return (
        user_context.current() is None
        and _revision(python) is not None
        and project_files.others_write(python)
    )


def _revision(python: str) -> tuple[int, ...] | None:
    """Return what tells the binary at *python* from one that replaced it: its device, inode,
    modification and change times and size (``None`` when there is no such binary)."""
    try:
        st = os.stat(python)
    except OSError:  # ``""`` when PATH has no Python
        return None
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)


def _python_version(python: str) -> str:
    """Ask the interpreter at *python* for its version (``""`` when it does not run).

    An answer is kept for as long as the binary keeps its revision (an
    environment rebuilt on another Python is asked again, also one whose
    binary kept its modification time), unless the binary was replaced
    while it was asked: the answer may then be the replacement's.  A
    failure is not kept, since the same binary may run the next time (a
    probe that timed out under load, a mode fixed since).  What the
    interpreter writes to stderr is not read, and an answer that is no
    text is a failure.  The interpreter is started in its own folder,
    which was asked about with it (:func:`_others_decide`), not in the
    daemon's: another user may be able to put a file into that one.
    Both are named by the way that was asked about, made absolute and
    otherwise as it is: a ``..`` taken out of it would lead elsewhere
    where a link stands before it.  Only the owner's answers are kept
    and read back: a guest is answered by its own call, which the
    daemon starts nowhere but in the guest's sandbox, never by what the
    owner's call learnt.
    """
    stamp = _revision(python)
    if stamp is None:
        return ""
    owner = user_context.current() is None
    kept = _versions.get(python) if owner else None
    if kept is not None and kept[0] == stamp:
        return kept[1]
    try:
        program = os.fspath(Path(python).absolute())
        probe = subprocess.run(
            [program, *_VERSION_PROBE], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, timeout=10, stdin=subprocess.DEVNULL, cwd=os.path.dirname(program),
        )
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
        return ""
    version = probe.stdout.strip() if probe.returncode == 0 else ""
    if version and owner and _revision(python) == stamp:
        _versions[python] = (stamp, version)
    return version

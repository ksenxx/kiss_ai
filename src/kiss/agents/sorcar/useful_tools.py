# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Useful tools for agents: file editing and bash execution."""

import bisect
import codecs
import collections
import contextvars
import difflib
import errno
import functools
import hashlib
import io
import json
import logging
import math
import mimetypes
import os
import posixpath
import queue
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from kiss.agents.sorcar.checkpoints import Checkpoints

# Whether the task's Stop or the tool panel's Stop of the call is set: the waits of the host
# and docker Bash tools poll it in 0.2 s slices, so either ends a command promptly.
from kiss.agents.sorcar.checkpoints import _stop_pressed as _stop_requested
from kiss.agents.sorcar.edit_guards import (
    HEREDOC_VERDICT,
    HeredocCopy,
    MechanicalEdit,
    edit_call,
    heredoc_copy,
    heredoc_guard,
    line_of,
    mechanical_edit,
    numbered_region,
    output_shows_file,
    preview,
    region_around_string,
    repo_read_key,
    rewrite_guard,
    shadow_command,
    shell_view_target,
)
from kiss.agents.sorcar.edit_matching import (
    nearest_region,
    reindent,
    tolerant_matches,
)
from kiss.agents.sorcar.fanout_guard import parse_tasks_json
from kiss.agents.sorcar.git_worktree import (
    _WORKTREE_SLUG_PREFIX,
    _WORKTREE_SUBDIR,
)
from kiss.agents.sorcar.shell_guards import refuse_or_lift
from kiss.agents.sorcar.shell_scan import (
    UV_VALUED_OPTIONS,
    TooDeepError,
    Word,
    bash_path,
    host_path,
    simple_commands,
    walks,
)
from kiss.core import guest, tool_interrupt, user_context
from kiss.core.config import DEFAULT_CONFIG, machine_home
from kiss.core.kiss_tmp import kiss_tmp_dir
from kiss.core.locked import locked_call
from kiss.core.models.model import (
    READ_TOOL_BINARY_MIME_TYPES,
    encode_binary_attachment,
    environ_without,
)
from kiss.core.processes import (
    _other_group_members,
    exit_status_unreaped,
    exited_unreaped,
    find_bash,
    kill_process_tree,
    popen_process_group,
    run_process_group,
)
from kiss.core.secret_redaction import StreamRedactor, _secrets, redact_secrets
from kiss.core.tool_verdict import (
    ToolRedirect,
    followup_result,
    parallel_bash_end_run,
    parallel_bash_veto,
    refusal_result,
)
from kiss.core.utils import unlink_waiting_for_holders

logger = logging.getLogger(__name__)

_MAX_BINARY_READ_BYTES = 20 * 1024 * 1024
_OUTLINE_SYMBOL_RE = re.compile(
    r"^\s*(?:"
    r"(?:async\s+)?def\s+\w+|class\s+\w+"  # Python
    r"|(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\*?\s+\w+|class\s+\w+)"  # JS/TS
    r"|(?:export\s+)?(?:const|let|var)\s+\w+\s*=\s*(?:async\s*)?(?:\([^)]*\)\s*=>|function\b)"
    r"|(?:pub\s+)?(?:fn|struct|enum|impl|trait)\s+\w+"  # Rust
    r"|func\s+(?:\([^)]*\)\s*)?\w+"  # Go
    r")"
)
_OUTLINE_HEADING_RE = re.compile(r"^#{1,6}\s+\S")
_MARKDOWN_SUFFIXES = frozenset({".md", ".markdown", ".mdx"})
_OUTLINE_MAX_ENTRIES = 400
_OUTLINE_MIN_ENTRIES = 5


def _worktree_index(parts: tuple[str, ...]) -> int | None:
    """Return the index of the worktree marker segment in *parts*.

    The kiss worktree layout is ``<repo>/<subdir>/<prefix><slug>/...``
    (see ``git_worktree``, which owns both constants and creates the
    directories).  Every path guard in this module needs the same scan,
    so it lives here once: duplicating the literals would let a rename
    in ``git_worktree`` silently turn all of them into dead code, and
    the agent would write straight into the user's main checkout.

    When *parts* runs through several nested worktrees (a repo that
    itself lives inside another repo's ``.kiss-worktrees/kiss_wt-*``
    directory, e.g. a project checked out under a kiss worktree, or
    the test suite running from inside one), the *innermost* marker
    is returned: the worktree closest to the path is the one whose
    parent repo the agent is actually working on.  Matching the
    outermost marker instead would make every guard in this module
    treat the outer checkout as "the" parent repo and silently skip
    remap/fallback for the nested one.

    Args:
        parts: ``Path.parts`` of the path (or work dir) to inspect.

    Returns:
        The largest index ``i`` such that ``parts[i]`` is the worktree
        subdir and ``parts[i + 1]`` is a worktree slug, or ``None``
        when *parts* does not run through a worktree.
    """
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == _WORKTREE_SUBDIR and parts[i + 1].startswith(_WORKTREE_SLUG_PREFIX):
            return i
    return None


def _stale_worktree_fallback(resolved: Path) -> Path | None:
    """If *resolved* lives under a now-deleted ``.kiss-worktrees/kiss_wt-*``
    directory, return the equivalent path with that worktree segment
    stripped (i.e. relative to the parent repo).

    Worktrees are torn down by ``commit_and_merge``, so a model that
    remembers a worktree path from earlier in the task ends up with a
    dangling path.  Returning the equivalent in-repo path lets the
    subsequent read succeed transparently.

    A worktree whose root directory still exists on disk is *live*,
    not stale: its working tree is authoritative for paths under it
    (it may have deleted or diverged from the parent repo's copy), so
    no fallback applies and ``None`` is returned.
    """
    parts = resolved.parts
    i = _worktree_index(parts)
    if i is None:
        return None
    if Path(*parts[: i + 2]).is_dir():
        return None
    return Path(*parts[:i], *parts[i + 2 :])


def remap_vanished_worktree(path: Path) -> Path:
    """Return *path*, or its parent-repo equivalent when *path* is missing
    because the ``.kiss-worktrees/kiss_wt-*`` worktree it lived in was
    torn down.

    A finished worktree task's ``work_dir`` keeps naming the removed
    worktree (the task-update side channel, ``run_agent`` sub-tasks
    and :func:`~kiss.agents.sorcar.relentless_agent.resolve_work_dir`
    all start from it).  Every caller that is about to ``mkdir`` or
    operate on such a directory must resolve it through this function
    first: creating the vanished directory resurrects an unregistered
    husk under ``.kiss-worktrees/`` that no cleanup ever removes and
    that disables :func:`_stale_worktree_fallback` for every later
    path under it.

    Nested worktrees (a repo checked out inside another repo's
    worktree) are peeled one level per pass, innermost first, until
    the path exists or no vanished worktree encloses it — stopping
    after one level would hand back a path inside the (also removed)
    outer worktree and resurrect that one instead.

    Args:
        path: An absolute path, possibly inside a vanished worktree.

    Returns:
        *path* when it exists or is not under a vanished worktree;
        otherwise the same path relative to the parent repo.
    """
    while not path.exists():
        fallback = _stale_worktree_fallback(path)
        if fallback is None:
            break
        path = fallback
    return path


def _active_worktree_remap(resolved: Path, work_dir: str | None) -> Path | None:
    """If *work_dir* lives inside a live ``.kiss-worktrees/kiss_wt-*`` worktree
    and *resolved* points to a file in the parent repo (outside any
    worktree), return the equivalent path *inside* the active worktree.
    Otherwise return ``None``.

    This is the symmetric inverse of :func:`_stale_worktree_fallback`:
    while a worktree is *live*, the agent's tool calls must operate on
    the worktree's working tree even when the model emits an absolute
    path that points at the parent repo.  Without this remap, an LLM
    that ignores the ``Work dir:`` hint and edits e.g.
    ``/abs/repo/README.md`` would mutate the user's main checkout,
    leave the worktree clean (so the framework's auto-commit finds
    nothing), and skip the squash-merge entirely — i.e. the
    "why didn't you run the last task in worktree and why didn't you
    commit the changes?" failure mode.

    The remap is structural — it only inspects path strings
    (``.kiss-worktrees/kiss_wt-*`` segments), so it works regardless
    of whether the worktree is currently registered with git.  The
    one exception is a worktree directory that no longer exists on
    disk (torn down by a concurrent cleanup/discard/merge): remapping
    into it would dead-end every Read/Edit ("File not found" for
    files that DO exist in the parent repo) and make Write resurrect
    a zombie worktree directory whose contents are never merged.  In
    that case no remap applies — mirroring the vanished-worktree
    fallback in ``UsefulTools._spawn``, which runs Bash commands from
    the parent repo root in the same situation.

    Args:
        resolved: An already-resolved absolute path the caller is about
            to read/write/edit.
        work_dir: The agent's working directory (usually inside the
            worktree).  May be ``None`` (no worktree → no remap).

    Returns:
        The remapped worktree-internal path, or ``None`` when no remap
        applies (no active worktree in *work_dir*, *resolved* is not
        under the parent repo, is already inside a worktree, or is a
        scratch file: the OS temp directory may lie in the parent repo).
    """
    if not work_dir:
        return None
    work_parts = Path(work_dir).resolve().parts
    i = _worktree_index(work_parts)
    if i is None:
        return None
    main_repo_parts = work_parts[:i]
    wt_root_parts = work_parts[: i + 2]
    if not Path(*wt_root_parts).is_dir():
        return None
    res_parts = resolved.parts
    if (
        len(res_parts) <= len(main_repo_parts)
        or res_parts[: len(main_repo_parts)] != main_repo_parts
        or _is_scratch_path(resolved, str(Path(*main_repo_parts)))
    ):
        return None
    tail = res_parts[len(main_repo_parts) :]
    if (tail and tail[0] == _WORKTREE_SUBDIR) or _worktree_index(tail) is not None:
        # Already inside a worktree: this one, or the worktree of a
        # repository nested under the parent repo (isolated on its own
        # by ``create_worktree(path)``).
        return None
    return Path(*wt_root_parts, *tail)


def _is_scratch_path(resolved: Path, work_dir: str | None) -> bool:
    """True when *resolved* is an agent scratch file: in the agents' temp directory
    (:func:`~kiss.core.kiss_tmp.kiss_tmp_dir`) or under the cron work directory.

    The system prompt sends every scratch file to the task's folder of that
    temp directory (a sub-agent's private folder is one of them) and cron
    runs keep their notes under ``$KISS_HOME/cron/work``.  Such files are
    rewritten from scratch by each session, so requiring a ``Read`` before
    overwriting one only costs a wasted step: all eleven read-before-write
    refusals in a 24 h audit were on such files.  No other path is scratch:
    a ``tmp`` directory of the work tree holds files like any other, and
    so does a *work_dir* that itself lies in the agents' temp directory (a
    clone a task made in its scratch dir and works in): its files are the
    work.
    """
    if resolved.is_relative_to((machine_home() / "cron" / "work").resolve()):
        return True
    temp_dir = kiss_tmp_dir()
    if not resolved.is_relative_to(temp_dir):
        return False
    root = Path(work_dir).resolve() if work_dir else None
    return root is None or not (root.is_relative_to(temp_dir) and resolved.is_relative_to(root))


def _absolutize(file_path: str, work_dir: str | None) -> str:
    """Anchor a bare relative path under *work_dir* before resolving.

    ``Path("README.md").resolve()`` uses the *host process's*
    ``os.getcwd()`` — not the agent's ``work_dir``.  When the agent
    is running inside a ``.kiss-worktrees/kiss_wt-*`` worktree but
    the host process was launched somewhere unrelated (e.g. the
    daemon's own home directory), a relative path emitted by the
    LLM would resolve to ``<unrelated>/README.md`` and bypass the
    worktree entirely — re-creating the original "task didn't run
    in worktree / no commit" failure mode.

    Joining the relative path under ``work_dir`` first makes the
    subsequent ``_active_worktree_remap`` (and the plain resolution)
    behave consistently regardless of host cwd.

    ``~``-prefixed paths are expanded to the user's home directory
    first (matching the shell semantics the Bash tool already has);
    without this, ``Write("~/notes.txt", ...)`` would silently create
    a directory literally named ``~`` under *work_dir*.  For a guest of
    the machine (:mod:`kiss.core.guest`) ``~`` is the guest's home, as
    it is for the guest's programs, not the home of the OS account.
    """
    ctx = user_context.current()
    if ctx is not None and (file_path == "~" or file_path.startswith("~/")):
        file_path = f"{ctx.home}{file_path[1:]}"
    try:
        p = Path(file_path).expanduser()
    except RuntimeError:
        p = Path(file_path)
    if p.is_absolute():
        return str(p)
    if not work_dir:
        return file_path
    return str(Path(work_dir) / p)


def resolve_tool_path(
    file_path: str,
    work_dir: str | None,
    exists: Callable[[Path], bool] | None = None,
) -> Path:
    """Resolve the path a file tool is about to operate on.

    Anchors *file_path* under *work_dir* (:func:`_absolutize`),
    resolves it, then applies the two worktree corrections in order:
    a path in the parent repo while *work_dir* is inside a live
    worktree is remapped into that worktree
    (:func:`_active_worktree_remap`); otherwise a path under a
    worktree that has since been torn down falls back to the parent
    repo, through every vanished layer of a nested one
    (:func:`remap_vanished_worktree`).

    Args:
        file_path: The path as given to the tool (relative, ``~`` or
            absolute).
        work_dir: The agent's working directory, or ``None``.
        exists: For tools that need the target to already exist
            (``Read``, ``Edit``): the fallback is taken only when
            *exists* fails for the resolved path and holds for the
            fallback.  ``None`` (``Write``, ``screenshot``) takes the
            fallback unconditionally so a vanished worktree is never
            resurrected by a ``mkdir``.

    Returns:
        The fully resolved path to operate on.
    """
    resolved = Path(_absolutize(file_path, work_dir)).resolve()
    remapped = _active_worktree_remap(resolved, work_dir)
    if remapped is not None:
        return remapped
    if exists is not None and exists(resolved):
        return resolved
    fallback = remap_vanished_worktree(resolved)
    if exists is not None and not exists(fallback):
        return resolved
    return fallback.resolve()


def _bash_parent_repo_guard(command: str, work_dir: str | None) -> str | None:
    """Refuse a Bash command that targets the parent repo's working tree.

    When the agent is running inside a ``.kiss-worktrees/kiss_wt-*``
    worktree, shell commands that hard-code an absolute path under
    the *parent* repo's working tree (e.g.
    ``echo X > /abs/repo/README.md``, ``sed -i ... /abs/repo/X``,
    ``rm /abs/repo/X``) silently mutate the user's main checkout,
    leave the worktree clean, and skip the framework's auto-commit
    — exactly the bug that prompted the worktree-path remap for
    Read/Write/Edit.  The Bash tool can't do a clean rewrite (shell
    strings are unstructured), so we refuse the command with an
    actionable error pointing the model at the worktree path.

    The guard only kicks in when:

    * ``work_dir`` is inside a live ``.kiss-worktrees/kiss_wt-*``
      worktree, and
    * the command literally contains the *parent-repo* absolute path
      prefix (not the worktree's prefix — that's a legitimate write
      inside the worktree), outside its ``.venv``: the shared
      environment's binaries (``<repo>/.venv/bin/pytest``) are how a
      worktree runs the project's tools (:func:`uv_in_worktree`).  A
      scratch file is not the repo's either (:func:`_is_scratch_path`;
      the OS temp directory may lie in the parent repo).

    Args:
        command: The Bash command line the model wants to run.
        work_dir: The agent's working directory.

    Returns:
        An actionable error string to return to the model in place
        of running the command, or ``None`` when the command is
        allowed to proceed.
    """
    for main_repo, wt_root in _worktree_roots(work_dir):
        pattern = re.escape(main_repo) + rf"(?={_PATH_SEPARATOR_CLASS}|{_PATH_END}|$)"
        for m in re.finditer(pattern, command, flags=_PATH_RE_FLAGS):
            hit = _path_at(m)
            if (
                Path(hit).is_relative_to(wt_root)
                or Path(hit).is_relative_to(Path(main_repo) / ".venv")
                or _is_scratch_path(Path(hit).resolve(), main_repo)
            ):
                continue
            if _worktree_index(Path(hit).parts[len(Path(main_repo).parts) :]) is not None:
                # The worktree of a repository nested under the parent
                # repo, isolated on its own: not the user's checkout.
                continue
            suggested = rewrite_parent_repo_paths(command, wt_root)
            return (
                f"Error: command references the parent-repo path "
                f"{hit!r}, which is outside the active worktree "
                f"{wt_root!r}.  Rewrite the command to use the "
                f"worktree path (or a path relative to it) so the "
                f"change is captured by the framework's auto-commit "
                f"and does not mutate the user's main checkout. "
                f"Copy this rewritten command as is: {suggested[:20000]}"
            )
    return None


def _path_at(match: re.Match[str]) -> str:
    """Return the whole path that starts with the repo root *match* found in a text."""
    text, end = match.string, match.end()
    while end < len(text) and not re.match(_PATH_END, text[end]):
        end += 1
    return text[match.start() : end]


def _worktree_roots(work_dir: str | None) -> list[tuple[str, str]]:
    """Return ``(main_repo, wt_root)`` for each spelling of an active worktree *work_dir*.

    Empty when *work_dir* is not inside a live ``.kiss-worktrees/kiss_wt-*``
    worktree.  Both the given and the resolved spelling are returned when
    they differ (symlinked checkouts).
    """
    if not work_dir:
        return []
    roots: list[tuple[str, str]] = []
    for wd_parts in (Path(work_dir).parts, Path(work_dir).resolve().parts):
        i = _worktree_index(wd_parts)
        if i is None:
            continue
        main_repo, wt_root = str(Path(*wd_parts[:i])), str(Path(*wd_parts[: i + 2]))
        if not os.path.isdir(wt_root):
            continue
        # Git bash on Windows accepts ``C:/repo`` as well as ``C:\repo``,
        # so both separator spellings are returned there (one on POSIX).
        for pair in (
            (main_repo, wt_root),
            (main_repo.replace(os.sep, "/"), wt_root.replace(os.sep, "/")),
        ):
            if pair not in roots:
                roots.append(pair)
    return roots


#: The ``uv`` subcommands that sync the project environment first.
_UV_SYNCING = frozenset({"sync", "run", "add", "remove"})
#: ``uv run`` flags after which the program word names a module of the
#: environment's Python, and ones that make it no program at all (a script
#: path, uv's own help or version).
_UV_MODULE_FLAGS = frozenset({"-m", "--module"})
_UV_NO_PROGRAM_FLAGS = frozenset({
    "-s", "--script", "--gui-script", "-h", "--help", "-V", "--version",
})
#: Where ``uv [global options] sync|run|add|remove`` starts in a command's text.
_UV_COMMAND = re.compile(
    r"(?<![\w./-])uv(?:[ \t]+[^ \t;&|\n]+)*?[ \t]+(sync|run|add|remove)(?=[ \t;&|\n]|$)")


def _after_uv_options(argv: list[str], index: int) -> int:
    """Return the index of the first word of ``argv`` from ``index`` on that is no option.

    An option in :data:`~kiss.agents.sorcar.shell_scan.UV_VALUED_OPTIONS`
    takes the next word with it, so ``uv --directory . run`` finds ``run``
    and ``uv run -p 3.12 pytest`` finds ``pytest``.
    """
    while index < len(argv) and argv[index].startswith("-"):
        index += 2 if argv[index] in UV_VALUED_OPTIONS else 1
    return index


#: Appended to the result of a ``uv run`` rewritten by :func:`uv_in_worktree`:
#: after it, so the result still opens with the status its readers look for
#: (``Error (exit code N):``, ``Error: Command timed out``; the coding SEA's
#: gate reads them, :mod:`kiss.agents.seas.coding.gate_readers`).
UV_REWRITTEN_NOTE = (
    "\nNote: the worktree has no environment of its own (it shares the main checkout's), "
    "so `uv run` ran as the environment's binary on the worktree's sources; run it so "
    "yourself next time: {command}"
)


def _uv_syncing_command(command: str) -> tuple[list[str], int, bool] | None:
    """The first ``uv sync|run|add|remove`` among *command*'s simple commands.

    Returns:
        ``(argv, at, wrapped)``: the command's words, the index of the
        subcommand and whether a wrapper (``timeout 5``, ``command``)
        precedes ``uv``, or ``None`` when no simple command is one
        (``uv`` in a quoted word or a here-document body is text, not a
        command).
    """
    for simple in simple_commands(command, None):
        words = simple.argv()
        argv = [word.text for word in words]
        at = _after_uv_options(argv, 1) if argv and argv[0] == "uv" else len(argv)
        if at < len(argv) and argv[at] in _UV_SYNCING:
            prefix = simple.words[:len(simple.words) - len(words)]
            return argv, at, any("=" not in word.text for word in prefix)
    return None


def _argvs(command: str) -> list[list[str]]:
    """Return the words of each simple command of *command*, assignments and wrappers dropped."""
    return [[word.text for word in simple.argv()] for simple in simple_commands(command, None)]


def _uv_run_rewritten(command: str, argv: list[str], at: int, environment: Path,
                      sources: str, wrapped: bool) -> str | None:
    """*command* with its first ``uv run PROGRAM`` replaced by the environment's binary.

    Args:
        command: The command text.
        argv: The words of its ``uv`` simple command (:func:`_uv_syncing_command`).
        at: The index of the subcommand in *argv*.
        environment: The main checkout's environment.
        sources: The ``PYTHONPATH=...`` prefix that puts the worktree's sources first.
        wrapped: Whether a wrapper precedes ``uv``; the prefix then opens
            with ``env``, which keeps the assignment one after ``timeout 5``.

    Returns:
        The rewritten command, or ``None`` when the rewrite is not
        unambiguous: a subcommand other than ``run``, an option with a
        value before or after ``run`` (``--directory x`` changes what
        runs where, ``--with x`` what is installed; flags such as ``-q``
        are dropped without harm), a flag after which the program word
        names no program of the environment (``--script``, ``--help``;
        ``-m MODULE`` runs as the environment's Python with ``-m``), a
        program the environment lacks, or a text in which no occurrence
        of the command's words rewrites exactly that command (the words
        inside an earlier quoted argument or here-document are text).
    """
    if argv[at] != "run":
        return None
    index = _after_uv_options(argv, at + 1)
    options = argv[1:at] + argv[at + 1:index]
    if any(o in UV_VALUED_OPTIONS or "=" in o or o in _UV_NO_PROGRAM_FLAGS for o in options):
        return None
    program = argv[index] if index < len(argv) else ""
    module = any(o in _UV_MODULE_FLAGS for o in options)
    if module and not re.fullmatch(r"[\w.]+", program):
        return None
    binary = environment / "bin" / (
        "python" if module or program in ("python", "python3") else program)
    if not program or not binary.is_file():
        return None
    replacement = ("env " if wrapped else "") + f"{sources} {shlex.quote(str(binary))}"
    run = [str(binary)]
    if module:
        replacement += f" -m {program}"
        run += ["-m", program]
    before = _argvs(command)
    position = before.index(argv)
    expected = before[:position] + [run + argv[index + 1:]] + before[position + 1:]
    for match in _UV_COMMAND.finditer(command):
        # The program's word in the text: the (index - at)-th after ``run``.
        words = list(re.finditer(r"\S+", command[match.end():]))
        if len(words) <= index - at - 1 or words[index - at - 1].group().strip("'\"") != program:
            continue
        end = match.end() + words[index - at - 1].end()
        rewritten = command[:match.start()] + replacement + command[end:]
        if _argvs(rewritten) == expected:
            return rewritten
    return None


def uv_in_worktree(command: str, work_dir: str | None) -> tuple[str | None, str, str]:
    """Rewrite or refuse a ``uv sync``/``run``/``add``/``remove`` run inside a worktree.

    A worktree shares the main checkout's environment (``.venv``) and has
    none of its own, so ``uv`` either builds it one (every dependency
    again, on whatever Python it finds newest) or, when
    ``UV_PROJECT_ENVIRONMENT`` or a ``.venv`` link names the main
    checkout's environment, installs the worktree as that environment's
    editable project, a path that is removed when the work is merged
    (the 2026-11-01 audit counted 19 ``check --full`` runs doing so).
    A ``uv run PROGRAM`` whose rewrite is unambiguous
    (:func:`_uv_run_rewritten`) runs as the main checkout's environment
    binary with the worktree's sources first on ``PYTHONPATH``, so a
    project script (``check``, ``pytest``, ``python``) runs on the
    worktree's code in the daemon's own environment, and the result says
    so (:data:`UV_REWRITTEN_NOTE`; the 2026-11-03 audit counted 6
    refusals whose rewritten command the agent then copied by hand).  Any
    other such ``uv`` command is refused naming what to run instead.

    This reads the command line only.  A ``uv`` run it cannot see (a
    script, a Makefile, a sub-process) is refused by uv itself where the
    worktree's ``.venv`` is a file
    (:meth:`~kiss.agents.sorcar.git_worktree.GitWorktreeOps.block_own_environment`).

    With no ``.venv`` in the main checkout there is no environment to
    share and no such file: the command runs as written, typed as in a
    script, and uv builds the worktree's own environment, its one Python.

    Args:
        command: The Bash command line the model wants to run.
        work_dir: The agent's working directory.

    Returns:
        ``(refusal, note, command)``: the refusal (``None`` when the
        command may run: it is not in a worktree, the main checkout has
        no environment, it runs no such ``uv`` command, or was
        rewritten), the note to append to the result (``""`` when
        nothing was rewritten) and the command to run.
    """
    roots = _worktree_roots(work_dir)
    if not roots:
        return None, "", command
    main_repo, wt_root = roots[0]
    environment = Path(main_repo) / ".venv"
    if not environment.is_dir():
        return None, "", command
    sources = "PYTHONPATH=" + shlex.quote(f"{wt_root}/src:{wt_root}/projects")
    binaries = shlex.quote(str(environment)) + "/bin"
    original = command
    while (found := _uv_syncing_command(command)) is not None:
        argv, at, wrapped = found
        rewritten = _uv_run_rewritten(command, argv, at, environment, sources, wrapped)
        if rewritten is None:
            return (
                f"REFUSED: `uv {argv[at]}` did NOT run: the worktree {wt_root!r} has no "
                f"environment of its own and shares the main checkout's ({environment}); a "
                f"sync from here would build the worktree one or re-point that environment's "
                f"editable install at the worktree, which is removed when the work is merged.  "
                f"Run the environment's binaries directly, with the worktree's sources first: "
                f"{sources} {binaries}/<program> ...  (the project check: "
                f"{sources} {binaries}/check --full --fix)."
            ), "", original
        command = rewritten
    if command == original:
        return None, "", command
    return None, UV_REWRITTEN_NOTE.format(command=command[:20000]), command


# Windows paths are case-insensitive, so the parent-repo guard must not be
# bypassable by re-casing ``C:\Repo`` as ``c:\repo`` (or ``C:\Répo`` as
# ``c:\répo``: NTFS folds non-ASCII letters too, so the folding is the
# full Unicode one — a guard may refuse too much, never too little).
# POSIX stays exact.  Likewise only Windows treats ``\`` as a separator.
_PATH_RE_FLAGS = re.IGNORECASE if sys.platform == "win32" else 0
_PATH_SEPARATOR_CLASS = r"[/\\]" if sys.platform == "win32" else "/"
# Characters that end a path inside a shell command or task text; shared by
# the parent-repo guard and the rewrite so the two never disagree on where
# a path stops.
_PATH_END = r"[\s'\";|&<>()`,:]"
# What a rewrite leaves under the parent repository, as the guard lets it
# through: another worktree, and the environment every worktree shares.
_KEPT_UNDER_REPO = (
    rf"{re.escape(_WORKTREE_SUBDIR)}|\.venv(?={_PATH_SEPARATOR_CLASS}|{_PATH_END}|$)"
)


def rewrite_parent_repo_paths(text: str, work_dir: str | None) -> str:
    """Rewrite absolute parent-repo paths in *text* to the active worktree's.

    Sub-agent tasks written by a parent running in a worktree kept
    naming files under the parent repository (134 refused Bash commands
    in the 7-day audit of 2026-09-19).  Every ``<main_repo>/...`` path
    that is not already inside a ``.kiss-worktrees`` directory becomes
    ``<wt_root>/...``; the bare repo path itself is rewritten too.
    A path under ``<main_repo>/.venv`` stays: that is the environment
    the worktree runs on (:func:`uv_in_worktree`), the worktree has
    none, and a brief that names its ``bin/pytest`` or its Python must
    reach the sub-agent as written (on 2026-11-12 six reviewers' briefs
    were rewritten onto a stray environment in the worktree, on another
    Python).  A scratch file stays too (:func:`_is_scratch_path`): the
    OS temp directory may lie in the repo, and a file the brief names
    in the caller's scratch dir is not in the worktree.

    The rewrite is textual: prose that deliberately names the parent
    repository ("do not touch <main_repo>") is rewritten too.  A parent
    that needs the child to act on the main checkout must say so
    without an absolute path (the worktree is the only tree a
    sub-agent's tools may modify anyway).

    Args:
        text: A task description or shell command.
        work_dir: The dispatching agent's working directory.

    Returns:
        *text* with the paths rewritten, or unchanged when *work_dir*
        is not inside a live worktree.
    """
    for main_repo, wt_root in _worktree_roots(work_dir):
        pattern = re.escape(main_repo) + rf"(?={_PATH_SEPARATOR_CLASS}|{_PATH_END}|$)"
        text = re.sub(
            pattern, functools.partial(_swap_root, wt_root=wt_root), text, flags=_PATH_RE_FLAGS
        )
    return text


def _swap_root(match: re.Match[str], wt_root: str) -> str:
    """Replace one matched repo root unless it names a worktree, the shared environment
    or a scratch file."""
    rest = match.string[match.end() :]
    if rest[:1] in ("/", "\\") and re.match(_KEPT_UNDER_REPO, rest[1:], flags=_PATH_RE_FLAGS):
        return match.group(0)
    if _is_scratch_path(Path(_path_at(match)).resolve(), match.group(0)):
        return match.group(0)
    return wt_root


def _suggest_close_path(resolved: Path, work_dir: str | None = None) -> str:
    """Return a ``Did you mean: …`` suffix for a missing file, or ``""``.

    Looks in *resolved*'s parent directory for the closest filename
    (case-insensitive) via :func:`difflib.get_close_matches`.  If the
    parent itself does not exist, walks upward to the nearest existing
    ancestor and suggests an entry from it.  A guest gets a suggestion
    only from a folder the guest may read (:func:`_folder_names`, with
    the run's *work_dir*).
    """
    parent = resolved.parent
    while parent != parent.parent and not parent.is_dir():
        parent = parent.parent
    if not parent.is_dir():
        return ""
    try:
        names = _folder_names(parent, work_dir)
    except OSError:  # a folder a guest may not read; else a permission edge case
        return ""
    matches = difflib.get_close_matches(resolved.name, names, n=1, cutoff=0.6)
    if not matches:
        lowered = {n.lower(): n for n in names}
        ci = difflib.get_close_matches(resolved.name.lower(), list(lowered), n=1, cutoff=0.6)
        if ci:
            matches = [lowered[ci[0]]]
    if matches:
        return f" Did you mean: {parent / matches[0]} ?"
    return ""


def _outline(file_path: str, total: int, chars: int, found: int, entries: list[str]) -> str | None:
    """Build the outline a whole-file ``Read`` of a long file returns.

    Args:
        file_path: The path as the model passed it (for the header).
        total: The file's lines.
        chars: The file's characters.
        found: Its definitions and headings.
        entries: The first :data:`_OUTLINE_MAX_ENTRIES` of them, each
            ``line: text`` (:func:`_scan_text`).

    Returns:
        The line count plus a ``line: symbol`` list of definitions and
        headings and how to read a range, or ``None`` when the file has
        too few recognisable symbols for an outline to be useful (the
        caller then returns the first window as before).
    """
    if found < _OUTLINE_MIN_ENTRIES:
        return None
    more = found - len(entries)
    return (
        f"{file_path}: {total:,} lines, {chars:,} chars. Too long to send "
        f"whole; outline of its {found} definitions/headings (line: text):\n"
        + "\n".join(entries)
        + (f"\n... {more} more entries" if more else "")
        + "\n\nRead a range with Read(file_path, start_line=N, max_lines=M), or "
        'locate text with Bash("grep -n PATTERN FILE").'
    )


_BASH: str | None = find_bash()

# Where a command reaches Git bash on Windows (:func:`_with_env`), and the script that runs
# it: the variable leaves the environment before the command starts.  No shell variable takes
# a copy: a bash that inherits ``allexport`` (``SHELLOPTS``) exports every variable it sets,
# to each program of the command.
_BASH_COMMAND_ENV = "KISS_BASH_COMMAND"
_RUN_BASH_COMMAND_ENV = f'eval "unset {_BASH_COMMAND_ENV};" "${_BASH_COMMAND_ENV}"'


def _popen_kwargs(command: str) -> dict[str, Any]:
    """Return Popen kwargs appropriate for the current platform.

    Invokes bash directly wherever it is found (the tool is ``Bash``:
    ``shell=True`` runs ``/bin/sh``, dash on Debian, which expands no
    braces and has no arrays); on Unix without bash, falls back to the
    platform shell, on Windows without Git bash to PowerShell.  Spawn
    with :func:`popen_process_group` so :func:`kill_process_group` can
    stop the child together with everything it spawned.

    Args:
        command: The command string to execute.

    Returns:
        Dict of keyword arguments for ``subprocess.Popen``.
    """
    if _BASH:
        return {"args": [_BASH, "-c", command]}
    if sys.platform != "win32":  # pragma: no cover — a host without bash
        return {"args": command, "shell": True}
    ps = shutil.which("pwsh") or shutil.which("powershell") or "powershell"  # pragma: no cover
    return {"args": [ps, "-NoProfile", "-Command", command]}


def _with_env(popen_kwargs: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
    """Return *popen_kwargs* (:func:`_popen_kwargs`) with *env* as the command's environment.

    On Windows Git bash gets the command in :data:`_BASH_COMMAND_ENV` of
    that environment, not as an argument: its MSYS runtime cuts an
    argument at 8,186 characters and drops one backslash of every two in
    it before bash runs what is left.
    """
    args = popen_kwargs["args"]
    if sys.platform == "win32" and args[:2] == [_BASH, "-c"]:  # pragma: no cover — Windows
        env = {**env, _BASH_COMMAND_ENV: args[2]}
        args = [_BASH, "-c", _RUN_BASH_COMMAND_ENV, *args[3:]]  # $0, $1... of a probe
    return {**popen_kwargs, "args": args, "env": env}


def _truncate_output(output: str, max_chars: int, spilled_to: str = "", dropped: int = 0) -> str:
    """Return *output* cut to *max_chars*: its head and tail around a marker.

    A stored secret is replaced by its variable's name before the cut
    (:func:`~kiss.core.secret_redaction.redact_secrets`): a cut inside
    one would leave a part of the value that no later pass recognises.

    Args:
        output: The full text, or its head and tail when *dropped*.
        max_chars: Characters kept, marker included.
        spilled_to: Path of the file holding the full text (named in
            the marker so the model can grep it), ``""`` when none.
        dropped: Characters already missing between the head and the
            tail of *output* (see :class:`_Capture`); at most
            *max_chars* of each end may be kept then.
    """
    output = redact_secrets(output)
    total = len(output) + dropped
    if total <= max_chars:
        return output
    where = f"; full output ({total} chars) in {spilled_to}" if spilled_to else ""
    worst_msg = f"\n\n... [truncated {total} chars{where}] ...\n\n"
    if max_chars < len(worst_msg):
        return output[:max_chars]
    remaining = max_chars - len(worst_msg)
    head = remaining // 2
    tail = remaining - head
    msg = f"\n\n... [truncated {total - head - tail} chars{where}] ...\n\n"
    if tail:
        return output[:head] + msg + output[-tail:]
    return output[:head] + msg


def _redacted_start(text: str) -> str:
    """Return *text*, the start of something longer, with its secrets replaced, ready to be cut.

    An end of *text* that may be the start of a secret of the caller's
    own whose rest was not read is left out, the way a
    :class:`~kiss.core.secret_redaction.StreamRedactor` holds it back:
    what is returned shows no part of a secret of the caller's own, cut
    where it may be.  The start of somebody else's secret is left in
    (see :mod:`kiss.core.secret_redaction`).
    """
    shown: list[str] = []
    StreamRedactor(shown.append).feed(text)
    return "".join(shown)


_CAPTURE_CHARS = 1_000_000
"""Characters of each end of a command's output kept once it passes twice this."""
_READ_CHARS = 1 << 16
"""The longest piece of output read at once: a longer line arrives in pieces."""
_QUEUED_PIECES = 64
"""Pieces of output a reader thread may read ahead of the thread taking them."""


class _Capture:
    """The combined output of a command, bounded in memory.

    All of it is kept until it passes twice :data:`_CAPTURE_CHARS`; from
    then on only the first :data:`_CAPTURE_CHARS` and (to the piece) the
    last :data:`_CAPTURE_CHARS` stay.  Once the output passes
    *spill_after* characters (at the latest when the first piece is
    dropped) and *new_spill* gives a file, the whole output goes on to
    that file as it arrives, so it can still be grepped.  A result cut
    to its budget (:func:`_truncate_output`) needs no more than what is
    kept.

    Attributes:
        dropped: Characters left out between the kept head and tail.
        spilled_to: The file holding the whole output, as shown to the
            model; ``""`` when there is none.
    """

    def __init__(
        self,
        spill_after: int = 0,
        new_spill: Callable[[], tuple[str, Path] | None] | None = None,
    ) -> None:
        """Start empty.

        Args:
            spill_after: Characters of output that fit without a spill
                file.
            new_spill: Returns the shown and the real path of a new spill
                file, ``None`` when there is no directory for one; ``None``
                keeps no spill file.
        """
        self._spill_after = min(spill_after, 2 * _CAPTURE_CHARS)
        self._new_spill = new_spill
        self._head = ""
        self._tail: collections.deque[str] = collections.deque()
        self._tail_chars = 0
        self._file: IO[str] | None = None
        self.dropped = 0
        self.spilled_to = ""

    def append(self, piece: str) -> None:
        """Add the next *piece* of output."""
        self._tail.append(piece)
        self._tail_chars += len(piece)
        if self._file is not None:
            self._write(piece)
        elif self._new_spill is not None and self._tail_chars > self._spill_after:
            self._start_spill(self._new_spill)
        if self._head:
            self._trim()
        elif self._tail_chars > 2 * _CAPTURE_CHARS:
            whole = "".join(self._tail)
            self._head = whole[:_CAPTURE_CHARS]
            self._tail = collections.deque([whole[_CAPTURE_CHARS:]])
            self._tail_chars -= _CAPTURE_CHARS

    def text(self) -> str:
        """Return the output kept: all of it, or its head and tail when :attr:`dropped`."""
        return self._head + "".join(self._tail)

    def close(self) -> None:
        """Close the spill file, if one was started; a failed close gives it up."""
        if self._file is None:
            return
        try:
            self._file.close()
        except OSError:
            self.spilled_to = ""
        self._file = None

    def _trim(self) -> None:
        """Drop the oldest pieces of the tail that are not among its last characters."""
        while self._tail_chars - len(self._tail[0]) >= _CAPTURE_CHARS:
            piece = self._tail.popleft()
            self._tail_chars -= len(piece)
            self.dropped += len(piece)

    def _start_spill(self, new_spill: Callable[[], tuple[str, Path] | None]) -> None:
        """Open the one spill file *new_spill* gives and write the output so far to it.

        Runs once, before anything is dropped, so the file gets the
        whole output.
        """
        self._new_spill = None
        spill = new_spill()
        if spill is None:
            return
        shown, path = spill
        try:
            self._file = _open_own(path, "w", encoding="utf-8", errors="replace", newline="")
        except OSError:
            return
        self.spilled_to = shown
        self._write("".join(self._tail))

    def _write(self, text: str) -> None:
        """Append *text* to the spill file; a failed write gives the file up (no longer whole)."""
        assert self._file is not None
        try:
            self._file.write(text)
        except OSError:
            self.close()
            self.spilled_to = ""


def _drain_stdout(
    stdout: IO[str], out_queue: queue.Queue[str | None], abandoned: threading.Event,
) -> None:
    """Reader thread of :meth:`UsefulTools._bash_streaming`: queue *stdout*, then ``None``.

    Lines are queued as they arrive, a line longer than
    :data:`_READ_CHARS` in pieces of that size.  *out_queue* is bounded,
    so a command that prints faster than its output is taken waits on
    the pipe instead of filling memory.  Once *abandoned* is set nobody
    takes from the queue any more: the rest is read and dropped, so a
    child still holding the inherited pipe never blocks on it.  The
    reader is the pipe's only user, so it owns the close: EOF means
    every writer let go, whether the caller is still waiting or
    returned (abandoned) long ago.
    """
    try:
        for piece in iter(functools.partial(stdout.readline, _READ_CHARS), ""):
            _put_unless_abandoned(out_queue, piece, abandoned)
    finally:
        try:
            stdout.close()
        except Exception:
            logger.debug("stdout close failed", exc_info=True)
        _put_unless_abandoned(out_queue, None, abandoned)


def _put_unless_abandoned(
    out_queue: queue.Queue[str | None], item: str | None, abandoned: threading.Event,
) -> None:
    """Put *item* on the bounded *out_queue*, waiting for room until *abandoned* is set."""
    while not abandoned.is_set():
        with suppress(queue.Full):
            out_queue.put(item, timeout=0.2)
            return


def _edit_pairs(edits: str) -> list[tuple[str, str, bool]] | str:
    """Parse the ``edits`` JSON list of an Edit call into ``(old, new, replace_all)`` triples.

    Returns the error text instead when the JSON is not a non-empty
    list of objects with string ``old_string`` and ``new_string``, or
    when a ``replace_all`` is neither a boolean nor left out (read by
    its truth, the string ``"false"`` replaced every occurrence).
    """
    try:
        items = json.loads(edits)
    except (ValueError, RecursionError) as e:  # RecursionError: nested past the decoder's depth
        return f"Error: edits must be a JSON list of objects: {e}"
    if not isinstance(items, list) or not items:
        return "Error: edits must be a non-empty JSON list of objects"
    pairs: list[tuple[str, str, bool]] = []
    for index, item in enumerate(items, 1):
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("old_string"), str)
            or not isinstance(item.get("new_string"), str)
        ):
            return (
                f"Error: edit {index} must be an object with string old_string and new_string"
            )
        every = item.get("replace_all", False)
        if not isinstance(every, bool):
            return f"Error: edit {index}: replace_all must be true or false"
        pairs.append((item["old_string"], item["new_string"], every))
    return pairs


def _crlf_edit(old: str, new: str, crlf: bool) -> tuple[str, str]:
    """Return *old* and *new* with CRLF line ends when the file has them (*crlf*), *old* none.

    ``Read`` shows a CRLF file with LF line ends, so an edit written from
    its output is matched (and its new text written) as if it had been
    written with CRLF.  Other edits are returned unchanged.
    """
    if crlf and "\r\n" not in old:
        return old.replace("\n", "\r\n"), new.replace("\r\n", "\n").replace("\n", "\r\n")
    return old, new


def _changed_part(old: str, new: str) -> tuple[int, int, str]:
    """Return what replacing *old* by *new* changes: ``(offset, replaced length, new text)``.

    The lines the two texts share at their start and at their end are
    left out: a model quotes unchanged lines around its change to make
    ``old_string`` unique, and the Edit's report shows the lines that
    differ.  A line is shared at the start only when a newline ends it
    in both texts (the last line of a text goes on with whatever
    follows it in the file).
    """
    olds, news = old.split("\n"), new.split("\n")
    shorter = min(len(olds), len(news))
    head = 0
    while head < shorter - 1 and olds[head] == news[head]:
        head += 1
    tail = 0
    while tail < shorter - head and olds[-1 - tail] == news[-1 - tail]:
        tail += 1
    offset = sum(len(line) + 1 for line in news[:head])
    cut = sum(len(line) + 1 for line in news[len(news) - tail:]) - 1 if tail else 0
    return offset, len(old) - offset - cut, new[offset:len(new) - cut]


def _moved_by_later_edit(
    spans: list[tuple[int, int]], starts: list[int], old_len: int, new_len: int,
) -> list[tuple[int, int]]:
    """Return an earlier edit's ``(begin, end)`` spans as a later edit leaves them.

    The later edit replaced *old_len* characters at each of *starts*
    (ascending, non-overlapping) with *new_len* others.  A span below
    an occurrence moves by the occurrence's net length.  One an
    occurrence overlaps grows to hold the replacement too, so the lines
    of the earlier edit that are left stay in its report; one swallowed
    whole is the replacement that stands there.
    """
    shift = new_len - old_len
    moved: list[tuple[int, int]] = []
    for begin, end in spans:
        above = bisect.bisect_right(starts, begin - old_len)  # occurrences that end by begin
        below = bisect.bisect_left(starts, end)  # index of the first that starts at or after end
        if above < below:
            begin = min(begin, starts[above])
            end = max(end, starts[below - 1] + old_len) + shift * (below - above)
        moved.append((begin + shift * above, end + shift * above))
    return moved


# An Edit's report shows what the first occurrences of a ``replace_all`` changed and counts
# the others: of the 533 replacements of several occurrences recorded from 2026-12-05 to
# 12-19, 518 had 20 or fewer, and the one of 173 would have printed 48,000 characters.
_REPORTED_OCCURRENCES = 20


def _shown_lines(content: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return the line ranges of *content* an Edit's report shows for the *spans* it changed.

    Each span's lines (those of *spans* in file order) with the two
    before and the two after them, up to the file's last line; ranges
    that overlap or touch are one.
    """
    last_line = content.count("\n") + (not content.endswith("\n"))
    shown: list[tuple[int, int]] = []
    for begin, end in spans:
        start = max(1, line_of(content, begin) - 2)
        stop = min(line_of(content, max(begin, end - 1)) + 2, last_line)
        if shown and start <= shown[-1][1] + 1:
            shown[-1] = (shown[-1][0], max(shown[-1][1], stop))
        else:
            shown.append((start, stop))
    return shown


def _nearest(content: str, old: str) -> str:
    """Name the region of *content* closest to a not-found *old* string, numbered; ``""`` for none.

    Appended to the Edit's not-found error (:func:`nearest_region`), so
    the next Edit can quote the region verbatim without a Read: its
    lines are shown as Read shows them, a ``\\r\\n`` as ``\\n`` and any
    other ``\\r`` as it is.
    """
    region = nearest_region(content, old)
    if region is None:
        return ""
    first, last, text = region
    lines = text.replace("\r\n", "\n").removesuffix("\n").split("\n")
    numbered = "\n".join(f"{number:5d} | {line}" for number, line in enumerate(lines, first))
    return (
        f" The closest region is lines {first}-{last}:\n{numbered}\n"
        "Re-issue the Edit with the exact text of those lines as old_string."
    )


_LOG_SCAN_BYTES = 8_000_000
"""The most of a job log ``bash_job(until=...)`` searches (its end, when the log is longer)."""


_LINE_BREAK = re.compile(rb"\r\n|[\r\n]")


def _read_end_bytes(path: Path, max_bytes: int, lead: int = 0) -> tuple[bytes, bytes]:
    """Return the last *max_bytes* of *path* from the first line start in them, after their lead.

    When the read starts mid-file the partial first line is dropped: a
    line starts after ``\\n``, ``\\r\\n`` or a lone ``\\r`` (a progress
    bar rewrites one line for a whole run).  A window holding no line
    start at all is the end of one line and is kept as such, so a log
    of one long line is not reported as empty.  Its lead, the first
    value, is what that line holds before the window, as far back as
    *lead* bytes and one; a window that begins a line has none.  Bytes
    appended after the size was taken (a job log grows) are not read.

    Raises:
        OSError: When the file cannot be read.
    """
    with _open_own(path, "rb") as f:
        size = f.seek(0, os.SEEK_END)
        start = max(0, size - max_bytes)
        first = max(0, start - 1 - lead)
        f.seek(first)
        data = f.read(size - first)
    if start == 0:
        return b"", data
    # One byte before the window tells whether the window starts
    # on a line boundary (that byte is a line break) or mid-line.
    before = start - 1 - first
    line_break = _LINE_BREAK.search(data, before)
    if line_break:
        return b"", data[line_break.end():]
    return _LINE_BREAK.split(data[: before + 1])[-1], data[before + 1 :]


def _log_matches(log_path: Path, pattern: re.Pattern[str]) -> bool:
    """Return whether *pattern* occurs in the job log at *log_path* (unreadable = no).

    A log of at most :data:`_LOG_SCAN_BYTES` is searched whole, so an
    anchored or multi-line pattern (``^READY``, ``START[\\s\\S]*END``)
    keeps its meaning; a longer one only in its last
    :data:`_LOG_SCAN_BYTES`, from a line start (where ``\\A`` then
    matches).  The wait scans once a second: rereading a log of
    gigabytes each time would hold that much of the daemon's memory
    and delay a Stop.
    """
    try:
        end = _read_end_bytes(log_path, _LOG_SCAN_BYTES)[1]
    except OSError:
        return False
    return pattern.search(end.decode("utf-8", errors="replace")) is not None


def _match_log_until(log_path: str, pattern: str) -> None:
    """Return once the job log at *log_path* matches *pattern*, scanning it once a second.

    The body of the matcher's search worker: a pattern that backtracks
    for minutes (``(a+)+$`` on a long line, the 2026-11-04 audit) holds
    the GIL for as long in whichever process searches, so the search
    runs in a child the wait kills at its deadline or a Stop instead of
    on the task thread.  Nothing in this process can end it meanwhile
    (no thread gets the GIL back during the search): its supervisor
    (:data:`_SUPERVISE_LOG_MATCHER`) kills it once the daemon is gone.
    """
    compiled = re.compile(pattern)
    while not _log_matches(Path(log_path), compiled):
        time.sleep(1.0)


# The matcher's supervisor, a ``python -c`` body (light: no kiss import): starts the search
# worker its arguments name, exits with the worker's status, and kills the worker at end of
# file on its stdin, a pipe whose only write end the daemon holds (non-inheritable, and the
# daemon never forks), so the worker dies with the daemon on every platform, however long its
# search holds the GIL.  Each Stop route ends both at once through the process group.  The
# worker is killed as well when this process ends early (no thread to watch its stdin with).
_SUPERVISE_LOG_MATCHER = """
import os, subprocess, sys, threading
worker = subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL)
def kill_at_eof():  # os.read: sys.stdin's buffer lock would deadlock the exit below
    try:
        while os.read(0, 4096):
            pass
    finally:
        worker.kill()
try:
    threading.Thread(target=kill_at_eof, daemon=True).start()
    status = worker.wait()
finally:
    worker.kill()
    worker.wait(5)
sys.exit(status)
"""


# The one-shot search worker of an ``until`` poll (:func:`_searched`): exits 0
# when the file its first argument names matches the pattern its second names, 1 when not.
# No kiss import: it starts once per run of the poll.
_SEARCH_FILE_ONCE = (
    "import re, sys; sys.exit(0 if re.search(sys.argv[2], open(sys.argv[1], encoding='utf-8', "
    "errors='surrogatepass').read()) else 1)"
)


def _start_log_matcher(
    log_path: Path, until: re.Pattern[str], once: bool = False,
) -> subprocess.Popen:
    """Start the matcher: a child that exits 0 once the job log at *log_path* matches *until*.

    The child is the supervisor (:data:`_SUPERVISE_LOG_MATCHER`) of the
    worker that searches (:func:`_match_log_until`; with *once*,
    :data:`_SEARCH_FILE_ONCE`, which searches the file as it is and
    exits 1 when it does not match), in one process group with it, so
    :func:`kill_process_tree` ends both; its stdin is a pipe from this
    process, whose death ends both as well.
    """
    search = _SEARCH_FILE_ONCE if once else (
        "import sys; from kiss.agents.sorcar.useful_tools import _match_log_until; "
        "_match_log_until(*sys.argv[1:])"
    )
    # A guest's matcher searches in the guest's sandbox (for the owner the
    # command and the environment stay as they are): the pattern is the
    # guest's and the log lies where the guest's programs write, so an
    # unconfined search of a link put in the log's place would tell, match by
    # match, what a file of the owner holds.  The worker imports this module
    # from where the daemon does, and neither interpreter takes a module from
    # the working directory (-P; ``python -c`` looks there first): the owner's
    # matcher runs unconfined, in a folder that the owner may share with a
    # user of the machine.
    python_path = os.environ.get("PYTHONPATH")
    argv, env = _sandboxed(
        [sys.executable, "-P", "-c", _SUPERVISE_LOG_MATCHER]
        + [sys.executable, "-P", "-c", search, str(log_path), until.pattern],
        "",
        extra_env={} if python_path is None else {"PYTHONPATH": python_path},
    )
    return popen_process_group(
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )


def _exits_within(process: subprocess.Popen, seconds: float) -> bool:
    """Return whether *process* exits within *seconds*, without reaping it.

    ``Popen.wait(timeout)`` with the reap left out (the same poll, its
    sleeps doubling from 1 ms to 50 ms): the exited leader keeps its
    pid, so the thread that owns it can still signal its group by that
    number (:func:`kill_process_group` documents the pid-reuse hazard
    of signalling a reaped leader).
    """
    deadline = time.monotonic() + seconds
    delay = 0.0005
    while not exited_unreaped(process):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        delay = min(delay * 2, remaining, 0.05)
        time.sleep(delay)
    return True


def _run_log_matcher(
    start: Callable[[], subprocess.Popen],
    done: threading.Event,
    stops: list[threading.Event],
    deadline: float,
    matched: threading.Event,
    failed: list[str],
) -> None:
    """Own the matcher child of one wait: *start* it, set *matched* if it exits 0, end it in time.

    Runs on a daemon thread per wait.  The waiting task thread cannot
    own the child itself: the runner's Stop lands at any check point of
    its bytecode, including inside ``Popen`` after the fork and right
    after :func:`_start_log_matcher` returned, before a handle a
    ``finally`` could kill is bound (R1 of the 2026-11-04 review).  This
    thread receives no injection, and *done*, which the wait's
    ``finally`` sets, exists before the child does.  A Stop landing at
    that ``finally``'s first statement skips the whole cleanup, *done*
    included (R2 of the review), so the child is ended as well once one
    of *stops* fires (the task's stop event and the tool call's
    interrupt event, thread-local and so captured by the waiting
    thread) or *deadline* (``time.monotonic``, the wait's own) passes.
    The child's whole group is killed while the child is still
    unreaped (:func:`kill_process_group` documents the pid-reuse hazard
    of signalling a reaped leader), also when the child ended on its
    own (a supervisor killed from outside leaves its worker in the
    group), and the child is reaped here.  A launch that fails (the
    daemon at its process or descriptor limit, an argument ``Popen``
    refuses) is reported through *failed*, and so is a child that
    ended on its own without a match (a wait's worker searches until
    it matches: it crashed, or its supervisor was killed), so the wait
    ends with an error instead of running to its deadline with no search.
    The child's exit is seen as it happens (:func:`_exits_within` in
    0.2 s slices, between which *done*, *stops* and *deadline* are
    checked): an ``until`` poll searches once per run, and a run that
    waited out a 0.2 s tick for its verdict added that much to every poll.
    """
    try:
        process = start()
    except (OSError, ValueError) as e:
        failed.append(str(e))
        return
    exited = False
    try:
        while not exited and time.monotonic() < deadline and not done.is_set():
            if any(stop.is_set() for stop in stops):
                break
            exited = _exits_within(process, 0.2)
    finally:
        kill_process_tree(process)
        status = process.wait()
        assert process.stdin is not None  # the lifeline: closed here, not by the collector
        process.stdin.close()
        if status == 0:
            matched.set()
        elif exited:
            failed.append(f"it exited with status {status} before a match")


def _search_output(
    output: str,
    regex: re.Pattern[str],
    done: threading.Event,
    stops: list[threading.Event],
    deadline: float,
    matched: threading.Event,
) -> None:
    """Search *output* for *regex* in a matcher child, owning the spool file it reads.

    The helper thread of :func:`_searched`: the output is
    spooled to a temporary file, the one-shot matcher
    (:func:`_start_log_matcher` with ``once``) is run on it as
    :func:`_run_log_matcher` runs a wait's, and the file is removed
    here, on a thread no Stop injection reaches, so a Stop landing
    anywhere in the task thread's frame leaves no file behind.  A
    spool that cannot be made is a search that found nothing, as a
    matcher that cannot be launched is: this thread may outlive a
    stopped task, and a guest's spool is in the guest's home, which
    takes no file once the guest's store is sealed.

    Args:
        output: The text to search.
        regex: The pattern.
        done: Set by the task thread when it stops waiting.
        stops: The events that end the search early.
        deadline: ``time.monotonic`` time at which the search is ended.
        matched: Set when the child found a match.
    """
    try:
        path, spool = _new_spool()
    except OSError:
        logger.debug("Exception caught", exc_info=True)
        return
    start = functools.partial(_start_log_matcher, path, regex, True)
    try:
        with spool:
            spool.write(output)
        # Nothing reads the reasons: a matcher that could not be launched is a search that
        # found nothing, and an exit without a match is the one-shot worker's verdict.
        _run_log_matcher(start, done, stops, deadline, matched, [])
    finally:
        path.unlink(missing_ok=True)


def _searched(
    pattern: re.Pattern[str], output: str, deadline: float, cancel: threading.Event | None,
) -> bool:
    """Return whether *pattern* occurs in *output*: a child's search, ended at *deadline* or a Stop.

    A pattern that backtracks for minutes (``(a+)+$`` on a long line)
    holds the GIL of whichever process searches (:func:`_match_log_until`),
    so the search runs in the matcher child of ``bash_job``'s wait
    (one-shot: the output goes to a file the worker reads once), owned
    by a helper thread (:func:`_search_output`) that ends it at
    *deadline*, on *cancel* or on the tool call's interrupt, while this
    thread waits in slices a Stop can land in.  A search ended that way
    counts as no match: the poll of the host and docker ``Bash`` tools
    ends there anyway.
    """
    done, matched = threading.Event(), threading.Event()
    stops = [
        event for event in (cancel, tool_interrupt.current_tool_interrupt_event())
        if event is not None
    ]
    # The search is for whoever this thread works for: a guest's runs in the guest's sandbox.
    owner = threading.Thread(
        target=user_context.run_in,
        args=(
            user_context.current(), _search_output,
            output, pattern, done, stops, deadline, matched,
        ),
        daemon=True,
    )
    try:
        tool_interrupt.call_without_injection(owner.start)
        while owner.is_alive():
            owner.join(0.2)
    finally:
        done.set()
    return matched.is_set()


def _until_pattern(until: str) -> re.Pattern[str] | str:
    """Compile the ``until`` regex of a poll or a wait, or return the ``Error:`` text refusing it.

    Refused like a pattern that does not compile is one that cannot be
    a program argument of the matcher child (:func:`_start_log_matcher`):
    it holds a NUL, or a character the file-system encoding has no
    bytes for (a lone surrogate).  ``Popen`` raised on those before the
    fork, so nothing was searched and the call ran to its deadline.
    A repeat count past what the compiler holds (``OverflowError``) and
    nesting past what its parser recurses into (``RecursionError``) do
    not compile either: both raised out of the tool.
    """
    try:
        encoded = until.encode("utf-8")
        if b"\0" in encoded:
            raise ValueError("embedded null byte")
        return re.compile(until)
    except (re.error, ValueError, OverflowError, RecursionError) as e:
        return f"Error: until is not a valid regular expression: {e}"


FOREGROUND_SLEEP_MAX_SECONDS = 30
# A literal ``sleep`` operand: a number with GNU sleep's optional unit suffix.  Its digits
# are the ASCII ones: ``\d`` took those of any script, which sleep rejects.
_SLEEP_OPERAND = re.compile(r"([0-9]+(?:\.[0-9]*)?|\.[0-9]+)([smhd]?)")
_SLEEP_UNIT_SECONDS = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}


def _sleep_seconds(operands: list[Word]) -> float:
    """Return how long ``sleep`` waits for *operands*: the sum of the literal ones, as GNU sleep.

    ``inf``/``infinity`` is forever; an operand only the shell knows
    (``"$N"``) or that sleep rejects counts as nothing.
    """
    total = 0.0
    for word in operands:
        if not word.literal:
            continue
        if word.text.lower() in ("inf", "infinity"):
            return math.inf
        match = _SLEEP_OPERAND.fullmatch(word.text)
        if match:
            total += float(match[1]) * _SLEEP_UNIT_SECONDS[match[2]]
    return total


def long_sleep(command: str, limit: float) -> float | None:
    """Return the seconds of the first ``sleep`` of *command* longer than *limit*, if any.

    Every ``sleep`` the shell runs counts (read with
    :func:`~kiss.agents.sorcar.shell_scan.simple_commands`: in a loop,
    a substitution, behind ``nohup``), with GNU sleep's ``s``/``m``/
    ``h``/``d`` suffixes and the sum of its operands.  A ``sleep N &``
    counts too: the child keeps the call's output pipe, so the call
    blocks until the sleep ends all the same.  Text that only mentions
    a sleep (quoted, a here-document body outside its substitutions)
    does not.

    Args:
        command: The shell command text.
        limit: Seconds a sleep may take without counting.
    """
    for simple in simple_commands(command, None):
        if simple.program() == "sleep":
            seconds = _sleep_seconds(simple.argv()[1:])
            if seconds > limit:
                return seconds
    return None


def sleep_guard(command: str) -> str | None:
    """Refuse a ``sleep`` longer than :data:`FOREGROUND_SLEEP_MAX_SECONDS` (:func:`long_sleep`).

    A long sleep is a polling turn: the model pays a full step to wait.
    The wait belongs in ``bash_job(action="wait", until=<regex>,
    timeout_seconds=N)``, which blocks server-side at no step cost; the
    refusal names that call and the sleep's own length.

    Args:
        command: The shell command text.
    """
    seconds = long_sleep(command, FOREGROUND_SLEEP_MAX_SECONDS)
    return None if seconds is None else sleep_refusal(seconds)


def sleep_refusal(seconds: float, job_id: str = "") -> str:
    """Return the refusal of a foreground sleep of *seconds*, naming the wait to make instead.

    Args:
        seconds: The sleep's length (``inf`` for ``sleep infinity``).
        job_id: The id of a running background job to wait on, or ``""``.
    """
    shown = "infinity" if math.isinf(seconds) else f"{seconds:.10g}s"
    wait = f"{min(seconds, 3600):.10g}"
    return (
        f"REFUSED: the Bash call did NOT run: a foreground sleep of {shown} "
        "is a polling turn. Start the thing you are waiting for with "
        "Bash(<its command>, background=True) and block on it with "
        f'bash_job({job_id or "job_id"!r}, action="wait", until="<regex in its log>", '
        f"timeout_seconds={wait}); or agent_job(job_id, \"wait\") for a sub-agent."
    )


# The one ``sleep`` a wait on a job may stand for (:func:`wait_instead_of_sleep`): the
# command begins with it, spelled plainly with whole seconds, and it ends there (``;``, a
# newline, the end of the text) or starts a list (``&&``, ``||``).
_LEADING_SLEEP = re.compile(
    r"[ \t\n]*(?P<program>(?:(?:/usr)?/bin/)?sleep)[ \t]+(?P<seconds>[0-9]+)[ \t]*"
    r"(?:(?P<list>&&|\|\|)|[;\n]|\Z)"
)
# The ``&`` that cannot end a list, putting it in the background: those of ``&&`` and of
# ``>&``/``<&``, as written with no backslash before them (``\&&`` and ``\>&`` end one).
_NO_BACKGROUND = re.compile(r"(?<![\\&])&&(?!&)|(?<!\\)[<>]&(?!&)")
SLEEP_PROBE = (
    "POSIXLY_CORRECT=1; unset -f command; "
    'case ":$PATH:" in *::* | *:[!/]*) exit 1 ;; esac; command -v -- "$1"'
)
"""Shell text that prints what the shell running it runs for the word ``$1``.

It fails, printing nothing, when its ``PATH`` holds a relative entry
(an empty one is the directory of the moment), and prints the name
alone for a function the environment exports.  The answer is the
shell's own where the shell ran no text of its environment first
(:func:`_runs_environment_text`): POSIX mode finds ``unset`` and
``exit`` before a function of their name, and ``command`` is then none.
"""
_SYSTEM_SLEEPS = ("/bin/sleep\n", "/usr/bin/sleep\n")


def _runs_environment_text(env: dict[str, str]) -> bool:
    """Return whether the bash started with *env* runs text *env* names before its command.

    A startup file (``BASH_ENV``; the ``~/.bashrc`` bash reads under
    ``SSH_CLIENT`` unless ``SHLVL`` says another shell started it) or
    the prompt ``xtrace`` expands before each command (``PS4``).  Such
    text sees what the shell was asked (``$0``, ``$1``), so it may
    answer :data:`SLEEP_PROBE` one way and run the command another,
    and it changes what the shell knows of it (``unset BASH_ENV``):
    only the environment the shell is started with tells.
    """
    nested = re.fullmatch("[1-9][0-9]?", env.get("SHLVL", ""))
    return bool(
        env.get("BASH_ENV")
        or "xtrace" in env.get("SHELLOPTS", "").split(":")
        or (not nested and not {"SSH_CLIENT", "SSH2_CLIENT"}.isdisjoint(env))
    )


def wait_instead_of_sleep(
    command: str,
    timeout_seconds: float,
    running_job: Callable[[], str | None],
    wait: Callable[[str, float], str],
    probe: Callable[[str], str],
) -> tuple[str | None, str, str]:
    """Settle a long foreground ``sleep`` of *command* before it runs.

    The one rule of the host and the container ``Bash`` tools.  A
    ``sleep`` of at most :data:`FOREGROUND_SLEEP_MAX_SECONDS` runs as
    written.  A longer one past *timeout_seconds* is refused: the wait
    belongs in ``bash_job``.  With no running job it runs as written
    and the note names what to do instead (:func:`sleep_alternative`).
    While a job runs, the sleep is spent waiting on the one started
    last and the command runs with the sleep's seconds written ``0``
    (``sleep 60; tail log`` waits, then runs ``sleep 0; tail log``),
    but only when the wait is all that can differ:

    * the command begins with the sleep (:data:`_LEADING_SLEEP`), so
      nothing of the script (a function, an alias, a trap, ``PATH``, a
      background process) precedes it, and it runs in the foreground,
      unpiped and unredirected: a list it starts (``&&``, ``||``) is
      taken only from a text with no ``&`` that may end the list
      (:data:`_NO_BACKGROUND`);
    * the shell that will run the command runs no text of its
      environment first (:func:`_runs_environment_text`) and, asked
      with *probe*, runs the system's sleep for that word
      (:data:`_SYSTEM_SLEEPS`).

    Any other sleep runs as written: a missed wait costs time, a
    sleep taken out wrongly changes what the command does.

    Args:
        command: The shell command text.
        timeout_seconds: The call's deadline.
        running_job: Returns the id of the running background job
            started last, or ``None``; called only for a long sleep.
        wait: ``wait(job_id, seconds)`` blocks until that job exits or
            the seconds pass and returns its status line.
        probe: ``probe(word)`` runs :data:`SLEEP_PROBE` for *word* with
            the shell and the environment the command gets and returns
            what it printed (``""`` when no answer came or that shell
            runs text of its environment first).

    Returns:
        ``(refusal, note, command)``: the refusal (``None`` when the
        command may run), the line telling what was waited on, or what
        to wait with instead when the sleep ran with no job known
        (``""`` otherwise), and the command to run.
    """
    seconds = long_sleep(command, FOREGROUND_SLEEP_MAX_SECONDS)
    if seconds is None:
        return None, "", command
    job_id = running_job()
    if seconds > timeout_seconds:
        return sleep_refusal(seconds, job_id or ""), "", command
    if job_id is None:
        return None, sleep_alternative(seconds), command
    leading = _LEADING_SLEEP.match(command)
    if (
        leading is None
        or float(leading["seconds"]) != seconds
        or (leading["list"] and "&" in _NO_BACKGROUND.sub("", command))
        or probe(leading["program"]) not in _SYSTEM_SLEEPS
    ):
        return None, "", command
    status = wait(job_id, seconds)
    # On a line of its own, as every note of a result: it follows output that may end no
    # line, an exit code or an ``until`` verdict, and the readers of a result go by lines.
    note = f"\nWaited on job {job_id} for up to {seconds:.10g} s instead of sleeping ({status}).\n"
    return None, note, command[:leading.start("seconds")] + "0" + command[leading.end("seconds"):]


def sleep_alternative(seconds: float) -> str:
    """Return the note after a long foreground sleep that ran as written, naming the alternatives.

    No background job of the task was running to spend the sleep on,
    so the sleep was a polling turn; the next wait fits in one call.

    Args:
        seconds: The sleep's length.
    """
    return (
        f"\n[note: the sleep of {seconds:.10g} s ran as written: no background job of this "
        "task is running. Wait in one call instead: Bash(command, until=\"<regex>\", "
        "poll_seconds=N, timeout_seconds=M) re-runs the command until the regex matches "
        "its output; a process a Bash call leaves running is adopted as a job (the result "
        "names its id): bash_job(<id>, \"wait\") returns when it exits.]\n"
    )


BATCHING_HINT = (
    "\n[hint: this turn made one short read-only call; independent greps, reads and git "
    "queries fit in one Bash call or one run_commands_parallel call]"
)
"""Appended to a short read-only Bash result, at most once per :data:`BATCHING_HINT_EVERY` calls."""
BATCHING_HINT_EVERY = 20
# A call is short when it took less than these seconds and returned fewer characters.
_SHORT_CALL_SECONDS = 2.0
_SHORT_CALL_CHARS = 2000
_READ_ONLY_PROGRAMS = frozenset({"grep", "cat", "ls", "sed", "head", "tail", "git", "find", "wc"})
_READ_ONLY_GIT = frozenset({"log", "status", "diff", "show"})
_FIND_ACTIONS = frozenset({"-delete", "-exec", "-execdir", "-ok", "-okdir"})
_SED_IN_PLACE = re.compile(r"-[a-zA-Z]*i|--in-place")


def _is_read_only(command: str) -> bool:
    """Whether every program of *command* only reads, with no output redirection.

    Those are ``grep``, ``cat``, ``ls``, ``sed -n``, ``head``, ``tail``,
    ``git log``/``status``/``diff``/``show``, ``find`` without an action
    and ``wc``.
    """
    commands = simple_commands(command, None)
    if not commands:
        return False
    for simple in commands:
        program = simple.program()
        args = [word.text for word in simple.argv()[1:]]
        if program not in _READ_ONLY_PROGRAMS or simple.outputs:
            return False
        if program == "sed" and ("-n" not in args or any(_SED_IN_PLACE.match(a) for a in args)):
            return False
        if program == "git" and (not args or args[0] not in _READ_ONLY_GIT):
            return False
        if program == "find" and any(a in _FIND_ACTIONS or a.startswith("-fprint") for a in args):
            return False
    return True


def edit_args(path: str, edits: list[tuple[str, str, bool]]) -> dict[str, Any]:
    """Return the ``Edit`` arguments making *edits* of *path*: a pair inline, several as ``edits``.

    The call stands for a shell rewrite (a ``sed -i``, a python
    ``.replace``), which matches verbatim: it is ``exact``, so that the
    ``Edit``, made once the agent gets to it, retries nothing the
    rewrite would not have matched in the text the file holds by then.

    Args:
        path: The file to edit.
        edits: ``(old, new, replace_all)`` per replacement, in order.
    """
    if len(edits) == 1:
        old, new, every = edits[0]
        return {
            "file_path": path, "old_string": old, "new_string": new, "replace_all": every,
            "exact": True,
        }
    pairs = [
        {"old_string": old, "new_string": new, "replace_all": every} for old, new, every in edits
    ]
    return {"file_path": path, "edits": json.dumps(pairs), "exact": True}


def _applied(call: str, result: str, appended: bool = False) -> str:
    """Report *result* of the Write/Edit *call* a shell rewrite was applied as.

    A *result* starting with ``Error`` says the call failed instead of
    claiming the change was applied.
    """
    if result.startswith("Error"):
        return f"Not applied: the command stands for {call}, which failed: {result}"
    return f"{'Appended through' if appended else 'Applied as'} {call}: {result}"


def rewrite_redirect(
    name: str,
    args: dict[str, Any],
    call: str,
    appended: bool = False,
    followup: tuple[str, dict[str, Any]] | None = None,
) -> ToolRedirect:
    """Return the redirect making the *name* call (*args*) a shell rewrite stands for.

    The agent makes the call through its own tool path and the result
    of the rewrite opens with what it was applied as (*call*, the call
    as :func:`edit_call` spells it).

    Args:
        name: ``"Write"`` or ``"Edit"``.
        args: The call's arguments.
        call: The call as the result names it.
        appended: Whether the rewrite appended (a ``>>`` copy).
        followup: The ``Bash`` call running the rest of the command
            (:func:`followup_call`), made once the call went through.
    """
    made = "Appended through" if appended else "Applied as"
    return ToolRedirect(name, args, f"{made} {call}, whose result follows:", followup)


CD_VERDICT = (
    "REFUSED: the command did not run: its `cd {cwd}` fails, there is no such directory, "
    "so bash would run nothing after it."
)
"""The refusal of a compound rewrite whose leading ``cd`` names a missing directory."""
CD_LINK_VERDICT = (
    "REFUSED: the command did not run: its `cd {cwd}` reaches a directory only through a "
    "symbolic link, so only the shell knows which one. Name that directory by its own path."
)
"""The refusal of a compound rewrite whose leading ``cd`` bash enters by its links alone."""


def followup_call(
    cwd: str,
    remainder: str,
    description: str,
    timeout_seconds: float,
    max_output_chars: int,
    **options: Any,
) -> tuple[str, dict[str, Any]] | None:
    """Return the ``Bash`` call running *remainder*, the rest of a compound rewrite command.

    The rest runs where the command's leading ``cd`` moved to (``cd
    <directory> && <remainder>``), with the original call's
    *description*, *timeout_seconds*, *max_output_chars* and *options*;
    the same guards apply to it as to any ``Bash`` call.

    Args:
        cwd: The absolute POSIX path of the leading ``cd`` as written,
            which bash walks (:func:`cd_refusal`) to the normalised
            directory; ``""`` without one.
        remainder: The rest of the command after its rewrite; ``""`` without one.
        description: The original call's description.
        timeout_seconds: The original call's deadline.
        max_output_chars: The original call's output budget.
        **options: The original call's other arguments, which say how
            it runs (the host ``Bash``'s ``background`` and
            ``on_timeout``): the rest runs as the model asked.

    Returns:
        ``("Bash", arguments)``, or ``None`` when there is no rest to run.
    """
    if not remainder:
        return None
    if cwd:
        remainder = f"cd {shlex.quote(posixpath.normpath(cwd))} && {remainder}"
    return "Bash", {
        "command": remainder,
        "description": description,
        "timeout_seconds": timeout_seconds,
        "max_output_chars": max_output_chars,
        **options,
    }


def _lines_within_budget(lines: list[str], budget: int) -> list[str]:
    """Return the longest prefix of *lines* that fits *budget* characters.

    At least one line is kept; a first line longer than the budget (a
    one-line JSON or log file) is clipped to it with a marker, so no
    file can put more than *budget* characters into the context.  It
    is clipped with its secrets replaced (:func:`_redacted_start`): cut
    before, a secret left a start of itself that no later pass
    recognises.  The line may be only the start read of a longer one.
    """
    kept: list[str] = []
    size = 0
    for line in lines:
        if kept and size + len(line) > budget:
            break
        if not kept and len(line) > budget:
            note = f"\n[line clipped to {budget} chars; grep or cut for the rest]\n"
            return [_redacted_start(line)[:budget] + note]
        kept.append(line)
        size += len(line)
    return kept


SPILL_DIR = "tool-out"
"""The folder of an agent's scratch dir a truncated tool output is written to in full."""
JOB_LOG_DIR = "bash_jobs"
"""The folder of an agent's scratch dir that holds the logs of its background jobs."""
SUBAGENT_DIR_ENV = "KISS_SUBAGENT_DIR"
"""The variable naming a sub-agent's private folder in the environment of its commands.

The folder (:data:`~kiss.core.kiss_tmp.SUBAGENT_DIR_PREFIX`)
holds the sub-agent's job logs and spilled output (:func:`_tools_dir`)
and is the temp directory of every command its tools start
(:func:`_clean_env`).  What still carries the variable when the
sub-agent ends is killed (:func:`~kiss.core.processes.kill_env_marked`).
"""


def _tools_dir(scratch_dir: str | None, name: str) -> Path:
    """Make the folder *name* the tools keep files of their own in (job logs, spilled output).

    It is in the agent's *scratch_dir* (a task's folder of the agents'
    temp directory, a sub-agent's private folder), so that nothing of it
    is left in the work tree; an agent without one (a run with no task
    id) keeps it in the temp directory itself
    (:func:`~kiss.core.kiss_tmp.kiss_tmp_dir`).  The model is shown the
    folder's files in POSIX form (``as_posix``): it pastes them into the
    Bash tool, which is bash on Windows too, where a backslash would be
    eaten.

    Raises:
        OSError: When the folder cannot be made.
    """
    path = Path(scratch_dir or kiss_tmp_dir(), name)
    try:
        guest.make_dirs(path, "")
    except guest.Refused as e:
        raise PermissionError(str(e)) from e
    return path


def _own_opener(path: str, flags: int) -> int:
    """The ``opener`` of ``open`` for a file of the tools' own: a job's log, a spilled output.

    The commands of the task write where these files are, so the open
    is :func:`_open_regular`'s: a FIFO put in a file's place is not
    waited for (a log read would hold the tool call for good), and only
    a regular file is opened.  A guest's scratch dir lies in the guest's
    home: there the file is opened so that a symbolic link put in its
    place, or in the place of its folder, leads nowhere
    (:func:`kiss.core.guest.open_file`), and a scratch dir outside the
    guest's home is refused.

    Raises:
        OSError: When the file cannot be opened (``PermissionError``
            for a guest's file that is not in the guest's home) or is
            not a regular file.
    """
    fd = _open_regular(Path(path), flags)
    if fd is None:
        raise OSError(errno.EINVAL, "Not a regular file", path)
    return fd


def _open_own(path: str | Path, mode: str, **text: Any) -> IO[Any]:
    """``open(path, mode, **text)`` of a file of the tools' own (:func:`_own_opener`).

    The opener is Python code of the calling thread: a Stop injected
    after its ``os.open`` and before ``open`` took the descriptor over
    left it open for the life of the daemon.  The Stop is held back for
    the length of the open, which waits for nothing, and raised once a
    file object owns the descriptor: dropped unbound, the object closes it.

    Raises:
        OSError: As :func:`_own_opener`.
    """
    file: IO[Any] = tool_interrupt.call_without_injection(
        functools.partial(open, path, mode, opener=_own_opener, **text),
    )
    return file


def _sandboxed(
    argv: list[str], work_dir: str, scratch_dir: str = "",
    extra_env: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str] | None]:
    """:func:`kiss.core.guest.command`; a refusal is the error of a command that cannot start.

    Raises:
        PermissionError: A guest's command that cannot be put in the sandbox.
    """
    try:
        return guest.command(argv, work_dir, scratch_dir, extra_env)
    except guest.Refused as e:
        raise PermissionError(str(e)) from e


def _new_spool() -> tuple[Path, IO[str]]:
    """Open a new temporary file for the text a matcher child searches; its path and the file.

    A guest's is in the guest's temp directory, where the guest's
    matcher, which runs in the sandbox, can read it.
    """
    if not guest.active():
        spool = tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", errors="surrogatepass", suffix=".txt", delete=False,
        )
        return Path(spool.name), spool
    path = kiss_tmp_dir() / f"search-{uuid.uuid4().hex}.txt"
    return path, _open_own(path, "x", encoding="utf-8", errors="surrogatepass")


def _output_budget(max_output_chars: int) -> int:
    """Return the characters a result may keep: the model's request, capped at the ceiling."""
    return max(1, min(int(max_output_chars), DEFAULT_CONFIG.tool_output_max_chars))


def _clean_env(work_dir: str | None = None, private_dir: str | None = None) -> dict[str, str]:
    """Return the environment of a command of the calling run, without ``VIRTUAL_ENV``.

    It is the daemon's as a child gets it, with the API keys of the
    run's project in place of the daemon's
    (:func:`~kiss.core.models.model.environ_without`).

    When the agent process runs inside a virtual-env (e.g. the
    installed daemon's own ``.venv``), the ``VIRTUAL_ENV`` variable leaks into
    child processes and causes ``uv run`` to emit a spurious warning about
    a mismatched environment. Stripping it lets ``uv`` (and other tools)
    discover the correct project ``.venv`` on their own.

    When ``work_dir`` is provided, ``KISS_WORKDIR`` is overridden so that
    child processes (e.g. project scripts that compute "project root" via
    that env var) target the agent's working directory — critical when
    the agent is running inside a git worktree, where the inherited
    ``KISS_WORKDIR`` would otherwise still point at the original repo
    checkout and writes would leak out of the worktree.

    Args:
        work_dir: Agent working directory to expose to child processes
            via ``KISS_WORKDIR``.  ``None`` or ``""`` (the unresolved
            default on a freshly constructed agent) leaves the inherited
            value untouched.
        private_dir: A sub-agent's private folder: the temp directory of
            the child processes, which :data:`SUBAGENT_DIR_ENV` marks
            as the sub-agent's.  On Windows it is their ``TMPDIR`` only:
            Git Bash keeps one mount table for all of its processes,
            filled in by the first of them from its own ``TMP`` and
            ``TEMP``, so a private folder there became ``/tmp`` of every
            Git Bash shell of the user, and once the sub-agent had ended
            and the folder was gone each of them started with "could
            not find /tmp" and had no temp directory.
    """
    env = environ_without(("VIRTUAL_ENV",))
    if work_dir:
        env["KISS_WORKDIR"] = work_dir
    if private_dir:
        names = ["TMPDIR", SUBAGENT_DIR_ENV]
        if sys.platform != "win32":  # pragma: no branch
            names += ["TMP", "TEMP"]
        env.update(dict.fromkeys(names, private_dir))
    return env


def _guest_env(private_dir: str | None) -> dict[str, str]:
    """Return what a guest's command gets besides the environment of its sandbox policy.

    The mark of a sub-agent's commands (:data:`SUBAGENT_DIR_ENV`), by
    which they are found and killed when the sub-agent ends.  Not the
    API keys of the run's project
    (:func:`~kiss.core.config.run_overlay_env`): a project shared with
    the guest keeps the keys of its owner, which the daemon uses for the
    model calls it makes itself and which no program of the guest gets.
    The guest's own keys are part of the policy
    (:func:`kiss.core.guest.policy`).
    """
    return {SUBAGENT_DIR_ENV: private_dir} if private_dir else {}


def _for_whoever(
    popen_kwargs: dict[str, Any], cwd: str | None, private_dir: str | None,
) -> dict[str, Any]:
    """Return *popen_kwargs* with the environment of a command, for whoever is current.

    For the owner: the command of *popen_kwargs* (:func:`_popen_kwargs`)
    in :func:`_clean_env` (:func:`_with_env`).  For a guest of the machine
    (:mod:`kiss.core.guest`): the command of the sandbox launcher, whose
    policy has *cwd* as the work folder and *private_dir* (a sub-agent's
    folder) as the temp directory and gives the program
    :func:`_guest_env` besides the guest's own variables.  Nothing of the
    daemon's environment reaches a guest's program.

    Raises:
        PermissionError: A guest's command that cannot be put in the
            sandbox.
    """
    if not guest.active():
        return _with_env(popen_kwargs, _clean_env(cwd, private_dir))
    argv = popen_kwargs["args"]
    if popen_kwargs.get("shell"):  # pragma: no cover — a host without bash
        argv = ["/bin/sh", "-c", argv]
    wrapped, env = _sandboxed(argv, cwd or "", private_dir or "", _guest_env(private_dir))
    return {"args": wrapped, "env": env}


def _program_env(cwd: str | None, private_dir: str | None) -> dict[str, str]:
    """Return the environment the program of a command runs in, for whoever is current.

    :func:`_clean_env` for the owner, the sandbox policy's for a guest
    (as :func:`_for_whoever` starts it).
    """
    built = guest.policy(cwd or "", private_dir or "", _guest_env(private_dir))
    return _clean_env(cwd, private_dir) if built is None else built.env


def _format_bash_result(
    returncode: int, output: str, max_output_chars: int, spilled_to: str = "", dropped: int = 0,
) -> str:
    """Report a finished command: its output, after its exit code when that is not 0.

    Only the output is cut to *max_output_chars*: cut with it, a small
    budget dropped the status and a failed command read as one that
    passed.  *spilled_to* and *dropped* are as for :func:`_truncate_output`.
    """
    output = _truncate_output(output, max_output_chars, spilled_to, dropped)
    if returncode == 0:
        return output
    return f"Error (exit code {returncode}):" + (f"\n{output}" if output else "")


def _format_bash_timeout(
    output: str, timeout_seconds: float, max_output_chars: int, spilled_to: str = "",
    dropped: int = 0,
) -> str:
    """Report a killed-at-the-deadline command, keeping what it printed before the kill.

    The partial output (how far a test run or build got) is what lets the
    model act on the next step instead of re-running the command blind.
    Only it is cut to *max_output_chars*, as in :func:`_format_bash_result`;
    *spilled_to* and *dropped* are as for :func:`_truncate_output`.
    """
    output = _truncate_output(output, max_output_chars, spilled_to, dropped)
    msg = "Error: Command execution timeout"
    if output:
        msg += f" after {timeout_seconds:g}s. Output before the timeout:\n{output}"
    return msg


def _common_guards(
    command: str, work_dir: str | None, timeout_seconds: float, on_host: bool,
) -> tuple[str | None, str, str, float]:
    """Apply the guards every launch path runs first; see :func:`_refuse_or_lift` for the shape.

    The refusals and the timeout lift of :func:`refuse_or_lift`, the
    parent-repository guard, and, when the command runs *on_host*
    (not on another machine), the ``uv`` rewrite of a worktree command
    (:func:`uv_in_worktree`).
    """
    guard, timeout_seconds = refuse_or_lift(command, work_dir, timeout_seconds)
    refusal, note = _bash_parent_repo_guard(command, work_dir), ""
    if refusal is None and on_host:
        refusal, note, command = uv_in_worktree(command, work_dir)
    return refusal or guard, note, command, timeout_seconds


def _refuse_or_lift(
    command: str,
    work_dir: str | None,
    timeout_seconds: float,
    cwd: str,
) -> tuple[str | None, str, str, float]:
    """Apply the shell guards to *command* and lift its timeout for installs.

    The guard chain of :func:`_run_one_command`; :meth:`UsefulTools.Bash`
    runs the same first guards (:func:`_common_guards`) but applies a
    mechanical rewrite through ``Write``/``Edit`` instead of refusing
    it (:meth:`UsefulTools._rewrite_instead`).

    Args:
        command: The shell command the model wants to run.
        work_dir: The agent's working directory (worktree + destructive guards).
        timeout_seconds: The caller's deadline.
        cwd: The directory the command runs in on this host
            (:meth:`UsefulTools._resolve_cwd`), where the here-document
            guard looks its targets up.

    Returns:
        ``(refusal, note, command, timeout_seconds)``: the guard's error
        message (``None`` when the command may run), the note to prefix
        to the result and the command to run (a ``uv run`` in a worktree
        is rewritten, :func:`uv_in_worktree`), and the possibly lifted
        deadline.
    """
    refusal, note, command, timeout_seconds = _common_guards(
        command, work_dir, timeout_seconds, True)
    if refusal is None:
        guarded = functools.partial(_host_guarded, work_dir)
        bash_cwd = bash_path(os.path.abspath(cwd))
        refusal = rewrite_guard(command, bash_cwd, guarded, _host_isdir) or heredoc_guard(
            command, bash_cwd, guarded, _host_isdir)
    return refusal, note, command, timeout_seconds


def _host_lexists(path: str) -> bool:
    """Return whether the absolute bash *path* (see :func:`bash_path`) exists on this host."""
    return os.path.lexists(host_path(path))


def _host_guarded(work_dir: str | None, path: str) -> bool:
    """Return whether a shell rewrite of the absolute bash *path* is refused on this host.

    It is when the file exists and is not a scratch file of a task in
    *work_dir* (:func:`_is_scratch_path`): a scratch file is rewritten
    from scratch by every session and never reviewed, so a here-document,
    a ``sed -i`` or a python rewrite of one may run as written, as
    ``Write`` overwrites one unread.  Bound to *work_dir* with
    :func:`functools.partial` for the guards (:func:`rewrite_guard`,
    :func:`heredoc_guard`).
    """
    return _host_lexists(path) and not _is_scratch_path(Path(host_path(path)).resolve(), work_dir)


def _host_isdir(path: str) -> bool:
    """Return whether the absolute bash *path* (see :func:`bash_path`) is a directory here."""
    return os.path.isdir(host_path(path))


#: Seconds a python gets to say where it loads a rewrite's modules from.
_SHADOW_PROBE_SECONDS = 10


def _host_shadows(program: str, path: str, modules: set[str]) -> bool:
    """Return whether the python *program*, run in the bash directory *path*, shadows *modules*.

    The interpreter is asked (:func:`shadow_command`), in the
    environment a command gets: before its own library it searches the
    directory a program read from stdin runs in, the ``PYTHONPATH``
    entries as it reads them and what its own startup adds, and
    ``json.py`` there is what ``import json`` runs.  An answer nobody
    got (no shell, a python that hangs) stands for a shadow.
    """
    command = shadow_command(program, path, modules)
    try:
        asked = run_process_group(
            [_BASH or "sh", "-c", command], _SHADOW_PROBE_SECONDS, env=_clean_env())
    except (OSError, subprocess.TimeoutExpired):
        return True
    return asked.returncode != 1


#: Exit 0 when Git Bash finds ``$1`` on a ``PATH`` whose every entry is absolute.
_GIT_BASH_FINDS = (
    'case ":$PATH:" in *::* | *:[!/]*) exit 1 ;; esac; command -v -- "$1" >/dev/null 2>&1'
)


def _host_runs(program: str) -> bool:
    """Return whether bash finds *program* here: a name on ``PATH`` or an absolute bash path.

    A bare name counts as not found on a ``PATH`` holding a relative
    entry (an empty one is the current directory): bash takes that from
    the directory the command's ``cd`` entered, this process from its own.
    """
    if "/" in program:
        return shutil.which(host_path(program)) is not None
    if sys.platform == "win32" and _BASH:
        try:
            # Git Bash's own PATH, with the same relative-entry refusal as below.
            found = run_process_group(
                [_BASH, "-c", _GIT_BASH_FINDS, "bash", program],
                5,
                env=_clean_env(),
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return found.returncode == 0
    entries = os.environ.get("PATH", os.defpath).split(os.pathsep)
    return all(map(os.path.isabs, entries)) and shutil.which(program) is not None


def _host_sleep_probe(cwd: str | None, private_dir: str | None, word: str) -> str:
    """Return what the shell of a command of this host prints for :data:`SLEEP_PROBE` and *word*.

    The shell is the command's, in the environment the command gets
    (*cwd* and *private_dir* as for :func:`_clean_env`); ``""`` when
    that shell runs text of the environment first
    (:func:`_runs_environment_text`) or no answer came (no shell, one
    that hangs or fails).
    """
    try:
        if _runs_environment_text(_program_env(cwd, private_dir)):
            return ""
        started = _for_whoever(
            {"args": [_BASH or "/bin/sh", "-c", SLEEP_PROBE, "sh", word]}, cwd, private_dir,
        )
        asked = run_process_group(started["args"], _SHADOW_PROBE_SECONDS, env=started["env"])
    except (OSError, subprocess.TimeoutExpired, guest.Refused):
        return ""
    return asked.stdout if asked.returncode == 0 else ""


def _sed_replaces_link(path: str) -> bool:
    """Return whether a ``sed -i`` on the host *path* changes other files than an ``Edit`` of it.

    GNU sed writes a new file and renames it over the operand: a
    symlink is replaced by a regular file and its target left as it
    was; a hard link is cut from its other names, which keep the old
    text.  ``Edit`` writes the file in place, through the link.
    """
    try:
        return os.path.islink(path) or os.lstat(path).st_nlink > 1
    except OSError:
        return False


def _fails_as_written(path: str) -> bool:
    """Return whether a command naming the host *path* fails where an ``Edit`` of it may not.

    The system refuses the name (too long, not encodable, through a
    file or a directory it may not search), on which the tools'
    resolution raises; or it finds nothing by a name that holds a
    ``..``, which :meth:`~pathlib.Path.resolve` drops along with a name
    that is no directory (``nosub/../f`` is no file, ``f`` may be one).
    A name that is just missing is left to the ``Edit``, which reports
    it, or finds the file in the parent of a vanished worktree
    (:func:`resolve_tool_path`).
    """
    try:
        os.stat(path)
    except FileNotFoundError:
        return ".." in Path(path).parts
    except (OSError, ValueError):
        return True
    return False


def cd_refusal(cwd: str, isdir: Callable[[str], bool]) -> str | None:
    """Return the refusal of a compound rewrite whose leading ``cd`` bash does not walk.

    Bash drops a ``..`` of the path only after a directory
    (:func:`~kiss.agents.sorcar.shell_scan.walks`) and enters the
    normalised path, where the rewrite's file was resolved.  Where it
    cannot, it takes the path as written: no directory, unless a
    symbolic link leads to one, which is then not the rewrite's.

    Args:
        cwd: The path of the ``cd`` before the rewrite, as written; ``""`` without one.
        isdir: Whether a path is a directory where the command would run.

    Returns:
        ``None`` without a ``cd`` and when bash walks *cwd*;
        :data:`CD_LINK_VERDICT` when *cwd* is a directory as written
        only; else :data:`CD_VERDICT`: the ``cd`` fails.
    """
    if not cwd or walks(cwd, isdir):
        return None
    through_link = posixpath.normpath(cwd) != cwd and isdir(cwd)
    return (CD_LINK_VERDICT if through_link else CD_VERDICT).format(cwd=cwd)


def _run_one_command(
    command: str,
    cancel: threading.Event,
    work_dir: str | None,
    timeout_seconds: float,
    max_output_chars: int,
    private_dir: str | None = None,
) -> tuple[int | None, str, float]:
    """Run one host ``run_commands_parallel`` command on a worker thread.

    Args:
        command: The shell command.
        cancel: The fan-out's stop event; setting it kills the shell.
        work_dir: The agent's working directory (worktree guard + cwd).
        timeout_seconds: Deadline for the shell.
        max_output_chars: The report's per-command budget; an output too
            big to be kept whole (see :class:`_Capture`) is cut to it
            here, where the count of what was left out is known.
        private_dir: The private folder of the sub-agent running the
            command, if one is (:func:`_clean_env`).

    Returns:
        ``(returncode, output, seconds)``: the exit code (``None`` on
        timeout, ``-1`` when the command was refused, not started because
        *cancel* was set, or failed to launch), the combined output, and
        the wall time spent.
    """
    # Stream-less: printers attribute output by thread-local task id, so
    # a callback from this worker thread would detach the output from
    # the task.
    runner = UsefulTools(stop_event=cancel, work_dir=work_dir, private_dir=private_dir)
    cwd = runner._resolve_cwd()
    try:
        guard, note, command, timeout_seconds = _refuse_or_lift(
            command, work_dir, timeout_seconds, cwd or os.getcwd())
    except TooDeepError as e:
        return -1, str(e), 0.0  # this command's verdict, not the whole fan-out's failure
    # Every command of the fan-out is a foreground wait for the caller,
    # so a long sleep is refused as in a foreground ``Bash`` call.
    guard = guard or sleep_guard(command)
    if guard is not None:
        return -1, guard, 0.0
    if cancel.is_set():
        # A stop before the launch: the shell is not started at all.
        return -1, NOT_STARTED, 0.0
    started = time.monotonic()
    capture = _Capture()
    try:
        returncode, output = runner._bash_streaming(command, timeout_seconds, cwd, capture)
    except Exception as e:
        logger.debug("Exception caught", exc_info=True)
        return -1, f"Error: {e}", time.monotonic() - started
    if capture.dropped:
        output = _truncate_output(output, max_output_chars, dropped=capture.dropped)
    return returncode, output + note, time.monotonic() - started


CommandRunner = Callable[[str, threading.Event], tuple[int | None, str, float]]

NOT_STARTED = "Not started: the task was stopped."


class _Cancel(threading.Event):
    """The cancel event of a fan-out: set as soon as one of the events of a stop is.

    The workers of :func:`run_commands_pool` cannot name the tool
    panel's Stop (it is the submitting thread's), and that thread
    looked at the stops once per slice of its wait: a worker that took
    a queued command within the slice started it after the stop.
    """

    def __init__(self, stops: list[threading.Event]) -> None:
        """Watch *stops*: the task's stop event and the tool panel's, those there are."""
        super().__init__()
        self._stops = stops

    def is_set(self) -> bool:
        """Whether the fan-out is cancelled; sets the event when a stop was asked for."""
        if not super().is_set() and any(stop.is_set() for stop in self._stops):
            self.set()
        return super().is_set()


def _run_in_context(
    context: contextvars.Context, run_one: CommandRunner, command: str, cancel: threading.Event,
) -> tuple[int | None, str, float]:
    """Return ``run_one(command, cancel)``, run in *context* (what a pool worker is given).

    A command a worker takes once the fan-out is cancelled is not started.
    """
    if cancel.is_set():
        return -1, NOT_STARTED, 0.0
    return context.run(run_one, command, cancel)


def _commands_ended(futures: list[Future[Any]], cancel: threading.Event) -> bool:
    """Wait up to 0.2 s for the commands of :func:`run_commands_pool`; whether all have ended.

    A stop asked for by now sets *cancel* (:class:`_Cancel`), which ends
    the running commands, and cancels those no worker has taken yet.
    """
    if cancel.is_set():
        for future in futures:
            future.cancel()
    return not wait(futures, timeout=0.2).not_done


def run_commands_pool(
    commands: str,
    run_one: CommandRunner,
    max_workers: int,
    stop_event: threading.Event | None,
    max_output_chars: int,
    spill: Callable[[str], str | None] | None = None,
) -> str:
    """Validate the ``run_commands_parallel`` arguments, run them via *run_one*, render the report.

    The one engine behind the ``run_commands_parallel`` tools (host
    shell, Docker container, exec bridge).  The workers watch ONE cancel event
    (:class:`_Cancel`), set when the task's *stop_event* or the tool panel's Stop
    (:func:`kiss.core.tool_interrupt.current_tool_interrupt_event`,
    thread-local and therefore invisible to workers) fires; queued
    commands are cancelled at the same time and a worker starts none
    it takes after that, so a stop never starts
    work.  An exception injected into the waiting thread (a task Stop's
    ``KeyboardInterrupt``, a forced ``ToolCallInterrupted``) also
    cancels everything before propagating.

    Args:
        commands: The tool's ``commands`` argument: a JSON-encoded list of
            shell command strings.
        run_one: ``run_one(command, cancel) -> (exit_code, output,
            seconds)``; must not raise.
        max_workers: Concurrency bound; ``0`` runs all commands at once.
        stop_event: The task's stop event, or ``None``.
        max_output_chars: Per-command output cap in the report.
        spill: Writes a report longer than the conversation's ceiling
            (``DEFAULT_CONFIG.tool_output_max_chars``) to a file and
            returns the path to show, or ``None`` when it cannot; the
            result is then the digest (:func:`digest_parallel_report`).
            ``None`` returns the whole report, however long.

    Returns:
        A report starting with a tally line
        (``N commands: K succeeded, F failed, T timed out``) followed by
        one section per command, in input order, giving its exit code,
        wall time and (truncated) output (see
        :func:`_format_parallel_report`), or its digest when it is over
        the ceiling and *spill* kept the whole of it.  A string starting
        with ``Error:`` when the arguments were invalid.

    Raises:
        ToolCallInterrupted: When the tool panel's Stop was pressed.
    """
    try:
        command_list = parse_tasks_json(commands, name="commands")
    except ValueError as e:
        return f"Error: {e.args[0]}"
    if max_workers < 0:
        return f"Error: max_workers must be 0 or a positive integer, got {max_workers}."
    interrupt = tool_interrupt.current_tool_interrupt_event()
    cancel = _Cancel([stop for stop in (stop_event, interrupt) if stop is not None])
    pool = ThreadPoolExecutor(max_workers=max_workers or len(command_list))
    try:
        # Each worker runs in a copy of this thread's context, as the
        # one command of a ``Bash`` call does (``_spawn_owned``).  A
        # Stop raised as the pool or a future takes one of its locks
        # (the stdlib's ``Condition``) left that lock held, a worker
        # blocked on it for good and the interpreter's exit waiting for
        # that worker: it is held back for each submit and each slice.
        # Inner commands are vetted SEQUENTIALLY on this (calling agent)
        # thread before dispatch: hooks and guards then run with their
        # normal thread-local state and without racing each other.  A
        # refused command never reaches the pool; ``end_run`` also stops
        # every command after it.  Allowed commands still run concurrently
        # in pool workers.
        veto = parallel_bash_veto.get()
        end_cb = parallel_bash_end_run.get()
        presets: dict[int, tuple[int | None, str, float]] = {}
        notes: dict[int, str] = {}
        futures: list[Future[Any]] = []
        fut_indices: list[int] = []
        stopped = False
        for index, command in enumerate(command_list):
            if stopped:
                presets[index] = (-1, NOT_STARTED, 0.0)
                continue
            if veto is not None:
                verdict = veto(command)
                if not verdict.allowed:
                    presets[index] = (126, refusal_result("Bash", verdict.text), 0.0)
                    if verdict.ends_run:
                        if end_cb is not None:
                            end_cb(verdict)
                        stopped = True
                    continue
                if verdict.text:
                    notes[index] = verdict.text
            fut = tool_interrupt.call_without_injection(
                pool.submit,
                _run_in_context,
                contextvars.copy_context(),
                run_one,
                command,
                cancel,
            )
            futures.append(fut)
            fut_indices.append(index)
        # Short slices keep this loop in Python, where an injected
        # KeyboardInterrupt / ToolCallInterrupted lands.
        while not tool_interrupt.call_without_injection(_commands_ended, futures, cancel):
            pass
    except BaseException:
        cancel.set()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    tool_interrupt.raise_if_interrupted()
    by_index = dict(presets)
    for index, fut in zip(fut_indices, futures):
        code, out, elapsed = (-1, NOT_STARTED, 0.0) if fut.cancelled() else fut.result()
        if index in notes and code != -1:
            out = f"{out}{notes[index]}"
        by_index[index] = (code, out, elapsed)
    results = [by_index[i] for i in range(len(command_list))]
    report = _format_parallel_report(command_list, results, max_output_chars)
    if spill is not None and len(report) > DEFAULT_CONFIG.tool_output_max_chars:
        shown = spill(report)
        if shown is not None:
            return digest_parallel_report(command_list, results, shown)
    return report


#: Characters of a failed command's output a digest keeps (its tail: the
#: test runner's summary, the compiler's last errors).
DIGEST_TAIL_CHARS = 1200


def _command_status(code: int | None, seconds: float) -> str:
    """One command's outcome for the report: its exit code or timeout and wall time."""
    if code is None:
        return f"TIMED OUT after {seconds:.1f}s"
    if code < -1:
        return f"killed by signal {-code} in {seconds:.1f}s"
    return f"exit {code} in {seconds:.1f}s"


def _tally(results: list[tuple[int | None, str, float]]) -> str:
    """Return the first sentence of a ``run_commands_parallel`` report: how its commands ended."""
    codes = [code for code, _, _ in results]
    succeeded = sum(1 for code in codes if code == 0)
    timed_out = sum(1 for code in codes if code is None)
    failed = len(codes) - succeeded - timed_out
    return f"{len(codes)} commands: {succeeded} succeeded, {failed} failed, {timed_out} timed out."


def digest_parallel_report(
    commands: list[str], results: list[tuple[int | None, str, float]], shown: str,
) -> str:
    """Render the short form of a ``run_commands_parallel`` report whose whole text is in a file.

    The tally, one line per command with its status, the tail of each
    command that did not succeed (:data:`DIGEST_TAIL_CHARS`), and the
    file to ``grep`` for the rest: a 60-split test run then costs the
    conversation a page, not the whole of every split's output (the
    2026-11-01 audit saw 22 such runs fill 365 k tokens).

    Args:
        commands: The commands, in input order.
        results: Their ``(exit code, output, seconds)``.
        shown: The path of the file holding the whole report, as the
            model should name it.
    """
    lines = [
        f"{_tally(results)} The whole report ({len(commands)} sections) is in {shown}; "
        "this is its digest."
    ]
    pairs = list(zip(commands, results, strict=True))
    for index, (command, (code, _, seconds)) in enumerate(pairs, 1):
        one_line = " ".join(command.split())
        lines.append(f"[{index}/{len(commands)}] {_command_status(code, seconds)}: "
                     f"{one_line[:160]}{'...' if len(one_line) > 160 else ''}")
    for index, (command, (code, output, seconds)) in enumerate(pairs, 1):
        if code == 0:
            continue
        tail = output.rstrip("\n")[-DIGEST_TAIL_CHARS:] or "(no output)"
        lines.append(f"\n### [{index}/{len(commands)}] {_command_status(code, seconds)}, "
                     f"last {min(len(tail), DIGEST_TAIL_CHARS)} chars (section {index} of {shown} "
                     f"has all of it)\n{tail}")
    return "\n".join(lines)


def spill_report(scratch_dir: str | None, kind: str, text: str) -> str | None:
    """Write *text* to ``tool-out/`` of *scratch_dir* and return the path to show, or ``None``.

    The file is ``tool-out/<tag>-<kind>.txt``, *tag* six random hex
    digits, shown by its absolute path (:func:`_tools_dir`); ``None``
    when the folder cannot be made or written.

    Args:
        scratch_dir: The scratch dir of the agent the report is for.
        kind: What the file holds, for its name (``parallel``, ``agents``).
        text: The whole report.
    """
    try:
        path = _tools_dir(scratch_dir, SPILL_DIR) / f"{uuid.uuid4().hex[:6]}-{kind}.txt"
        with _open_own(path, "w", encoding="utf-8") as file:
            file.write(text)
    except OSError:
        return None
    return path.as_posix()


def _format_parallel_report(
    commands: list[str],
    results: list[tuple[int | None, str, float]],
    max_output_chars: int,
) -> str:
    """Render the ``run_commands_parallel`` report: a tally, then one section per command."""
    lines = [_tally(results)]
    for index, (command, (code, output, seconds)) in enumerate(
        zip(commands, results, strict=True), start=1
    ):
        status = _command_status(code, seconds)
        lines.append(f"\n### [{index}/{len(commands)}] {status}\n$ {command}")
        lines.append(_truncate_output(output.rstrip("\n"), max_output_chars) or "(no output)")
    return "\n".join(lines)


def _kill_process_group(process: subprocess.Popen) -> None:
    """Kill the shell *process* and all its children, unless the shell has exited.

    For the thread that owns the shell (:func:`_spawn_owned`), the only
    one to signal or reap it: the pid, and the group named after it, is
    then the shell's own whenever this looks at it, where a reaped
    shell's may be a stranger's by the time of the signal
    (:func:`kill_process_group` documents the hazard).  An exited
    shell's group is left alone: its exit already broke the pipes this
    module reads, and what it detached is meant to run on.

    Args:
        process: The shell started by :func:`popen_process_group`.
    """
    if not exited_unreaped(process):
        kill_process_tree(process)


@dataclass
class BackgroundJob:
    """A detached command started by ``Bash(background=True)``.

    Attributes:
        job_id: Short id the model passes to ``bash_job``.
        command: The shell command.
        log_path: File receiving the job's combined stdout and stderr.
        process: The job's shell.  Its watcher (:func:`_watch_job`) alone
            signals and reaps it; :meth:`returncode` is its liveness.
        started: ``time.monotonic()`` at launch.
        ended: The shell's exit status, set by the watcher's thread after
            its last signal to the group and before it reaps the shell.
        kill: Set to have the watcher kill the job's process group.
        released: Set once the job proved a foreground result
            (:meth:`UsefulTools._run_then_detach`): the watcher then
            leaves alone what the shell left running in its group.
    """

    job_id: str
    command: str
    log_path: Path
    process: subprocess.Popen
    started: float
    ended: Future[int | None]
    kill: threading.Event
    released: threading.Event

    def returncode(self) -> int | None:
        """Return the shell's exit status without reaping it, ``None`` while it runs."""
        status = exit_status_unreaped(self.process)
        # A wait polls this: a Stop raised as the future takes its lock
        # left it held, and the watcher never got its verdict in.
        if status is None and tool_interrupt.call_without_injection(self.ended.done):
            # Read while the watcher was reaping the shell.
            return tool_interrupt.call_without_injection(self.ended.result)
        return status

    def status(self) -> str:
        """Return ``running (pid N, Ts)`` or ``exited with code N``."""
        returncode = self.returncode()
        if returncode is None:
            elapsed = time.monotonic() - self.started
            return f"running (pid {self.process.pid}, {elapsed:.0f}s)"
        if returncode < 0:
            return f"killed by signal {-returncode}"
        return f"exited with code {returncode}"


def _tail_lines(path: Path, lines: int, max_chars: int) -> str:
    """Return the last *lines* lines of *path* that fit *max_chars* characters, whole lines only.

    A build or training log can be gigabytes long, so only its end is
    read (:func:`_read_end_bytes`): four bytes per character of the
    budget, the most UTF-8 needs, so a line that fits the budget is
    never lost to its byte count.  A last line longer than the budget
    is left out; the end of a log that is one line without any line
    break (a minified blob, a progress bar still being rewritten) is
    cut to the budget instead, so the log is not reported as empty.
    That cut is made in the line's end with its secrets replaced: made
    before, it left the end of a secret it parted in the report, as did
    the start of the bytes read.  The line's end is therefore read with
    a lead of twice the longest secret of the caller's own, and what the
    first half of a lead read whole shows (the end of a secret begun
    before it, after the bytes left of the character it begins in) is
    never part of the result.  A secret of somebody else does not size
    the lead: the length of what is shown would tell the caller how long
    it is, and it is in the caller's log only if the caller's program
    printed it (:mod:`kiss.core.secret_redaction` holds back for the
    caller's own secrets alone for the same reason).
    """
    if lines <= 0 or max_chars <= 0:
        return ""
    longest = max(map(len, _secrets().own), default=0)
    try:
        lead, end = _read_end_bytes(path, 4 * max_chars, 8 * longest)
    except OSError as e:
        return f"(log unreadable: {e})"
    text = end.decode("utf-8", errors="replace")
    pieces = text.splitlines(keepends=True)[-lines:]
    if pieces == [text] and not text.endswith(("\n", "\r")):
        line = (lead + end).decode("utf-8", errors="replace")
        # Parted in its first character, a secret shows two characters more than it has.
        unsafe = longest + 2 if len(lead) > 8 * longest > 0 else 0
        return redact_secrets(line)[len(redact_secrets(line[:unsafe])) :][-max_chars:]
    kept: list[str] = []
    size = 0
    for line in reversed(pieces):
        size += len(line)
        if size > max_chars:
            break
        kept.append(line)
    return "".join(reversed(kept))


def _format_job_report(job: BackgroundJob, tail_lines: int, max_output_chars: int) -> str:
    """Return the ``bash_job`` result: status, command, log path and log tail.

    The status line is whole under any budget (the coding SEA's gate
    reads the job's exit from it,
    :data:`kiss.agents.seas.coding.gate_readers.JOB_EXITED`); what
    follows is cut to the rest of *max_output_chars*.
    """
    status = f"Job {job.job_id}: {job.status()}\n"
    budget = max(max_output_chars - len(status), 0)
    report = (
        f"Command: {job.command}\n"
        f"Log: {job.log_path.as_posix()}\n"
        f"--- last {tail_lines} log lines ---\n"
    )
    tail = _tail_lines(job.log_path, tail_lines, budget - len(report))
    return status + _truncate_output(report + tail, budget)


def _job_group_alive(process: subprocess.Popen) -> bool:
    """Return whether the exited job shell *process* left members in its process group.

    The orphans of an exited shell (``sh -c "server &"``) stay in the
    group named after its pid.  The shell, unreaped, is a member too,
    so ``killpg(pid, 0)`` cannot tell an empty group: every other
    process is asked for its group instead, listed by ``/proc`` (no
    ``ps`` to depend on in a slim container) or, where there is none,
    by ``ps`` (:func:`_other_group_members`).  Windows has no process
    groups to probe: there the watch ends with the shell.
    """
    if sys.platform == "win32":  # pragma: no cover — Windows-only branch
        return False
    try:
        names = os.listdir("/proc")
    except OSError:  # pragma: no cover — no /proc: macOS, BSD
        return _other_group_members(process.pid)
    for name in names:
        if name.isdigit() and int(name) != process.pid:
            with suppress(OSError):  # the process ended since the listing
                if os.getpgid(int(name)) == process.pid:
                    return True
    return False


def _watch_job(
    stop_event: threading.Event | None,
    process: subprocess.Popen,
    settled: threading.Event,
    registered: threading.Event,
    interrupt: threading.Event | None,
    kill: threading.Event,
    released: threading.Event,
    log_path: Path,
    call: tool_interrupt.ToolCallToken | None = None,
) -> None:
    """Own the background job *process*: kill its group on a Stop or on *kill*.

    Runs on the daemon thread that spawned the job (:func:`_spawn_owned`),
    the only one to signal the job's group; the shell is reaped once
    this returns (:func:`_own_child`), never earlier, so each signal
    names the group of an unreaped shell and not a stranger's.
    Until *settled* is set (the launch left its cleanup region) the
    shell is killed on *stop_event* or *interrupt*; then it is killed unless
    *registered* is set (the launch bound and registered the job),
    so a Stop or a failure that unwound the launch between the fork
    and the registration leaves no shell running with no watcher and
    no job id anyone could kill it by, and no log at *log_path*: a
    launch unwound while its shell was being started could not delete
    the log that was not there yet.  The kill mirrors what a task
    Stop does to a foreground command; *kill* is how
    ``bash_job(action="kill")`` asks for it.  The watch goes on after
    the shell exited while its group still has members
    (:func:`_job_group_alive`), so both reach a ``server &`` the shell
    left behind.  The members are looked for one poll after the exit
    was seen, then after pauses doubling up to a minute: a process
    table read every poll would cost more than the job.  *released*
    (set once the shell has exited) ends the watch at its next poll
    and is looked at before the Stop: what a foreground result left
    running is not this watcher's to kill.

    *interrupt* is the launching tool call's interrupt event: the tool
    panel's Stop can unwind the launch right before it sets *settled*,
    the job registered under an id no result names.  *call* is that
    tool call when its Stop is the job's for as long as the call runs
    (every launch but an ``on_timeout="background"`` wait's): a Stop
    that unwound the call after the launch settled (before the result
    with the id was returned, between the launch and the wait of a
    foreground command's grace) left the job running with nobody to
    name it.  A Stop is accepted for a call only while it runs, so the
    look that follows the call's end is the last: the job outlives its
    tool call.
    """
    while not settled.wait(timeout=0.2):
        if any(event is not None and event.is_set() for event in (stop_event, interrupt)):
            kill_process_tree(process)
            return
    if not registered.is_set():
        kill_process_tree(process)
        with suppress(OSError):  # Windows: a holder that never lets go
            unlink_waiting_for_holders(log_path)
        return
    pause, scan_at = 0.2, 0.0
    while True:
        exited = exited_unreaped(process)
        asked = kill.wait(timeout=0.2)
        if released.is_set():
            return
        if call is not None:
            ended = call.closing  # read first: no Stop is accepted once it is set
            asked = asked or call.event.is_set()
            if ended:
                call = None
        if asked or (stop_event is not None and stop_event.is_set()):
            kill_process_tree(process)
            return
        if exited and time.monotonic() >= scan_at:
            if not _job_group_alive(process):
                return
            pause = min(2 * pause, 60)
            scan_at = time.monotonic() + pause


def _stop_monitor(
    stop_events: list[threading.Event],
    process: subprocess.Popen,
    done: threading.Event,
) -> None:
    """Own the foreground shell *process*: kill its group once a stop fires or *done* is set.

    Runs on the daemon thread that spawned the shell
    (:func:`_spawn_owned`).  The events are the task's stop event (the
    agent was stopped) and the running tool call's interrupt event (the
    user pressed the tool panel's Stop button); *done* is set by the
    wait once it is over, or to have a shell it found running at its
    deadline killed.  The kill after *done* is a no-op for a shell
    that has exited (:func:`_kill_process_group`, so the descendants a
    ``nohup job &`` left behind are untouched) and ends a shell the
    wait left running: at its deadline, or unwound by a Stop or a
    failure, before it bound the handle included.
    """
    while not done.wait(timeout=0.2):
        if any(event.is_set() for event in stop_events):
            break
    _kill_process_group(process)


def _own_child(
    spawn: Callable[[], subprocess.Popen],
    own: Callable[[subprocess.Popen], None],
    handoff: Future[subprocess.Popen],
    ended: Future[int | None],
) -> None:
    """Body of the owner thread of :func:`_spawn_owned`: spawn, hand off, own, then reap.

    Nothing else signals or reaps the child.  Its exit status goes to
    *ended* after the last signal *own* sent and before the reap, so a
    signal always names the group of an unreaped child, and a status
    read by another thread (without reaping,
    :func:`exit_status_unreaped`, or from *ended*) is never lost to the
    reap.  A child *own* left running was killed: it is given 5 s to
    exit, and *ended* is ``None`` for one that outlives them.
    """
    try:
        process = spawn()
    except BaseException as e:  # a failed launch is the caller's to report
        handoff.set_exception(e)
        return
    handoff.set_result(process)
    try:
        own(process)
    finally:
        _exits_within(process, 5)
        ended.set_result(exit_status_unreaped(process))
        process.poll()


def _spawn_owned(
    spawn: Callable[[], subprocess.Popen],
    own: Callable[[subprocess.Popen], None],
) -> tuple[subprocess.Popen, Future[int | None]]:
    """Spawn a child on a daemon thread that then owns it; return it and its exit status to be.

    The calling task thread cannot own the child from its creation: the
    server's Stop (``KeyboardInterrupt``, or the tool panel's
    :class:`~kiss.core.tool_interrupt.ToolCallInterrupted`) is injected
    at any check point of its bytecode, inside ``Popen`` after the fork
    or right after *spawn* returned, before a handle a ``finally``
    could kill is bound (the ownership :func:`_run_log_matcher` gives
    the matcher child).  The owner thread receives no injection: it
    runs *spawn*, hands the child over, then runs *own* on it, which
    watches the caller's events and kills the child when the caller
    left without taking it over.  Call it inside the cleanup region
    whose ``finally`` signals *own*.

    Args:
        spawn: Starts the child; its exception is raised here.
        own: Runs on the owner thread for as long as the child needs
            watching (:func:`_stop_monitor`, :func:`_watch_job`).

    Returns:
        The started child, and the future of its exit status
        (:func:`_own_child`).  The child is the owner thread's alone to
        signal and to reap: the caller watches it without reaping
        (:func:`exited_unreaped`) and reads its status from the future.

    Raises:
        ToolCallInterrupted: When the running tool call was interrupted
            while waiting for the child; the owner then kills it.
    """
    handoff: Future[subprocess.Popen] = Future()
    ended: Future[int | None] = Future()
    # *spawn* runs in a copy of this thread's context: the child's
    # environment is the calling run's (``_clean_env``).
    spawn_in_context = functools.partial(contextvars.copy_context().run, spawn)
    owner = threading.Thread(
        target=_own_child, args=(spawn_in_context, own, handoff, ended), daemon=True,
    )
    # A Stop raised as the start takes the lock of the thread's event
    # would leave the owner blocked for good, its child never spawned.
    tool_interrupt.call_without_injection(owner.start)
    return tool_interrupt.result_interruptible(handoff), ended


def _spawn_job(
    popen_kwargs: dict[str, Any], log_path: Path, cwd: str | None, private_dir: str | None = None,
    followed: list[IO[bytes]] | None = None,
) -> subprocess.Popen:
    """Start a background job's shell: stdout and stderr on *log_path*, stdin ``/dev/null``.

    A launch that fails leaves no log behind.  *private_dir* is the
    sub-agent's private folder, if the job is one's (:func:`_clean_env`).
    *followed* is the list of a caller that reads the job's output as it
    grows (:meth:`UsefulTools._run_then_detach`): it receives the log,
    open for reading before the shell runs.  Opened by its name once the
    shell ran, the log of a command that deletes it (``rm -rf "$TMPDIR"``
    deletes the folder it is in) was not found whenever the shell got
    there first, as it did on a busy machine: the call failed and the
    command was killed half done.
    """
    try:
        with _open_own(log_path, "wb") as log_file:
            if followed is not None:
                followed.append(_open_own(log_path, "rb"))
            return popen_process_group(
                **_for_whoever(popen_kwargs, cwd, private_dir),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=cwd,
            )
    except BaseException:
        if followed:
            followed.pop().close()  # before the unlink: Windows deletes no file held open
        log_path.unlink(missing_ok=True)
        raise


# Held by ``Edit`` for its read-modify-write of a file and by ``Write`` for
# its overwrite or append: the tool instances of a task and its sub-agents
# (threads of one process editing the same tree) would otherwise undo each
# other's changes, both calls reporting success, when one's write landed
# between another's read and write of the same file.  Taken through
# :func:`locked_call` (an ``RLock`` for its owner check): a task thread
# parked in an untimed ``acquire`` while another task's write holds the
# lock reaches no check point, so its Stop would wait for that write.
_FILE_WRITE_LOCK = threading.RLock()


def _open_regular(resolved: Path, flags: int, work_dir: str = "") -> int | None:
    """Open *resolved* with the ``os.open`` *flags*: its descriptor, ``None`` when not regular.

    For a guest of the machine the open is :func:`kiss.core.guest.open_file`:
    the file is one the guest may read (write, for *flags* that write)
    with *work_dir* as the work folder, by its real path and by what the
    open really reached, so a symbolic link a program of the guest puts
    in the path between the tool's check and the open gains nothing.

    The type check and the open are one step, on the descriptor: a
    path checked with ``is_file`` and then opened may have been swapped
    for a FIFO meanwhile, and ``open`` of a FIFO with no writer (no
    reader, for a write) blocks in C for good, where no Stop lands
    (under :data:`_FILE_WRITE_LOCK` it would hold every Write and Edit
    of the daemon).  The open is non-blocking where the flag exists, so
    a FIFO is seen by ``fstat`` instead of waited for (one opened for
    writing with no reader fails at once), and closed again, as is a
    descriptor ``fstat`` fails on.  The caller owns the descriptor
    returned and runs where no Stop can part the two (:func:`_unstopped`,
    :func:`_open_own`).

    Args:
        resolved: The path to open.
        flags: ``os.O_RDONLY``, or ``os.O_WRONLY | os.O_CREAT`` with
            ``os.O_TRUNC``, ``os.O_APPEND`` or ``os.O_EXCL``; a file
            created gets the mode ``open`` gives.
        work_dir: The work folder of the run, for a guest; without one
            a guest's file is in the guest's home.

    Raises:
        OSError: When the file cannot be opened (``FileNotFoundError``
            when it does not exist and *flags* do not create it,
            ``PermissionError`` for a file a guest may not open).
    """
    # O_BINARY: on Windows a descriptor is opened in the C runtime's text mode, where
    # ``os.read`` drops the ``\r`` of a ``\r\n`` and ends the file at its first ``\x1a``.
    flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if guest.active():
        try:
            fd = guest.open_file(resolved, flags, work_dir)
        except guest.Refused as e:
            raise PermissionError(str(e)) from e
    else:
        fd = os.open(resolved, flags, 0o666)
    regular = False
    try:
        regular = stat.S_ISREG(os.fstat(fd).st_mode)
        return fd if regular else None
    finally:
        if not regular:
            os.close(fd)


def _run_unstopped(work: Callable[[], Any], result: Future[Any]) -> None:
    """Body of the thread of :func:`_unstopped`: give *result* what *work* returns or raises.

    Nothing runs for a *result* its caller cancelled: a Stop took the
    caller away before this began.
    """
    if not result.set_running_or_notify_cancel():
        return
    try:
        result.set_result(work())
    except BaseException as e:  # the caller's to see, whatever it is
        result.set_exception(e)


def _unstopped[**P, T](fn: Callable[P, T]) -> Callable[P, T]:
    """Decorator: run *fn* on a thread of its own, where no Stop is injected, and wait for it.

    For a function that holds a file descriptor only a local variable
    knows (from :func:`_open_regular` to the ``with`` that closes it).
    The server's Stop is injected into the task thread at any check
    point of its bytecode: one landing in that interval left the
    descriptor open for the life of the daemon.  The thread started
    here receives no injection, so it always reaches its close, and the
    caller leaves only once it has, or with the work cancelled where a
    Stop took it out of the thread's start: a Stop still finds the file
    whole, and :data:`_FILE_WRITE_LOCK`, which the caller holds, still
    covers the write.  The Stop is held back for the start and for each
    call on the future, the wait for the work included (no Stop cut that
    one short before either): raised as one of them takes its lock, it
    left the thread blocked on that lock for good.
    """

    @functools.wraps(fn)
    def call_unstopped(*args: P.args, **kwargs: P.kwargs) -> T:
        result: Future[T] = Future()
        work = functools.partial(fn, *args, **kwargs)
        # The file is opened for whoever the caller works for (a guest's is checked).
        worker = threading.Thread(
            target=user_context.run_in,
            args=(user_context.current(), _run_unstopped, work, result),
            daemon=True,
        )
        try:
            tool_interrupt.call_without_injection(worker.start)
            return tool_interrupt.call_without_injection(result.result)
        finally:
            # Not cancelled: the work has begun, wait for its end.
            if not tool_interrupt.call_without_injection(result.cancel):
                tool_interrupt.call_without_injection(result.exception)

    return call_unstopped


@_unstopped
def _read_regular(resolved: Path, work_dir: str = "") -> str | None:
    """Return the UTF-8 text of the regular file *resolved*, ``None`` when it is not one.

    The line endings are the file's: nothing is translated.

    Args:
        resolved: The path to read (:func:`_open_regular`).
        work_dir: The work folder of the run (:func:`_open_regular`).

    Raises:
        OSError: When the file cannot be opened (``FileNotFoundError``
            when it does not exist).
        UnicodeDecodeError: When it is not UTF-8 text.
    """
    fd = _open_regular(resolved, os.O_RDONLY, work_dir)
    if fd is None:
        return None
    with open(fd, encoding="utf-8", newline="") as f:
        return f.read()


class _Start(io.RawIOBase):
    """The bytes a file held when it was opened: its first ones, as many as its size then.

    A file read to its end is read for as long as a writer appends to
    it faster than its lines are counted (a job's log): the ``Read``
    did not return while the job wrote, and no Stop reached it, held
    back for the length of the read (:func:`_unstopped`).  What the
    kernel generates (``/proc``) has no size and is read to its end: a
    file of size 0 on a filesystem that holds no data blocks.  On any
    other filesystem a size of 0 is an empty file (a log its job has
    not written to yet), whatever is written to it after the open.
    """

    def __init__(self, fd: int) -> None:
        """Read the file open at *fd*, a descriptor this object owns and closes."""
        self._fd = fd
        self._left: int | None = os.fstat(fd).st_size
        if not self._left and hasattr(os, "fstatvfs") and not os.fstatvfs(fd).f_blocks:
            self._left = None  # generated: read to its end

    def readable(self) -> bool:
        """Return True: the file is one to read."""
        return True

    def readinto(self, buffer: Any) -> int:
        """Read the next bytes into *buffer*; their number, 0 once the size at the open is read."""
        if self._left is None:
            data = os.read(self._fd, len(buffer))
        else:
            data = os.read(self._fd, min(len(buffer), self._left))
            self._left -= len(data)
        buffer[: len(data)] = data
        return len(data)

    def close(self) -> None:
        """Close the descriptor."""
        if not self.closed:
            os.close(self._fd)
        super().close()


def _pieces(f: IO[str]) -> Iterator[str]:
    """Yield the text of *f* in pieces: each the end of a line, or a part of a longer one.

    A line ends with its ``\\n``; a ``\\r\\n`` comes as ``\\n``, and a
    lone ``\\r`` stays in its line, which ends where grep and sed end
    it.  A piece has :data:`_READ_CHARS` characters and one at most, so
    a file of one line is never held whole, and only a line longer
    than that comes in more than one piece.
    """
    held = ""  # the ``\r`` a full piece ended with: half of a ``\r\n`` when ``\n`` is read next
    while read := f.readline(_READ_CHARS):
        piece, held = held + read, ""
        if piece.endswith("\r\n"):
            piece = piece[:-2] + "\n"
        elif piece.endswith("\r") and len(read) == _READ_CHARS:  # a shorter one ends the file
            piece, held = piece[:-1], "\r"
        yield piece
    if held:
        yield held


def _cut_line(piece: str, pieces: Iterator[str], limit: float) -> tuple[str, int]:
    """Return the line *piece* begins, cut, and its length; its other pieces come from *pieces*.

    Of a line longer than *limit* characters the first *limit* are
    kept, wherever its pieces end, and the rest is read and counted
    (under a negative *limit* nothing is kept): a line costs what is
    shown of it, however long it is.
    """
    parts: list[str] = []
    size = 0
    while piece:
        if size < limit:
            parts.append(piece[: int(min(limit - size, len(piece)))])
        size += len(piece)
        piece = "" if piece.endswith("\n") else next(pieces, "")
    return "".join(parts), size


@_unstopped
def _scan_text(
    resolved: Path, start_line: int, max_lines: int, budget: float,
    outline_lines: int, file_path: str, work_dir: str = "",
) -> tuple[list[str], int, str | None] | None:
    """Read the regular file *resolved* for ``Read``; ``None`` when it is not a regular file.

    The file is read once (:func:`_pieces`), as far as its size when it
    was opened (:class:`_Start`).  A line is kept only when
    the window has it or an outline may list it, and then cut
    (:func:`_cut_line`) to *budget* characters plus the
    :data:`_READ_CHARS` a clip after its secrets are replaced is made
    from.  An outline lists a line whose kept part is a definition
    however the line goes on; the entry of a line that was cut, or
    that is longer than *budget*, is clipped to it and says so.

    Args:
        resolved: The path to read (:func:`_open_regular`).
        start_line: The first line of the window, counted from 1.
        max_lines: The most lines of the window.
        budget: The characters after which no line is added to the
            window; ``math.inf`` keeps every line of it whole.
        outline_lines: The lines past which the file gets an outline
            (:func:`_outline`); 0 for none.
        file_path: The path as the model passed it, for the outline.
        work_dir: The work folder of the run (:func:`_open_regular`).

    Returns:
        The window's lines, the file's line count and its outline
        (``None`` when it gets none).

    Raises:
        OSError: When the file cannot be opened.
        UnicodeDecodeError: When it is not UTF-8 text, wherever in it.
    """
    fd = _open_regular(resolved, os.O_RDONLY, work_dir)
    if fd is None:
        return None
    pattern = None  # what a line an outline lists starts with
    if outline_lines:
        markdown = Path(file_path).suffix.lower() in _MARKDOWN_SUFFIXES
        pattern = _OUTLINE_HEADING_RE if markdown else _OUTLINE_SYMBOL_RE
    window: list[str] = []
    entries: list[str] = []
    total = kept = chars = found = 0  # lines; characters of the window, of the file; entries
    with io.TextIOWrapper(io.BufferedReader(_Start(fd)), encoding="utf-8", newline="\n") as f:
        pieces = _pieces(f)
        for piece in pieces:
            total += 1
            windowed = start_line <= total < start_line + max_lines and kept <= budget
            limit = budget + _READ_CHARS if windowed or pattern else -1
            line, size = _cut_line(piece, pieces, limit)
            chars += size
            if windowed:
                window.append(line)
                kept += len(line)
            # ``function`` ends no definition when the part cut off begins with a letter
            if pattern and pattern.match(line) and (len(line) == size or pattern.match(line + "x")):
                found += 1
                if len(entries) < _OUTLINE_MAX_ENTRIES:
                    text = line.strip()
                    if len(text) > budget or len(line) < size:
                        cut = int(budget)
                        text = f"{_redacted_start(text)[:cut]} [line clipped to {cut} chars]"
                    entries.append(f"{total}: {text}")
    outlined = 0 < outline_lines < total
    return window, total, _outline(file_path, total, chars, found, entries) if outlined else None


@_unstopped
def _read_regular_bytes(resolved: Path, limit: int, work_dir: str = "") -> bytes | None:
    """Return the first *limit* bytes of the regular file *resolved*, ``None`` when it is not one.

    Args:
        resolved: The path to read (:func:`_open_regular`).
        limit: The most bytes to read.
        work_dir: The work folder of the run (:func:`_open_regular`).

    Raises:
        OSError: When the file cannot be opened.
    """
    fd = _open_regular(resolved, os.O_RDONLY, work_dir)
    if fd is None:
        return None
    with open(fd, "rb") as f:
        return f.read(limit)


@_unstopped
def _guest_folder_names(folder: Path, work_dir: str) -> list[str]:
    """Return the names in *folder* for a guest: of the folder that was really opened.

    Raises:
        OSError: When the folder cannot be opened (``PermissionError``
            for one the guest may not read).
    """
    try:
        fd = guest.open_file(folder, os.O_RDONLY | os.O_DIRECTORY, work_dir)
    except guest.Refused as e:
        raise PermissionError(str(e)) from e
    try:
        return os.listdir(fd)
    finally:
        os.close(fd)


def _folder_names(folder: Path, work_dir: str | None) -> list[str]:
    """Return the names of the entries of *folder*, for whoever is current.

    A guest of the machine gets the names of a folder the guest may
    read (:func:`kiss.core.guest.open_file`, with *work_dir* as the work
    folder), listed through its descriptor: a symbolic link a program of
    the guest puts in the folder's place does not get an owner's folder
    listed.  The owner gets the names that may be shown
    (:func:`kiss.core.guest.browsable`): none of a folder of another
    user of the machine.

    Raises:
        OSError: When the folder cannot be listed.
    """
    if guest.active():
        return _guest_folder_names(folder, work_dir or "")
    with guest.one_look():
        return [entry.name for entry in folder.iterdir() if guest.browsable(str(entry))]


@_unstopped
def _write_regular(resolved: Path, content: str, flags: int, work_dir: str = "") -> None:
    """Write *content* into the regular file *resolved* in place, as UTF-8, line endings as given.

    The file is created when missing; *flags* say where the text goes
    (``os.O_TRUNC`` replaces the file's text, ``os.O_APPEND`` follows
    it, ``os.O_EXCL`` takes a new file only: ``FileExistsError`` for one
    that exists).  The text is encoded before the file is opened: the open is
    what empties the file, and a text UTF-8 cannot encode (a lone
    surrogate) left it empty behind the error.

    Raises:
        OSError: When the file cannot be opened, or is not a regular
            file (:func:`_open_regular`): a write into a FIFO or a
            device could block for good.
        UnicodeEncodeError: When *content* is not text UTF-8 encodes
            (nothing is opened, nothing written).
    """
    data = content.encode("utf-8")
    fd = _open_regular(resolved, os.O_WRONLY | os.O_CREAT | flags, work_dir)
    if fd is None:
        raise OSError(
            f"{resolved} is not a regular file (FIFO/device/socket); refusing to write to it"
        )
    with open(fd, "wb") as f:
        f.write(data)


def _not_regular_error(file_path: str) -> str:
    """Return the error of a ``Read`` of *file_path* that is not a regular file."""
    return (
        f"Error: {file_path} is not a regular file "
        f"(FIFO/device/socket); reading it could block forever. "
        f"Use Bash (which has a timeout) if you really need its "
        f"contents."
    )


_INODE_XATTRS = ("security.", "trusted.")
"""The extended attributes only the inode itself keeps (:func:`_copy_xattrs`)."""
_KEPT_XATTRS = ("user.", "system.posix_acl_access", *_INODE_XATTRS)
"""The extended attributes a rewritten file keeps: the user's own, the ACL and the inode's."""


def _xattrs(path: Path | int) -> dict[str, bytes]:
    """Return the extended attributes of *path* that a rewrite of it has to keep.

    *path* is a file's name, or the descriptor of one that is open.

    Those of :data:`_KEPT_XATTRS`: any other is the file system's own
    (an NFSv4 ACL made from the mode, a layout) and no two files hold
    the same.  None where the system keeps none.

    Raises:
        OSError: When they cannot be listed or read.
    """
    if sys.platform != "linux":  # pragma: no cover — ``os.listxattr`` is Linux's
        return {}
    try:
        names = os.listxattr(path)
    except OSError as error:  # pragma: no cover — a file system that lists none (FUSE, 9p)
        if error.errno != errno.ENOTSUP:
            raise
        return {}
    return {name: os.getxattr(path, name) for name in names if name.startswith(_KEPT_XATTRS)}


def _copy_xattrs(source: Path, target: int) -> None:
    """Give *target*, a new file beside *source*, the extended attributes of *source*.

    *target* is the descriptor the new file is open on, not its name:
    that is whatever stands there by now (in a folder that is shared,
    a link that a program of another user put in its place).

    The ``user.*`` attributes and the POSIX ACL of *target* become
    those of *source*: the ones that differ are set, and an ACL
    *target* got from the directory's default one is removed where
    *source* has none.  A ``security.*`` or ``trusted.*`` attribute (a
    label, a capability, a hash of the content) is the kernel's or the
    administrator's to give: it is left alone, and is in order where
    *target* was made with the value *source* holds (the label of the
    directory's files).

    Raises:
        PermissionError: When a ``security.*`` or ``trusted.*``
            attribute differs: only the inode of *source* keeps it.
        OSError: When an attribute cannot be read, set or removed.
    """
    if sys.platform != "linux":  # pragma: no cover — ``os.setxattr`` is Linux's
        return
    wanted, held = _xattrs(source), _xattrs(target)
    for name in wanted.keys() | held.keys():
        if wanted.get(name) == held.get(name):
            continue
        if name.startswith(_INODE_XATTRS):
            raise PermissionError(errno.EPERM, "no new file can be given the attribute", name)
        if name in wanted:
            os.setxattr(target, name, wanted[name])
        else:
            os.removexattr(target, name)


def _write_file(resolved: Path, content: str, work_dir: str = "", create: bool = False) -> None:
    """Replace the content of *resolved* with *content*, as UTF-8 with its line endings as given.

    With *create* the file is one the caller found absent and may not
    replace (its model has not read it): it is made, and one another
    writer made since, of this process or of another, is left as it is
    (``FileExistsError``).  The text then gets its name with
    ``os.link``, which replaces nothing, where the rename below
    replaced a file nobody had read; a write in place opens the file
    with ``os.O_EXCL``.  The link is of the temporary file itself, never
    of what a symbolic link put in its place leads to (``os.link``
    follows one by default): in a folder that is shared, a program of
    another user would get a file from elsewhere named in it.

    A guest's file (:mod:`kiss.core.guest`) is written in place, opened
    as :func:`_open_regular` opens it for a guest: the temporary file
    and the rename described below go by path, through a folder the
    guest's programs write, where a symbolic link put in the path would
    send them to a file of the owner.  The rest is the owner's.

    The text goes to a sibling temporary file renamed over *resolved*
    (``os.replace``, atomic), with the mode of the file it replaces: a
    Stop injected between the truncating open and the write of an
    in-place ``write_text`` left the file empty for good, and another
    agent's Read meanwhile returned ``(file is empty)``; a reader now
    sees the old text or the new.  A file with other hard links is
    written in place, through the link, as :func:`_sed_replaces_link`
    promises (the rename would cut it from its other names); so is a
    file whose directory refuses the temporary file, one that is a
    mount point (a single file bound into a sandbox or a container: the
    rename over it is refused as busy), and one this user may not write
    (the rename takes the directory's permission only: a read-only file
    is refused, as the shell's ``>`` refuses it).  The temporary file
    is given the owner, the group and the extended attributes of the
    file it replaces (:func:`_copy_xattrs`: a rename dropped its ACL,
    which may deny a user what the mode allows); where that is refused
    or not supported the file is written in place too.  Until it has
    them the temporary file of an existing file is its owner's alone:
    made with the mode of a new file, it held the new text of a private
    file where others could read it.  It is given them through its
    descriptor, before it is closed: given to its name, they went to
    whatever stood there by then, in a folder that is shared a link
    to a file elsewhere.  Any other failure (a full disk)
    leaves the old text.  The temporary name does not carry the file's:
    a name near the file system's limit leaves no room for a longer
    sibling.
    """
    flags = os.O_EXCL if create else os.O_TRUNC  # of a write in place
    if guest.active():
        _write_regular(resolved, content, flags, work_dir)
        return
    try:
        st: os.stat_result | None = resolved.stat()
    except FileNotFoundError:
        st = None
    if st is not None and (create or st.st_nlink > 1 or not os.access(resolved, os.W_OK)):
        _write_regular(resolved, content, flags)
        return
    tmp = resolved.with_name(f".{uuid.uuid4().hex}.tmp")
    # ``os.open`` itself is the opener: no frame of this thread holds the bare descriptor.
    private = None if st is None else functools.partial(os.open, mode=0o600)
    try:
        with open(tmp, "x", encoding="utf-8", newline="", opener=private) as f:
            f.write(content)
            if st is not None:
                f.flush()  # a write after them would take a set-user-ID bit off again
                made = os.fstat(f.fileno())
                if (made.st_uid, made.st_gid) != (st.st_uid, st.st_gid):
                    os.fchown(f.fileno(), st.st_uid, st.st_gid)
                _copy_xattrs(resolved, f.fileno())
                os.fchmod(f.fileno(), stat.S_IMODE(st.st_mode))
        if create:
            os.link(tmp, resolved, follow_symlinks=False)
        else:
            os.replace(tmp, resolved)
    except OSError as error:
        in_place = isinstance(error, PermissionError) or error.errno in (errno.EBUSY, errno.ENOTSUP)
        if not in_place:
            raise
        _write_regular(resolved, content, flags)
    finally:
        tmp.unlink(missing_ok=True)


def _write_or_append(
    resolved: Path, content: str, pending: tuple[Path, str, str] | None, work_dir: str = "",
    create: bool = False,
) -> None:
    """The critical section of :meth:`UsefulTools.Write`: overwrite *resolved*, or append to it.

    Raises:
        FileExistsError: With *create*, when a text to write whole finds
            the file there (:func:`_write_file`); an append keeps what
            the file holds, so it is made either way.
    """
    if pending is not None and (resolved, content) == (pending[0], pending[1] + pending[2]):
        # The Write stands for an append (``_pending_append``): the body
        # goes after what the file holds as the Write lands, the file
        # opened for appending as the shell's ``>>`` opens it, so what
        # another writer appended since the file was read for the
        # call, or appends now, is kept.
        _write_regular(resolved, pending[2], os.O_APPEND, work_dir)
    else:
        _write_file(resolved, content, work_dir, create)


def _edit_locked(
    file_path: str, resolved: Path, pairs: list[tuple[str, str, bool]], exact: bool = False,
    rewrite: MechanicalEdit | None = None, work_dir: str = "",
) -> str | tuple[str, list[list[tuple[int, int]]]]:
    """The critical section of :meth:`UsefulTools.Edit`: apply *pairs* to *resolved*.

    An *exact* edit matches each ``old`` verbatim: neither the CRLF
    retry nor the whitespace-tolerant one is made.  Pairs standing for
    the shell *rewrite* are written only while they are the ones exact
    for the text the file holds now (:meth:`MechanicalEdit.edits_for`):
    a writer since the command was read may have left a text the
    command changes otherwise (a line holding a ``sed`` pattern twice).

    Returns:
        The new content and, per edit, the ``(begin, end)`` span in it of
        what each of its occurrences changed (:func:`_changed_part`), in
        file order, or the error naming what went wrong (nothing written).
    """
    original = _read_regular(resolved, work_dir)
    if original is None:
        return f"Error: File not found: {file_path}"
    content = original
    crlf = "\r\n" in content
    # Per edit, the span in the final content of what each occurrence changed.
    placed: list[list[tuple[int, int]]] = []
    for index, (old, new, every) in enumerate(pairs, 1):
        label = f"edit {index}: " if len(pairs) > 1 else ""
        if old == new:
            return f"Error: {label}new_string must be different from old_string"
        if old == "":
            return (
                f"Error: {label}old_string must not be empty. "
                "Use the Write tool to create or overwrite a file."
            )
        count = content.count(old)
        # A one-line old string is found as it is in a CRLF file too: the
        # lines its new text adds still take the file's line ends.
        if not exact and (count == 0 or "\n" not in old):
            old, new = _crlf_edit(old, new, crlf)
            count = content.count(old)
        position = content.find(old)
        if count == 0 and not every and not exact:
            matches = tolerant_matches(content, old)
            if len(matches) > 1:
                return (
                    f"Error: {label}String not found verbatim; ignoring "
                    f"whitespace it matches {len(matches)} places (not unique). "
                    "Include more surrounding lines in old_string."
                )
            if matches:
                match = matches[0]
                position, count = match.start, 1
                old, new = content[match.start:match.end], reindent(new, match.indent)
        if count == 0:
            return f"Error: {label}String not found in file.{_nearest(content, old)}"
        if not every and count > 1:
            return (
                f"Error: {label}String appears {count} times (not unique). "
                f"Use replace_all=True to replace all occurrences."
            )
        offset, replaced, changed = _changed_part(old, new)
        starts = (
            [m.start() + offset for m in re.finditer(re.escape(old), content)]
            if every else [position + offset]
        )
        placed = [
            _moved_by_later_edit(spans, starts, replaced, len(changed)) for spans in placed
        ]
        shift = len(changed) - replaced
        placed.append([
            (start + shift * nth, start + shift * nth + len(changed))
            for nth, start in enumerate(starts)
        ])
        content = (
            content.replace(old, new) if every
            else content[:position] + new + content[position + len(old):]
        )
    if rewrite is not None and rewrite.edits_for(original) != pairs:
        return (
            f"Error: {file_path} changed since the {rewrite.what} was read as this Edit, which "
            "the command no longer stands for: nothing was written. Re-issue the command."
        )
    _write_file(resolved, content, work_dir)
    return content, placed


class _StreamCallbackError(Exception):
    """The caller's ``stream_callback`` raised *error* (:meth:`UsefulTools._stream`).

    Tells :meth:`UsefulTools._run_once` the callback's exception,
    which propagates out of ``Bash``, from an internal failure of the
    command's launch or wait, which is an ``Error:`` result.
    """

    def __init__(self, error: Exception) -> None:
        super().__init__(error)
        self.error = error


class UsefulTools:
    """A hardened collection of useful tools with improved security."""

    def __init__(
        self,
        stream_callback: Callable[[str], None] | None = None,
        stop_event: threading.Event | None = None,
        work_dir: str | None = None,
        jobs: dict[str, BackgroundJob] | None = None,
        private_dir: str | None = None,
        scratch_dir: str | None = None,
    ) -> None:
        """Initialise the tools.

        Args:
            stream_callback: Optional sink that receives Bash output line
                by line for live streaming to the UI.
            stop_event: Optional event signalled by the host agent when
                the user requests a stop; the Bash tool kills the
                running command's process group.
            work_dir: Agent working directory.  When set, ``Bash``
                subprocesses are launched with ``cwd=work_dir`` and the
                ``KISS_WORKDIR`` env var is forced to ``work_dir`` so
                project scripts that derive a "project root" from it
                stay inside the worktree the agent is operating on.
            jobs: Registry of background jobs (job id ->
                :class:`BackgroundJob`) shared with the host agent, so
                jobs started by an earlier tool instance stay addressable
                through ``bash_job``.  A fresh private registry when
                ``None``.
            private_dir: A sub-agent's private folder
                (:data:`~kiss.core.kiss_tmp.SUBAGENT_DIR_PREFIX`):
                its scratch dir and the temp directory of its commands.
            scratch_dir: The scratch dir of a task that is no sub-agent
                (its folder of the agents' temp directory).  The tools
                keep their job logs and spilled output in the scratch
                dir (:func:`_tools_dir`).
        """
        self.stream_callback = stream_callback
        self.stop_event = stop_event
        self.work_dir = work_dir
        self.private_dir = private_dir
        self.scratch_dir = private_dir or scratch_dir
        # Background jobs started by ``Bash(background=True)``, by job id.
        self._jobs: dict[str, BackgroundJob] = {} if jobs is None else jobs
        # Read dedupe: sha256 of a window's text the model was shown ->
        # (step, path, lines) of the Read that showed it (see :meth:`Read`).
        self._reads_shown: dict[str, tuple[int, str, str]] = {}
        # Returns the agent's current step number, for the Read dedupe note;
        # set by the agent that registers these tools.  Without one the
        # note numbers this instance's Read calls.
        self.current_step: Callable[[], int] | None = None
        # Set by the agent that registers these tools: says when every
        # sub-agent job of the task has finished and a result of one is
        # still unread (agent_dispatch.unread_results_note), else "".  A
        # ``Bash(until=)`` poll and a ``bash_job`` wait end early on it:
        # what they wait for can then only be something a child was to
        # leave behind, and its result says what it did instead.
        self.idle_children: Callable[[], str] | None = None
        self._read_calls = 0
        # Outputs spilled to tool-out/ by this instance (see _spill); the
        # tag keeps instances sharing a scratch dir (runs with no task id
        # share the temp directory itself) from overwriting each other's files.
        self._spill_count = 0
        self._spill_tag = uuid.uuid4().hex[:6]
        # Files this instance has shown the model (Read) or written itself
        # (Write, Edit), keyed by ``edit_guards.repo_read_key`` so a file
        # shown at the main checkout stays read at its worktree path.
        # Edit and Write refuse an existing file that is not in this set,
        # so the read-before-modify rule of SYSTEM.md is enforced by the
        # tools and not only requested by the prompt.
        self._read_keys: set[str] = set()
        # Files this instance wrote (Write, Edit): listed in a
        # continuation's first message.
        self.written_files: set[Path] = set()
        # Snapshots saved by ``checkpoint`` for ``rollback``, by name.
        self._checkpoints = Checkpoints(stop_event)
        # Set by the agent that registers these tools: the Write/Edit a
        # shell rewrite stands for is then raised as a ToolRedirect for
        # the agent to make (its hook, guard and events see it) instead
        # of being made here directly, as it is without an agent.
        self.redirect = False
        # The append a here-document copy stands for (:meth:`_write_instead`):
        # the file, its text when the copy was read for the Write and the
        # body.  The ``Write`` made for it appends to what the file holds
        # by then (an append does not overwrite what another writer added
        # in between); any other call forgets it.
        self._pending_append: tuple[Path, str, str] | None = None
        # The rewrite an ``Edit`` stands for (:meth:`_edit_instead`): the file,
        # the pairs exact for its text when the command was read, and the
        # rewrite.  The ``Edit`` made for it is refused when the file holds
        # a text by then for which the command means other pairs
        # (:func:`_edit_locked`); any other call forgets it.
        self._pending_edit: tuple[Path, list[tuple[str, str, bool]], MechanicalEdit] | None = None

    def _mark_read(self, resolved: Path) -> None:
        """Record that the model has seen *resolved* (a Read, a Write, or a Bash view of it)."""
        self._read_keys.add(repo_read_key(resolved))

    def _is_read(self, resolved: Path) -> bool:
        """Return whether the model has seen *resolved*, at this path or at its other checkout."""
        return repo_read_key(resolved) in self._read_keys

    def forget_reads(self) -> None:
        """Forget which file windows the model has already been shown.

        Called by the agent when earlier tool outputs left the model's
        context (compaction, a new session: its ``context_reset_hook``),
        so the next ``Read`` of an unchanged file returns its content
        instead of the dedupe stub.  The read set is kept: the model has
        still seen the file once in this task, so Edit and Write stay
        permitted on it.
        """
        self._reads_shown.clear()

    def _step(self) -> int:
        """Return the step number the Read dedupe note cites (:attr:`current_step`)."""
        return self.current_step() if self.current_step is not None else self._read_calls

    def _unread_error(self, file_path: str, verb: str) -> str:
        """Return the error text for modifying a file the model has not read."""
        return (
            f"Error: {file_path} has not been read in this session. "
            f"Call Read on it before {verb} it."
        )

    def _unread_edit_refusal(self, file_path: str, resolved: Path, old_string: str) -> str:
        """Refuse an Edit of an unread file, showing the region around *old_string*.

        The refusal is itself a read of that region (the file is marked
        read), so the next Edit call can go ahead without a separate
        Read; the edit is not applied here — the read-before-modify
        rule stays a rule.
        """
        try:
            content = _read_regular(resolved, self.work_dir or "")
        except (OSError, UnicodeDecodeError):
            content = None
        if content is None:
            return self._unread_error(file_path, "editing")
        self._mark_read(resolved)
        return (
            f"Error: {file_path} had not been read in this session, so the edit was NOT "
            f"applied. The region around old_string is shown below (the file now counts "
            f"as read): re-issue the Edit with the exact current text.\n"
            + region_around_string(content, old_string)
        )

    def _spawn(self, command: str, cwd: str | None) -> subprocess.Popen:
        """Launch *command* in *cwd* with the shared Popen configuration.

        Output (stdout + stderr combined) is captured as UTF-8 text and
        the child runs with a cleaned environment and ``/dev/null`` as
        its stdin, as a background job does: with the stdin of this
        process (an open pipe, the terminal of the CLI) a command that
        reads its input waited for it until the timeout.
        Invalid UTF-8 bytes in the output (e.g. ``cat`` of a binary,
        ``grep`` on a binary file) are replaced with U+FFFD instead of
        raising ``UnicodeDecodeError`` — strict decoding would lose the
        ENTIRE output (and, on the streaming path, leak the exception
        out of the tool) even when the command itself succeeded.

        Args:
            command: The shell command to execute.
            cwd: The directory :meth:`_resolve_cwd` chose for this
                command before its guards checked it.  It is not
                resolved again here: a worktree removed since makes the
                launch fail with ``FileNotFoundError`` instead of running
                the command in a fallback directory no guard checked.

        Returns:
            The started subprocess.
        """
        return popen_process_group(
            **_for_whoever(_popen_kwargs(command), cwd, self.private_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
        )

    def _resolve_cwd(self) -> str | None:
        """Return the directory a Bash command runs in.

        ``self.work_dir`` when it exists, its parent repository root when
        the worktree vanished mid-task (:func:`remap_vanished_worktree`),
        ``None`` (inherit the agent's
        cwd) when neither exists or no ``work_dir`` was set.  The
        per-task ``.kiss-worktrees/kiss_wt-*`` worktree can be torn down
        by a concurrent cleanup, discard or crashed merge; falling back
        to the main checkout keeps every later command working instead
        of failing on the missing directory.

        Called once per command: its guards and its launch
        (:meth:`_spawn`, :meth:`_start_background_job`) use the same
        result, so a command never runs in a directory its guards did
        not check.
        """
        cwd: str | None = self.work_dir or None
        if cwd is None or os.path.isdir(cwd):
            return cwd
        fallback = remap_vanished_worktree(Path(cwd))
        if fallback.is_dir():
            logger.warning(
                "Bash work_dir %r vanished mid-task; falling back to parent repo root %r",
                cwd,
                str(fallback),
            )
            return str(fallback)
        logger.warning(
            "Bash work_dir %r vanished mid-task and no fallback parent exists; running without cwd",
            cwd,
        )
        return None

    def _start_background_job(
        self, command: str, cwd: str | None, machine: str = "",
        followed: list[IO[bytes]] | None = None, outlives_stop: bool = False,
        launched: list[BackgroundJob] | None = None,
    ) -> tuple[BackgroundJob | None, str]:
        """Start *command* detached and register it as a background job.

        Equivalent to ``nohup command > log 2>&1 < /dev/null &``: the
        child runs in its own session (so no terminal SIGHUP can reach
        it), reads stdin from ``/dev/null`` and writes stdout and stderr
        to ``bash_jobs/<job_id>.log`` in the scratch dir
        (:func:`_tools_dir`).  Unlike a shell ``&``
        the tool keeps the ``Popen`` handle, so :meth:`bash_job` can
        report the exit code and a task Stop kills the job's process
        group like it kills a foreground command.

        With *machine* (a registered SSH machine, ``/machine add``) the
        command runs there through ``ssh``: the ssh client is the local
        job, so the remote output streams into the same local log and
        ``bash_job`` works unchanged; an experiment on a bench node is
        one turn to start and one to collect.

        Args:
            command: The shell command to run.
            cwd: The directory :meth:`_resolve_cwd` chose before the
                command's guards ran (see :meth:`_spawn`).
            machine: Name or address of a registered SSH machine to run
                on; empty runs locally.
            followed: The empty list of a caller that follows the job's
                output (:meth:`_run_then_detach`): it receives the log
                of a job that started, open for reading since before the
                shell ran (:func:`_spawn_job`), for the caller to close.
            outlives_stop: Whether the tool panel's Stop of this call
                leaves a job running whose launch settled (the wait of
                ``on_timeout="background"``); otherwise the job is the
                call's until the call ends (:func:`_watch_job`).
            launched: The empty list of the caller, which receives the
                job before it is registered: a Stop raised as this
                returns reaches the caller before the result does, and
                the caller then drops the job (:meth:`_drop_launched`).

        Returns:
            The registered job and the model-facing text giving its id,
            pid and log path plus how to follow it; ``None`` and a string
            starting with ``Error:`` when it could not be started.
        """
        job_id = "j" + uuid.uuid4().hex[:8]
        popen_kwargs = _popen_kwargs(command)
        if machine and guest.active():
            # ssh would use the keys of the machine's owner.
            return None, (
                "Error: a guest of this machine cannot run a command on another machine "
                "(machine= is the owner's)."
            )
        if machine:
            from kiss.agents.sorcar.machines import find_machine, ssh_command

            found = find_machine(machine)
            if found is None:
                return None, f"Error: no registered machine named {machine!r} (see /machine list)."
            if not found.ssh:
                return None, (
                    f"Error: machine {found.name!r} was registered by URL, not over ssh; a "
                    "background job can only be started on an SSH machine."
                )
            popen_kwargs = {"args": ssh_command(found.ssh, command=command)}
        # The shell is spawned by the watcher thread that owns it
        # (:func:`_spawn_owned`): a Stop injected anywhere in this
        # region, inside ``Popen`` after the fork included, or a failure
        # before the job is registered, ends with the shell killed
        # (:func:`_watch_job`) instead of running on with no watcher and
        # no job id anyone could kill it by.
        settled, registered, kill, released = (threading.Event() for _ in range(4))
        log_path = process = None
        try:
            try:
                try:
                    log_path = _tools_dir(self.scratch_dir, JOB_LOG_DIR) / f"{job_id}.log"
                    process, ended = _spawn_owned(
                        functools.partial(
                            _spawn_job, popen_kwargs, log_path, cwd, self.private_dir, followed,
                        ),
                        functools.partial(
                            _watch_job, self.stop_event, settled=settled, registered=registered,
                            interrupt=tool_interrupt.current_tool_interrupt_event(),
                            kill=kill, released=released, log_path=log_path,
                            call=None if outlives_stop else tool_interrupt.current_tool_call(),
                        ),
                    )
                except (OSError, ValueError) as e:
                    # ValueError: a command ``Popen`` cannot pass on (a NUL byte, a lone
                    # surrogate).
                    logger.debug("Exception caught", exc_info=True)
                    return None, f"Error: could not start background job: {e}"
                job = BackgroundJob(
                    job_id,
                    f"[{machine}] {command}" if machine else command,
                    log_path,
                    process,
                    time.monotonic(),
                    ended,
                    kill,
                    released,
                )
                if launched is not None:
                    launched.append(job)
                self._jobs[job_id] = job
                registered.set()
            finally:
                # The watcher waits on this event: a Stop raised as ``set`` takes
                # its lock left the lock held and the watcher blocked on it for
                # good, the job running whatever was stopped or asked to be killed.
                tool_interrupt.call_without_injection(settled.set)
            where = f" on {machine}" if machine else ""
            return job, (
                f"Started background job {job_id}{where} (pid {process.pid}).\n"
                f"Log: {log_path.as_posix()}\n"
                f'Follow it with bash_job({job_id!r}, action="tail") or block on it with '
                f'bash_job({job_id!r}, action="wait", timeout_seconds=...); '
                f'bash_job({job_id!r}, action="kill") stops it.'
            )
        except BaseException:
            # No result names the job of a launch that does not return: the watcher
            # kills it, and it left its entry and its log behind when the Stop was
            # raised after the launch had settled.  A registered job that outlives
            # its call's Stop is left as a Stop during its wait leaves it.
            if not (outlives_stop and registered.is_set()):
                if followed:
                    followed.pop().close()  # before the unlink: Windows deletes no file held open
                self._drop_job(job_id, kill, process, log_path)
            raise

    def _drop_launched(self, launched: list[BackgroundJob]) -> None:
        """Drop the job a launch gave its caller in *launched*, if any (:meth:`_drop_job`)."""
        for job in launched:
            self._drop_job(job.job_id, job.kill, job.process, job.log_path)

    def _drop_job(
        self, job_id: str, kill: threading.Event, process: subprocess.Popen | None,
        log_path: Path | None,
    ) -> None:
        """Leave nothing of job *job_id*, which no result names: no shell, no entry, no log.

        The watcher kills (*kill*); this thread only waits for the shell
        to be gone, with no check of the Stop it is unwinding from.  A
        second Stop is held back while the watcher is asked (see
        :meth:`bash_job`).  On Windows a process of the killed tree may
        still hold the log for a moment, which would replace the Stop by
        ``PermissionError``.  *process* and *log_path* are ``None`` for a
        launch that was unwound before it had them.
        """
        tool_interrupt.call_without_injection(kill.set)
        if process is not None:
            _exits_within(process, 5)
        self._jobs.pop(job_id, None)
        if log_path is not None:
            unlink_waiting_for_holders(log_path)

    def _wait_for_job(
        self, job: BackgroundJob, timeout_seconds: float, until: re.Pattern[str] | None = None,
    ) -> str:
        """Block until *job* exits, *timeout_seconds* pass, the log matches *until* or a stop lands.

        Polls in 0.2 s slices so the task Stop event and the tool
        panel's interrupt event are observed promptly; a tool-panel
        Stop raises :class:`~kiss.core.tool_interrupt.ToolCallInterrupted`
        after the loop, exactly like a foreground :meth:`Bash`.  The
        log is searched once a second for *until* by a matcher child
        (:func:`_start_log_matcher`) that exits 0 on a match and is
        killed when the wait ends, so a pattern that backtracks for
        minutes cannot hold the task thread past the deadline or a Stop.
        A helper thread (:func:`_run_log_matcher`) owns that child, is
        started inside the cleanup region and ends the child on its own
        at the deadline or either Stop, so a Stop landing anywhere in
        this frame, the launch and the cleanup included, still ends it.

        Returns:
            ``""`` when the wait ran to the job's exit, the deadline, a
            match or a Stop; the ``Error:`` text of a matcher that could
            not be started or ended without a match (the wait ends at
            once then); or the note of :attr:`idle_children` when the
            wait ended early on it.
        """
        deadline = time.monotonic() + timeout_seconds
        done, matched = threading.Event(), threading.Event()
        failed: list[str] = []
        matcher = None
        idle = ""
        if until is not None:
            stops = [
                event
                for event in (self.stop_event, tool_interrupt.current_tool_interrupt_event())
                if event is not None
            ]
            # The matcher is for whoever this thread works for (a guest's is sandboxed).
            matcher = threading.Thread(
                target=user_context.run_in,
                args=(
                    user_context.current(), _run_log_matcher,
                    functools.partial(_start_log_matcher, job.log_path, until),
                    done, stops, deadline, matched, failed,
                ),
                daemon=True,
            )
        try:
            if matcher is not None:
                tool_interrupt.call_without_injection(matcher.start)
            while job.returncode() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or _stop_requested(self.stop_event):
                    break
                if matched.is_set() or failed:
                    break
                idle = self._idle_children_note()
                if idle:
                    break
                time.sleep(min(remaining, 0.2))
        finally:
            done.set()
            if matcher is not None and matcher.is_alive():
                matcher.join(timeout=5)
        tool_interrupt.raise_if_interrupted()
        if failed and until is not None:
            return (
                f"Error: could not start the log matcher for until={until.pattern!r}: {failed[0]}"
            )
        return idle

    def _idle_children_note(self) -> str:
        """Return :attr:`idle_children`'s note (every sub-agent done, a result unread) or ``""``."""
        return self.idle_children() if self.idle_children is not None else ""

    def Read(  # noqa: N802
        self,
        file_path: str,
        max_lines: int = 2000,
        start_line: int = 1,
        force: bool = False,
    ) -> str:
        """Read file contents; a long file with no line range returns its outline first.

        Args:
            file_path: Absolute path to file.
            max_lines: Maximum number of lines to return.
            start_line: 1-indexed line at which to begin the returned
                window.  ``start_line=1`` (the default) reads from the
                top of the file and is backward-compatible.  Values
                less than 1 are rejected; values beyond EOF return an
                explicit sentinel rather than empty content so the
                model is not misled into thinking the file is empty.
            force: Re-send a window whose text an earlier Read of this
                session already returned, from any file or range (by
                default such a Read returns a one-line "unchanged" note
                naming that Read instead of the content).
        """
        if start_line < 1:
            return f"Error: start_line must be >= 1 (got {start_line}); the parameter is 1-indexed."
        if max_lines < 1:
            return f"Error: max_lines must be >= 1 (got {max_lines})."
        self._read_calls += 1
        try:
            self._pending_append = self._pending_edit = None
            resolved = resolve_tool_path(file_path, self.work_dir, Path.exists)
            refusal = guest.readable(str(resolved), self.work_dir or "")
            refusal = refusal or guest.another_users(str(resolved))
            if refusal:
                return f"Error: {refusal}"

            if resolved.is_dir():
                return self._read_directory_listing(file_path, resolved)

            if resolved.exists() and not resolved.is_file():
                return _not_regular_error(file_path)

            # No range asked for: keep the default output budget, the
            # way Bash does, so a 200 KB file does not land whole in
            # the context; the note says where to continue.
            whole_file_requested = start_line == 1 and max_lines >= 2000
            budget = DEFAULT_CONFIG.tool_output_default_chars
            mime_type, _ = mimetypes.guess_type(str(resolved))
            try:
                if (
                    mime_type in READ_TOOL_BINARY_MIME_TYPES
                    and resolved.stat().st_size > _MAX_BINARY_READ_BYTES
                ):
                    # Refused by size before the text attempt reads it whole.
                    return self._read_binary(file_path, resolved)
                scan = _scan_text(
                    resolved, start_line, max_lines, budget if whole_file_requested else math.inf,
                    DEFAULT_CONFIG.read_outline_lines if whole_file_requested else 0, file_path,
                    self.work_dir or "",
                )
            except UnicodeDecodeError:
                logger.debug("Binary file detected", exc_info=True)
                shown = self._read_binary(file_path, resolved)
                if not shown.startswith("Error:"):
                    self._mark_read(resolved)
                return shown
            except FileNotFoundError:
                suggestion = _suggest_close_path(resolved, self.work_dir)
                return f"Error: File not found: {file_path}.{suggestion}"
            if scan is None:
                return _not_regular_error(file_path)

            window, total, outline = scan
            if not total:
                self._mark_read(resolved)
                return "(file is empty)"

            if start_line > total:
                return (
                    f"Error: start_line={start_line} is past EOF "
                    f"(file has {total} line{'s' if total != 1 else ''})."
                )
            self._mark_read(resolved)  # not above: a Read past the end shows nothing of it
            if whole_file_requested:
                window = _lines_within_budget(window, budget)
            last = start_line - 1 + len(window)
            remaining = total - last
            if outline is not None:
                content, shown = outline, "outline"
            else:
                content, shown = "".join(window), f"lines {start_line}-{last}"
            # The window's text, before the continuation note, is what is
            # matched against every window shown so far, from any file.
            digest = hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()
            earlier = self._reads_shown.get(digest)
            if DEFAULT_CONFIG.read_dedupe and not force and earlier is not None:
                step, path, where = earlier
                return (
                    f"Unchanged since your earlier Read at step {step} ({where} of {path}): "
                    f"the content is already in your context above. Pass force=True to "
                    f"re-read it."
                )
            self._reads_shown.setdefault(digest, (self._step(), file_path, shown))
            if outline is None and remaining > 0:
                content += (
                    f"\n[truncated: {remaining} more lines; "
                    f"Read(file_path, start_line={last + 1}, max_lines=N) continues]"
                )
            return content
        except Exception as e:
            logger.debug("Exception caught", exc_info=True)
            return f"Error: {e}"

    def _read_directory_listing(self, file_path: str, resolved: Path) -> str:
        """Return a helpful directory listing when Read is called on a dir.

        Models occasionally call ``Read`` on a directory path (e.g. when
        searching for the right module).  Instead of returning the bare
        ``[Errno 21] Is a directory`` error we surface a one-per-line
        listing so the model can self-correct on the next turn.
        """
        try:
            entries = sorted(
                name + ("/" if (resolved / name).is_dir() else "")
                for name in _folder_names(resolved, self.work_dir)
            )
        except OSError as e:  # pragma: no cover — permission edge case
            return f"Error: Cannot list directory {file_path}: {e}"
        listing = "\n".join(entries) if entries else "(empty directory)"
        return (
            f"Error: {file_path} is a directory, not a file. "
            f"Pass a file path inside it, or use Bash('ls -la ...').\n"
            f"Directory contents:\n{listing}"
        )

    def _read_binary(self, file_path: str, resolved: Path) -> str:
        """Encode a binary file as a sentinel attachment or return error."""
        mime_type, _ = mimetypes.guess_type(str(resolved))
        if mime_type in READ_TOOL_BINARY_MIME_TYPES:
            size = resolved.stat().st_size
            if size > _MAX_BINARY_READ_BYTES:
                return (
                    f"Error: Binary file {file_path} is too large to embed "
                    f"inline ({size} bytes > {_MAX_BINARY_READ_BYTES} byte "
                    f"limit, mime={mime_type}). Use Bash tools (e.g. "
                    f"ffmpeg/ImageMagick to downscale, or split the file) "
                    f"to produce a smaller artifact first."
                )
            data = _read_regular_bytes(resolved, _MAX_BINARY_READ_BYTES, self.work_dir or "")
            if data is None:
                return _not_regular_error(file_path)
            header = (
                f"Read binary file {file_path} as {mime_type} "
                f"({len(data)} bytes); content attached below.\n"
            )
            return header + encode_binary_attachment(mime_type, data)
        size = resolved.stat().st_size
        return (
            f"Error: Cannot read binary file: {file_path} "
            f"(size: {size} bytes, mime={mime_type or 'unknown'}). "
            f"The Read tool only embeds binaries with a supported "
            f"MIME type (images, PDFs, audio, video); use a "
            f"different tool to handle this binary file."
        )

    def Write(  # noqa: N802
        self,
        file_path: str,
        content: str,
    ) -> str:
        """Write content to a file, creating it if it doesn't exist or overwriting if it does.

        Args:
            file_path: Path to the file to write.
            content: The full content to write to the file.
        """
        try:
            pending, self._pending_append, self._pending_edit = self._pending_append, None, None
            resolved = resolve_tool_path(file_path, self.work_dir)
            work_dir = self.work_dir or ""
            refusal = guest.writable(str(resolved), work_dir)
            refusal = refusal or guest.another_users(str(resolved))
            if refusal:
                return f"Error: {refusal}"
            if resolved.exists() and not resolved.is_file():
                return (
                    f"Error: {file_path} exists and is not a regular file "
                    f"(directory/FIFO/device/socket); refusing to write to it."
                )
            unread = not self._is_read(resolved) and not _is_scratch_path(resolved, self.work_dir)
            if unread and resolved.is_file():
                return self._unread_error(file_path, "overwriting")
            guest.make_dirs(resolved.parent, work_dir)
            try:
                # The file was not there at the check above: the write makes it or fails,
                # as another tool, or another program, may have made it since.
                locked_call(
                    _FILE_WRITE_LOCK, _write_or_append, resolved, content, pending, work_dir,
                    unread,
                )
            except FileExistsError:
                return self._unread_error(file_path, "overwriting")
            self._mark_read(resolved)
            self.written_files.add(resolved)
            return f"Successfully wrote {len(content)} characters to {file_path}"
        except Exception as e:
            logger.debug("Exception caught", exc_info=True)
            return f"Error: {e}"

    def Edit(  # noqa: N802
        self,
        file_path: str,
        old_string: str = "",
        new_string: str = "",
        replace_all: bool = False,
        edits: str = "",
        exact: bool = False,
    ) -> str:
        """Performs precise string replacements in files with exact matching.

        An ``old_string`` not in the file verbatim is matched line by
        line with runs of blanks collapsed and trailing whitespace
        ignored (:func:`~kiss.agents.sorcar.edit_matching.tolerant_matches`);
        a unique match is replaced in place of its original lines, the
        replacement indented as the file's lines are when they only differ
        from ``old_string`` by a uniform indentation.  When nothing matches
        that way either, the error names the region of the file closest to
        ``old_string`` with its line numbers, so the next Edit needs no Read.

        Args:
            file_path: Absolute path to the file to modify.
            old_string: Exact text to find and replace.
            new_string: Replacement text, must differ from old_string.
            replace_all: If True, replace all occurrences (of the exact
                text only).
            edits: Several replacements in one call, as a JSON list of
                ``{"old_string": ..., "new_string": ..., "replace_all": bool}``
                objects applied in order (all or none); ``old_string`` /
                ``new_string`` are then ignored.
            exact: If True, match verbatim only: no retry ignoring
                whitespace or line endings.  Set on the Edit a shell
                rewrite (a ``sed -i``, a python ``.replace``) is applied as.

        Returns:
            The lines each replacement changed, with the two lines before
            and after them, as they are after the edit (so no verifying
            Read is needed; of a ``replace_all``, the first 20 occurrences
            are shown and the others counted), or an error naming what
            went wrong.
        """
        try:
            pending, self._pending_edit, self._pending_append = self._pending_edit, None, None
            resolved = resolve_tool_path(file_path, self.work_dir, Path.is_file)
            refusal = guest.writable(str(resolved), self.work_dir or "")
            refusal = refusal or guest.another_users(str(resolved))
            if refusal:
                return f"Error: {refusal}"
            if not resolved.is_file():
                return f"Error: File not found: {file_path}"
            pairs = _edit_pairs(edits) if edits else [(old_string, new_string, replace_all)]
            if isinstance(pairs, str):
                return pairs
            rewrite = pending[2] if pending and pending[:2] == (resolved, pairs) else None
            if not self._is_read(resolved) and not _is_scratch_path(resolved, self.work_dir):
                # a scratch file (a note of an earlier session, say) is edited unread,
                # as Write overwrites one: the result shows the region changed
                return self._unread_edit_refusal(file_path, resolved, pairs[0][0])
            applied = locked_call(
                _FILE_WRITE_LOCK, _edit_locked, file_path, resolved, pairs, exact, rewrite,
                self.work_dir or "",
            )
            if isinstance(applied, str):
                return applied
            content, placed = applied
            self.written_files.add(resolved)
            total = sum(len(spans) for spans in placed)
            done = f"Successfully replaced {total} occurrence(s) in {file_path}\n"
            if not content:
                return done + "The file is empty after the edit."
            reports: list[str] = []
            for index, spans in enumerate(placed, 1):
                shown = _shown_lines(content, spans[:_REPORTED_OCCURRENCES])
                head = f"edit {index} ({len(spans)} occurrence(s)); " if len(pairs) > 1 else ""
                named = ", ".join(f"{start}-{end}" for start, end in shown)
                report = f"{head}lines {named} after the edit:\n" + "\n".join(
                    numbered_region(content, start, end) for start, end in shown
                )
                if len(spans) > _REPORTED_OCCURRENCES:
                    more = len(spans) - _REPORTED_OCCURRENCES
                    report += f"\n... and {more} more occurrence(s), not shown"
                reports.append(report)
            return done + "\n\n".join(reports)
        except Exception as e:
            logger.debug("Exception caught", exc_info=True)
            return f"Error: {e}"

    def _rewrite_instead(
        self,
        command: str,
        cwd: str,
        description: str,
        timeout_seconds: float,
        max_output_chars: int,
        until: str = "",
        **options: Any,
    ) -> str | None:
        """Apply the ``Write``/``Edit`` a shell rewrite of a file stands for, or refuse the rewrite.

        A ``cat``/``tee`` here-document copy into an existing file
        (:func:`heredoc_copy`), a python ``.replace`` rewrite or a
        one-substitution ``sed -i`` (:func:`mechanical_edit`) is applied
        through :meth:`Write` / :meth:`Edit` when the file was shown, so
        the change is logged and reviewable and the model pays no turn
        to re-issue it; a file not shown is refused naming the exact
        calls to make.  The rest of a compound command (``cd DIR &&
        <rewrite> && <rest>``) then runs as the ``Bash`` call
        :func:`followup_call` names, once the ``Write``/``Edit`` went
        through; a ``cd`` that bash does not walk to the directory it
        names is refused up front (:func:`cd_refusal`), as bash would
        run nothing after a failed one.  Any other rewrite is refused
        as :func:`rewrite_guard` and :func:`heredoc_guard` refuse it.

        Args:
            command: The shell command text.
            cwd: The host directory it would run in.
            description: The call's description, for the follow-up.
            timeout_seconds: The call's deadline, for the follow-up.
            max_output_chars: The call's output budget, for the follow-up.
            until: The call's ``until`` regex: a rewrite it would poll
                is refused instead of applied (:meth:`_apply`).
            **options: The call's ``background`` and ``on_timeout``, for
                the follow-up (:func:`followup_call`).

        Returns:
            The result of the applied call, a refusal, or ``None`` when
            *command* is no such rewrite and may run.
        """
        bash_cwd = bash_path(os.path.abspath(cwd))
        copy = heredoc_copy(command, bash_cwd)
        if copy is not None and copy.path is not None:
            if copy.path.startswith("/dev/"):
                return None
            refusal = cd_refusal(copy.cwd, _host_isdir)
            if refusal is not None:
                return refusal
            if not _host_lexists(copy.path):
                return None  # the here-document creates the file: the shell may
            followup = followup_call(
                copy.cwd, copy.remainder, description, timeout_seconds, max_output_chars,
                **options,
            )
            return self._write_instead(copy, host_path(copy.path), followup, until)
        edit = mechanical_edit(command, bash_cwd, _host_shadows, _host_runs)
        if edit is not None and edit.path is not None:
            refusal = cd_refusal(edit.cwd, _host_isdir)
            if refusal is not None:
                return refusal
            followup = followup_call(
                edit.cwd, edit.remainder, description, timeout_seconds, max_output_chars,
                **options,
            )
            applied = self._edit_instead(edit, host_path(edit.path), followup, until)
            if applied is not None:
                return applied
        guarded = functools.partial(_host_guarded, self.work_dir)
        return rewrite_guard(command, bash_cwd, guarded, _host_isdir) or heredoc_guard(
            command, bash_cwd, guarded, _host_isdir)

    def _write_instead(
        self,
        copy: HeredocCopy,
        path: str,
        followup: tuple[str, dict[str, Any]] | None,
        until: str = "",
    ) -> str:
        """Write the here-document *copy* into the existing file *path* through :meth:`Write`.

        The file must have been shown (or be a scratch file, which
        :meth:`Write` overwrites unread); otherwise the refusal names the
        ``Read`` to make before the same command, and the ``Write``.
        An append (``>>``, ``tee -a``) is the ``Write`` of the file's
        text followed by the body, and is remembered as the pending
        append :meth:`Write` makes as the shell would, after the file's
        text by then; one into a file that is not regular is refused
        unread.
        *followup* is the ``Bash`` call running the rest of the command
        after the ``Write`` (:func:`followup_call`), if any; *until* the
        command's poll regex, which refuses the ``Write`` (:meth:`_apply`).
        """
        resolved = resolve_tool_path(path, self.work_dir)
        shown = json.dumps(path)
        if not self._is_read(resolved) and not _is_scratch_path(resolved, self.work_dir):
            content = (
                f"<the current content followed by {preview(copy.body)}>" if copy.append
                else preview(copy.body)
            )
            return (
                HEREDOC_VERDICT.format(path=copy.path)
                + f"\nThe file was not shown in this session: call Read(file_path={shown}) and "
                "then the same command again (it is then applied as that Write), or "
                f"Write(file_path={shown}, content={content})."
            )
        content = copy.body
        old = ""
        if copy.append and resolved.exists():
            try:
                text = _read_regular(resolved, self.work_dir or "")
            except (OSError, UnicodeDecodeError) as e:
                return f"Error: cannot append to {path}: {e}"
            if text is None:
                # Seen on the descriptor, not read: reading a FIFO blocks.
                return (
                    f"Error: {path} exists and is not a regular file "
                    f"(directory/FIFO/device/socket); refusing to append to it."
                )
            old = text
            content = old + content
        if copy.append:
            # Remembered for a file gone since the command was checked too:
            # another writer may create it before the Write lands, and
            # ``>>`` would have kept its bytes.
            self._pending_append = (resolved, old, copy.body)
        call = f"Write(file_path={shown}, content={preview(content)})"
        args = {"file_path": path, "content": content}
        return self._apply(call, "Write", args, copy.append, followup, until)

    def _edit_instead(
        self,
        edit: MechanicalEdit,
        path: str,
        followup: tuple[str, dict[str, Any]] | None,
        until: str = "",
    ) -> str | None:
        """Apply the *edit* a python heredoc or ``sed -i`` stands for to *path* via :meth:`Edit`.

        The pairs are the ones exact for the file's text
        (:meth:`MechanicalEdit.edits_for`: a per-line ``sed`` matching
        several lines gets ``replace_all``); when none is exact (a line
        holds the pattern twice) the result is ``None`` and the rewrite
        guards decide.  They are remembered, so that the ``Edit`` made
        for them is refused once the file holds a text they are not
        exact for (:func:`_edit_locked`).  A file not shown is refused with the ``Edit``
        call to make and the region around its first ``old_string``; the
        file then counts as read (as after an ``Edit`` of an unread
        file), so the re-issued call goes through.  *followup* is the
        ``Bash`` call running the rest of the command after the ``Edit``
        (:func:`followup_call`), if any; *until* the command's poll
        regex, which refuses the ``Edit`` (:meth:`_apply`).  A ``sed -i``
        on a link is not converted (:func:`_sed_replaces_link`), nor one
        on a file this user may not write, which sed replaces all the
        same (its rename takes the directory's permission) where the
        ``Edit``, writing in place, is refused: the guards decide.  So
        they do for a rewrite of a name the system does not take as
        written (:func:`_fails_as_written`).
        """
        if _fails_as_written(path) or edit.what != "python heredoc" and (
            _sed_replaces_link(path) or os.path.isfile(path) and not os.access(path, os.W_OK)
        ):
            return None
        resolved = resolve_tool_path(path, self.work_dir, Path.is_file)
        content: str | None = None
        if resolved.is_file():
            with suppress(OSError, UnicodeDecodeError):
                content = _read_regular(resolved, self.work_dir or "")
            if content is None and not self._is_read(resolved):
                call = edit_call(path, edit.edits)
                return (
                    f"REFUSED: the {edit.what} did NOT run: it rewrites {path}, which was "
                    f"not shown in this session. Read(file_path={json.dumps(path)}) first, "
                    f"then {call}."
                )
        edits = edit.edits if content is None else edit.edits_for(content)
        if edits is None:
            return None
        # Remembered for the Edit made for it: the pairs are exact for the text read here.
        self._pending_edit = (resolved, edits, edit)
        call = edit_call(path, edits)
        if content is not None and not self._is_read(resolved):
            # A scratch file counts as shown, as Write overwrites one unread.
            self._mark_read(resolved)
            if not _is_scratch_path(resolved, self.work_dir):
                return (
                    f"REFUSED: the {edit.what} did NOT run: it rewrites {path}, which was not "
                    f"shown in this session, with no reviewable change. Make the same change with "
                    f"{call} — the region around its first old_string follows and the file now "
                    "counts as read, so that call (or the same command, applied as that Edit) "
                    "goes through.\n" + region_around_string(content, edits[0][0])
                )
        return self._apply(call, "Edit", edit_args(path, edits), followup=followup, until=until)

    def _apply(
        self,
        call: str,
        name: str,
        args: dict[str, Any],
        appended: bool = False,
        followup: tuple[str, dict[str, Any]] | None = None,
        until: str = "",
    ) -> str:
        """Make the ``Write``/``Edit`` *call* (*name* with *args*) a shell rewrite stands for.

        Under an agent (:attr:`redirect`) the call is raised as a
        :class:`ToolRedirect` for the agent to make through its own tool
        path, so its hook, guard and events see the ``Write``/``Edit``
        as if the model had issued it, and the *followup* after it;
        without one both are made here.  A command polled with *until*
        is refused instead, before any edit: ``until`` re-runs a
        command as written, and the call stands for a change made once.

        Args:
            call: The call as the result names it (:func:`edit_call`).
            name: ``"Write"`` or ``"Edit"``.
            args: The call's arguments.
            appended: Whether the rewrite appended (a ``>>`` copy).
            followup: The ``Bash`` call running the rest of the command
                (:func:`followup_call`), made once the call went through.
            until: The ``until`` regex of the ``Bash`` call, if any.

        Returns:
            The call's result, prefixed with what it was applied as, then
            the follow-up's (:func:`followup_result`); or the refusal of
            a polled rewrite, naming the call to make and the rest to poll.

        Raises:
            ToolRedirect: Under an agent, naming the calls to make.
        """
        if until:
            rest = "" if followup is None else (
                f", then poll {json.dumps(followup[1]['command'])} with until= in a Bash call "
                "of its own"
            )
            return (
                f"Error: until= re-runs a command as written, but this one is applied as {call} "
                f"instead of running: make that call{rest}."
            )
        if self.redirect:
            raise rewrite_redirect(name, args, call, appended, followup)
        result = self.Write(**args) if name == "Write" else self.Edit(**args)
        text = _applied(call, result, appended)
        if followup is not None:
            tool, arguments = followup
            # The rest runs only once the call went through: a failed one says ``Error``.
            after = None if result.startswith("Error") else self.Bash(**arguments)
            text += "\n" + followup_result(tool, arguments, after, name)
        return text

    def _last_running_job(self) -> BackgroundJob | None:
        """Return the background job of this instance started last that is still running."""
        for job in reversed(self._jobs.values()):
            if job.returncode() is None:
                return job
        return None

    def _last_running_job_id(self) -> str | None:
        """Return the id of the running background job started last, or ``None``."""
        job = self._last_running_job()
        return None if job is None else job.job_id

    def _wait_on_job(self, job_id: str, seconds: float) -> str:
        """Wait up to *seconds* for the job *job_id* to exit and return its status line.

        The status carries the :attr:`idle_children` note when the wait
        ended on it, as ``bash_job``'s report does, so the sleep that
        became this wait (:func:`wait_instead_of_sleep`) says why it
        returned early and what to read.
        """
        job = self._jobs[job_id]
        ended = self._wait_for_job(job, seconds)
        return f"{job.status()}; the wait ended early: {ended}" if ended else job.status()

    def _wait_instead_of_sleep(
        self, command: str, timeout_seconds: float, cwd: str | None,
    ) -> tuple[str | None, str, str]:
        """Settle a long ``sleep`` of *command*, run in *cwd* (:func:`wait_instead_of_sleep`)."""
        return wait_instead_of_sleep(
            command, timeout_seconds, self._last_running_job_id, self._wait_on_job,
            functools.partial(_host_sleep_probe, cwd, self.private_dir),
        )

    def _not_started(self, max_output_chars: int) -> str | None:
        """Return the result of a ``Bash`` call a Stop precedes, ``None`` when no Stop is set.

        Nothing is started then, as in the fan-out (:func:`_run_one_command`):
        each launch path spawns its shell before the thread owning it looks
        at the Stop, so under load the command ran first, and the paths that
        start a job returned it as running.  The tool panel's Stop raises
        :class:`~kiss.core.tool_interrupt.ToolCallInterrupted`.
        """
        if not _stop_requested(self.stop_event):
            return None
        tool_interrupt.raise_if_interrupted()
        return _format_bash_result(-1, NOT_STARTED, max_output_chars)

    # Bash calls made and the call number at which the next batching hint may go out.
    _bash_calls = 0
    _hint_due_at = 1

    def batching_hint(self, name: str, args: dict[str, Any], result: str, seconds: float) -> str:
        """Return :data:`BATCHING_HINT` for a short read-only ``Bash`` call, once per 20 calls.

        Args:
            name: The tool called; only ``"Bash"`` is rated.
            args: Its arguments (``command``).
            result: What it returned.
            seconds: How long it took.

        Returns:
            The hint when the call only read (:func:`_is_read_only`), took
            under 2 s and returned under 2,000 characters, and no hint went
            out in the last :data:`BATCHING_HINT_EVERY` Bash calls; else ``""``.
        """
        if name != "Bash":
            return ""
        self._bash_calls += 1
        if (
            self._bash_calls < self._hint_due_at
            or seconds >= _SHORT_CALL_SECONDS
            or len(result) >= _SHORT_CALL_CHARS
            or not _is_read_only(str(args.get("command", "")))
        ):
            return ""
        self._hint_due_at = self._bash_calls + BATCHING_HINT_EVERY + 1
        return BATCHING_HINT

    def Bash(  # noqa: N802
        self,
        command: str,
        description: str,
        timeout_seconds: float = 300,
        max_output_chars: int = DEFAULT_CONFIG.tool_output_default_chars,
        background: bool = False,
        machine: str = "",
        on_timeout: str = "kill",
        until: str = "",
        poll_seconds: float = 5.0,
    ) -> str:
        """Runs a bash command and returns its output.

        With ``background=True`` the command is started detached (like
        ``nohup cmd > log 2>&1 < /dev/null &``) and the call returns at
        once with a job id; follow the job with ``bash_job``.  Use it for
        anything expected to run longer than about a minute (builds,
        training runs, servers, large test suites).  A foreground call
        with ``timeout_seconds`` over the configured grace period (120 s)
        that is still running after that grace goes on as a background
        job: the result gives its job id, its output so far and the
        ``bash_job`` wait to make.  A foreground ``sleep N`` longer than
        ``timeout_seconds`` is refused; while a background job of this
        task is running, a long sleep waits on that job instead.  To wait
        for a condition (a line in a log, a file, a port) pass ``until``:
        the command is re-run every ``poll_seconds`` inside this one call
        until the regex matches its output or ``timeout_seconds`` pass,
        instead of one call per poll.

        Args:
            command: The bash command to run.
            description: A brief description of the command.
            timeout_seconds: Timeout in seconds for the command.  Ignored
                when ``background`` is true; put the deadline on the
                ``bash_job`` wait instead.
            max_output_chars: Characters of output kept in the result
                (head and tail); the rest is written to tool-out/ in the
                scratch dir and the result names the file.  Raise it for a result
                you need whole, up to the configured ceiling (50,000).
            background: Start the command in the background and return a
                job id immediately instead of waiting for it.
            machine: With ``background=True``, the registered SSH machine
                (``/machine add``) to run the command on; its output
                streams into the local job log.
            on_timeout: ``"kill"`` (default) kills the command at the
                deadline and returns what it printed; ``"background"``
                starts the command as a background job up front and
                waits ``timeout_seconds`` for it, so a command that
                outlives the deadline keeps running and is followed with
                ``bash_job``.
            until: A regular expression; when given, the command is run
                again every ``poll_seconds`` until the regex matches its
                combined output or ``timeout_seconds`` elapse, and the
                result is the last run's output plus a line saying whether
                the regex matched and after how many runs and seconds.
                The poll also ends once every sub-agent job of this task
                has finished with a result you have not read (the line
                says so: read it with ``agent_job('', 'wait_any')``).
                Not for ``background=True`` (follow a job's log with
                ``bash_job(id, "wait", until=...)`` instead).
            poll_seconds: Seconds between two runs of an ``until`` poll
                (at least 1).

        Returns:
            The output of the command, or for a background job its job
            id, pid and log file path.
        """
        max_output_chars = _output_budget(max_output_chars)
        started = time.monotonic()
        self._pending_append = self._pending_edit = None
        stopped = self._not_started(max_output_chars)
        if stopped is not None:
            return stopped
        # The arguments are checked before anything runs: a shell rewrite
        # below is applied as the Edit it stands for.
        if until and background:
            return (
                "Error: until= polls a foreground command; with background=True follow the "
                "job's log with bash_job(id, \"wait\", until=<regex>) instead."
            )
        if machine and not background:
            return "Error: machine= applies to background=True only."
        if not background and on_timeout not in ("kill", "background"):
            return f"Error: on_timeout must be \"kill\" or \"background\", got {on_timeout!r}."
        regex = _until_pattern(until) if until else None
        if isinstance(regex, str):
            return regex

        cwd = self._resolve_cwd()
        guard, note, command, timeout_seconds = _common_guards(
            command, self.work_dir, timeout_seconds, not machine)
        if guard is None and machine:
            guard = rewrite_guard(command)  # a machine's files this host cannot see
        if guard is not None:
            return guard
        if not machine:
            # A shell rewrite of a file is applied as the Write/Edit it stands
            # for, or refused naming it.
            applied = self._rewrite_instead(
                command, cwd or os.getcwd(), description, timeout_seconds, max_output_chars,
                until, background=background, on_timeout=on_timeout,
            )
            if applied is not None:
                return applied
        if background:
            launched: list[BackgroundJob] = []
            try:
                return self._start_background_job(
                    command, cwd, machine, launched=launched,
                )[1] + note
            except BaseException:
                # A Stop raised as the launch returned: no result names the job.
                self._drop_launched(launched)
                raise
        refused, waited, command = self._wait_instead_of_sleep(command, timeout_seconds, cwd)
        if refused is not None:
            return refused
        # The wait a long sleep was spent on ends on a Stop: the rest is not started either.
        stopped = self._not_started(max_output_chars)
        if stopped is not None:
            return stopped
        note += waited
        grace = DEFAULT_CONFIG.bash_detach_seconds
        result = None
        if regex is not None:
            # The wait a long sleep was spent on counts against the call's deadline.
            result = self._poll_until(
                command, regex, poll_seconds, started + timeout_seconds, max_output_chars, cwd,
            )
        elif on_timeout == "background":
            result = self._run_then_detach(command, timeout_seconds, max_output_chars, cwd)
        elif 0 < grace < timeout_seconds:
            result = self._run_then_detach(command, timeout_seconds, max_output_chars, cwd, grace)
        if result is None:
            result = self._run_once(command, timeout_seconds, max_output_chars, cwd)[0]
        hint = self.batching_hint(
            "Bash", {"command": command}, result, time.monotonic() - started,
        )
        return result + hint + note

    def _run_once(
        self, command: str, timeout_seconds: float, max_output_chars: int, cwd: str | None,
    ) -> tuple[str, str | None, int]:
        """Run *command* once in the foreground: its formatted result, its output, what was dropped.

        The output (stdout and stderr combined, as captured) is ``None``
        when the command could not be launched or was killed at the
        deadline, the cases that end an ``until`` poll
        (:meth:`_poll_until`); the dropped count is the characters of
        output the capture left out between its head and its tail
        (:class:`_Capture`).  A command killed at the deadline, or one
        that could not be launched, gives a result starting with
        ``Error:``; a finished one counts as a view of the file it
        showed (:meth:`_note_shell_view`).
        """
        capture = _Capture(max_output_chars, self._new_spill)
        try:
            returncode, output = self._bash_streaming(command, timeout_seconds, cwd, capture)
        except _StreamCallbackError as failed:
            # Contract (see test_bash_background_pipe_hang): an exception
            # raised by the caller-supplied stream callback must PROPAGATE
            # out of Bash (after the process group is killed), not be
            # swallowed into an "Error:" string like internal failures
            # (a launch in a directory that cannot be entered) are.
            raise failed.error from failed.error.__cause__
        except Exception as e:
            logger.debug("Exception caught", exc_info=True)
            return f"Error: {e}", None, 0
        finally:
            capture.close()
        if returncode is None:
            return _format_bash_timeout(
                output, timeout_seconds, max_output_chars, capture.spilled_to, capture.dropped,
            ), None, capture.dropped
        self._note_shell_view(command, returncode, output)
        return _format_bash_result(
            returncode, output, max_output_chars, capture.spilled_to, capture.dropped,
        ), output, capture.dropped

    def _poll_until(
        self,
        command: str,
        regex: re.Pattern[str],
        poll_seconds: float,
        deadline: float,
        max_output_chars: int,
        cwd: str | None,
    ) -> str:
        """Re-run *command* every *poll_seconds* until *regex* matches its output or *deadline*.

        One tool call however long the wait: the run that matches ends
        the poll, as does the deadline (the last run is killed at it), a
        command that cannot be launched, the stop event, an output too
        long to be searched whole (the capture keeps a head and a tail:
        a match across or inside the gap would be wrong), or
        :attr:`idle_children` saying that every sub-agent job of the
        task has finished with a result unread (a poll for what a child
        was to produce can then only time out).  Each run is a
        foreground run (:meth:`_run_once`), so its output streams and
        counts as a view of the file it shows.

        Args:
            command: The shell command to repeat.
            regex: Ends the poll when it matches a run's combined output.
            poll_seconds: Seconds between two runs, at least 1.
            deadline: The call's deadline, as :func:`time.monotonic` time.
            max_output_chars: The result's output budget.
            cwd: The directory the command runs in.

        Returns:
            The last run's result and a line saying whether the regex
            matched, after how many runs and seconds.
        """
        pause = max(poll_seconds, 1.0)
        stop = self.stop_event or threading.Event()
        started = time.monotonic()
        runs = 0
        idle = ""
        while True:
            runs += 1
            # The time left, to the hundredth: the timeout a killed run reports.
            result, output, dropped = self._run_once(
                command, round(max(deadline - time.monotonic(), 0.0), 2), max_output_chars, cwd,
            )
            matched = output is not None and not dropped and _searched(
                regex, output, deadline, self.stop_event,
            )
            left = deadline - time.monotonic()
            if matched or output is None or dropped or left <= 0:
                break
            # The pause is waited in slices: the last child finishing during
            # it ends the poll there, before another run of the command.
            wake = time.monotonic() + min(pause, left)
            while not (idle := self._idle_children_note()) and time.monotonic() < wake:
                if tool_interrupt.wait_interruptible(stop, min(wake - time.monotonic(), 0.2)):
                    break
            if idle or stop.is_set() or time.monotonic() >= deadline:
                break
        verdict, why = "did not match", ""
        if dropped:
            verdict = "was not searched"
            why = (
                f": the output is too long to keep whole ({dropped:,} characters dropped); "
                "poll with a command that prints less (grep, tail)"
            )
        elif matched:
            verdict = "matched"
        elif idle:
            why = f"; the poll ended early: {idle}"
        elif time.monotonic() >= deadline:
            why = ": the call's deadline (timeout_seconds) passed"
        return (
            f"{result}\n[until {regex.pattern!r} {verdict} after {runs} run(s) and "
            f"{time.monotonic() - started:.1f} s{why}]"
        )

    def _note_shell_view(self, command: str, returncode: int | None, output: str) -> None:
        """Count a ``cat`` / ``sed -n`` / ``grep -n`` of one file as a read of it for Edit/Write.

        Only a command that succeeded and printed a line of the file
        counts: a ``grep -q``, a ``sed -n`` of a line past the end or
        an ``echo x; true || cat f`` shows the model nothing of it.

        Args:
            command: The shell command that ran.
            returncode: Its exit status (``None`` on timeout).
            output: What it printed.
        """
        if returncode != 0 or not output.strip():
            return
        viewed = shell_view_target(command, self._resolve_cwd())
        if viewed is not None and output_shows_file(output, viewed):
            self._mark_read(viewed)

    def _new_spill(self) -> tuple[str, Path] | None:
        """Name the next file an output over its budget is written to in full.

        The file is ``tool-out/<tag>-<n>-bash.txt`` in the scratch dir
        (:func:`_tools_dir`), ``tag`` naming this instance and ``n``
        counting its spills, shown by its absolute path so the model can
        ``grep`` it.

        Returns:
            The shown path and the real one, ``None`` when ``tool-out``
            cannot be made.
        """
        try:
            spill_dir = _tools_dir(self.scratch_dir, SPILL_DIR)
        except OSError:
            return None
        self._spill_count += 1
        name = f"{self._spill_tag}-{self._spill_count}-bash.txt"
        return f"{spill_dir.as_posix()}/{name}", spill_dir / name

    def _run_then_detach(
        self,
        command: str,
        timeout_seconds: float,
        max_output_chars: int,
        cwd: str | None,
        grace_seconds: float = 0,
    ) -> str | None:
        """Run *command* as a background job in *cwd*; wait for it, then report or leave it running.

        The ``on_timeout="background"`` path of :meth:`Bash` waits
        *timeout_seconds*; its auto-detach path waits only the
        *grace_seconds* of ``DEFAULT_CONFIG.bash_detach_seconds``.  A
        command that finishes in time reads like a foreground result
        (its output, exit code first, the same truncation and spill, and
        it counts as a view for Edit/Write) and leaves no job or log
        behind; one that does not stays running under its job id instead
        of being killed, and the result gives its output so far and the
        ``bash_job`` wait to make for the rest of the deadline.  A
        tool-panel Stop during the grace kills the command, as it kills
        a foreground shell, and so does a stream callback that raises
        (:meth:`_bash_streaming` does the same); during an
        ``on_timeout="background"`` wait both leave the job running, as
        ``bash_job`` does.

        Returns:
            The result, or ``None`` when no job could be started (no log
            directory) on the auto-detach path: the command then runs in
            the foreground as before.
        """
        followed: list[IO[bytes]] = []
        launched: list[BackgroundJob] = []
        wait_seconds = grace_seconds or timeout_seconds
        capture = _Capture(max_output_chars, self._new_spill)
        try:
            # The launch and the making of the result are in the region the
            # cleanup below is for: a Stop raised as the launch returned or
            # between it and the wait left the command running, and one
            # raised while the result was made left the job with no id given.
            job, started = self._start_background_job(
                command, cwd, followed=followed, outlives_stop=not grace_seconds,
                launched=launched,
            )
            if job is None:
                return None if grace_seconds else started
            # Closed as the wait ends, before the log is deleted below: Windows
            # deletes no file that is held open.
            with followed[0] as log:
                finished = self._follow_job(job, log, wait_seconds, capture)
            capture.close()
            output = capture.text()
            # A job the wait left (deadline, stop) may have exited since its last
            # read: it is reported as running, with its log, not as finished with
            # the output that read missed.
            returncode = job.returncode() if finished else None
            if returncode is None:
                remaining = timeout_seconds - grace_seconds if grace_seconds else timeout_seconds
                return (
                    f"Still running after {wait_seconds:g}s; left running as background job "
                    f"{job.job_id} (pid {job.process.pid}). Log: {job.log_path.as_posix()}\n"
                    f'Follow it with bash_job({job.job_id!r}, action="wait", until=<regex>, '
                    f"timeout_seconds={remaining:g}).\nOutput so far:\n"
                    + _truncate_output(
                        output, max_output_chars, capture.spilled_to, capture.dropped,
                    )
                )
            # Finished in time, this is a foreground result: the model never saw
            # the job id, so neither the registry entry nor the log lingers, and
            # what the command left running is watched no longer: a later Stop
            # leaves it alone, as it does after a foreground shell.
            self._jobs.pop(job.job_id, None)
            job.released.set()
            unlink_waiting_for_holders(job.log_path)
            self._note_shell_view(command, returncode, output)
            return _format_bash_result(
                returncode, output, max_output_chars, capture.spilled_to, capture.dropped,
            )
        except BaseException:
            for log in followed:
                log.close()  # still open when the Stop came before the wait
            if grace_seconds:
                # The model asked for a foreground command: the tool panel's
                # Stop kills it, as it kills a foreground shell, and the job
                # the model never saw leaves neither an entry nor a log.
                self._drop_launched(launched)
            raise
        finally:
            capture.close()

    def _follow_job(
        self, job: BackgroundJob, log: IO[bytes], seconds: float, capture: _Capture,
    ) -> bool:
        """Wait up to *seconds* for *job* as :meth:`_wait_for_job` does, reading its growing log.

        *log* is that log, open since before the shell ran
        (:func:`_spawn_job`): what the command does to its name since
        (it may delete the scratch dir) changes nothing to the reading.
        Every new piece of the log goes to *capture* and, with the key
        store's secrets redacted, to ``stream_callback``, so the tool
        panel shows the output live as it does a foreground command's;
        an end held back as the possible beginning of a secret is shown
        when the wait ends.  The deadline and a stop are
        looked at between pieces, whether the shell is running or has
        exited: a job writing faster than the pieces are taken, or a
        writer the exited shell left on its log, cannot hold the wait
        past them.  The wait ends early on a stop, and a tool-panel
        Stop raises after it.  While the log has nothing new the
        shell's exit is seen as it happens (:func:`_exits_within`): a
        fixed 0.2 s sleep made every call last a multiple of it, a
        command that ends at once included.

        Returns:
            Whether the job exited and its log was then read to the end:
            the output is complete.  ``False`` at the deadline or on a
            stop, when the job may have exited since the last read or
            its log may still grow.
        """
        deadline = time.monotonic() + seconds
        # Decoded incrementally: a text-mode read of a log still being
        # written flushes a character's lead bytes as U+FFFD as soon as it
        # catches up with the writer, before the rest of the character lands.
        # Line endings are translated as the foreground path's text-mode
        # pipe does, so a Windows command's CRLF output reads the same.
        decoder = io.IncrementalNewlineDecoder(
            codecs.getincrementaldecoder("utf-8")(errors="replace"), translate=True
        )
        redactor = StreamRedactor(self.stream_callback)
        while True:
            exited = job.returncode() is not None
            piece = decoder.decode(log.read(_READ_CHARS))
            if not piece and exited:
                piece = decoder.decode(b"", final=True)  # a cut-off last character
            if piece:
                capture.append(piece)
                redactor.feed(piece)
            elif exited:
                finished = True
                break
            remaining = deadline - time.monotonic()
            if _stop_requested(self.stop_event) or remaining <= 0:
                finished = False
                break
            if not piece:
                _exits_within(job.process, min(remaining, 0.2))
        redactor.flush()
        tool_interrupt.raise_if_interrupted()
        return finished

    def bash_job(
        self,
        job_id: str,
        action: str = "tail",
        timeout_seconds: float = 300,
        tail_lines: int = 50,
        max_output_chars: int = 50000,
        until: str = "",
    ) -> str:
        """Wait for, tail, or kill a background job started by ``Bash(background=True)``.

        Every action returns the same report: the job's status (running
        with its pid and elapsed time, or its exit code), the command,
        the log file path and the last ``tail_lines`` lines of the log.
        The full log stays on disk at the reported path.

        Args:
            job_id: The id returned by ``Bash(background=True)``.
            action: ``"tail"`` (default) reports the current status and
                log tail at once; ``"wait"`` blocks until the job exits or
                ``timeout_seconds`` pass, then reports (a still-running
                status means the wait timed out, not that the job failed);
                ``"kill"`` kills the job's whole process group, then reports.
            timeout_seconds: How long ``"wait"`` blocks at most.  Prefer
                one long wait over many short polls; the wait ends early
                on the task's Stop button, and once every sub-agent job
                of this task has finished with a result you have not
                read (the report then says so: read it with
                ``agent_job('', 'wait_any')``).
            tail_lines: Number of trailing log lines to include.
            max_output_chars: Maximum characters in the report before truncation.
            until: With ``"wait"``, a regular expression: the wait also
                ends as soon as the log matches it (an epoch marker, a
                "Serving on" line), so a long run is one turn to start
                and one to collect.

        Returns:
            The job report, or a string starting with ``Error:`` for an
            unknown job id or action.
        """
        job = self._jobs.get(job_id)
        if job is None:
            known = ", ".join(self._jobs) or "none"
            return f"Error: unknown job id {job_id!r}. Known jobs: {known}."
        note = ""
        if action == "wait":
            pattern = _until_pattern(until) if until else None
            if isinstance(pattern, str):
                return pattern
            ended = self._wait_for_job(job, timeout_seconds, pattern)
            if ended.startswith("Error:"):
                return ended
            if ended:
                note = f"\n[wait ended early: {ended}]"
        elif action == "kill":
            # The watcher signals the group, the only thread to; 5 s is its own
            # wait for a killed shell to be gone (:func:`_own_child`).  It waits
            # on this event: a Stop raised as ``set`` takes its lock left the
            # lock held, the watcher blocked on it and the job running for good.
            tool_interrupt.call_without_injection(job.kill.set)
            with suppress(TimeoutError):
                tool_interrupt.result_interruptible(job.ended, 5)
        elif action != "tail":
            return f"Error: action must be one of wait, tail, kill; got {action!r}."
        return _format_job_report(job, tail_lines, max_output_chars) + note

    def checkpoint(self, name: str) -> str:
        """Save the files of the work dir's git working tree as checkpoint *name*.

        The snapshot holds every file git does not ignore, tracked or not,
        and changes nothing: HEAD, the branch, the index and the files
        stay as they are.  Take one of a working version before a risky
        or large change; ``rollback(name)`` returns to it.  Saving a name
        again replaces it.

        Args:
            name: A short label: letters, digits, ``-`` and ``_`` (1 to 40).

        Returns:
            A confirmation naming the snapshot's git tree, or a string
            starting with ``Error:`` (for instance outside a git repository).
        """
        return self._checkpoints.save(name, self._resolve_cwd() or os.getcwd())

    def rollback(self, name: str) -> str:
        """Restore the files of the work dir's git working tree from checkpoint *name*.

        Files changed or deleted since the checkpoint are rewritten from
        it and files created since are deleted; files git ignores are
        left alone.  The state it replaces is saved first as checkpoint
        ``before-rollback``, so a rollback can be undone.

        Args:
            name: The label given to ``checkpoint``.

        Returns:
            The files rewritten and deleted, or a string starting with ``Error:``.
        """
        return self._checkpoints.roll_back(name, self._resolve_cwd() or os.getcwd())

    def close(self) -> None:
        """Release what the run's tools hold in the repository: the refs of its checkpoints.

        For the end of the run.  Without it every checkpoint's ref stays
        in the repository for good and keeps its tree from ``git gc``.
        """
        self._checkpoints.close()

    def _run_one_command_noting_views(
        self,
        command: str,
        cancel: threading.Event,
        work_dir: str | None,
        timeout_seconds: float,
        max_output_chars: int,
    ) -> tuple[int | None, str, float]:
        """Run one ``run_commands_parallel`` command and count a file it showed as read.

        Args:
            command: The shell command.
            cancel: The pool's cancel event.
            work_dir: Directory the command runs in.
            timeout_seconds: Per-command deadline.
            max_output_chars: The report's per-command budget.

        Returns:
            What :func:`_run_one_command` returns.
        """
        result = _run_one_command(
            command, cancel, work_dir, timeout_seconds, max_output_chars, self.private_dir)
        self._note_shell_view(command, result[0], result[1])
        return result

    def run_commands_parallel(
        self,
        commands: str,
        max_workers: int = 0,
        timeout_seconds: float = 1800,
        max_output_chars: int = 5000,
        description: str = "",
    ) -> str:
        """Run several independent shell commands concurrently, with no LLM sub-agents.

        Use this instead of ``run_parallel`` whenever the parallel work is
        just shell commands whose output you read once they finish: test
        splits (one ``pytest`` invocation per split), builds, linters,
        benchmarks, batch conversions.  Each command runs in its own
        thread under the same rules as ``Bash`` (working directory,
        environment, worktree guard, Stop button); output is not streamed
        live, the combined report is returned when the last command ends.

        Args:
            commands: A JSON-encoded list of shell command strings, e.g.
                ``'["uv run pytest tests/a.py", "uv run pytest tests/b.py"]'``.
                Shell substitutions such as ``"$(cat cmds.json)"`` are not
                expanded and are rejected.
            max_workers: Maximum number of commands running at once.  ``0``
                (default) runs all of them at once.
            timeout_seconds: Timeout in seconds applied to EACH command.
            max_output_chars: Maximum characters of each command's output
                kept in the report (head and tail are kept when truncating).
            description: A brief description of the commands, shown as
                the title of this call in the chat.

        Returns:
            A report starting with a tally line
            (``N commands: K succeeded, F failed, T timed out``) followed by
            one section per command, in input order, giving its exit code,
            wall time and (truncated) output.  A report too long for the
            conversation is written whole to ``tool-out/`` of the
            scratch dir and its digest returned instead: the tally, one status line per
            command, the tail of each command that did not succeed, and
            the file's path.  A string starting with ``Error:`` when the
            arguments were invalid.
        """
        del description
        run_one = functools.partial(
            self._run_one_command_noting_views,
            work_dir=self.work_dir,
            timeout_seconds=timeout_seconds,
            max_output_chars=max_output_chars,
        )
        spill = functools.partial(spill_report, self.scratch_dir, "parallel")
        return run_commands_pool(
            commands, run_one, max_workers, self.stop_event, max_output_chars, spill,
        )

    def _consume_stream(
        self,
        out_queue: "queue.Queue[str | None]",
        capture: _Capture,
        redactor: StreamRedactor,
        deadline: float,
        until_stop: bool = False,
    ) -> bool:
        """Consume streamed lines from *out_queue* until EOF, *deadline* or (opted in) a Stop.

        Runs on the thread that called :meth:`Bash` so that
        ``stream_callback`` executes with the caller's thread-local
        context intact — printers route every event (task attribution,
        per-task bash buffers, recordings, stop events) by thread-local
        ``task_id``, so invoking the callback from an internal reader
        thread would silently detach the output from the task (bash
        output vanishing from the tool panel and unattributed
        "garbage" events reaching every chat client).

        Args:
            out_queue: Queue fed by the reader thread: lines, a longer
                line in pieces of :data:`_READ_CHARS`; ``None`` marks EOF.
            capture: Where the received pieces go.
            redactor: Shows them to ``stream_callback`` with the key
                store's secrets redacted.
            deadline: ``time.monotonic()`` timestamp to stop waiting at.
            until_stop: When true, the wait also ends once the task's
                stop event or the tool panel's Stop fired (see
                :func:`_stop_requested`).  ``_stop_monitor`` alone
                cannot end the wait when the shell has already exited
                but a background child still holds the stdout pipe (no
                group to kill), so without this a stop would block for
                the whole *deadline*.  The drain after a kill leaves it
                off: its short deadline is the bound there.

        The queue is polled in 0.2 s slices rather than one long C-level
        wait, so the loop keeps returning to Python: that is where an
        asynchronously injected exception — the task Stop's
        ``KeyboardInterrupt`` — can land and reach :meth:`Bash`'s
        process-group kill.  It is held back for the slice itself: raised
        as ``Queue.get`` takes the queue's lock, it left that lock held
        and the reader blocked in its ``put`` for good.

        Returns:
            True when the EOF sentinel was received, False on deadline,
            stop or interrupt.
        """
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or (until_stop and _stop_requested(self.stop_event)):
                return False
            remaining = min(remaining, 0.2)
            try:
                line = tool_interrupt.call_without_injection(out_queue.get, timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                return True
            capture.append(line)
            redactor.feed(line)

    def _stream(self, piece: str) -> None:
        """Hand *piece* to ``stream_callback`` (if set).

        Its exception is raised as :class:`_StreamCallbackError`, which
        :meth:`_run_once` tells from an internal failure.
        """
        callback = self.stream_callback
        if callback is None:
            return
        try:
            callback(piece)
        except Exception as e:
            raise _StreamCallbackError(e) from e

    def _bash_streaming(
        self,
        command: str,
        timeout_seconds: float,
        cwd: str | None,
        capture: _Capture | None = None,
    ) -> tuple[int | None, str]:
        """Run *command* in *cwd* through a reader thread, bounded by *timeout_seconds*.

        Single engine behind :meth:`Bash` and :meth:`run_commands_parallel`
        for both the streaming and the non-streaming case
        (``stream_callback`` may be ``None``).  Returns the shell's exit
        code — ``None`` for a genuine timeout — and its combined
        stdout/stderr as *capture* keeps it: all of it, or its head and
        tail once it is too big (a new :class:`_Capture` without a spill
        file when *capture* is ``None``).  The timeout is a deadline on
        the SHELL, not on its descendants:

        * Shell still running at the deadline — genuine timeout.  The
          whole process group is killed and the timeout error returned.
        * Shell already exited but the stdout pipe is still open (a
          background child inherited it — e.g. ``cd d && nohup job &``
          wraps ``job`` in a pipe-holding subshell) — the command itself
          SUCCEEDED, so its output is returned and the lingering
          children are LEFT RUNNING.  Killing the group here used to
          silently SIGKILL deliberately detached background jobs minutes
          after this method returned success-looking output.  The reader
          thread stays behind in discard mode so a child that writes to
          the inherited pipe can never block on a full pipe buffer.

        A ``stop_event`` ends the wait early in both states: a running
        shell is killed and its exit code reported; an exited shell's
        output is returned after the same short EOF grace period.
        """
        if capture is None:
            capture = _Capture()
        done = threading.Event()
        abandoned = threading.Event()
        out_queue: queue.Queue[str | None] = queue.Queue(_QUEUED_PIECES)
        redactor = StreamRedactor(self._stream)
        eof = False
        process: subprocess.Popen | None = None
        # Both the task's Stop button and the tool panel's own Stop
        # button kill the shell: its owner thread watches this
        # instance's ``stop_event`` and the interrupt event of the tool
        # call running on this thread.
        interrupt = tool_interrupt.current_tool_interrupt_event()
        stops = [event for event in (self.stop_event, interrupt) if event is not None]
        try:
            # The shell is spawned INSIDE the kill/cleanup region, by the
            # thread that owns it until it exits (:func:`_spawn_owned`,
            # :func:`_stop_monitor`), and so is the reader started: a
            # stop injected anywhere here, or a ``Thread.start()`` that
            # raises (thread exhaustion), must still end with the shell
            # killed and ``done`` set — otherwise the command runs on
            # unowned and an already-started monitor polls forever.
            # That thread alone signals and reaps the shell: this one
            # asks for the kill with ``done`` and watches without reaping,
            # so no signal goes to a pid a reap has freed for a stranger.
            process, ended = _spawn_owned(
                functools.partial(self._spawn, command, cwd),
                functools.partial(_stop_monitor, stops, done=done),
            )
            reader = threading.Thread(
                target=_drain_stdout, args=(process.stdout, out_queue, abandoned), daemon=True,
            )
            tool_interrupt.call_without_injection(reader.start)
            deadline = time.monotonic() + timeout_seconds
            eof = self._consume_stream(out_queue, capture, redactor, deadline, until_stop=True)
            if not eof:
                # A stop is not a timeout: the shell is killed (the
                # monitor may already have done so) and its exit code
                # reported, exactly as when the stop landed on a running
                # shell before this loop learned to observe it.
                stopped = self.stop_event is not None and self.stop_event.is_set()
                interrupted = interrupt is not None and interrupt.is_set()
                still_running = not exited_unreaped(process)
                timed_out = still_running and not stopped and not interrupted
                if still_running:
                    tool_interrupt.call_without_injection(done.set)
                # The tool panel's Stop keeps this whole tail inside the
                # interrupt's 1 s cooperative grace: a longer EOF wait
                # would let the forced injection land in this loop
                # instead of at the raise below.
                eof = self._consume_stream(
                    out_queue,
                    capture,
                    redactor,
                    time.monotonic() + (0.5 if interrupted else 5),
                )
                if not eof:
                    abandoned.set()
            else:
                # EOF only says every writer closed the pipe: a shell that
                # redirects its own stdout away (``exec >log 2>&1; …``) is
                # still running, so wait for it until the caller's
                # deadline — expiry there is a genuine timeout, and a stop
                # ends the wait through the monitor's group kill.  The
                # wait has a short floor: a shell whose output ended at
                # the deadline edge is in its last microseconds of
                # exiting, and a zero wait (one look at it)
                # would report it timed out and SIGKILL the group, with
                # any ``nohup job &`` the command meant to leave behind.
                timed_out = not _exits_within(process, max(0.5, deadline - time.monotonic()))
        except BaseException:
            # The reader thread outlives this frame: in discard mode it
            # closes the pipe itself once the child lets go of it.
            abandoned.set()
            raise
        finally:
            # The owner kills a shell still running; it has exited when this returns.
            # It waits on ``done``: a Stop raised as ``set`` takes the event's lock
            # left the lock held and the owner blocked on it, the shell never killed.
            tool_interrupt.call_without_injection(done.set)
            if process is not None:
                _exits_within(process, 5)

        # The output has ended: what was held back as the possible beginning
        # of a secret is shown.
        redactor.flush()
        # The tool panel's own Stop: whether the monitor killed the shell
        # (EOF) or the loop above noticed the event first, the shell is
        # dead and its pipe closed or abandoned, so this is the safe
        # point to raise the interrupt the agent loop turns into "User
        # interrupted the tool call.".
        tool_interrupt.raise_if_interrupted()

        if timed_out:
            return None, capture.text()
        return tool_interrupt.result_interruptible(ended), capture.text()

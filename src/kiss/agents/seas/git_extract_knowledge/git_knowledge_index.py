# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Deterministic indexing of a git repository into knowledge blocks.

:func:`index_locked` walks every tracked file and every commit reachable
from any ref and writes one
:class:`~kiss.agents.seas.git_extract_knowledge.git_knowledge_store.Block`
per file, per chunk of a file, per symbol definition, per commit, per
(commit, file) change with its patch, per tag, per branch, per
contributor and per directory into the repository's
:class:`KnowledgeStore`.  Every run is incremental: files are compared
by blob hash (``git ls-files -s``), commits by set difference between
``git rev-list --all`` and the commits already stored, so new branches,
an unshallowed history and a rewritten history (whose dropped commits
are deleted) are all handled by the same code.  Agent-written ``note``
blocks are never touched here.

The repository named in a prompt is resolved by :func:`resolve_repo`: a
local absolute path (any directory inside a work tree) is indexed in
place; a URL is cloned under ``$KISS_HOME/knowledge/checkouts/<name>``
and reset to the remote's default branch on every run.  Both tiers of a
repository's memory — the curated pages and the block store — live in
the repository's domain memory directory (:func:`memory_location`), the
same directory every Sorcar run inside that repository attaches through
its ``memory_*`` tools.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

from kiss.agents.seas.git_extract_knowledge.git_knowledge_store import KINDS, Block, KnowledgeStore
from kiss.agents.sorcar.git_worktree import _guarded
from kiss.core.config import kiss_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.processes import (
    _pipe_readable,
    child_environ,
    kill_process_tree,
    start_process_group,
)
from kiss.core.utils import rmtree_force

GIT_TIMEOUT = 3600
"""Seconds one git command may run (clone and log over a huge history included), and the
longest wait for another process indexing the same store or syncing the same checkout."""

POLL_SECONDS = 0.1
"""Longest single wait on a streaming git command's output (see :class:`_DeadlinePipe`)."""

SNAPSHOT_ATTEMPTS = 3
"""Times :func:`index_locked` reads the state of the repository until nothing of it moved
meanwhile."""

CHUNK_LINES = 80
"""Lines per ``chunk`` block."""

CHUNK_CHARS = 6000
"""Characters per ``chunk`` block; a longer line is stored as pieces of this size."""

MAX_LINE_CHARS = 400
"""Longer lines are cut in the *summary* text of ``file`` and ``symbol`` blocks only."""

MAX_CONTENT_BYTES = 64 << 20
"""Text files larger than this get a metadata-only ``file`` block that says so."""

MAX_PATCH_CHARS = 8000
"""Characters of a patch per ``change`` block; longer patches continue in more blocks."""

MAX_RECORD_BYTES = 64 << 20
"""Bytes of one commit's diff kept; a longer diff is cut and the ``commit`` block says so."""

HEAD_LINES = 40
"""Lines of a file quoted in its ``file`` block."""

SYMBOL_CONTEXT_LINES = 12
"""Lines after a definition line quoted in its ``symbol`` block."""

MAX_DIR_ENTRIES = 300
"""Entries listed in a ``dir`` block."""

GENERATED_SUFFIXES = (".min.js", ".min.css", ".map")
"""Derived artifacts whose content carries no fact of its own; metadata only."""

_NUMSTAT_RE = re.compile(r"^(\d+|-)\t(\d+|-)\t(.+)$")
_IMPORT_RE = re.compile(
    r"^\s*(?:import\b|from\s+\S+\s+import\b|require\(|#include\b|use\s+\w|using\s+\w|"
    r"package\s+\w|@import\b)"
)
_ESCAPE_RE = re.compile(rb'\\([abtnvfr"\\]|[0-7]{1,3})')
_QUOTED_PAIR_RE = re.compile(r'^("(?:[^"\\]|\\.)*") ("(?:[^"\\]|\\.)*")$')
_ESCAPES = {b"a": b"\a", b"b": b"\b", b"t": b"\t", b"n": b"\n", b"v": b"\v", b"f": b"\f",
            b"r": b"\r", b'"': b'"', b"\\": b"\\"}
_KEYWORDS = frozenset(
    "if else for while switch return do case break continue goto sizeof typedef".split()
)

LANGUAGES = {
    ".py": "Python", ".pyi": "Python", ".js": "JavaScript", ".jsx": "JavaScript",
    ".mjs": "JavaScript", ".cjs": "JavaScript", ".ts": "TypeScript", ".tsx": "TypeScript",
    ".go": "Go", ".rs": "Rust", ".java": "Java", ".kt": "Kotlin", ".kts": "Kotlin",
    ".scala": "Scala", ".cs": "C#", ".swift": "Swift", ".c": "C", ".h": "C/C++ header",
    ".cc": "C++", ".cpp": "C++", ".cxx": "C++", ".hpp": "C++", ".hh": "C++",
    ".m": "Objective-C", ".mm": "Objective-C++", ".rb": "Ruby", ".php": "PHP",
    ".sh": "Shell", ".bash": "Shell", ".zsh": "Shell", ".lua": "Lua", ".pl": "Perl",
    ".r": "R", ".jl": "Julia", ".ex": "Elixir", ".exs": "Elixir", ".erl": "Erlang",
    ".hs": "Haskell", ".ml": "OCaml", ".clj": "Clojure", ".dart": "Dart", ".sql": "SQL",
    ".md": "Markdown", ".markdown": "Markdown", ".rst": "reStructuredText", ".txt": "Text",
    ".html": "HTML", ".htm": "HTML", ".css": "CSS", ".scss": "SCSS", ".json": "JSON",
    ".yaml": "YAML", ".yml": "YAML", ".toml": "TOML", ".xml": "XML", ".ini": "INI",
    ".cfg": "INI", ".tex": "LaTeX", ".bib": "BibTeX", ".proto": "Protocol Buffers",
    ".ipynb": "Jupyter", ".vue": "Vue", ".svelte": "Svelte",
}
"""File extension to language name."""

SPECIAL_FILES = {"Dockerfile": "Dockerfile", "Makefile": "Makefile", "CMakeLists.txt": "CMake"}

# Definition-line patterns per language family: (regex with a ``name`` group
# and an optional ``kind`` group, default kind).
_PATTERNS: dict[str, list[tuple[re.Pattern[str], str]]] = {
    "python": [(re.compile(r"^\s*(?:async\s+)?(?P<kind>def|class)\s+(?P<name>\w+)"), "")],
    "js": [
        (re.compile(
            r"^\s*(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?(?:async\s+)?"
            r"(?P<kind>function\*?|class|interface|type|enum|namespace)\s+(?P<name>\w+)"
        ), ""),
        # The return type is ``:[^=]+``: with a ``\s*`` before it, which it matches as
        # well, a run of spaces after the colon took quadratic time.
        (re.compile(
            r"^\s*(?:export\s+)?(?:const|let|var)\s+(?P<name>\w+)\s*(?::[^=]+)?=\s*"
            r"(?:async\s*)?(?:function\b|\([^)]*\)\s*(?::[^=]+)?=>|\w+\s*=>)"
        ), "function"),
    ],
    "go": [
        (re.compile(r"^func\s+(?:\([^)]*\)\s*)?(?P<name>\w+)"), "func"),
        (re.compile(r"^type\s+(?P<name>\w+)\s+(?P<kind>struct|interface)"), ""),
    ],
    "rust": [(re.compile(
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?"
        r"(?P<kind>fn|struct|enum|trait|impl|mod|type|macro_rules!)\s+(?P<name>\w+)"
    ), "")],
    "jvm": [
        (re.compile(
            r"^\s*(?:(?:public|private|protected|static|final|abstract|sealed|open|data|"
            r"internal|export)\s+)*(?P<kind>class|interface|enum|record|object|trait|struct|"
            r"protocol|extension)\s+(?P<name>\w+)"
        ), ""),
        (re.compile(r"^\s*(?:[\w@]+\s+)*(?P<kind>fun|def|func)\s+(?P<name>\w+)"), ""),
        # A visibility keyword, a type and the name before the first ``(``.  One greedy
        # run between single spaces: the lazy type between two ``\s+`` this replaces
        # matched the same lines, in cubic time on a long run of spaces.
        (re.compile(
            r"^\s+(?:public|private|protected)\s[\w<>\[\],.?\s]+\s(?P<name>\w+)\s*\("
        ), "method"),
    ],
    "c": [
        (re.compile(
            r"^(?:typedef\s+)?(?P<kind>struct|class|enum|union|namespace)\s+(?P<name>\w+)"
        ), ""),
        # Every run of spaces after the ``)`` has one reading: ``\s*(?:const\s*)?\{?\s*$``
        # split a run before a ``;`` between its ``\s*`` in quadratic time.
        (re.compile(
            r"^[A-Za-z_][\w\s*&:<>,]*?\b(?P<name>\w+)\s*\([^;{]*\)\s*(?:const\s*)?(?:\{\s*)?$"
        ), "function"),
    ],
    "ruby": [(re.compile(r"^\s*(?P<kind>def|class|module)\s+(?P<name>[\w.?!]+)"), "")],
    "php": [(re.compile(
        r"^\s*(?:(?:public|private|protected|static|abstract|final)\s+)*"
        r"(?P<kind>function|class|interface|trait|enum)\s+(?P<name>\w+)"
    ), "")],
    "shell": [(re.compile(r"^\s*(?:function\s+)?(?P<name>[\w-]+)\s*\(\)\s*\{?"), "function")],
    "lua": [(re.compile(r"^\s*(?:local\s+)?function\s+(?P<name>[\w.:]+)"), "function")],
}  # Markdown headings are found by :func:`heading_name`.

_FAMILIES = {
    "Python": "python", "JavaScript": "js", "TypeScript": "js", "Vue": "js", "Svelte": "js",
    "Go": "go", "Rust": "rust", "Java": "jvm", "Kotlin": "jvm", "Scala": "jvm", "C#": "jvm",
    "Swift": "jvm", "C": "c", "C/C++ header": "c", "C++": "c", "Objective-C": "c",
    "Objective-C++": "c", "Ruby": "ruby", "PHP": "php", "Shell": "shell", "Lua": "lua",
    "Markdown": "markdown",
}


class KnowledgeError(Exception):
    """A repository cannot be indexed (not a repository, no commits, git failure)."""


@dataclass
class Commit:
    """One commit of the ``git log`` stream, with its numstat and per-file patches."""

    sha: str
    parents: str
    author: str
    email: str
    authored: str
    committed: str
    timestamp: int
    refs: str
    message: str
    numstat: list[tuple[str, str, str]] = field(default_factory=list)
    patches: dict[str, str] = field(default_factory=dict)
    truncated: bool = False

    @property
    def subject(self) -> str:
        """The first line of the message."""
        return self.message.split("\n", 1)[0].strip()


@dataclass
class _Author:
    """Per-contributor aggregate over every ref's history."""

    email: str
    last: str
    first: str = ""
    count: int = 0
    names: set[str] = field(default_factory=set)


@dataclass
class IndexReport:
    """What one :func:`index_locked` run did."""

    repo: str
    slug: str
    memory_dir: str
    store_path: str
    mode: str
    head: str
    previous_head: str
    seconds: float
    counts: dict[str, int]
    files_total: int
    files_indexed: int
    files_removed: int
    changed_paths: list[str]
    commits_indexed: int
    commits_removed: int
    new_commits: list[str]
    languages: dict[str, int]
    top_dirs: list[tuple[str, int]]
    authors: list[str]
    tags: list[str]


def now_iso() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _started_in(repo: Path, args: tuple[str, ...]) -> tuple[list[str], dict[str, str] | None]:
    """Return the argv and environment that start ``git <args>`` in *repo*.

    The environment is ``None``, this process's, unless the guard has an
    answer: on a machine with guests, a repository that another user can
    write names no program git runs here, and no command that reaches the
    network is run there (:func:`kiss.agents.sorcar.git_worktree._guarded`).

    Raises:
        PermissionError: For such a command.
    """
    argv = ["git", "-C", str(repo), *args]
    return _guarded(argv, repo, child_environ(), None) or (argv, None)


def run_git(repo: Path, *args: str, check: bool = True, stdin: str | None = None) -> str:
    """Run one git command in *repo*, with *stdin* as its input if given, and return its stdout.

    Git is started as every git of the daemon is, guarded where another
    user of the machine can write *repo* (:func:`_started_in`), and run as
    the streaming commands are (:func:`_git_stream`): in a process group of
    its own, read in slices.  ``subprocess.run`` waited for it in one
    blocking read, so a Stop reached a clone or a fetch whose remote never
    answers when git gave up, up to :data:`GIT_TIMEOUT` seconds later and
    with the locks of the checkout and the index held, and what git had
    started outlived it.  The output is decoded byte for byte: read as
    text, a carriage return in a file name became a newline, and two
    tracked files one.

    Raises:
        KnowledgeError: When git fails and *check* is true, is not done within
            :data:`GIT_TIMEOUT` seconds, or is not run where another user of
            the machine can write.
    """
    lines = stdin.splitlines() if stdin else []
    with _git_stream(repo, " ".join(args), lines, GIT_TIMEOUT, *args, check=check) as stdout:
        output = stdout.read()
    return output.decode(errors="backslashreplace")


def is_url(spec: str) -> bool:
    """Return True when *spec* names a remote repository rather than a local path."""
    return "://" in spec or bool(re.match(r"^[\w.-]+@[\w.-]+:", spec))


def checkouts_dir() -> Path:
    """The directory remote repositories are cloned into."""
    return kiss_home() / "knowledge" / "checkouts"


def _checkout_name(url: str) -> str:
    """The repository name of *url*, as a directory name of letters, digits, ``_``, ``.``
    and ``-`` only."""
    name = re.sub(r"\.git$", "", url.rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1])
    return re.sub(r"[^\w.-]+", "-", name) or "repo"


def _clone(url: str, dest: Path) -> None:
    """Clone *url* to *dest*, whose lock the caller holds.

    The clone is made beside its place and moved there once complete, so an
    interrupted one is never taken for a checkout; what a killed one left is
    cleared first, its read-only files too: git writes its objects read-only, and
    Windows deletes no such file as it is, so that every later clone found the
    directory not empty and failed.  The unfinished clone has a ``~`` in its name,
    which no checkout has (:func:`_checkout_name`): at ``<name>.cloning`` it took the
    place of the checkout of a repository of that name, which the next clone of
    ``<name>`` deleted.
    """
    staging = dest.with_name(f"{dest.name}~cloning")
    # What cannot be cleared fails the clone, which says so in git's words.
    with contextlib.suppress(OSError):
        rmtree_force(staging)
    run_git(dest.parent, "clone", "--quiet", url, str(staging))
    try:
        os.replace(staging, dest)
    except OSError as exc:
        raise KnowledgeError(f"cannot move the clone of {url} to {dest}: {exc}") from exc


@contextlib.contextmanager
def _checkout_lock(dest: Path) -> Iterator[None]:
    """Hold the lock of the URL checkout *dest* for the block, across processes.

    A sync looks at the checkout and changes it under the lock, and a run reads its
    state under it (:func:`_snapshot`).

    Raises:
        KnowledgeError: When another process holds it for :data:`GIT_TIMEOUT` seconds.
    """
    with contextlib.ExitStack() as held:
        try:
            # ``~``: the lock is no checkout's name either (see :func:`_clone`).
            held.enter_context(
                exclusive_file_lock(dest.with_name(f"{dest.name}~lock"), timeout=GIT_TIMEOUT)
            )
        except TimeoutError as exc:
            raise KnowledgeError(
                f"another process is still cloning or fetching into {dest}: {exc}"
            ) from exc
        yield


def _sync_checkout(url: str) -> Path:
    """Clone *url* under :func:`checkouts_dir`, or bring its checkout up to the remote.

    The checkout is the directory of the repository's name (also the memory slug,
    so the memory matches the one a user's own clone attaches) or, when that one
    is the checkout of another URL, the name plus a hash of the URL.  Each of the
    two is looked at and changed under its own lock, across processes, and fetched
    into only when its origin is *url*: two URLs of one name both saw no checkout
    yet and took the plain directory, and the hashed one was never checked, so a
    run fetched into the clone of another repository and returned it.

    Raises:
        KnowledgeError: When git fails, both directories are checkouts of other
            repositories, or another process holds a lock for :data:`GIT_TIMEOUT`
            seconds.
    """
    name = _checkout_name(url)
    names = [name, f"{name}-{hashlib.sha1(url.encode()).hexdigest()[:8]}"]
    for dest in (checkouts_dir() / candidate for candidate in names):
        with _checkout_lock(dest):
            if not (dest / ".git").exists():
                _clone(url, dest)
                return dest.resolve()
            # The URL as cloned: ``git remote get-url`` answers with ``url.<base>.insteadOf``
            # applied, which is not *url*, and the URL's own checkout passed for another's.
            origin = run_git(dest, "config", "--get", "remote.origin.url", check=False)
            if origin.strip() == url:
                run_git(dest, "fetch", "--quiet", "--prune", "origin")
                run_git(dest, "remote", "set-head", "origin", "--auto")
                run_git(dest, "reset", "--quiet", "--hard", "refs/remotes/origin/HEAD")
                return dest.resolve()
    raise KnowledgeError(
        f"{' and '.join(names)} in {checkouts_dir()} are checkouts of other repositories "
        f"than {url}"
    )


def resolve_repo(spec: str) -> Path:
    """Resolve the repository named by *spec* to the root of a local checkout.

    A local absolute path (any directory inside a git work tree) resolves
    to the work tree's top level.  A URL is cloned under
    :func:`checkouts_dir` on first use and, on later calls, fetched and
    hard-reset to the remote's default branch so the checkout mirrors the
    remote.

    Raises:
        KnowledgeError: When *spec* is relative (the tools run in the
            daemon, whose working directory is not the task's), is not a
            work tree, or is not a cloneable URL.
    """
    spec = spec.strip()
    if is_url(spec):
        return _sync_checkout(spec)
    path = Path(spec).expanduser()
    if not path.is_absolute():
        raise KnowledgeError(
            f"{spec!r} is a relative path; pass the repository's absolute path (run `pwd` "
            "with Bash to find the working directory) or its clone URL"
        )
    if not path.is_dir():
        raise KnowledgeError(f"{spec!r} is not a directory or a repository URL")
    top = run_git(path, "rev-parse", "--show-toplevel", check=False).strip()
    if not top:
        raise KnowledgeError(f"{path} is not inside a git work tree")
    return Path(top).resolve()


def memory_domains(repo: Path) -> dict[str, str]:
    """The domain memory every Sorcar run inside *repo* attaches, as ``{slug: description}``
    (``sorcar_agent._repo_memory_domains``).

    Raises:
        KnowledgeError: When *repo* is not a git work tree (any more: a checkout
            resolved earlier in the process may have been moved or deleted).
    """
    from kiss.agents.sorcar.sorcar_agent import _repo_memory_domains

    domains = _repo_memory_domains(str(repo)) if repo.is_dir() else {}
    if not domains:
        raise KnowledgeError(f"{repo} is not a git work tree")
    return domains


def memory_location(repo: Path) -> tuple[str, Path]:
    """Return ``(slug, directory)`` of the repository's domain memory.

    The directory is the one every Sorcar run inside *repo* attaches as
    its domain memory (:func:`memory_domains`), under the
    configured memory root (``sorcar_agent._memory_settings``).
    """
    from kiss.agents.sorcar.sorcar_agent import _memory_settings

    slug = next(iter(memory_domains(repo)))
    return slug, _memory_settings()[1] / slug


def store_path(repo: Path) -> Path:
    """The block-store database of *repo*: ``<domain memory>/knowledge.sqlite3``."""
    return memory_location(repo)[1] / "knowledge.sqlite3"


# ----- files ------------------------------------------------------------------


def language_of(path: str) -> str:
    """Return the language name of *path* by its extension or special name."""
    name = path.rsplit("/", 1)[-1]
    if name in SPECIAL_FILES:
        return SPECIAL_FILES[name]
    return LANGUAGES.get(Path(name).suffix.lower(), "")


def is_binary(data: bytes) -> bool:
    """Return True when the first 8 KB of *data* contain a NUL byte."""
    return b"\0" in data[:8192]


def _cut(line: str) -> str:
    return line if len(line) <= MAX_LINE_CHARS else line[:MAX_LINE_CHARS] + " …"


def split_lines(text: str) -> list[str]:
    """Split *text* at newlines only (``str.splitlines`` also splits at ``\\x85``,
    ``\\x1e`` and other separators that editors treat as ordinary characters)."""
    lines = text.replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def heading_name(line: str) -> str | None:
    """The text of the Markdown heading *line* (``## Title ##`` gives ``Title``), or None.

    Exactly what ``^#{1,6}\\s+(?P<name>.+?)\\s*#*\\s*$`` captured, in linear time: that
    pattern took cubic time on a heading holding a long run of spaces, which stalled
    the indexing of a file for hours.
    """
    rest = line.lstrip("#")
    body = rest.lstrip()
    if not 1 <= len(line) - len(rest) <= 6 or body == rest:
        return None
    if not body:  # nothing but whitespace: the pattern named the heading by its last character
        return rest[-1] if len(rest) > 1 else None
    return body.rstrip().rstrip("#").rstrip() or body[0]


def find_symbols(lines: list[str], language: str) -> list[tuple[int, str, str]]:
    """Return ``(line_number, kind, name)`` for every definition line.

    Line numbers are 1-based.  Languages without patterns yield nothing.
    """
    family = _FAMILIES.get(language, "")
    patterns = _PATTERNS.get(family, [])
    found: list[tuple[int, str, str]] = []
    for number, line in enumerate(lines, start=1):
        if family == "markdown":
            heading = heading_name(line)
            if heading is not None and heading not in _KEYWORDS:
                found.append((number, "heading", heading))
            continue
        for pattern, default_kind in patterns:
            match = pattern.match(line)
            if not match:
                continue
            name = match.group("name")
            if name in _KEYWORDS:
                continue
            kind = (match.groupdict().get("kind") or default_kind).rstrip("!")
            found.append((number, kind, name))
            break
    return found


def chunk_spans(lines: list[str]) -> list[tuple[int, int, int]]:
    """Split *lines* into ``(start, end, piece)`` spans (0-based, half-open).

    A span holds at most :data:`CHUNK_LINES` lines and :data:`CHUNK_CHARS`
    characters (``piece`` 0).  A single line longer than :data:`CHUNK_CHARS`
    is split into pieces of that size, one span each (``piece`` 1, 2, ...),
    so no text is dropped.
    """
    spans: list[tuple[int, int, int]] = []
    start = 0
    size = 0
    for number, line in enumerate(lines):
        if len(line) > CHUNK_CHARS:
            if number > start:
                spans.append((start, number, 0))
            for piece in range(-(-len(line) // CHUNK_CHARS)):
                spans.append((number, number + 1, piece + 1))
            start, size = number + 1, 0
            continue
        full = number - start >= CHUNK_LINES or size + len(line) > CHUNK_CHARS
        if number > start and full:
            spans.append((start, number, 0))
            start, size = number, 0
        size += len(line) + 1
    if len(lines) > start:
        spans.append((start, len(lines), 0))
    return spans


def chunk_blocks(
    path: str, blob: str, lines: list[str], symbols: list[tuple[int, str, str]],
) -> list[Block]:
    """Build the ``chunk`` blocks that together hold the whole file (:func:`chunk_spans`).

    *symbols* are in line order, as the spans are: each chunk is named after the
    symbols that follow those of the chunks before it, not after a scan of all of them.
    """
    blocks = []
    first = 0  # the first symbol below the lines of the chunks built so far
    for start, end, piece in chunk_spans(lines):
        if piece:
            offset = (piece - 1) * CHUNK_CHARS
            label = f"{path} line {start + 1} part {piece}"
            blocks.append(Block(
                "chunk", f"chunk:{path}:{start + 1}:p{piece}", label,
                f"{label}\n{lines[start][offset:offset + CHUNK_CHARS]}", path, blob,
            ))
            continue
        while first < len(symbols) and symbols[first][0] <= start:
            first += 1
        names = [name for number, _, name in symbols[first:first + 5] if number <= end]
        label = f"{path} lines {start + 1}-{end}"
        title = label + (" · " + ", ".join(names) if names else "")
        body = "\n".join(lines[start:end])
        blocks.append(
            Block("chunk", f"chunk:{path}:{start + 1}", title, f"{label}\n{body}", path, blob)
        )
    return blocks


def file_blocks(
    path: str, blob: str, data: bytes, last_touch: tuple[str, str] | None,
) -> list[Block]:
    """Build the ``chunk``, ``symbol`` and (last) ``file`` blocks of one file.

    Args:
        path: Repository-relative path.
        blob: The blob hash the content came from.
        data: The file content.
        last_touch: ``(sha, date)`` of the latest commit touching the file, if known.
    """
    language = language_of(path)
    size = len(data)
    meta = [f"path: {path}", f"language: {language or 'unknown'}", f"size: {size} bytes"]
    if last_touch:
        meta.append(f"last commit: {last_touch[0][:12]} ({last_touch[1]})")
    reason = (
        "binary" if is_binary(data) else "generated" if path.endswith(GENERATED_SUFFIXES)
        else "too large" if size > MAX_CONTENT_BYTES else ""
    )
    if reason:
        limit = f": {size} bytes, limit {MAX_CONTENT_BYTES}" if reason == "too large" else ""
        meta.append(f"content: not indexed ({reason}{limit})")
        return [
            Block("file", f"file:{path}", f"{path} ({reason} file)", "\n".join(meta), path, blob)
        ]
    lines = split_lines(data.decode("utf-8", errors="replace"))
    symbols = find_symbols(lines, language)
    meta.append(f"lines: {len(lines)}")
    imports = [_cut(line.strip()) for line in lines if _IMPORT_RE.match(line)][:50]
    if imports:
        meta.append("imports:\n  " + "\n  ".join(imports))
    if symbols:
        meta.append(
            "symbols: " + ", ".join(f"{kind} {name}" for _, kind, name in symbols[:200])
        )
    meta.append("head:\n" + "\n".join(_cut(line) for line in lines[:HEAD_LINES]))
    title = f"{path} ({language or 'file'}, {len(lines)} lines)"
    blocks = chunk_blocks(path, blob, lines, symbols)
    for number, kind, name in symbols:
        context = "\n".join(_cut(line) for line in lines[number - 1:number + SYMBOL_CONTEXT_LINES])
        blocks.append(Block(
            "symbol", f"symbol:{path}:{number}:{name}", f"{kind} {name} — {path}:{number}",
            f"{kind} {name}\n{path}:{number}\n{context}", path, blob,
        ))
    # The file block comes last: it is the marker that the file is completely
    # indexed, so an interrupted run re-indexes the file next time.
    blocks.append(Block("file", f"file:{path}", title, "\n".join(meta), path, blob))
    return blocks


def ls_files(repo: Path) -> dict[str, str]:
    """Map every tracked path to its blob hash (``git ls-files -s``)."""
    files: dict[str, str] = {}
    for entry in run_git(repo, "ls-files", "-s", "-z").split("\0"):
        if not entry:
            continue
        info, path = entry.split("\t", 1)
        mode, blob = info.split()[:2]
        if mode != "160000":  # skip submodule gitlinks
            files[path] = blob
    return files


class _DeadlinePipe(io.RawIOBase):
    """The output pipe of a streaming git command, read against the command's deadline.

    Every read first waits for bytes in slices of :data:`POLL_SECONDS`: a blocking
    read of a git that stalled (a partial clone fetching a blob, a helper keeping
    the pipe open) never returned, and held back a Stop injected into the reader.
    The clock is read before every read, not only when no bytes wait: a git that
    kept writing was read for as long as it liked.
    """

    def __init__(self, pipe: IO[bytes], deadline: float) -> None:
        self._pipe = pipe
        self._deadline = deadline

    def readable(self) -> bool:
        """Return True: the pipe is read-only."""
        return True

    def readinto(self, buffer: Any, /) -> int:
        """Read into *buffer* once bytes arrive or the pipe ends (0).

        Raises:
            TimeoutError: When the deadline passes first.
        """
        while True:
            remaining = self._deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            if _pipe_readable(self._pipe, min(remaining, POLL_SECONDS)):
                return self._pipe.readinto(buffer) or 0  # type: ignore[attr-defined]


@contextlib.contextmanager
def _git_stream(
    repo: Path, what: str, lines: list[str], timeout: float, *args: str, check: bool = True,
) -> Iterator[IO[bytes]]:
    """Run ``git <args>`` with *lines* on its stdin and yield its output stream.

    The command gets *timeout* seconds in all, the block's reading of its output
    included: a block that ends after the deadline fails as one that reads after it
    does, also when git has exited by then.  It runs in a process group of its
    own, which is killed when the block ends before git was seen to exit (the
    deadline, an error, a Stop), and it is reaped on every exit.  The group is
    killed before git is asked for its exit status: a git that had died was reaped
    by the asking, and what it had started lived on with the pipe.

    Args:
        repo: The repository git runs in.
        what: The git command, for error messages.
        lines: The lines git reads from its stdin.
        timeout: Seconds until the deadline.
        *args: The git arguments.
        check: Whether a non-zero exit status is an error.

    Raises:
        KnowledgeError: When git cannot be started, is not done by the deadline, or
            exits non-zero while *check* is true (raised as the block ends).
    """
    deadline = time.monotonic() + timeout
    # Made before the spawn, which runs inside the ``try``: a Stop raised as the
    # spawning call returns finds the child in hand (see ``start_process_group``).
    proc: subprocess.Popen[bytes] = object.__new__(subprocess.Popen)
    # Files, not pipes: nothing can block on git's input, and its messages cannot
    # fill a pipe nobody reads.
    with tempfile.TemporaryFile() as stdin, tempfile.TemporaryFile() as stderr:
        stdin.write("".join(f"{line}\n" for line in lines).encode())
        stdin.seek(0)
        try:
            try:
                argv, env = _started_in(repo, args)
                start_process_group(
                    proc, argv, env=env, stdin=stdin,
                    stdout=subprocess.PIPE, stderr=stderr, bufsize=0,
                )
            except OSError as exc:
                raise KnowledgeError(f"git {what} failed in {repo}: {exc}") from exc
            assert proc.stdout is not None
            yield io.BufferedReader(_DeadlinePipe(proc.stdout, deadline), 1 << 20)
            while True:  # in slices: a Stop is raised between two of them
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                with contextlib.suppress(subprocess.TimeoutExpired):
                    status = proc.wait(min(POLL_SECONDS, remaining))
                    break
        except TimeoutError as exc:  # the deadline passed before the output or the exit
            raise KnowledgeError(f"git {what} was not done within {timeout} seconds") from exc
        finally:
            if getattr(proc, "pid", None) is not None:  # git was started
                if proc.returncode is None:  # not reaped: the group is still git's
                    kill_process_tree(proc)
                assert proc.stdout is not None  # opened as a pipe before git was started
                proc.stdout.close()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=60)
        if check and status != 0:
            stderr.seek(0)
            message = stderr.read().decode(errors="replace").strip()
            raise KnowledgeError(f"git {what} failed in {repo} (exit {status}): {message}")


def read_blobs(
    repo: Path, blobs: Iterable[str], timeout: float = GIT_TIMEOUT,
) -> Iterator[tuple[str, bytes]]:
    """Yield ``(blob, content)`` for every requested blob via one ``git cat-file --batch``.

    Args:
        repo: The repository.
        blobs: The blob hashes.
        timeout: Seconds git may run in all.

    Raises:
        KnowledgeError: When an answer is not the requested blob in full (a stream
            cut short was stored as the whole file; an object git has not, or one
            that is no blob, was left out of an index that then called itself
            complete), or git fails or runs past *timeout*.
    """
    wanted = list(blobs)
    if not wanted:
        return
    with _git_stream(repo, "cat-file", wanted, timeout, "cat-file", "--batch") as stdout:
        for blob in wanted:
            header = stdout.readline().split()
            asked = [blob.encode(), b"blob"]
            if len(header) != 3 or header[:2] != asked or not header[2].isdigit():
                answer = b" ".join(header).decode(errors="replace")
                raise KnowledgeError(f"git cat-file has no blob {blob} in {repo}: {answer!r}")
            size = int(header[2])
            data = stdout.read(size)
            if len(data) != size or stdout.read(1) != b"\n":
                raise KnowledgeError(f"git cat-file ended inside blob {blob}")
            yield blob, data


def indexed_file_blocks(
    repo: Path, paths: list[str], files: dict[str, str],
    last_touch: dict[str, tuple[str, str]],
) -> Iterator[Block]:
    """Yield the blocks of every path in *paths*, reading blobs in one batch."""
    by_blob: dict[str, list[str]] = {}
    for path in paths:
        by_blob.setdefault(files[path], []).append(path)
    for blob, data in read_blobs(repo, list(by_blob)):
        for path in by_blob[blob]:
            yield from file_blocks(path, blob, data, last_touch.get(path))


# ----- commits ----------------------------------------------------------------

# One NUL-framed header per commit (NUL cannot occur in a commit object, so
# the framing survives any message text), then a newline and the numstat and
# patch git prints for the commit, then the next commit's NUL.  The message
# (``%B``) is the last field, so a separator byte inside it stays in it.  A
# patch may itself contain NUL (git only looks at a file's first 8 KB to call
# it binary), so a segment counts as a header only when it starts like one
# (a SHA-1 or SHA-256 hash followed by the field separator).
_LOG_FORMAT = "%x00%H%x1f%P%x1f%an%x1f%ae%x1f%aI%x1f%cI%x1f%ct%x1f%D%x1f%B%x00"
_HEADER_FIELDS = 9
_HEADER_RE = re.compile(rb"^[0-9a-f]{40}(?:[0-9a-f]{24})?\x1f")


def unquote_path(path: str) -> str:
    """Decode a C-quoted git path (``"caf\\303\\251.txt"``); plain paths pass through."""
    if len(path) < 2 or path[0] != '"' or path[-1] != '"':
        return path

    def replace(match: re.Match[bytes]) -> bytes:
        code = match.group(1)
        return _ESCAPES.get(code) or bytes([int(code, 8)])

    return _ESCAPE_RE.sub(replace, path[1:-1].encode("utf-8", "surrogateescape")).decode(
        "utf-8", errors="backslashreplace"
    )


def _parse_header(header: str) -> Commit:
    fields = header.split("\x1f", _HEADER_FIELDS - 1)
    if len(fields) != _HEADER_FIELDS:
        raise KnowledgeError(f"unexpected git log record: {header[:200]!r}")
    sha, parents, author, email, authored, committed, timestamp, refs, message = fields
    return Commit(
        sha.strip(), parents.strip(), author, email, authored, committed, int(timestamp),
        refs, message.strip("\n"),
    )


def _parse_diff(commit: Commit, diff: str) -> None:
    """Fill *commit*'s numstat and per-file patches from git's diff output."""
    numstat_lines, _, patch = diff.partition("\ndiff --git ")
    for line in numstat_lines.split("\n"):
        match = _NUMSTAT_RE.match(line)
        if match:
            commit.numstat.append((match.group(1), match.group(2), unquote_path(match.group(3))))
    if patch:
        for file_patch in ("diff --git " + patch).split("\ndiff --git "):
            if not file_patch.startswith("diff --git "):
                file_patch = "diff --git " + file_patch
            commit.patches[_patch_path(file_patch)] = file_patch


def _patch_path(file_patch: str) -> str:
    """The repository path a per-file patch is about.

    Git writes ``+++ b/<path>`` (``--- a/<path>`` for a deletion), adds a
    tab after a path containing spaces, and C-quotes the whole ``b/<path>``
    when the name needs escaping.
    """
    for line in file_patch.split("\n")[:8]:
        for marker in ("+++ ", "--- "):
            if line.startswith(marker) and not line.startswith(marker + "/dev/null"):
                name = unquote_path(line[len(marker):].removesuffix("\t"))
                return name[2:]  # drop the a/ or b/ prefix
    # No ---/+++ lines (a mode-only change): read the ``diff --git a/x b/x`` line,
    # whose two names are C-quoted as a whole when they need escaping.
    first = file_patch.split("\n", 1)[0][len("diff --git "):]
    quoted = _QUOTED_PAIR_RE.match(first)
    if quoted:
        return unquote_path(quoted.group(2))[2:]
    return first.split(" b/", 1)[-1]


def _decode_diff(parts: list[bytes]) -> str:
    """Join the NUL-split pieces of one commit's diff, spelling the NUL bytes out."""
    return b"\\0".join(parts).decode("utf-8", errors="backslashreplace")


def _segments(stream: IO[bytes]) -> Iterator[bytes]:
    """Yield the NUL-separated segments of *stream*.

    Chunks are collected in a list and joined once per segment, so a
    segment spanning many chunks costs linear time.  A segment longer than
    :data:`MAX_RECORD_BYTES` (a commit whose diff is gigantic) keeps only
    its first bytes: the numstat survives, the tail of the patch is dropped.
    """
    parts: list[bytes] = []
    size = 0
    while True:
        data = stream.read(1 << 20)
        if not data:
            break
        if b"\0" not in data:
            if size < MAX_RECORD_BYTES:
                parts.append(data)
                size += len(data)
            continue
        first, *complete, rest = data.split(b"\0")
        parts.append(first)
        yield b"".join(parts)
        yield from complete
        parts = [rest]
        size = len(rest)
    if parts:
        yield b"".join(parts)


def iter_commits(repo: Path, shas: list[str], timeout: float = GIT_TIMEOUT) -> Iterator[Commit]:
    """Stream the given commits, in the given order, with numstat and first-parent patches.

    A commit is yielded once git has written the next one, the last one once git has
    exited with status 0: a record cut short by a failing git is never yielded (it
    was stored as a completely indexed commit, which no later run looked at again).

    Args:
        repo: The repository.
        shas: The commit hashes.
        timeout: Seconds git may run in all.

    Raises:
        KnowledgeError: When git fails or runs past *timeout*.
    """
    if not shas:
        return
    commit: Commit | None = None
    diff_parts: list[bytes] = []
    diff_size = 0
    with _git_stream(
        repo, "log", shas, timeout, "-c", "core.quotePath=false", "-c", "log.showRoot=true",
        "log", "--stdin", "--no-walk=unsorted", "--no-color", "--no-renames", "--numstat",
        "-p", "-U1", "--no-ext-diff", "--no-textconv", "--src-prefix=a/", "--dst-prefix=b/",
        "--diff-merges=first-parent", f"--format={_LOG_FORMAT}",
    ) as stdout:
        for segment in _segments(stdout):
            if _HEADER_RE.match(segment):
                if commit is not None:
                    _parse_diff(commit, _decode_diff(diff_parts))
                    yield commit
                commit = _parse_header(segment.decode("utf-8", errors="backslashreplace"))
                diff_parts, diff_size = [], 0
            elif commit is not None:
                if diff_size + len(segment) > MAX_RECORD_BYTES or len(segment) >= MAX_RECORD_BYTES:
                    commit.truncated = True  # _segments cut it, or this piece overflows the cap
                if diff_size < MAX_RECORD_BYTES:
                    diff_parts.append(segment)  # the diff, or its continuation after a NUL byte
                    diff_size += len(segment)
    if commit is not None:
        _parse_diff(commit, _decode_diff(diff_parts))
        yield commit


def commit_blocks(commit: Commit) -> list[Block]:
    """Build the ``commit`` block and the ``change`` blocks of every touched file.

    A patch longer than :data:`MAX_PATCH_CHARS` continues in
    ``change:<sha>#2:<path>``, ``#3``, ... so the whole patch is searchable.
    """
    short = commit.sha[:12]
    changed = [f"  {added:>5} {deleted:>5} {path}" for added, deleted, path in commit.numstat]
    lines = [
        f"commit {commit.sha}",
        f"author: {commit.author} <{commit.email}>",
        f"date: {commit.authored}",
        f"parents: {commit.parents or '(root commit)'}",
    ]
    if commit.refs:
        lines.append(f"refs: {commit.refs}")
    lines.append(f"message:\n{commit.message}")
    if commit.truncated:
        lines.append(f"patch: truncated at {MAX_RECORD_BYTES} bytes; later files have no patch")
    if changed:
        lines.append(
            f"files changed ({len(changed)}):\n  added deleted path\n" + "\n".join(changed)
        )
    blocks = []
    for added, deleted, path in commit.numstat:
        patch = commit.patches.get(path, "")
        pieces = [
            patch[i:i + MAX_PATCH_CHARS] for i in range(0, len(patch), MAX_PATCH_CHARS)
        ] or [""]
        header = (
            f"commit {commit.sha} ({commit.authored}) by {commit.author}\n"
            f"subject: {commit.subject}\nfile: {path} (+{added} -{deleted})"
        )
        for number, piece in enumerate(pieces, start=1):
            marker = f"#{number}" if number > 1 else ""  # a hash cannot contain '#'
            part = f" part {number}/{len(pieces)}" if len(pieces) > 1 else ""
            blocks.append(Block(
                "change", f"change:{commit.sha}{marker}:{path}",
                f"{short} {path} (+{added} -{deleted}){part}", f"{header}{part}\n{piece}",
                path, commit.sha,
            ))
    # The commit block comes last: it marks the commit as completely indexed.
    blocks.append(Block(
        "commit", f"commit:{commit.sha}", f"{short} {commit.subject}"[:200],
        "\n".join(lines), "", commit.sha,
    ))
    return blocks


def history_blocks(
    commits: Iterable[Commit], on_head: set[str], last_touch: dict[str, tuple[str, str]],
    subjects: list[str],
) -> Iterator[Block]:
    """Yield the blocks of every commit, recording each file's newest touching commit.

    Args:
        commits: The commit stream, newest first (children before parents).
        on_head: The commits in HEAD's history; only they describe the
            checked-out content, so only they attribute files.
        last_touch: Filled with ``path -> (sha, date)`` of the first commit
            seen touching each path (the newest, given the order).
        subjects: Filled with ``"<sha7> <subject>"`` for every commit.
    """
    for commit in commits:
        subjects.append(f"{commit.sha[:7]} {commit.subject}")
        if commit.sha in on_head:
            for _, _, path in commit.numstat:
                last_touch.setdefault(path, (commit.sha, commit.authored))
        yield from commit_blocks(commit)


def _with_refs(text: str, refs: str) -> str:
    """The text of a ``commit`` block with *refs* as its ``refs:`` line (none when empty),
    the fifth line where :func:`commit_blocks` puts it."""
    lines = text.split("\n")
    if lines[4:5] and lines[4].startswith("refs: "):
        del lines[4]
    return "\n".join(lines[:4] + ([f"refs: {refs}"] if refs else []) + lines[4:])


def _decorations(tips: str) -> dict[str, str]:
    """``{commit: the refs naming it}`` of *tips*, git's listing of the tip of every ref
    (:data:`_TIPS_FORMAT`)."""
    lines = (line.partition("\x1f") for line in tips.split("\n") if line)
    return {sha: names for sha, _, names in lines}


def refresh_decorations(store: KnowledgeStore, refs: dict[str, str], stamp: str) -> None:
    """Rewrite the ``commit`` blocks whose ``refs:`` line is not what *refs* says.

    A commit is indexed once, with the refs that named it then: every former HEAD
    kept its ``HEAD -> main``, and a moved branch or tag stayed on its old commit too.

    Args:
        store: The block store.
        refs: The tip of every ref to the refs naming it (:func:`_decorations`).
        stamp: ISO timestamp recorded on every rewritten block.
    """
    blocks = {block.key: block for block in store.iter_blocks("commit", containing="\nrefs: ")}
    for sha, names in refs.items():
        block = store.get(f"commit:{sha}") if names else None
        if block is not None:
            blocks[block.key] = block
    stale = [
        Block("commit", block.key, block.title, text, "", block.sha)
        for block in blocks.values()
        if (text := _with_refs(block.text, refs.get(block.sha, ""))) != block.text
    ]
    store.upsert(stale, stamp)


# ----- refs, authors, directories, repo ---------------------------------------


_TIPS_FORMAT = "--format=%H%x1f%D"
"""``git log --all --no-walk`` with it: the tip of every ref and the refs naming it."""

# Six NUL-separated fields per ref (NUL cannot occur in a message, unlike
# every other separator byte); git ends each record with a newline.
_REFS_FORMAT = (
    "--format=%(refname)%00%(objectname)%00%(*objectname)%00%(creatordate:iso-strict)"
    "%00%(contents:subject)%00%(contents:body)%00"
)
"""``git for-each-ref`` with it: what :func:`ref_blocks` reads."""

_AUTHORS_FORMAT = "--format=%ae%x1f%an%x1f%aI"
"""``git log`` with it: what :func:`author_blocks` reads."""


def ref_blocks(refs: str) -> list[Block]:
    """Build one ``tag`` block per tag and one ``branch`` block per local or remote branch
    of *refs*, git's listing of them (:data:`_REFS_FORMAT`)."""
    blocks = []
    fields = refs.split("\0")
    for start in range(0, len(fields) - 1, 6):
        refname, obj, target, date, subject, body = fields[start:start + 6]
        refname = refname.lstrip("\n")  # the previous record's terminator
        commit = target or obj
        if refname.startswith("refs/tags/"):
            name = refname[len("refs/tags/"):]
            text = f"tag {name}\ncommit: {commit}\ndate: {date}\nmessage: {subject}\n{body}".strip()
            blocks.append(
                Block("tag", f"tag:{name}", f"tag {name} → {commit[:12]}", text, "", commit)
            )
        else:
            name = refname.split("/", 2)[-1]
            text = f"branch {name}\ntip: {commit}\ndate: {date}\nsubject: {subject}"
            blocks.append(Block(
                "branch", f"branch:{name}", f"branch {name} → {commit[:12]}", text, "", commit,
            ))
    return blocks


def author_blocks(log: str) -> tuple[list[Block], int, str, str]:
    """Build one ``author`` block per contributor email over every ref's history.

    Args:
        log: git's log of every ref's history (:data:`_AUTHORS_FORMAT`), newest first.

    Returns:
        ``(blocks, commit_count, first_date, last_date)``.
    """
    stats: dict[str, _Author] = {}
    total = 0
    first = last = ""
    for line in log.splitlines():
        email, name, date = line.split("\x1f")
        total += 1
        last = last or date
        first = date
        author = stats.setdefault(email, _Author(email, last=date))
        author.names.add(name)
        author.count += 1
        author.first = date
    blocks = []
    for author in stats.values():
        names = ", ".join(sorted(author.names))
        text = (
            f"contributor {names} <{author.email}>\ncommits: {author.count}\n"
            f"first commit: {author.first}\nlast commit: {author.last}"
        )
        blocks.append(Block(
            "author", f"author:{author.email}", f"{names} ({author.count} commits)", text,
        ))
    blocks.sort(key=lambda block: block.title)
    return blocks, total, first, last


def dir_blocks(files: dict[str, str], readmes: dict[str, str]) -> list[Block]:
    """Build one ``dir`` block per directory of the tree (the root is ``.``).

    Args:
        files: Tracked paths.
        readmes: Directory to the head of its README.
    """
    children: dict[str, set[str]] = {"": set()}
    counts: Counter[str] = Counter()
    for path in files:
        parts = path.split("/")
        for depth in range(len(parts)):
            parent = "/".join(parts[:depth])
            entry = parts[depth] + ("/" if depth < len(parts) - 1 else "")
            children.setdefault(parent, set()).add(entry)
            counts[parent] += 1
    blocks = []
    for directory, entries in children.items():
        shown = sorted(entries)
        listing = "\n".join(shown[:MAX_DIR_ENTRIES])
        if len(shown) > MAX_DIR_ENTRIES:
            listing += f"\n… {len(shown) - MAX_DIR_ENTRIES} more entries"
        label = directory or "."
        text = f"directory {label}\nfiles (recursive): {counts[directory]}\nentries:\n{listing}"
        if directory in readmes:
            text += f"\nREADME:\n{readmes[directory]}"
        blocks.append(Block(
            "dir", f"dir:{label}", f"directory {label}/ ({counts[directory]} files)", text,
            directory,
        ))
    return blocks


def readme_heads(repo: Path, files: dict[str, str]) -> dict[str, str]:
    """Map each directory holding a README to the first :data:`HEAD_LINES` lines of it."""
    candidates = {
        path.rsplit("/", 1)[0] if "/" in path else "": blob
        for path, blob in sorted(files.items())
        if path.rsplit("/", 1)[-1].lower().startswith("readme")
    }
    heads = {}  # by blob: READMEs with the same content share one
    for blob, data in read_blobs(repo, list(dict.fromkeys(candidates.values()))):
        if not is_binary(data):
            text = data.decode("utf-8", errors="replace")
            heads[blob] = "\n".join(_cut(line) for line in text.splitlines()[:HEAD_LINES])
    return {directory: heads[blob] for directory, blob in candidates.items() if blob in heads}


def repo_block(
    repo: Path, head: str, branch: str, files: dict[str, str], languages: dict[str, int],
    top_dirs: list[tuple[str, int]], commits: int, on_head: int, first: str, last: str,
    tags: list[str], authors: int,
) -> Block:
    """Build the single ``repo`` block summarizing the repository.

    *on_head* is the number of commits in HEAD's history as the run read it: counted
    again here, after a ``git fetch --unshallow`` meanwhile, it was more than *commits*,
    the commits on all refs.
    """
    remote = run_git(repo, "remote", "get-url", "origin", check=False).strip()
    lines = [
        f"repository {repo.name}",
        f"path: {repo}",
        f"remote: {remote or '(none)'}",
        f"branch: {branch}",
        f"HEAD: {head}",
        f"tracked files: {len(files)}",
        f"commits: {commits} on all refs, {on_head} on HEAD ({first} … {last})",
        f"contributors: {authors}",
        f"tags: {len(tags)}" + (f" (latest: {', '.join(tags[-10:])})" if tags else ""),
        "languages: " + ", ".join(f"{name} {count}" for name, count in languages.items()),
        "top-level directories: "
        + ", ".join(f"{name} ({count} files)" for name, count in top_dirs),
    ]
    return Block("repo", "repo", f"repository {repo.name}", "\n".join(lines), "", head)


# ----- the run ----------------------------------------------------------------


def shallow_boundary(repo: Path) -> set[str]:
    """The commits at the edge of a shallow clone (empty for a complete history).

    A boundary commit is shown without parents and with a diff against
    nothing; once ``git fetch --unshallow`` (or a deeper fetch) reveals its
    parents it must be indexed again.
    """
    # git prints the path relative to the work tree or absolute; joining handles both.
    shallow = repo / run_git(repo, "rev-parse", "--git-path", "shallow").strip()
    if not shallow.is_file():
        return set()
    return set(shallow.read_text(encoding="utf-8", errors="replace").split())


def pending_touches(store: KnowledgeStore) -> list[str]:
    """The paths whose ``git log -1`` lookup the previous runs had no budget left for."""
    try:
        pending = json.loads(store.get_meta("pending_touch") or "[]")
    except ValueError:
        return []
    return [path for path in pending if isinstance(path, str)]


def last_touch_of(repo: Path, path: str, head: str = "HEAD") -> tuple[str, str] | None:
    """``(sha, date)`` of the newest commit in the history of *head* touching *path*, if any.

    HEAD's history, not every ref: the checked-out content is HEAD's, and
    another branch may have touched the file more recently.  A run passes the
    HEAD commit it indexes, which a checkout meanwhile does not change.
    """
    out = run_git(
        repo, "--literal-pathspecs", "log", head, "-1", "--format=%H%x1f%aI", "--", path,
    ).strip()
    if not out:
        return None
    sha, date = out.split("\x1f")
    return sha, date


def _resumed(all_shas: list[str], new: set[str], fresh: set[str]) -> list[str]:
    """The stored commits among *fresh* that come before one of *new* in *all_shas*.

    A run stores the commits it reads newest first, so what a run that died left of
    its stream is newer than the commits the next run reads: that run's stream names
    an older commit as the last one of a file both have touched.

    Args:
        all_shas: Every commit, children first.
        new: The commits this run reads.
        fresh: The commits of HEAD's history that the last finished run did not know.
    """
    resumed: list[str] = []
    stored: list[str] = []  # the stored commits no new one has followed yet
    for sha in all_shas:
        if sha not in fresh:
            continue
        if sha in new:
            resumed += stored
            stored = []
        else:
            stored.append(sha)
    return resumed


MAX_LAST_TOUCH_LOOKUPS = 200
"""Per-path ``git log -1`` calls a run makes to settle files' "last commit" (see
:func:`index_locked`); the paths beyond it wait for the next runs in the ``pending_touch`` meta."""


def index_lock_path(store: KnowledgeStore) -> Path:
    """The lock file an :func:`index_locked` run holds on *store*."""
    return store.path.with_name(store.path.name + ".index.lock")


@contextlib.contextmanager
def index_lock(store: KnowledgeStore, timeout: float = GIT_TIMEOUT) -> Iterator[None]:
    """Hold the index lock of *store* for the block.

    A run holds it from its first read of the store until what it tells of the
    index is written (the tool's lookup page included), and a lookup while it
    reads: between two batches of a run a re-indexed file has no blocks, and the
    counts are not those of the HEAD the store names.

    Args:
        store: The block store.
        timeout: Seconds to wait for the lock.

    Raises:
        KnowledgeError: When another run holds the lock for *timeout* seconds.
    """
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(exclusive_file_lock(index_lock_path(store), timeout=timeout))
        except TimeoutError as exc:
            raise KnowledgeError(f"another run is still indexing into {store.path}: {exc}") from exc
        yield


@dataclass
class _State:
    """What git says of a repository that a checkout, a commit or a fetch changes."""

    head: str
    """The HEAD commit."""
    branch: str
    """The branch HEAD is on (``HEAD`` when detached)."""
    tips: str
    """The tip of every ref and the refs naming it (:data:`_TIPS_FORMAT`)."""
    refs: str
    """The tags and branches (:data:`_REFS_FORMAT`)."""
    shallow: set[str]
    """The boundary commits of a shallow clone."""
    files: dict[str, str]
    """The staged files, path to blob."""


def _state(repo: Path) -> _State:
    """Read the :class:`_State` of *repo*.

    Raises:
        KnowledgeError: When the repository has no commits yet.
    """
    head = run_git(repo, "rev-parse", "--verify", "HEAD", check=False).strip()
    if not head:
        raise KnowledgeError(f"{repo} has no commits yet")
    return _State(
        head=head,
        branch=run_git(repo, "rev-parse", "--abbrev-ref", "HEAD", check=False).strip(),
        tips=run_git(repo, "log", "--all", "--no-walk", _TIPS_FORMAT),
        refs=run_git(
            repo, "for-each-ref", "refs/tags", "refs/heads", "refs/remotes", _REFS_FORMAT,
        ),
        shallow=shallow_boundary(repo),
        files=ls_files(repo),
    )


def _snapshot(repo: Path) -> tuple[_State, list[str], set[str], str]:
    """Return ``(state, every commit, HEAD's history, the authors' log)`` of one moment.

    Everything a run reads of the repository that can change is read here, between
    two readings of the state that agree, and the histories are those of the tips
    in the state, not of the refs as they are when asked.  A run read HEAD, the
    files, the branch, the refs and the authors one after the other, each as it
    was then: a checkout in between (the user's, or the reset of a URL checkout)
    paired the old HEAD with the files or the branch of the new one, and a branch
    fetched meanwhile was listed without its commits.

    The checkout of a URL is read under its lock: the reset of a sync in another
    process writes the staged files before it moves HEAD, and two readings in between
    agreed on the new files under the old HEAD.
    """
    managed = repo.parent == checkouts_dir().resolve()
    with _checkout_lock(repo) if managed else contextlib.nullcontext():
        for _ in range(SNAPSHOT_ATTEMPTS):
            state = _state(repo)
            tips = "".join(f"{sha}\n" for sha in _decorations(state.tips))
            all_shas = run_git(repo, "rev-list", "--topo-order", "--stdin", stdin=tips).split()
            on_head = set(run_git(repo, "rev-list", state.head).split())
            authors = run_git(repo, "log", "--stdin", _AUTHORS_FORMAT, stdin=tips)
            if _state(repo) == state:
                return state, all_shas, on_head, authors  # ``all_shas``: children first
    raise KnowledgeError(
        f"{repo} keeps moving (its HEAD, refs or staged files); index it again when the "
        "checkout is at rest"
    )


def index_locked(repo: Path, store: KnowledgeStore) -> IndexReport:
    """Index *repo* into *store*: everything on the first run, the differences after.

    Files whose blob changed are re-indexed and removed files lose their
    blocks; commits are the set difference between ``git rev-list --all``
    and the stored commits, so new branches, an unshallowed history and a
    rewritten history (its dropped commits are deleted) are all covered.
    A store that held an unrelated repository (no commit in common; two
    checkouts with the same directory name share one memory slug) is
    emptied first.  Blocks are written children-first (chunks before the
    ``file`` block, changes before the ``commit`` block), so an interrupted
    run leaves no object that looks complete but is not.

    One run at a time per store, across processes (the tool, the daily job and
    every worktree of a repository share one store): the caller holds
    :func:`index_lock` on *store*, from before the call until what it tells of the
    index is written.  Two runs interleaved their deletes and writes into a store
    that held blocks of both checkouts, which no later run repaired.

    Args:
        repo: Root of a local checkout (:func:`resolve_repo`).
        store: The repository's block store.

    Raises:
        KnowledgeError: When the repository has no commits, git fails, the repository
            keeps moving, or a sync holds the checkout of a URL for
            :data:`GIT_TIMEOUT` seconds.
    """
    started = time.monotonic()
    stamp = now_iso()
    state, all_shas, on_head, authors_log = _snapshot(repo)
    head, files, shallow = state.head, state.files, state.shallow
    # Cleared by the run's last write.  A run that failed or died between a delete and
    # the blocks written in its place left the store without them under the HEAD of the
    # run before, and the lookups answered from it as from a whole index.
    store.set_meta(unfinished=stamp)
    store.delete_orphans()  # what a run that died left of files and commits now gone
    stored = {key[len("commit:"):] for key in store.keys("commit")}
    # One commit in common means the same repository (a shallow clone shares
    # its few commits with the complete history; a rewritten history keeps
    # some ancestor); no commit in common means another repository owned the
    # store, whose blocks are dropped except the agent's notes.
    same_repo = not stored.isdisjoint(all_shas)
    if stored and not same_repo:
        for kind in KINDS:
            if kind != "note":
                store.delete(kind=kind)
        stored = set()
    previous = store.get_meta("head")
    mode = "incremental" if same_repo else "full"
    known = store.file_shas()
    changed = {path for path, blob in files.items() if known.get(path) != blob}
    removed = sorted(path for path in known if path not in files)

    # A commit that stopped being a boundary got its parents, and one that became
    # one is a root from now on (no parents, a patch against nothing): both are
    # indexed again.
    reshaped = set(store.get_meta("shallow").split()) ^ shallow
    stale = sorted(stored.difference(all_shas) | (reshaped & stored))
    # The files those commits touched lose their blocks before the commits go: a run that
    # died after deleting the commits left no record of the files, whose blob is still
    # the stored one, and they kept a deleted commit as their last one for good.
    orphaned = sorted(path for path in store.paths_of_shas(stale) if path in files)
    changed.update(orphaned)
    store.delete_paths(orphaned)
    store.delete_shas(stale)

    last_touch: dict[str, tuple[str, str]] = {}
    subjects: list[str] = []
    new = [sha for sha in all_shas if sha not in stored or sha in reshaped]
    store.upsert(history_blocks(iter_commits(repo, new), on_head, last_touch, subjects), stamp)
    refresh_decorations(store, _decorations(state.tips), stamp)
    # Per-file ``git log -1`` lookups, at most MAX_LAST_TOUCH_LOOKUPS per run,
    # for the files whose "last commit" the new-commit stream cannot settle:
    # changed files it did not attribute (a checkout of another branch
    # changes files without any new commit); files it attributed to a commit
    # that is OLDER than the previous run's HEAD (history revealed by
    # ``fetch --unshallow`` or a re-indexed former boundary commit — the
    # newest commit touching the file may be one indexed long ago) or than
    # a commit that a run which died had stored (:func:`_resumed`); files a
    # new HEAD commit touched although their blob is what the store has
    # (edited and reverted between two runs, a mode-only change); files
    # touched by a commit that is in only one of the previous and the new
    # HEAD's histories (HEAD moved to another branch that holds the same
    # blob, last changed by another commit); and the files a previous run
    # had no budget left for.  The paths left over are kept in the
    # ``pending_touch`` meta and drained by the next runs.  The meta holds
    # every path of the queue until the run's last write: stored without
    # the paths looked up before their blocks were written again, it lost
    # them to a run that died in between.
    old_history = (
        set(run_git(repo, "rev-list", previous, check=False).split())
        if previous and mode == "incremental" else set()
    )
    doubtful = {path for path, (sha, _) in last_touch.items() if sha in old_history}
    doubtful |= store.paths_of_shas(_resumed(all_shas, set(new), on_head - old_history))
    moved = store.paths_of_shas(old_history ^ on_head) if old_history else set()
    queue = list(dict.fromkeys(
        [path for path in sorted(changed) if path not in last_touch or path in doubtful]
        + [path for path in sorted(last_touch) if path in files and path not in changed]
        + [path for path in sorted(moved) if path in files and path not in last_touch]
        + [path for path in pending_touches(store) if path in files],
    ))
    store.set_meta(pending_touch=json.dumps(queue))
    for path in queue[:MAX_LAST_TOUCH_LOOKUPS]:
        touch = last_touch_of(repo, path, head)
        if touch:
            last_touch[path] = touch
            changed.add(path)  # a no-op for a path already changed
    store.delete_paths(removed + sorted(changed))
    store.upsert(indexed_file_blocks(repo, sorted(changed), files, last_touch), stamp)

    for kind in ("tag", "branch", "author", "dir"):
        store.delete(kind=kind)
    refs = ref_blocks(state.refs)
    store.upsert(refs, stamp)
    authors, commit_count, first, last = author_blocks(authors_log)
    store.upsert(authors, stamp)
    store.upsert(dir_blocks(files, readme_heads(repo, files)), stamp)

    languages = Counter(language_of(path) or "other" for path in files)
    top_dirs = Counter(path.split("/", 1)[0] if "/" in path else "." for path in files)
    tags = [block.key[len("tag:"):] for block in refs if block.kind == "tag"]
    languages_sorted = dict(languages.most_common())
    dirs_sorted = top_dirs.most_common()
    store.upsert([repo_block(
        repo, head, state.branch, files, languages_sorted, dirs_sorted, commit_count,
        len(on_head), first, last, tags, len(authors),
    )], stamp)
    store.set_meta(
        head=head, indexed_at=stamp, repo=str(repo), previous_head=previous, mode=mode,
        shallow=" ".join(sorted(shallow)), unfinished="",
        pending_touch=json.dumps(queue[MAX_LAST_TOUCH_LOOKUPS:]),
    )
    slug, memory_dir = memory_location(repo)
    return IndexReport(
        repo=str(repo), slug=slug, memory_dir=str(memory_dir), store_path=str(store.path),
        mode=mode, head=head, previous_head=previous,
        seconds=round(time.monotonic() - started, 1), counts=store.counts(),
        files_total=len(files), files_indexed=len(changed), files_removed=len(removed),
        changed_paths=sorted(changed), commits_indexed=len(subjects),
        commits_removed=len(stale), new_commits=subjects, languages=languages_sorted,
        top_dirs=dirs_sorted, authors=[block.title for block in authors[:20]], tags=tags,
    )


def format_report(report: IndexReport, list_limit: int = 100) -> str:
    """Render an :class:`IndexReport` as the text the agent reads."""
    lines = [
        f"repository: {report.repo}",
        f"memory slug: {report.slug}",
        f"memory directory: {report.memory_dir}",
        f"block store: {report.store_path}",
        f"mode: {report.mode}" + (
            f" (previous HEAD {report.previous_head[:12]})" if report.previous_head else ""
        ),
        f"HEAD: {report.head}",
        f"seconds: {report.seconds}",
        "blocks: " + ", ".join(f"{kind} {count}" for kind, count in sorted(report.counts.items())),
        f"tracked files: {report.files_total}; indexed now: {report.files_indexed}; "
        f"removed: {report.files_removed}",
        f"commits indexed now: {report.commits_indexed}; dropped from history: "
        f"{report.commits_removed}",
        "languages: " + ", ".join(f"{k} {v}" for k, v in report.languages.items()),
        "top-level directories: " + ", ".join(f"{k} ({v})" for k, v in report.top_dirs),
        "top contributors: " + "; ".join(report.authors),
        "tags: " + (", ".join(report.tags[-list_limit:]) or "(none)"),
    ]
    if report.changed_paths:
        shown = report.changed_paths[:list_limit]
        more = len(report.changed_paths) - len(shown)
        lines.append(
            "changed files:\n  " + "\n  ".join(shown) + (f"\n  … {more} more" if more else "")
        )
    if report.new_commits:
        shown = report.new_commits[:list_limit]
        more = len(report.new_commits) - len(shown)
        lines.append(
            "new commits (newest first):\n  " + "\n  ".join(shown)
            + (f"\n  … {more} more" if more else "")
        )
    return "\n".join(lines)

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Deterministic indexing of a git repository (or a plain folder) into its knowledge store.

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

The same run stores what the blocks were built from (:func:`file_entry`):
one row per file with its mode, size, language and class, its exact
bytes, its definitions (Python through the syntax tree, other languages
through the definition patterns) and imports, the text and the tables
extracted from documents and data files.  Every lookup is answered from
the store, so a source that is gone can still be read, searched and
exported (:func:`open_store`).

A source is a git repository or a plain folder (:func:`resolve_source`);
:func:`index_source` indexes either one.

The source named in a prompt is resolved by :func:`resolve_source`: a
local absolute path (any directory inside a work tree, or a plain folder)
is indexed in place; a URL is cloned under
``$KISS_HOME/knowledge/checkouts/<name>`` and reset to the remote's
default branch on every run (:func:`sync_checkout`).  Both tiers of a
repository's memory — the curated pages and the block store — live in
the repository's domain memory directory (:func:`memory_location`), the
same directory every Sorcar run inside that repository attaches through
its ``memory_*`` tools.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import os
import re
import sqlite3
import stat
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

from kiss.agents.seas.git_extract_knowledge.git_knowledge_extract import (
    Table,
    extract,
    ignored_warnings,
)
from kiss.agents.seas.git_extract_knowledge.git_knowledge_store import (
    KINDS,
    SCHEMA_VERSION,
    Block,
    FileEntry,
    FileRow,
    KnowledgeError,
    KnowledgeStore,
    Symbol,
    stored_meta,
)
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

MAX_STORED_BYTES = 64 << 20
"""Files larger than this are described by their row only: their bytes are not stored."""

STORE_NAME = "knowledge.sqlite3"
"""The store's file name in the memory directory of its source."""

SYMLINK_MODE = "120000"
"""The git mode of a symbolic link, whose content is its target."""

DOC_LANGUAGES = frozenset({"Markdown", "reStructuredText", "Text", "LaTeX", "BibTeX"})
"""Languages of class ``doc``."""

CONFIG_LANGUAGES = frozenset(
    {"JSON", "YAML", "TOML", "XML", "INI", "Dockerfile", "Makefile", "CMake"}
)
"""Languages of class ``config``."""

DOC_SUFFIXES = frozenset({".pdf", ".docx", ".pptx", ".doc", ".odt", ".rtf"})
"""Suffixes of documents (class ``doc``), binary or not."""

DATA_SUFFIXES = frozenset({
    ".csv", ".tsv", ".jsonl", ".ndjson", ".xlsx", ".xlsm", ".xls", ".parquet", ".sqlite",
    ".sqlite3",
})
"""Suffixes of data files (class ``data``), beside every file a table was extracted from."""

DOC_NAMES = frozenset(
    {"readme", "license", "licence", "copying", "notice", "authors", "changelog", "contributing"}
)
"""Lower-case names of documents that have no extension."""

TEST_DIRS = frozenset({"test", "tests", "__tests__", "testing", "spec", "specs"})
"""Directories whose code files are of class ``test``."""

_TEST_NAME_RE = re.compile(r"test_.*|.*_test|.*\.(?:test|spec)|conftest|.*Tests?")
_QUOTED_MODULE_RE = re.compile(r"""["'<]([^"'<>]+)["'>]""")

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

NESTED_REPOSITORY = "nested git repository, index it separately"
"""What a ``dir`` block says of a directory of a plain folder that is a repository."""

GENERATED_SUFFIXES = (".min.js", ".min.css", ".map")
"""Derived artifacts whose content carries no fact of its own; metadata only."""

_NUMSTAT_RE = re.compile(r"^(\d+|-)\t(\d+|-)\t(.+)$")
_IMPORT_RE = re.compile(
    r"^\s*(?:import\b|from\s+\S+\s+import\b|require\(|#include\b|use\s+\w|using\s+\w|"
    r"package\s+\w|@import\b)"
)
_PYTHON_LINE_END_RE = re.compile(r"\r\n?|\n")  # where Python's tokenizer ends a line

PARSED_NAME = "<knowledge source>"
"""The file name a Python source is parsed under (:func:`python_symbols`).  What the
compiler warns about in the source (an invalid escape sequence) carries that name, which
tells such a warning from the application's own."""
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
    """What one index run did (:func:`index_source`).

    For a plain folder, ``head`` and ``previous_head`` are the ids of its last two
    snapshots and ``new_commits`` the snapshot of the run, if it found a change.
    """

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
    kind: str = "git"
    """``git`` or ``folder``."""
    files_read: int = 0
    """Files whose bytes the run read."""
    notes: list[str] = field(default_factory=list)
    """What the reader should know beside the counts: files that are not stored, nested
    repositories left out."""


@dataclass(frozen=True)
class Source:
    """A source of knowledge: a git repository or a plain folder.

    Attributes:
        root: The top level of the work tree, or the folder.
        kind: ``git`` or ``folder``.
        slug: The name of the source's memory.
        memory_dir: The memory directory, which holds the pages and the store.
    """

    root: Path
    kind: str
    slug: str
    memory_dir: Path


def now_iso() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _started_in(repo: Path, args: tuple[str, ...]) -> tuple[list[str], dict[str, str] | None]:
    """Return the argv and environment that start ``git <args>`` in *repo*.

    The environment is ``None``, this process's, unless the guard has an
    answer: on a machine with guests, a repository that another user can
    write names no program git runs here, and no command that reaches the
    network is run there (:func:`kiss.agents.sorcar.git_worktree._guarded`).

    Git is told to ignore replacement objects (``git replace``): with one, an
    object's id named the bytes of another object, and the store kept those under
    the id of the file.

    Raises:
        PermissionError: For such a command.
    """
    argv = ["git", "--no-replace-objects", "-C", str(repo), *args]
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


def _cloned_from(checkout: Path) -> str | None:
    """The URL that the checkout at *checkout* was cloned from, ``''`` when git says it
    has none, None when no checkout is there.

    The URL is the one as cloned: ``git remote get-url`` answers with
    ``url.<base>.insteadOf`` applied, which is not it, and the URL's own checkout passed
    for another's.  So it did when git could not read the checkout's configuration: asked
    without a default, git fails for a value that is not set as it does for a file it
    cannot read, and both were read as "none".

    Raises:
        KnowledgeError: When git fails: what the checkout was cloned from is not known.
        OSError: When the directory cannot be looked at (:func:`mode_of`).
    """
    if not mode_of(checkout / ".git"):
        return None
    return run_git(checkout, "config", "--default", "", "--get", "remote.origin.url").strip()


def _checkouts(url: str) -> tuple[Path, Path]:
    """The two directories under :func:`checkouts_dir` that *url* can be cloned into: the
    one of the repository's name and, for when that is the checkout of another URL, the
    name plus a hash of the URL."""
    name = _checkout_name(url)
    hashed = f"{name}-{hashlib.sha1(url.encode()).hexdigest()[:8]}"
    return checkouts_dir() / name, checkouts_dir() / hashed


def checkout_of(url: str) -> Path | None:
    """The root of the checkout that :func:`sync_checkout` keeps of *url*, None when it
    has made none.  Nothing is cloned or fetched, and no directory is listed: the two
    that *url* can be cloned into are looked at.

    Raises:
        KnowledgeError: When git cannot tell what a checkout there was cloned from, or
            *url* is text that names nothing (:func:`_spec`).
        OSError: When a directory cannot be looked at.
    """
    url = _spec(url)
    return next((real_path(each) for each in _checkouts(url) if _cloned_from(each) == url), None)


def _mirror(url: str, dest: Path, cloned: bool) -> Path:
    """Make *dest*, whose lock the caller holds, mirror the remote *url*: fetch into the
    checkout that is there (*cloned*) and hard-reset it to the remote's default branch,
    or clone *url* there.  Return the root of the checkout."""
    if cloned:
        run_git(dest, "fetch", "--quiet", "--prune", "origin")
        run_git(dest, "remote", "set-head", "origin", "--auto")
        run_git(dest, "reset", "--quiet", "--hard", "refs/remotes/origin/HEAD")
    else:
        _clone(url, dest)
    return dest.resolve()


def sync_checkout(url: str) -> Path:
    """Clone *url* under :func:`checkouts_dir` on first use; on later calls fetch into its
    checkout and hard-reset it to the remote's default branch, so that it mirrors the
    remote.  Return the root of the checkout.

    The checkout is the directory of the repository's name (also the memory slug,
    so the memory matches the one a user's own clone attaches) or, when that one
    is the checkout of another URL, the name plus a hash of the URL.  Both are
    looked at before one is changed, under the locks of both, across processes:
    the one whose origin is *url* is fetched into, and only when there is none is
    the first vacant one cloned into.  Two URLs of one name both saw no checkout
    yet and took the plain directory; and a plain name that another URL had vacated
    was cloned into while the checkout of *url* stood under the hashed name, which
    gave the URL a second checkout and a second store.

    The lock of the hashed name is taken first and held to the end: it is this
    URL's, and that of a repository whose own name is the hashed one, which no URL
    of another name takes.  The lock of the plain name, which every URL of that
    name takes, is held for the look, and longer only for the work in the plain
    directory: a clone into the hashed one does not keep another URL's checkout
    locked.

    Raises:
        KnowledgeError: When git fails (also where it is asked what a checkout was
            cloned from), both directories are checkouts of other repositories, or
            another process holds a lock for :data:`GIT_TIMEOUT` seconds.
        OSError: When a directory cannot be looked at.
    """
    plain, hashed = _checkouts(url)
    with _checkout_lock(hashed):
        with _checkout_lock(plain):
            at_plain, at_hashed = _cloned_from(plain), _cloned_from(hashed)
            if at_plain == url or (at_hashed != url and at_plain is None):
                return _mirror(url, plain, at_plain == url)
        if at_hashed == url or at_hashed is None:
            return _mirror(url, hashed, at_hashed == url)
    raise KnowledgeError(
        f"{plain.name} and {hashed.name} in {checkouts_dir()} are checkouts of other "
        f"repositories than {url}"
    )


def real_path(path: str | Path) -> Path:
    """*path* with its symbolic links resolved; an end of it that names nothing (it is
    missing, or below a file) is kept as it is written.

    Raises:
        OSError: When the links cannot be resolved: a directory on the way may not be
            searched, or the links form a loop.  ``Path.resolve`` keeps the rest of the
            path as written then: a link below a directory that may not be searched
            passed for a directory of the source above it, whose store was the answer
            and whose memory took a page written for another directory.
    """
    try:
        return Path(os.path.realpath(path, strict=os.path.ALLOW_MISSING))
    except NotADirectoryError:  # below a file: all before it was resolved, nothing is after
        return Path(os.path.realpath(path))


def _directory(spec: str) -> Path:
    """The existing local directory that the absolute path *spec* names, with its links
    resolved.

    Raises:
        KnowledgeError: When *spec* is relative or no directory.
        OSError: When its links cannot be resolved (:func:`real_path`).
    """
    path = Path(os.path.expanduser(spec))
    if not path.is_absolute():
        raise KnowledgeError(
            f"{spec!r} is a relative path; pass the repository's absolute path (run `pwd` "
            "with Bash to find the working directory) or its clone URL"
        )
    path = real_path(path)
    if not path.is_dir():
        raise KnowledgeError(f"{spec!r} is not a directory or a repository URL")
    return path


def _top_level(path: Path) -> Path | None:
    """The top level of the git work tree the directory *path* is in, or None."""
    top = run_git(path, "rev-parse", "--show-toplevel", check=False).strip()
    return Path(top).resolve() if top else None


def folder_slug(root: Path) -> str:
    """The memory name of the plain folder *root*: its slugified name, as a repository's."""
    from kiss.core.memoryfield.pages import slugify
    from kiss.core.memoryfield.tools import GENERAL

    slug = slugify(root.name)
    return f"{slug}-repo" if slug == GENERAL else slug


def _spec(spec: str) -> str:
    """*spec*, the text a caller gave to name a source or a memory, without the spaces
    around it.

    Raises:
        KnowledgeError: When it can name none: it has a NUL character, or one that UTF-8
            cannot encode (half of a surrogate pair, which is how the name of a file that
            is not UTF-8 is read).  The file system and git refuse the first with a
            ``ValueError``; SQLite refuses the second with a ``UnicodeEncodeError`` when
            an index run records the folder at such a path.
    """
    try:
        spec.encode()
    except UnicodeEncodeError as exc:
        raise KnowledgeError(
            f"{spec!r} is not valid UTF-8 text ({exc.reason}): it names nothing"
        ) from exc
    if "\0" in spec:
        raise KnowledgeError(f"{spec!r} has a NUL character: it names nothing")
    return spec.strip()


def resolve_source(spec: str) -> Source:
    """Resolve *spec* to the source it names: a git repository or a plain folder.

    A clone URL is the checkout :func:`sync_checkout` keeps of it.  A local absolute
    path inside a git work tree is that repository; any other existing directory
    is a plain folder, indexed as it is on disk.  The root of the file system is
    none: its memory would be the one of every directory.  A ``~user`` whose home
    directory is not known stays as it is, a relative path.

    Raises:
        KnowledgeError: When *spec* is relative (the tools run in the daemon, whose
            working directory is not the task's), is no directory, is the root of the
            file system, is a URL that cannot be cloned, or is text that names nothing
            (:func:`_spec`).
        OSError: When the links of a path cannot be resolved (:func:`real_path`).
    """
    from kiss.agents.sorcar.sorcar_agent import _memory_settings

    spec = _spec(spec)
    root = sync_checkout(spec) if is_url(spec) else _directory(spec)
    top = root if is_url(spec) else _top_level(root)
    if top is not None:
        slug, memory_dir = memory_location(top)
        return Source(top, "git", slug, memory_dir)
    if root == root.parent:
        raise KnowledgeError(f"{spec!r} is the root of the file system: name a folder below it")
    slug = folder_slug(root)
    return Source(root, "folder", slug, _memory_settings()[1] / slug)


class NoStoreError(KnowledgeError):
    """No store was indexed for what a lookup named.  :func:`find_store` raises it only
    when it knows that; a store that may be there and cannot be read is another error."""


def mode_of(path: Path) -> int:
    """The ``st_mode`` of what is at *path* (a link is followed), 0 when nothing is there.

    Raises:
        OSError: When that cannot be told, as for a file in a directory that may not be
            searched.  ``Path.exists``, ``is_file`` and ``is_dir`` answer ``False`` then,
            which is how a store that was there was called absent.
    """
    try:
        return path.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return 0


def _stores(memories: Path) -> tuple[dict[str, str], dict[str, str]]:
    """The stores below *memories*: for each memory whose store says so, the directory the
    store was indexed from (its ``repo`` meta; ``''`` for a new store, which has no meta:
    no index run has written to it), and for each memory whose store may be that of any
    directory, why: the store cannot be read, or it has meta and no ``repo`` (it was
    indexed, and the value was lost or the first run of an earlier version did not end;
    a run of this version records it with its first write).

    The directory is listed and each store looked at with ``stat``; ``Path.glob`` leaves
    out what it may not read.  A store that a newer version of this code wrote names its
    directory, so that opening it says what it is.

    Raises:
        OSError: When *memories* exists and cannot be listed.
    """
    sources: dict[str, str] = {}
    unmatched: dict[str, str] = {}
    try:
        names = sorted(os.listdir(memories))
    except FileNotFoundError:  # no memory was written yet
        names = []
    for name in names:
        database = memories / name / STORE_NAME
        try:
            if stat.S_ISREG(mode_of(database)):
                meta = stored_meta(database)
                if meta and not meta.get("repo"):
                    unmatched[name] = "does not say what it was indexed from"
                else:
                    sources[name] = meta.get("repo", "")
        except (OSError, sqlite3.Error) as exc:
            unmatched[name] = f"cannot be read ({exc})"
    return sources, unmatched


def _stored_at(path: Path, sources: dict[str, str]) -> str:
    """The memory of *sources* (:func:`_stores`) whose store was indexed from the directory
    *path* or from the nearest one above it, ``''`` when there is none: the one whose
    ``repo`` meta names that directory, whatever the memory is called (a linked work tree
    is kept in the memory of its repository)."""
    memory_of = {root: memory for memory, root in sources.items()}
    roots = (str(root) for root in (path, *path.parents))
    return next((memory_of[root] for root in roots if root in memory_of), "")


def _indexed_memory(spec: str, memories: Path) -> str:
    """The memory whose store was indexed for the absolute path or the clone URL *spec*,
    ``''`` when there is none.

    The stores are found through their ``repo`` meta (:func:`_stores`), so the answer is
    certain when every store says what it was indexed from, or one that does was indexed
    from exactly what *spec* names.  Otherwise a store that does not say may be the one,
    or one nearer than the one found: a directory inside a work tree then names the memory
    of its repository when that has a store (where an index run of it goes), and any
    other path is refused, as is a URL.  The path is the one its links resolve to
    (:func:`real_path`): where they cannot be resolved, the store of the directory it
    names may be there under another text, and the store of a directory above the text
    is not its store.

    The store of a URL is the one indexed from a checkout that was cloned from it, which
    the store's ``origin`` meta says or, when it has none (a store of the version before
    that meta, a first run that has not ended), the checkout itself; a store indexed from
    a checkout of which neither says may be the one.

    Raises:
        KnowledgeError: When the memory cannot be told; the message names each memory
            whose store does not say what it is the store of, why, and the nearest
            memory that was found.
        OSError: When the directory of memories cannot be listed, the links of the path
            cannot be resolved, or a checkout or the store of the repository cannot be
            looked at.
    """
    sources, unmatched = _stores(memories)
    if is_url(spec):
        memory_of = {root: memory for memory, root in sources.items()}
        # The plain name is the checkout of the first URL of that name, not of every one.
        for each in _checkouts(spec):
            checkout = real_path(each)
            memory = memory_of.get(str(checkout), "")
            if not memory:
                continue
            origin = stored_meta(memories / memory / STORE_NAME).get("origin")
            origin = origin or _cloned_from(checkout)
            if origin == spec:
                return memory
            if not origin:
                unmatched[memory] = "does not say which URL its checkout was cloned from"
        if not unmatched:
            return ""
        above = ""
    else:
        path = real_path(os.path.expanduser(spec))
        memory = _stored_at(path, sources)
        certain = not unmatched or sources.get(memory) == str(path)
        if memory and certain:
            return memory
        top = _top_level(path) if stat.S_ISDIR(mode_of(path)) else None
        slug = memory_location(top)[0] if top is not None else ""
        if certain or (slug and stat.S_ISREG(mode_of(memories / slug / STORE_NAME))):
            return slug
        above = f" ({memory} was indexed from a directory above it)" if memory else ""
    reasons = "; ".join(f"the store of {name} {why}" for name, why in unmatched.items())
    raise KnowledgeError(
        f"cannot tell which memory {spec!r} belongs to: {reasons}. Pass the name of the "
        f"memory instead{above}."
    )


def find_store(spec: str) -> Path:
    """The file of the store of the source *spec* names, which is not opened.

    *spec* is a path at or below the directory of the source, its clone URL, or the
    name of its memory.  The source itself is not needed: a path names the store
    that was indexed from it or from the nearest directory above it, whether it
    still exists or not, and a URL the store indexed from the checkout that was
    cloned from it, without cloning or fetching.  A directory inside a work tree
    names the store of its repository, whichever work tree that was indexed from.
    A name is the one store file of that memory, and no other store is read for it.

    Raises:
        NoStoreError: When no store was indexed for *spec*.
        KnowledgeError: When the store of a path or URL cannot be told
            (:func:`_indexed_memory`), or *spec* is text that names nothing (:func:`_spec`).
        OSError: When the store, the path or the directory of memories cannot be looked
            at.
        sqlite3.Error: When a store that could be read a moment ago cannot be any more.
    """
    from kiss.agents.sorcar.sorcar_agent import _memory_settings

    spec = _spec(spec)
    memories = _memory_settings()[1]
    if is_url(spec) or Path(os.path.expanduser(spec)).is_absolute():
        memory = _indexed_memory(spec, memories)
    else:  # the name of a memory, which is one directory name
        memory = spec if spec not in ("", "..") and Path(spec).name == spec else ""
    if not memory or not stat.S_ISREG(mode_of(memories / memory / STORE_NAME)):
        sources, unmatched = _stores(memories)
        known = ", ".join(sorted([*sources, *unmatched])) or "none yet"
        raise NoStoreError(
            f"no knowledge store for {spec!r}: pass the absolute path or the clone URL of an "
            f"indexed source, or the name of its memory ({known})"
        )
    return memories / memory / STORE_NAME


def open_store(spec: str) -> KnowledgeStore:
    """Open the store of the source *spec* names (:func:`find_store`), for lookups.

    Raises:
        NoStoreError: When no store was indexed for *spec*.
        KnowledgeError: When a newer version of this code wrote the store, or it cannot
            be found (:func:`find_store`).
        OSError: When the store, or what is looked at to find it, cannot be opened.
        sqlite3.Error: When the store's file cannot be opened as a database.
    """
    return KnowledgeStore(find_store(spec))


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
    return memory_location(repo)[1] / STORE_NAME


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


def regex_symbols(path: str, lines: list[str], language: str) -> list[Symbol]:
    """Return the definitions :func:`find_symbols` finds, each with the lines it spans.

    A definition ends on the line before the next one that is indented as much or
    less (a Markdown heading: before the next heading of its level or a higher
    one), without the blank lines at its end; the last ones end with the file.  A
    definition inside another is named ``outer.inner`` (a heading ``outer > inner``).
    """
    markdown = _FAMILIES.get(language) == "markdown"
    found: list[Symbol] = []
    enclosing: list[tuple[int, int]] = []  # (depth, index in found) of the open definitions
    for number, kind, name in find_symbols(lines, language):
        line = lines[number - 1]
        depth = len(line) - len(line.lstrip("#" if markdown else None))
        while enclosing and enclosing[-1][0] >= depth:
            _end_symbol(found, enclosing.pop()[1], number - 1, lines)
        outer = found[enclosing[-1][1]].qualname + (" > " if markdown else ".") if enclosing else ""
        enclosing.append((depth, len(found)))
        found.append(Symbol(path, name, outer + name, kind, number, number, _cut(line.strip())))
    for _, index in enclosing:
        _end_symbol(found, index, len(lines), lines)
    return found


def _end_symbol(found: list[Symbol], index: int, end: int, lines: list[str]) -> None:
    """End the definition ``found[index]`` on the last line up to *end* that is not blank."""
    symbol = found[index]
    while end > symbol.line and not lines[end - 1].strip():
        end -= 1
    found[index] = replace(symbol, end_line=end)


def python_symbols(path: str, text: str) -> tuple[list[Symbol], list[str]] | None:
    """Return the definitions and the imports of the Python source *text*, read from its
    syntax tree; None when the text is not valid Python.

    Every ``def`` and ``class``, however deep, is a definition from its first
    decorator to its last line, named by the definitions around it
    (``Ledger.deposit``), with its header on one line and the first line of its
    docstring.  A name assigned at the top level of the module or of a class is a
    ``variable``; a string that follows the assignment is its docstring and belongs
    to it.  The imports are dotted names (:func:`_imported`).

    The line numbers are those of the lookups (:func:`split_lines`).  Python ends a line
    at a carriage return alone as well: in a text that holds one, a line of the syntax
    tree is named by the line of the lookups that holds it, and several definitions
    may be at one line.

    The compiler's warnings about the source are not ours to report.  They are ignored
    through a filter on :data:`PARSED_NAME` alone (:func:`ignored_warnings`), which
    takes no warning from the threads that index other sources.
    """
    symbols: list[Symbol] = []
    imports: dict[str, None] = {}  # in order, each once
    lone = re.search(r"\r(?!\n)", text) is not None
    try:
        with ignored_warnings(re.escape(PARSED_NAME) + "$"):
            tree = ast.parse(text, PARSED_NAME)
        lines = _PYTHON_LINE_END_RE.split(text) if lone else split_lines(text)
        _python_scope(tree, path, "", True, lines, symbols, imports)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    if lone:
        held = _holding_lines(text)
        symbols = [
            replace(symbol, line=held[symbol.line - 1], end_line=held[symbol.end_line - 1])
            for symbol in symbols
        ]
    symbols.sort(key=_symbol_position)
    return symbols, list(imports)


def _holding_lines(text: str) -> list[int]:
    """For each line that Python's tokenizer counts in *text* (it ends one at ``\\r\\n``,
    ``\\n`` or a carriage return alone), the number of the line of :func:`split_lines`
    (which ends one at a newline only) that holds it."""
    number = 1
    numbers = [number]
    for end in _PYTHON_LINE_END_RE.finditer(text):
        if end[0] != "\r":  # a newline: the next line of the lookups begins
            number += 1
        numbers.append(number)
    return numbers


def _symbol_position(symbol: Symbol) -> tuple[int, int]:
    """Sort key of a definition: by its first line, the one around another first."""
    return symbol.line, -symbol.end_line


def _python_scope(
    node: ast.AST, path: str, prefix: str, variables: bool, lines: list[str],
    symbols: list[Symbol], imports: dict[str, None],
) -> None:
    """Add the definitions and the imports below *node* to *symbols* and *imports*.

    Args:
        node: The module, definition or compound statement whose statements are read.
        path: The file.
        prefix: The qualified name of the definitions around *node*, with its dot.
        variables: Whether an assignment here defines a variable: in a module or a
            class body, not in a function.
        lines: The lines of the file.
        symbols: Filled with the definitions.
        imports: Filled with the imported names.
    """
    assigned = range(0)  # where in symbols the variables of the statement before are
    for child in ast.iter_child_nodes(node):
        doc = _attribute_doc(child) if assigned else None
        if doc:
            for index in assigned:
                symbols[index] = replace(symbols[index], doc=_cut(doc[0]), end_line=doc[1])
        assigned = range(0)
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.append(_python_definition(path, prefix, child, lines))
            inner = f"{prefix}{child.name}."
            _python_scope(
                child, path, inner, isinstance(child, ast.ClassDef), lines, symbols, imports
            )
        elif isinstance(child, (ast.Import, ast.ImportFrom)):
            imports.update(dict.fromkeys(_imported(child, path)))
        elif isinstance(child, (ast.Assign, ast.AnnAssign)) and variables:
            targets = child.targets if isinstance(child, ast.Assign) else [child.target]
            header = _cut(lines[child.lineno - 1].strip()) if child.lineno <= len(lines) else ""
            names = [name for target in targets for name in _target_names(target)]
            assigned = range(len(symbols), len(symbols) + len(names))
            symbols.extend(
                Symbol(
                    path, name, prefix + name, "variable", child.lineno,
                    child.end_lineno or child.lineno, header,
                )
                for name in names
            )
        elif isinstance(child, (ast.stmt, ast.excepthandler, ast.match_case)):
            _python_scope(child, path, prefix, variables, lines, symbols, imports)


def _attribute_doc(node: ast.AST) -> tuple[str, int] | None:
    """``(first line, last line number)`` of *node* when it is a string that stands as a
    statement, the docstring of the variable assigned before it; else None."""
    if (
        isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ):
        return node.value.value.strip().split("\n", 1)[0], node.end_lineno or node.lineno
    return None


def _target_names(target: ast.expr) -> list[str]:
    """The plain names the assignment target *target* binds (``a``; ``a, b``; not ``a.b``)."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [name for element in target.elts for name in _target_names(element)]
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    return []


def _python_definition(
    path: str, prefix: str, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    lines: list[str],
) -> Symbol:
    """The :class:`Symbol` of the ``def`` or ``class`` *node* of the file with the lines
    *lines*, named below *prefix*."""
    generic = ", ".join(ast.unparse(parameter) for parameter in node.type_params)
    name = node.name + (f"[{generic}]" if generic else "")
    if isinstance(node, ast.ClassDef):
        kind = "class"
        bases = ", ".join(ast.unparse(base) for base in [*node.bases, *node.keywords])
        signature = f"class {name}" + (f"({bases})" if bases else "")
    else:
        kind = "def"
        keyword = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
        signature = f"{keyword} {name}({ast.unparse(node.args)}){returns}"
    first = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])
    # A decorator in parentheses begins above its expression, on the line of its ``@``.
    while node.decorator_list and 1 < first <= len(lines) and (
        not lines[first - 1].lstrip().startswith("@")
    ):
        first -= 1
    doc = (ast.get_docstring(node) or "").split("\n", 1)[0]
    return Symbol(
        path, node.name, prefix + node.name, kind, first, node.end_lineno or node.lineno,
        _cut(signature), _cut(doc),
    )


def _imported(node: ast.Import | ast.ImportFrom, path: str) -> list[str]:
    """The dotted names the import statement *node* of the file at *path* brings in.

    ``import a.b`` gives ``a.b``; ``from a.b import c`` gives ``a.b`` and ``a.b.c``
    (``c`` may be a module of the package).  A relative import is resolved against
    the directory of *path*: in ``pkg/sub/mod.py``, ``from . import x`` gives
    ``pkg.sub`` and ``pkg.sub.x``.
    """
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    package = path.split("/")[:-1]
    base = package[:max(0, len(package) - node.level + 1)] if node.level else []
    module = ".".join(base + ([node.module] if node.module else []))
    names = [alias.name for alias in node.names if alias.name != "*"]
    return ([module] if module else []) + [f"{module}.{name}" if module else name for name in names]


def module_names(path: str) -> list[str]:
    """The dotted names under which the Python file at *path* may be imported, longest first.

    Every suffix of the path is one (``src/pkg/mod.py``: ``src.pkg.mod``, ``pkg.mod``,
    ``mod``), since the directories on the import path are not known; a package's
    ``__init__.py`` goes by its directory.  :meth:`KnowledgeStore.importers_of` finds
    with them the files that import *path*.
    """
    parts = path.rsplit(".", 1)[0].split("/")
    if parts[-1] == "__init__":
        parts.pop()
    return [".".join(parts[start:]) for start in range(len(parts))]


def imported_modules(lines: list[str]) -> list[str]:
    """The modules that the import lines among *lines* name, each once, in order.

    The quoted name of a line that has one (``#include <x.h>``, ``import x from 'y'``),
    else the word after the keyword (``use std::io;``); a ``package`` line declares,
    it imports nothing.
    """
    modules: dict[str, None] = {}
    for line in lines:
        if not _IMPORT_RE.match(line) or line.lstrip().startswith("package"):
            continue
        quoted = _QUOTED_MODULE_RE.search(line)
        words = line.replace(";", " ").replace("(", " ").split()
        word = words[1].partition("{")[0].rstrip(",:") if len(words) > 1 else ""
        name = quoted.group(1) if quoted else word
        if name:
            modules[name] = None
    return list(modules)


def file_class(path: str, mode: str, binary: bool, tables: bool) -> str:
    """Return the class of a file: ``code``, ``test``, ``doc``, ``data``, ``config``,
    ``binary`` or ``other``.

    Args:
        path: Path below the root of the source.
        mode: The git file mode; a symbolic link is ``other``.
        binary: Whether the content is not text.
        tables: Whether a table was extracted from the file, which makes it ``data``.
    """
    parts = path.split("/")
    name = parts[-1]
    stem, suffix = Path(name).stem, Path(name).suffix.lower()
    language = language_of(path)
    if mode == SYMLINK_MODE:
        return "other"
    if suffix in DOC_SUFFIXES:
        return "doc"
    if tables or suffix in DATA_SUFFIXES:
        return "data"
    if binary:
        return "binary"
    if language in DOC_LANGUAGES or (not language and stem.lower() in DOC_NAMES):
        return "doc"
    if language in CONFIG_LANGUAGES or name.endswith(".lock") or name.startswith("."):
        return "config"
    if not language:
        return "other"
    tested = not TEST_DIRS.isdisjoint(parts[:-1]) or _TEST_NAME_RE.fullmatch(stem)
    return "test" if tested else "code"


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
    extracted: bool = False,
) -> list[Block]:
    """Build the ``chunk`` blocks that together hold the whole file (:func:`chunk_spans`).

    *symbols* are in line order, as the spans are: each chunk is named after the
    symbols that follow those of the chunks before it, not after a scan of all of them.
    With *extracted*, *lines* are the text an extractor read from the file, and the
    chunks say so.
    """
    blocks = []
    first = 0  # the first symbol below the lines of the chunks built so far
    source = f"{path} extracted text" if extracted else path
    for start, end, piece in chunk_spans(lines):
        if piece:
            offset = (piece - 1) * CHUNK_CHARS
            label = f"{source} line {start + 1} part {piece}"
            blocks.append(Block(
                "chunk", f"chunk:{path}:{start + 1}:p{piece}", label,
                f"{label}\n{lines[start][offset:offset + CHUNK_CHARS]}", path, blob,
            ))
            continue
        while first < len(symbols) and symbols[first][0] <= start:
            first += 1
        names = [name for number, _, name in symbols[first:first + 5] if number <= end]
        label = f"{source} lines {start + 1}-{end}"
        title = label + (" · " + ", ".join(names) if names else "")
        body = "\n".join(lines[start:end])
        blocks.append(
            Block("chunk", f"chunk:{path}:{start + 1}", title, f"{label}\n{body}", path, blob)
        )
    return blocks


def _short(commit: str) -> str:
    """The id of *commit* as it is shown: the first 12 characters of a hash, the whole id
    of a folder snapshot."""
    return commit if commit.startswith("snap-") else commit[:12]


def _file_meta(
    path: str, language: str, size: int, last_touch: tuple[str, str] | None,
) -> list[str]:
    """The first lines of the ``file`` block of the file at *path*."""
    meta = [f"path: {path}", f"language: {language or 'unknown'}", f"size: {size} bytes"]
    if last_touch:
        meta.append(f"last commit: {_short(last_touch[0])} ({last_touch[1]})")
    return meta


def _table_lines(tables: Sequence[Table]) -> list[str]:
    """One ``file`` block line per table extracted from the file: its label, rows and columns."""
    return [
        f"table {table.label}: {table.total_rows} rows; columns: "
        + _cut(", ".join(str(column) for column in table.columns))
        for table in tables
    ]


def file_entry(
    path: str, blob: str, mode: str, data: bytes, last_touch: tuple[str, str] | None,
    mtime_ns: int = 0,
) -> FileEntry:
    """Build everything the store keeps of one file.

    A text file has its lines as ``chunk`` blocks, its definitions as ``symbol``
    blocks and rows (Python: :func:`python_symbols`, else :func:`regex_symbols`),
    its imports, and the tables found in it (csv, json, ...).  Of a file from which
    an extractor reads text (pdf, docx, pptx, a notebook, the schema of a sqlite
    database; its bytes binary or not), that text is the text of the file: it is
    chunked instead, the row says so (``extracted``), and the tables are kept.  Any
    other binary file, a generated one and a text above :data:`MAX_CONTENT_BYTES`
    get a ``file`` block that says why their content is not indexed.  The bytes are
    kept, as they are, up to :data:`MAX_STORED_BYTES`.

    Args:
        path: Path below the root of the source.
        blob: The git blob id of *data*.
        mode: The git file mode (:data:`SYMLINK_MODE`: *data* is the link's target).
        data: The file content.
        last_touch: ``(commit, date)`` of the latest commit or snapshot touching the
            file, if known.
        mtime_ns: The file's modification time in a plain folder.

    Returns:
        The entry; the ``file`` block is the last of its blocks, the marker that the
        file is completely indexed.
    """
    link = mode == SYMLINK_MODE
    language = "" if link else language_of(path)
    size = len(data)
    binary = is_binary(data)
    stored = size <= MAX_STORED_BYTES
    skipped = (
        "binary" if binary else "generated" if path.endswith(GENERATED_SUFFIXES)
        else "too large" if size > MAX_CONTENT_BYTES else ""
    )
    extracted = extract(path, data) if stored and size <= MAX_CONTENT_BYTES and not link else None
    tables = list(extracted.tables) if extracted else []
    text = extracted.text if extracted else ""
    readable = bool(text)  # what an extractor reads of a file is its text, binary or not
    if not readable and not binary and skipped != "too large":  # too large: not decoded either
        text = data.decode("utf-8", errors="replace")
    lines = split_lines(text)
    indexed = readable or not skipped  # whether the lines become chunks
    meta = _file_meta(path, language, size, last_touch)
    if link:
        meta.append(f"symbolic link to: {text}")
    symbols: list[Symbol] = []
    imports: list[str] = []
    blocks: list[Block] = []
    if not indexed:
        limit = f": {size} bytes, limit {MAX_CONTENT_BYTES}" if skipped == "too large" else ""
        meta.append(f"content: not indexed ({skipped}{limit})")
        meta.extend(_table_lines(tables))
        title = f"{path} ({skipped} file)"
    else:
        if not readable:
            parsed = python_symbols(path, text) if language == "Python" else None
            symbols, imports = parsed or (
                regex_symbols(path, lines, language), imported_modules(lines)
            )
        named = [(s.line, s.kind, s.name) for s in symbols if s.kind != "variable"]
        meta.append(f"extracted text: {len(lines)} lines" if readable else f"lines: {len(lines)}")
        shown = [_cut(line.strip()) for line in lines if _IMPORT_RE.match(line)][:50]
        if shown and not readable:
            meta.append("imports:\n  " + "\n  ".join(shown))
        if named:
            meta.append("symbols: " + ", ".join(f"{kind} {name}" for _, kind, name in named[:200]))
        meta.extend(_table_lines(tables))
        meta.append("head:\n" + "\n".join(_cut(line) for line in lines[:HEAD_LINES]))
        what = "extracted text" if readable else language or "file"
        title = f"{path} ({what}, {len(lines)} lines)"
        blocks = chunk_blocks(path, blob, lines, named, extracted=readable)
        for number, kind, name in named:
            context = "\n".join(
                _cut(line) for line in lines[number - 1:number + SYMBOL_CONTEXT_LINES]
            )
            blocks.append(Block(
                "symbol", f"symbol:{path}:{number}:{name}", f"{kind} {name} — {path}:{number}",
                f"{kind} {name}\n{path}:{number}\n{context}", path, blob,
            ))
    blocks.append(Block("file", f"file:{path}", title, "\n".join(meta), path, blob))
    note = extracted.note if extracted else ""
    if not stored or skipped == "too large":
        reason = f"too large ({size} bytes)"
    else:
        reason = note or ("" if indexed or tables else skipped)
    row = FileRow(
        path, blob, mode, size, len(lines), language, file_class(path, mode, binary, bool(tables)),
        stored, binary, reason, mtime_ns, extracted=readable,
    )
    return FileEntry(
        row, data if stored else None, text if readable else None, symbols, imports, tables,
        blocks,
    )


def unread_entry(
    path: str, blob: str, mode: str, size: int, reason: str,
    last_touch: tuple[str, str] | None, mtime_ns: int = 0,
) -> FileEntry:
    """Build the entry of a file whose content is not read: its row, which says why in
    *reason*, and a ``file`` block of its facts.

    Args:
        path: Path below the root of the source.
        blob: The git blob id of the content when it is known, else ``''``.
        mode: The git file mode.
        size: Bytes of the file.
        reason: Why the content is not stored.
        last_touch: ``(snapshot, date)`` of the latest snapshot touching the file, if known.
        mtime_ns: The file's modification time.
    """
    language = language_of(path)
    meta = [*_file_meta(path, language, size, last_touch), f"content: not stored ({reason})"]
    row = FileRow(
        path, blob, mode, size, 0, language, file_class(path, mode, False, False), False, False,
        reason, mtime_ns,
    )
    block = Block("file", f"file:{path}", f"{path} (not stored)", "\n".join(meta), path, blob)
    return FileEntry(row, blocks=[block])


def file_blocks(
    path: str, blob: str, data: bytes, last_touch: tuple[str, str] | None,
) -> list[Block]:
    """Build the ``chunk``, ``symbol`` and (last) ``file`` blocks of one regular file
    (:func:`file_entry`).

    Args:
        path: Repository-relative path.
        blob: The blob hash the content came from.
        data: The file content.
        last_touch: ``(sha, date)`` of the latest commit touching the file, if known.
    """
    return list(file_entry(path, blob, "100644", data, last_touch).blocks)


def ls_entries(repo: Path) -> dict[str, tuple[str, str, str]]:
    """Map the path of every tracked file (a submodule is none) to its
    ``(mode, blob hash, name)`` (``git ls-files -s``).

    The name is the one by which git finds the file (``os.fsdecode`` of its bytes).  It
    need not be the path: the store spells a byte that is no UTF-8 as ``\\xNN``
    (:func:`run_git`), which is not the file's name, and by it git finds no commit, or
    those of another file.
    """
    entries: dict[str, tuple[str, str, str]] = {}
    with _git_stream(repo, "ls-files -s -z", [], GIT_TIMEOUT, "ls-files", "-s", "-z") as stdout:
        listed = stdout.read()
    for entry in listed.split(b"\0")[:-1]:  # a NUL ends every entry
        info, _, name = entry.partition(b"\t")
        mode, blob = info.decode().split()[:2]
        if mode != "160000":  # skip submodule gitlinks
            entries[name.decode(errors="backslashreplace")] = (mode, blob, os.fsdecode(name))
    return entries


def ls_files(repo: Path) -> dict[str, str]:
    """Map every tracked path to its blob hash (``git ls-files -s``)."""
    return {path: blob for path, (_, blob, _) in ls_entries(repo).items()}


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


def file_entries(
    repo: Path, paths: list[str], files: dict[str, str], modes: dict[str, str],
    last_touch: dict[str, tuple[str, str]],
) -> Iterator[FileEntry]:
    """Yield the entry of every path in *paths* (:func:`file_entry`), reading the blobs
    in one batch."""
    by_blob: dict[str, list[str]] = {}
    for path in paths:
        by_blob.setdefault(files[path], []).append(path)
    for blob, data in read_blobs(repo, list(by_blob)):
        for path in by_blob[blob]:
            yield file_entry(path, blob, modes[path], data, last_touch.get(path))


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


def merge_changes(
    repo: Path, shas: list[str], timeout: float = GIT_TIMEOUT,
) -> dict[str, set[str]]:
    """Map every merge among *shas* to the paths of its combined diff: the files it left
    unlike every one of its parents (a resolved conflict, an edit made while merging).

    Those are the files a merge changed itself.  Its file list (:func:`iter_commits`) is
    its diff against the first parent, which also has every file the merge took over as
    another parent had it: such a file was changed by a commit of that parent's history.
    A merge that changed no file itself is a key without a path.

    Args:
        repo: The repository.
        shas: The commit hashes; the ones that are no merges are passed over.
        timeout: Seconds git may run in all.

    Raises:
        KnowledgeError: When git fails or runs past *timeout*.
    """
    merged: dict[str, set[str]] = {}
    if not shas:
        return merged  # git reads HEAD when it is given no commit
    sha = ""
    with _git_stream(
        repo, "log", shas, timeout, "-c", "core.quotePath=false", "log", "--stdin",
        "--no-walk=unsorted", "--merges", "--no-renames", "--diff-merges=combined",
        "--name-only", "-z", "--format=%x00/%H%x00",
    ) as stdout:
        for segment in _segments(stdout):
            if segment.startswith(b"/"):  # a commit: no path of a repository begins so
                sha = segment[1:].decode()
                merged[sha] = set()
            elif segment:  # a name as git has it, byte for byte: spelt as a numstat path is
                merged[sha].add(segment.decode("utf-8", errors="backslashreplace"))
    return merged


def commit_blocks(commit: Commit) -> list[Block]:
    """Build the ``change`` blocks of every file *commit* touched (:func:`change_blocks`)
    and, last, its ``commit`` block (:func:`commit_block`), which marks the commit as
    completely indexed."""
    return [*change_blocks(commit), commit_block(commit)]


def commit_block(commit: Commit) -> Block:
    """Build the ``commit`` block of *commit*: its author, date, parents, refs, message
    and the files it changed with their added and deleted lines."""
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
    return Block(
        "commit", f"commit:{commit.sha}", f"{_short(commit.sha)} {commit.subject}"[:200],
        "\n".join(lines), "", commit.sha,
    )


def change_blocks(commit: Commit) -> list[Block]:
    """Build the ``change`` blocks of every file *commit* touched, each with its patch.

    A patch longer than :data:`MAX_PATCH_CHARS` continues in
    ``change:<sha>#2:<path>``, ``#3``, ... so the whole patch is searchable.
    """
    short = _short(commit.sha)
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
    return blocks


def _changed_itself(sha: str, path: str, merged: dict[str, set[str]]) -> bool:
    """Whether the commit *sha*, whose file list has *path*, changed that file itself:
    every commit but a merge did, a merge only the files of its combined diff (*merged*,
    :func:`merge_changes`)."""
    return sha not in merged or path in merged[sha]


def history_blocks(
    commits: Iterable[Commit], on_head: set[str], last_touch: dict[str, tuple[str, str]],
    subjects: list[str], merged: dict[str, set[str]], brought: dict[str, tuple[str, str]],
) -> Iterator[Block]:
    """Yield the blocks of every commit, recording each file's last commit.

    The last commit of a file is the newest commit of HEAD's history that changed it; a
    merge counts only for the files it changed itself (:func:`merge_changes`).  A file
    that a merge took over from a branch was changed by a commit of that branch: this
    stream names it when it reads that commit, and a lookup finds it otherwise
    (:func:`last_touch_of`).  Until then the merge is the provisional last commit of the
    file (*brought*) for the run that reads it: the ``file`` block which that run writes
    names the merge where the run knows no commit that changed the file.

    A file is its path as the store spells it, here as in every block: two names that
    the store spells alike (a byte that is no UTF-8, and that byte written out as
    ``\\xNN``) are one file to this stream.

    Args:
        commits: The commit stream, newest first (children before parents).
        on_head: The commits in HEAD's history; only they describe the
            checked-out content, so only they attribute files.
        last_touch: Filled with ``path -> (sha, date)`` of the first commit seen
            that changed each path itself (the newest, given the order).
        subjects: Filled with ``"<sha7> <subject>"`` for every commit.
        merged: The paths that each merge of HEAD's history among *commits* changed
            itself.
        brought: Filled with ``path -> (sha, date)`` of the first merge seen whose file
            list has the path although the merge did not change the file itself.
    """
    for commit in commits:
        subjects.append(f"{commit.sha[:7]} {commit.subject}")
        if commit.sha in on_head:
            for _, _, path in commit.numstat:
                touched = last_touch if _changed_itself(commit.sha, path, merged) else brought
                touched.setdefault(path, (commit.sha, commit.authored))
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


def dir_blocks(
    files: dict[str, str], readmes: dict[str, str], nested: Iterable[str] = (),
) -> list[Block]:
    """Build one ``dir`` block per directory of the tree (the root is ``.``).

    Args:
        files: Tracked paths.
        readmes: Directory to the head of its README.
        nested: Directories of a plain folder that are git repositories of their own:
            their files are not in *files*, and the block of their parent says so.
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
    for path in nested:
        parent, _, name = path.rpartition("/")
        children.setdefault(parent, set()).add(f"{name}/ ({NESTED_REPOSITORY})")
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


def readme_heads(store: KnowledgeStore, files: dict[str, str]) -> dict[str, str]:
    """Map each directory holding a README to the first :data:`HEAD_LINES` lines of it,
    read from the bytes *store* holds of the files (path to blob id)."""
    candidates = {
        path.rsplit("/", 1)[0] if "/" in path else "": blob
        for path, blob in sorted(files.items())
        if path.rsplit("/", 1)[-1].lower().startswith("readme")
    }
    heads = {}  # by blob: READMEs with the same content share one
    for blob in dict.fromkeys(candidates.values()):
        data = store.blob(blob)
        if data is not None and not is_binary(data):
            text = data.decode("utf-8", errors="replace")
            heads[blob] = "\n".join(_cut(line) for line in text.splitlines()[:HEAD_LINES])
    return {directory: heads[blob] for directory, blob in candidates.items() if blob in heads}


def tree_stats(files: Iterable[str]) -> tuple[dict[str, int], list[tuple[str, int]]]:
    """Count the paths *files* by language and by top-level directory, most frequent first.

    Returns:
        ``(language to files, [(directory, files)])``; files without a known language
        count as ``other``, files of the root as ``.``.
    """
    paths = list(files)
    languages = Counter(language_of(path) or "other" for path in paths)
    top_dirs = Counter(path.split("/", 1)[0] if "/" in path else "." for path in paths)
    return dict(languages.most_common()), top_dirs.most_common()


def tree_lines(languages: dict[str, int], top_dirs: list[tuple[str, int]]) -> list[str]:
    """The lines of a ``repo`` block that tell what :func:`tree_stats` counted."""
    return [
        "languages: " + ", ".join(f"{name} {count}" for name, count in languages.items()),
        "top-level directories: "
        + ", ".join(f"{name} ({count} files)" for name, count in top_dirs),
    ]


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
        *tree_lines(languages, top_dirs),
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
    """``(sha, date)`` of the newest commit in the history of *head* that changed *path*,
    if any.

    Git passes over a merge that left the file as one of its parents had it and goes on
    in the history of that parent, so it names a merge only for a file the merge changed
    itself: the rule of :func:`history_blocks`, answered by git.

    HEAD's history, not every ref: the checked-out content is HEAD's, and
    another branch may have touched the file more recently.  A run passes the
    HEAD commit it indexes, which a checkout meanwhile does not change.
    *path* is the file's name as git takes it (:func:`ls_entries`).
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
    modes: dict[str, str]
    """The staged files, path to git file mode."""
    names: dict[str, str]
    """The staged files that git finds by another name than their path, path to that name
    (:func:`ls_entries`)."""


def _state(repo: Path) -> _State:
    """Read the :class:`_State` of *repo*.

    Raises:
        KnowledgeError: When the repository has no commits yet.
    """
    head = run_git(repo, "rev-parse", "--verify", "HEAD", check=False).strip()
    if not head:
        raise KnowledgeError(f"{repo} has no commits yet")
    entries = ls_entries(repo)
    return _State(
        head=head,
        branch=run_git(repo, "rev-parse", "--abbrev-ref", "HEAD", check=False).strip(),
        tips=run_git(repo, "log", "--all", "--no-walk", _TIPS_FORMAT),
        refs=run_git(
            repo, "for-each-ref", "refs/tags", "refs/heads", "refs/remotes", _REFS_FORMAT,
        ),
        shallow=shallow_boundary(repo),
        files={path: blob for path, (_, blob, _) in entries.items()},
        modes={path: mode for path, (mode, _, _) in entries.items()},
        names={path: name for path, (_, _, name) in entries.items() if name != path},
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

    A re-indexed file is written with its row, bytes, symbols, imports and
    tables in one transaction (:func:`file_entry`), and the bytes no file has
    any more are dropped, so after the run the store holds every tracked file
    as it is staged; a file whose executable bit alone changed is not read
    again.  A store whose ``schema`` meta is before
    :data:`~kiss.agents.seas.git_extract_knowledge.git_knowledge_store.SCHEMA_VERSION`
    is filled from every file; one whose ``schema`` is after it is refused and left
    as it is.

    One run at a time per store, across processes (the tool, the daily job and
    every worktree of a repository share one store): the caller holds
    :func:`index_lock` on *store*, from before the call until what it tells of the
    index is written.  Two runs interleaved their deletes and writes into a store
    that held blocks of both checkouts, which no later run repaired.

    Args:
        repo: Root of a local checkout (:func:`resolve_source`).
        store: The repository's block store.

    Raises:
        KnowledgeError: When the repository has no commits, git fails, the repository
            keeps moving, a sync holds the checkout of a URL for
            :data:`GIT_TIMEOUT` seconds, or a newer version of this code wrote *store*.
    """
    store.check_schema()  # not in the constructor alone: the caller waited for the lock
    started = time.monotonic()
    stamp = now_iso()
    state, all_shas, on_head, authors_log = _snapshot(repo)
    head, files, shallow = state.head, state.files, state.shallow
    # Cleared by the run's last write.  A run that failed or died between a delete and
    # the blocks written in its place left the store without them under the HEAD of the
    # run before, and the lookups answered from it as from a whole index.  The first
    # write names the source too: a store that says nothing of it may be any path's
    # (:func:`_stores`), and a first run that died left one.  It names the URL as cloned
    # with it, by which :func:`find_store` knows the checkout of a URL: written last, a
    # run that died in the directory that another URL's checkout had held left that
    # URL's name on a store of this one's files.
    store.set_meta(unfinished=stamp, repo=str(repo), kind="git", origin=_cloned_from(repo) or "")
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
    rows = {row.path: row for row in store.file_rows()}
    refill = store.get_meta("schema") != SCHEMA_VERSION
    changed = {
        path for path, blob in files.items()
        if refill or known.get(path) != blob
        or _row_differs(rows.get(path), blob, state.modes[path])
    }
    removed = sorted(path for path in known.keys() | rows.keys() if path not in files)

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
    brought: dict[str, tuple[str, str]] = {}
    subjects: list[str] = []
    new = [sha for sha in all_shas if sha not in stored or sha in reshaped]
    # The merges of the commits that tell a file's last commit: the ones this run reads
    # and, where the store is filled anew, the stored ones of HEAD's history too.
    merged = merge_changes(repo, [sha for sha in (all_shas if refill else new) if sha in on_head])
    store.upsert(
        history_blocks(iter_commits(repo, new), on_head, last_touch, subjects, merged, brought),
        stamp,
    )
    refresh_decorations(store, _decorations(state.tips), stamp)
    # Not before: a file that lost a commit has lost its block, the commits that are gone
    # tell nothing any more and the new ones are stored.
    kept = (
        _kept_touches(repo, store, files, rows, state.modes, all_shas, on_head, merged)
        if refill and known else {}
    )
    fresh = changed - kept.keys()  # the files that are not what the store held of them
    # The last commit of a file is the newest commit of HEAD's history that changed
    # it; a merge counts only for the files it changed itself (:func:`merge_changes`).
    # Per-file ``git log -1`` lookups, at most MAX_LAST_TOUCH_LOOKUPS per run,
    # for the files whose "last commit" the new-commit stream cannot settle:
    # changed files it did not attribute (a checkout of another branch
    # changes files without any new commit; a new merge took the file over
    # from a branch whose commits a run before had stored as those of
    # another ref, and is the file's provisional last commit, *brought*,
    # until the lookup has answered); files it attributed to a commit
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
    # them to a run that died in between.  A run that fills a store of another
    # schema writes every file again; the ones the store held as they are
    # (*kept*) are no changed files here, and each tells the last commit that
    # the stored history gives it by the same rule (:func:`_kept_touches`).
    # One that a lookup of this run answers for counts as changed and tells
    # what the lookup found.
    old_history = (
        set(run_git(repo, "rev-list", previous, check=False).split())
        if previous and mode == "incremental" else set()
    )
    doubtful = {path for path, (sha, _) in last_touch.items() if sha in old_history}
    doubtful |= store.paths_of_shas(_resumed(all_shas, set(new), on_head - old_history))
    moved = store.paths_of_shas(old_history ^ on_head) if old_history else set()
    queue = list(dict.fromkeys(
        [path for path in sorted(fresh) if path not in last_touch or path in doubtful]
        + [
            path for path in sorted(last_touch.keys() | brought.keys())
            if path in files and path not in fresh
        ]
        + [path for path in sorted(moved) if path in files and path not in last_touch]
        + [path for path in pending_touches(store) if path in files],
    ))
    store.set_meta(pending_touch=json.dumps(queue))
    for path in queue[:MAX_LAST_TOUCH_LOOKUPS]:
        touch = last_touch_of(repo, state.names.get(path, path), head)
        if touch:
            last_touch[path] = touch
            changed.add(path)  # a no-op for a path already changed
            kept.pop(path, None)
    store.delete_files(removed)
    store.set_stats({
        path: (mode, 0) for path, mode in state.modes.items()
        if path not in changed and rows[path].mode != mode  # the executable bit alone
    })
    # No search finds the old lines of a changed file while the new are read.  A file kept
    # as it was keeps its blocks until its entry replaces them: a run that dies before
    # leaves the next one a file that the store holds as it is.
    store.delete_paths(sorted(changed - kept.keys()))
    store.put_files(
        file_entries(repo, sorted(changed), files, state.modes, brought | last_touch | kept),
        stamp,
    )
    store.drop_unreferenced_blobs()

    for kind in ("tag", "branch", "author", "dir"):
        store.delete(kind=kind)
    refs = ref_blocks(state.refs)
    store.upsert(refs, stamp)
    authors, commit_count, first, last = author_blocks(authors_log)
    store.upsert(authors, stamp)
    store.upsert(dir_blocks(files, readme_heads(store, files)), stamp)

    tags = [block.key[len("tag:"):] for block in refs if block.kind == "tag"]
    languages_sorted, dirs_sorted = tree_stats(files)
    store.upsert([repo_block(
        repo, head, state.branch, files, languages_sorted, dirs_sorted, commit_count,
        len(on_head), first, last, tags, len(authors),
    )], stamp)
    store.set_meta(
        head=head, indexed_at=stamp, previous_head=previous, mode=mode,
        shallow=" ".join(sorted(shallow)), unfinished="",
        pending_touch=json.dumps(queue[MAX_LAST_TOUCH_LOOKUPS:]), schema=SCHEMA_VERSION,
    )
    slug, memory_dir = memory_location(repo)
    return IndexReport(
        repo=str(repo), slug=slug, memory_dir=str(memory_dir), store_path=str(store.path),
        mode=mode, head=head, previous_head=previous,
        seconds=round(time.monotonic() - started, 1), counts=store.counts(),
        files_total=len(files), files_indexed=len(changed), files_removed=len(removed),
        changed_paths=sorted(changed - kept.keys()), commits_indexed=len(subjects),
        commits_removed=len(stale), new_commits=subjects, languages=languages_sorted,
        top_dirs=dirs_sorted, authors=[block.title for block in authors[:20]], tags=tags,
        files_read=len(changed),
        notes=[*([REFILL_NOTE] if refill and known else []), *unstored_notes(store)],
    )


def _kept_touches(
    repo: Path, store: KnowledgeStore, files: dict[str, str], rows: dict[str, FileRow],
    modes: dict[str, str], all_shas: list[str], on_head: set[str],
    merged: dict[str, set[str]],
) -> dict[str, tuple[str, str]]:
    """The last commit of every file that *store* holds as it is staged, by path, as the
    history that *store* holds tells it: the newest commit of HEAD's history with a
    ``change`` block of the file that changed the file itself (:func:`_changed_itself`).

    A run that fills a store of another schema writes every file again, and the commits
    it reads need not tell the last one of a file that did not change.  What the ``file``
    block of such a file told is not kept: a store of the version that counted a merge
    for every file it took over from a branch named the merge.  A store from before the
    file tables holds the block and no row.  A file that no stored commit changed is
    not among the result, and is looked up as a changed file is.  The stored ``change``
    blocks are taken for every change of a file: a commit whose list of files alone is
    longer than :data:`MAX_RECORD_BYTES` is stored without the ones beyond the cut, and a
    file whose newest change is one of those is told an older commit that the store holds
    a change of, and is looked up where it holds none.

    Args:
        repo: The repository, for the dates of the commits.
        store: The store, once it holds every commit and before the run writes a file.
        files: The blob of every staged path.
        rows: The stored rows by path.
        modes: The git file mode of every staged path.
        all_shas: Every commit, children first.
        on_head: The commits in HEAD's history.
        merged: The paths that each merge of HEAD's history changed itself
            (:func:`merge_changes`).
    """
    held = set()
    for path, blob in store.file_shas().items():
        row = rows.get(path)
        if files.get(path) == blob and not (row and _row_differs(row, blob, modes[path])):
            held.add(path)
    rank = {sha: position for position, sha in enumerate(all_shas) if sha in on_head}
    newest: dict[str, str] = {}
    for sha, path in store.changed_paths():
        if path not in held or sha not in rank or not _changed_itself(sha, path, merged):
            continue
        if path not in newest or rank[sha] < rank[newest[path]]:
            newest[path] = sha
    listing = run_git(
        repo, "rev-list", "--no-walk=unsorted", "--stdin", "--format=%aI",
        stdin="".join(f"{sha}\n" for sha in sorted(set(newest.values()))),
    ).split()  # of each commit: "commit", its hash and its author date
    dates = dict(zip(listing[1::3], listing[2::3]))
    return {path: (sha, dates[sha]) for path, sha in newest.items()}


REFILL_NOTE = (
    "the store was written by an older version of /git_extract_knowledge: every file was "
    "read again; \"changed files\" lists only the files that are not what the store held "
    "of them"
)
"""The report line of a run that filled a store of an older schema anew."""


def _row_differs(row: FileRow | None, blob: str, mode: str) -> bool:
    """Whether a file must be read again: its stored *row* is not that of its staged *blob*,
    or the file became or stopped being a symbolic link (*mode*)."""
    return (
        row is None or row.sha != blob
        or (row.mode != mode and SYMLINK_MODE in (row.mode, mode))
    )


def unstored_notes(store: KnowledgeStore) -> list[str]:
    """One report line per file whose bytes *store* does not hold, with the reason."""
    return [
        f"not stored: {row.path} ({row.reason})" for row in store.file_rows() if not row.stored
    ]


def index_source(source: Source, store: KnowledgeStore) -> IndexReport:
    """Index *source* into *store*: a git repository by :func:`index_locked`, a plain
    folder by ``git_knowledge_folder.index_folder_locked``.

    The caller holds :func:`index_lock` on *store*, as for :func:`index_locked`.

    Raises:
        KnowledgeError: When the source cannot be indexed.
    """
    if source.kind == "folder":
        from kiss.agents.seas.git_extract_knowledge.git_knowledge_folder import (
            index_folder_locked,
        )

        return index_folder_locked(source.root, store)
    return index_locked(source.root, store)


def format_report(report: IndexReport, list_limit: int = 100) -> str:
    """Render an :class:`IndexReport` as the text the agent reads."""
    folder = report.kind == "folder"
    head = "snapshot" if folder else "HEAD"
    lines = [
        f"{'folder' if folder else 'repository'}: {report.repo}",
        f"memory slug: {report.slug}",
        f"memory directory: {report.memory_dir}",
        f"block store: {report.store_path}",
        f"mode: {report.mode}" + (
            f" (previous {head} {_short(report.previous_head)})" if report.previous_head else ""
        ),
        f"{head}: {report.head}",
        f"seconds: {report.seconds}",
        "blocks: " + ", ".join(f"{kind} {count}" for kind, count in sorted(report.counts.items())),
        f"{'files' if folder else 'tracked files'}: {report.files_total}; indexed now: "
        f"{report.files_indexed}; removed: {report.files_removed}"
        + (f"; read now: {report.files_read}" if folder else ""),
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
    if report.notes:
        shown = report.notes[:list_limit]
        more = len(report.notes) - len(shown)
        lines.append("notes:\n  " + "\n  ".join(shown) + (f"\n  … {more} more" if more else ""))
    return "\n".join(lines)

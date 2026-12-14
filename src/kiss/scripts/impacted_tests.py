# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""List the test files whose import graph reaches the files changed in the working tree.

``uv run impacted-tests`` prints one test path per line: every test
module under ``src/kiss/tests`` that imports, directly or through other
``kiss`` modules, a changed source file (``git diff --name-only HEAD``
plus untracked files, or the paths given on the command line).  In a
checkout that has the private features (``singularity/`` next to
``src/``, :mod:`kiss.core.singularity`) their modules and the tests
under ``singularity/tests`` are part of the same graph.  A
changed test file is impacted by itself, and a changed ``conftest.py``
impacts every test below its directory, which pytest loads it for
without an import; one that imports a changed file impacts the tests
below it that run the import (:func:`impacted_tests`).  ``--splits N`` prints instead
the JSON list of ``N`` ``uv run pytest`` commands for
``run_commands_parallel``, each with a per-test timeout
(:data:`DEFAULT_TEST_TIMEOUT_SECONDS`) and balanced by the durations
earlier runs recorded (:mod:`kiss.scripts.durations`; the test suite's
conftest writes them at every session's end), by file size where none
is known.
``--owned <paths>`` lists instead the tests that are the given files or
are named for them (``test_<module>*.py``), no import hops: what a
sub-agent fixing a few files in a tree shared with siblings runs.

The 2026-10-24 trajectory audit found mid-task test runs selected by
directory globs (one of them 58 CPU-minutes for a one-module change)
and by guesswork; the import graph names the tests that can actually
see a change.  The 2026-11-08 sweep then ran the suite about five times
over (every fixer re-running the closure of its siblings' files too) and
lost a round to one 74-minute split, which ``--owned``, the timeout and
the duration balance address.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator
from pathlib import Path

from kiss.core.singularity import PACKAGE
from kiss.scripts.durations import durations_path, load_durations

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC = PROJECT_ROOT / "src"
_SKIP_DIRS = frozenset({"__pycache__", "node_modules", ".git", "tmp"})
_OURS = ("kiss", PACKAGE)
"""What the names of the graph's modules start with: the released package and the private one."""


def _base(path: Path, src: Path) -> Path | None:
    """Return the folder *path*'s module is named from; None for a file of neither tree.

    *src* for a file under it.  A file of the private package, the folder
    ``singularity`` next to *src*, is named from the folder above:
    ``singularity/a/b.py`` is ``singularity.a.b``.  A release has no such
    folder: a path below it is of neither tree there, as it always was.
    """
    if path.is_relative_to(src):
        return src
    private = src.parent / PACKAGE
    return src.parent if path.is_relative_to(private) and private.is_dir() else None


def _tests_dirs(src: Path) -> tuple[Path, Path]:
    """Return the two folders of the tests: of the released code and of the private features."""
    return src / "kiss" / "tests", src.parent / PACKAGE / "tests"


def _module_name(path: Path, src: Path = SRC) -> str:
    """Return the dotted module name of *path* under *src* (``a.b`` for ``src/a/b/__init__.py``).

    A private file is named from the folder above *src* (:func:`_base`).
    """
    parts = path.relative_to(_base(path, src) or src).with_suffix("").parts
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def source_files(src: Path = SRC) -> list[Path]:
    """Return every ``.py`` file under *src*, caches skipped."""
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        files.extend(Path(dirpath) / f for f in sorted(filenames) if f.endswith(".py"))
    return files


def imported_modules(path: Path, src: Path = SRC) -> set[str]:
    """Return the ``kiss`` and ``singularity`` module names *path* imports.

    ``from kiss.a import b`` yields both ``kiss.a`` and ``kiss.a.b``: the
    graph keeps whichever of the two is a module.  A relative import
    (``from ._helper import x``, ``from .. import y``) is resolved
    against the file's own package.  A private module loaded through
    :mod:`kiss.core.singularity` by a literal name is imported too
    (:func:`_hooked`).

    Args:
        path: A Python source file.
        src: The source root *path* lies under (default: the repository's ``src/``),
            or next to, for a file of the private package.
    """
    tree, package = _parse(path, src)
    return _imports(ast.walk(tree), package)


def _text(path: Path) -> str:
    """Return *path*'s text, empty when it cannot be read."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _parse(path: Path, src: Path) -> tuple[ast.Module, tuple[str, ...]]:
    """Return *path*'s syntax tree (empty if it does not parse) and package (none outside *src*)."""
    try:
        tree = ast.parse(_text(path))
    except (SyntaxError, ValueError):
        tree = ast.parse("")
    base = _base(path, src)
    return tree, path.parent.relative_to(base).parts if base else ()


def _hooked(call: ast.Call, hooks: tuple[str, ...] = ("module", "takes_over")) -> str:
    """Return the private module that *call* loads through ``kiss.core.singularity``, else ``""``.

    Released code has no ``import`` of the private package.  It reaches
    one of its modules by ``singularity.module("a.b")`` or
    ``@singularity.takes_over("a.b")``: with a literal name that is an
    import of ``singularity.a.b``.  Only calls of *hooks* count.
    """
    hook, name = call.func, call.args[0] if call.args else None
    if not (isinstance(hook, ast.Attribute) and hook.attr in hooks):
        return ""
    if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
        return ""
    receiver = ast.unparse(hook.value).rpartition(".")[2]  # the hooks' module, however imported
    return f"{PACKAGE}.{name.value}" if receiver == "singularity" else ""


def _taken_over(path: Path, src: Path) -> set[str]:
    """Return the private modules that answer for functions of the file *path*.

    ``@singularity.takes_over("a.b")`` on a function of a released module
    has ``singularity.a.b`` answer its calls: what the private module does,
    the released one does to its callers.
    """
    calls = (node for node in ast.walk(_parse(path, src)[0]) if isinstance(node, ast.Call))
    return {_hooked(call, ("takes_over",)) for call in calls} - {""}


def _imports(nodes: Iterable[ast.AST], package: tuple[str, ...]) -> set[str]:
    """Return the names of :data:`_OURS` that *nodes* import in a file of *package*.

    By an import statement, or through ``kiss.core.singularity`` (:func:`_hooked`).
    """
    names: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names if alias.name.startswith(_OURS))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = ".".join(package[: len(package) - (node.level - 1)])
                module = f"{base}.{node.module}" if node.module else base
            else:
                module = node.module or ""
            if module.startswith(_OURS):
                names.add(module)
                names.update(f"{module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Call) and (hooked := _hooked(node)):
            names.add(hooked)
    return names


def _and_packages(names: set[str]) -> set[str]:
    """Return *names* and every package above: importing ``a.b.c`` runs ``a`` and ``a.b`` first."""
    return {name.rsplit(".", n)[0] for name in names for n in range(name.count(".") + 1)}


def _reach(
    roots: Iterable[str], importers: dict[str, set[str]], depth: int,
    facades: dict[str, set[str]] | None = None,
) -> dict[str, int]:
    """Return the modules within *depth* import hops of *roots* (``0``: no bound), by their hops.

    The *facades* of a private module, the released ones whose functions it answers for
    (:func:`_taken_over`), are no hop from it: to their importers they are that module.
    """
    hops = dict.fromkeys(roots, 0)
    queue = deque(hops)
    while queue:
        module = queue.popleft()
        far = hops[module]
        for facade in (facades or {}).get(module, ()):
            if hops.get(facade, far + 1) > far:
                hops[facade] = far
                queue.appendleft(facade)  # before the modules one hop further
        if depth and far >= depth:
            continue
        for importer in importers.get(module, ()):
            if importer not in hops:
                hops[importer] = far + 1
                queue.append(importer)
    return hops


def _waits(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Return the names top-level conftest *function* waits to be asked by; none: it runs unasked.

    It waits unless something may run it on its own: pytest a ``pytest_*`` hook or a fixture
    that may be ``autouse`` (one with any setting but ``scope``, ``params``, ``ids``, a literal
    ``name`` and ``autouse=False``), Python a module ``__dunder__``, any decorator but
    ``pytest.fixture`` whatever it is handed.  A fixture is asked for by its function's name
    or its ``name=``.
    """
    if function.name.startswith(("pytest_", "__")):
        return set()
    names = {function.name}
    for decorator in function.decorator_list:
        call = decorator if isinstance(decorator, ast.Call) else ast.Call(decorator, [], [])
        if ast.unparse(call.func) != "pytest.fixture":
            return set()
        for keyword in call.keywords:
            setting = ast.unparse(keyword)
            if keyword.arg == "name" and isinstance(keyword.value, ast.Constant):
                names.add(str(keyword.value.value))
            elif keyword.arg not in ("scope", "params", "ids") and setting != "autouse=False":
                return set()
    return names


def _units(conftest: Path, src: Path) -> Iterator[tuple[Path, set[str], set[str], set[str]]]:
    """Yield the units *conftest* runs in, each (its directory, askers, names, imports).

    The first runs unasked, for every test below: its asker is ``""``.  It is everything but
    the body of ``if TYPE_CHECKING:``, which never runs, and the functions that wait
    (:func:`_waits`), a unit each.  Of those the body alone waits: decorators, argument
    defaults and annotations may be evaluated as the conftest loads, so what they name the
    first unit names as well, but for a string that is itself a setting of the fixture
    (``name="x"``), which pytest keeps.  A unit's names are its identifiers and its string
    literals, each as a whole (``"a b".split()`` computes its names).
    """
    tree, package = _parse(conftest, src)
    never = ("TYPE_CHECKING", "typing.TYPE_CHECKING")
    function = (ast.FunctionDef, ast.AsyncFunctionDef)
    unasked: list[ast.AST] = []
    units: list[tuple[set[str], list[ast.AST]]] = [({""}, unasked)]
    for statement in tree.body:
        if isinstance(statement, function) and (askers := _waits(statement)):
            units.append((askers, list(ast.walk(statement))))
            header = (p for p in ast.iter_child_nodes(statement) if not isinstance(p, ast.stmt))
            kept = [k.value for d in statement.decorator_list for k in getattr(d, "keywords", ())]
            unasked += (
                n for part in header for n in ast.walk(part)
                if isinstance(n, (ast.Name, ast.Attribute))
                or isinstance(n, ast.Constant) and n not in kept
            )
        elif isinstance(statement, ast.If) and ast.unparse(statement.test) in never:
            unasked += (node for part in statement.orelse for node in ast.walk(part))
        else:
            unasked += ast.walk(statement)
    for askers, nodes in units:
        named = {v for node in nodes for _, v in ast.iter_fields(node) if isinstance(v, str)}
        yield conftest.parent, askers, named, _and_packages(_imports(nodes, package))


def _naming(asker: str, directory: Path, by_module: dict[str, Path]) -> Iterator[str]:
    """Yield the modules whose text has the word *asker*; ``""`` is in every text.

    The conftests pytest loads for all of *directory* are left out: those are read by unit.
    """
    word = re.compile(rf"(?<!\w){re.escape(asker)}(?!\w)")
    for module, path in by_module.items():
        loaded = path.name == "conftest.py" and directory.is_relative_to(path.parent)
        if not asker or not loaded and asker in (text := _text(path)) and word.search(text):
            yield module


def _stood_for(
    pending: list[tuple[str, Path]], units: list[tuple[Path, set[str], set[str], set[str]]],
    by_module: dict[str, Path], importers: dict[str, set[str]],
) -> set[str]:
    """Return the modules that run a conftest unit asked for in *pending*, (asker, directory) pairs.

    They are the modules below the directory that name the asker: in their text or, at any
    distance, in that of a module they import.  A unit of a conftest above or below the
    directory that names the asker, or imports a module that does, asks on by its own
    askers, for the modules below both.
    """
    pending = sorted(pending, reverse=True)  # "" pops first: a whole directory spares its names
    asked: set[tuple[str, Path]] = set()
    modules: set[str] = set()
    while pending:
        pair = asker, directory = pending.pop()
        if pair in asked or any(directory.is_relative_to(d) for a, d in asked if not a):
            continue
        asked.add(pair)
        naming = _reach(_naming(asker, directory, by_module), importers, 0).keys()
        modules.update(m for m in naming if by_module[m].is_relative_to(directory))
        for other, askers, names, imports in units:
            deeper = other if other.is_relative_to(directory) else directory
            if deeper.is_relative_to(other) and (asker in names or imports & naming):
                pending += [(a, deeper) for a in askers]
    return modules


DEFAULT_DEPTH = 2
"""How many import hops from a changed module a test may sit: 1 is the
tests importing the module itself, 2 adds the tests of its direct
importers.  The full closure of a core module (``kiss_agent``,
``sorcar_agent``) is the whole suite, which is what the full run is for."""


def impacted_tests(changed: list[Path], src: Path = SRC, depth: int = DEFAULT_DEPTH) -> list[Path]:
    """Return the test files within *depth* import hops of *changed* in the reverse import graph.

    A changed ``conftest.py`` adds every test below its directory, whatever
    the depth: pytest loads it for them without an import.  A ``conftest.py``
    that imports a module reached with two hops to spare (the conftest is one
    hop from it, its tests are two) adds the tests below it that run the
    import: all of them, unless the import is in the body of a function that
    waits to be asked (:func:`_waits`), which runs for the tests that name it
    (:func:`_stood_for`).  A name counts where it is written out, as an import
    does: a fixture requested by a computed name, by the ``usefixtures`` ini
    option or by a fixture of a ``pytest_plugins`` module is not seen.

    The private package next to *src* (``singularity``, in a checkout that
    has it) is a second tree of the same graph: its modules, its tests under
    ``singularity/tests`` and their conftests, by the same rules.  A private
    module that answers for the functions of a released one
    (:func:`_taken_over`) is that one to its importers: the released module
    is no hop from it, so its callers are as far from a change as they were
    when it held the code itself.  A private conftest that takes the
    fixtures of a released one over imports it, a hop like any other: a
    module that only the released conftest imports is one hop further from
    the private tests than from the released ones.

    Args:
        changed: Changed files (absolute, or relative to the repo root);
            other files outside *src* and the private package next to it,
            or not ``.py``, are ignored.
        src: The source root to index (default: the repository's ``src/``).
        depth: Maximum import hops from a changed module to a test
            (:data:`DEFAULT_DEPTH`); ``0`` means no bound.
    """
    files = source_files(src) + source_files(src.parent / PACKAGE)
    by_module = {_module_name(f, src): f for f in files}
    # Every imported name is kept, module or not: a deleted module has
    # no file any more but its importers still name it, and they are the
    # tests that break.
    importers: dict[str, set[str]] = defaultdict(set)
    for path in files:
        importer = _module_name(path, src)
        for name in _and_packages(imported_modules(path, src)):
            importers[name].add(importer)
    roots = []
    pending: list[tuple[str, Path]] = []
    for path in changed:
        resolved = path.resolve() if path.is_absolute() else (src.parent / path).resolve()
        if resolved.name == "conftest.py":
            pending.append(("", resolved.parent))
        if resolved.suffix == ".py" and _base(resolved, src):
            roots.append(_module_name(resolved, src))
    # To its callers a released module is the private one that answers for its functions.
    # Only one that imports the private package at all, by a hook, has such a module.
    facades: dict[str, set[str]] = defaultdict(set)
    for module in importers.get(PACKAGE, ()):
        if by_module[module].is_relative_to(src):
            for private in _taken_over(by_module[module], src):
                facades[private].add(module)
    hops = _reach(roots, importers, depth, facades)
    near = {module for module, far in hops.items() if not depth or far + 2 <= depth}
    # The conftests pytest loads for the tests: those of the two trees and the repository's own.
    conftests = [f for f in (*files, src.parent / "conftest.py") if f.name == "conftest.py"]
    units = [unit for conftest in conftests for unit in _units(conftest, src)]
    pending += [(a, d) for d, askers, _, imports in units if imports & near for a in askers]
    stood_for = _stood_for(pending, units, by_module, importers)
    tests_dirs = _tests_dirs(src)
    return sorted(
        test
        for module, test in by_module.items()
        if test.name.startswith("test_")
        and (module in hops or module in stood_for)
        and any(test.is_relative_to(tests_dir) for tests_dir in tests_dirs)
    )


def owned_tests(changed: list[Path], src: Path = SRC) -> list[Path]:
    """Return the test files among *changed* and those named for the modules in *changed*.

    No import hops: a changed ``src/kiss/a/b.py`` selects every
    ``test_b.py`` and ``test_b_*.py`` under ``src/kiss/tests`` and, where
    the checkout has the private features, under ``singularity/tests``,
    as a changed ``singularity/a/b.py`` does; a changed
    test file selects itself, and a module with no test named for it
    selects none (named on stderr, so the change can get one).  The
    tests a sub-agent runs on the files it changed in a tree it shares
    with siblings: the depth-1 closure of a core module is already
    hundreds of files, most of them the siblings' concern.

    Args:
        changed: The files the caller changed (absolute, or relative to
            the repo root); files outside *src* and the private package
            next to it, or not ``.py``, are ignored.
        src: The source root (default: the repository's ``src/``).
    """
    tests_dirs = _tests_dirs(src)
    all_tests = [f for d in tests_dirs for f in source_files(d) if f.name.startswith("test_")]
    by_resolved = {f.resolve(): f for f in all_tests}
    owned: set[Path] = set()
    for path in changed:
        resolved = path.resolve() if path.is_absolute() else (src.parent / path).resolve()
        if resolved.suffix != ".py" or not _base(resolved, src):
            continue
        if any(resolved.is_relative_to(tests_dir) for tests_dir in tests_dirs):
            if resolved in by_resolved:
                owned.add(by_resolved[resolved])
            continue
        stem = resolved.parent.name if resolved.name == "__init__.py" else resolved.stem
        named = [
            t for t in all_tests if t.stem == f"test_{stem}" or t.stem.startswith(f"test_{stem}_")
        ]
        if not named:
            print(f"no test module named for {path} (test_{stem}*.py)", file=sys.stderr)
        owned.update(named)
    return sorted(owned)


def changed_files() -> list[Path]:
    """Return the files changed against ``HEAD`` plus the untracked ones.

    ``[]`` outside git: no ``.git`` at the project root or above it.  Both
    listings name their paths from the project root (``git diff`` would
    name them from the top of the repository, which may be above it), as
    they are on disk (``-z``: unquoted, so a name that is not ASCII is a
    file too).  The listings are read as bytes and each name decoded as
    Python reads file names: one that is not UTF-8 stays that file, and
    so does one with a carriage return, which text mode would turn into
    a line feed.  A rename is listed under both names: the tests that
    still import the old one are the ones that break.

    Raises:
        OSError: When git cannot be started.
        subprocess.SubprocessError: When git times out or fails in the
            repository: no answer must not read as "nothing changed".
    """
    if not any((d / ".git").exists() for d in (PROJECT_ROOT, *PROJECT_ROOT.parents)):
        return []
    names: list[bytes] = []
    for command in (
        ["git", "diff", "--name-only", "-z", "--relative", "--no-renames", "HEAD"],
        ["git", "ls-files", "-z", "--others", "--exclude-standard"],
    ):
        done = subprocess.run(
            command, cwd=PROJECT_ROOT, capture_output=True, timeout=30, check=False,
        )
        if done.returncode:
            raise subprocess.SubprocessError(
                f"{' '.join(command)} failed: {os.fsdecode(done.stderr).strip()}"
            )
        names += done.stdout.split(b"\0")
    return [PROJECT_ROOT / os.fsdecode(name) for name in names if name]


DEFAULT_TEST_TIMEOUT_SECONDS = 600
"""The ``--timeout`` (pytest-timeout) every split command carries: a test
still running after it fails there instead of holding its split, and
the round waiting on the split, open.  ``pyproject.toml`` keeps
``timeout = 0`` for a plain ``uv run pytest``."""


def _sizes(tests: list[Path]) -> dict[Path, int]:
    """Return the bytes of each of *tests* that is still there, every file looked at once."""
    sizes: dict[Path, int] = {}
    for test in tests:
        try:
            sizes[test] = test.stat().st_size
        except OSError:  # a sibling removed it since it was selected
            continue
    return sizes


def split_commands(
    tests: list[Path], splits: int, root: Path = PROJECT_ROOT,
    durations: dict[str, float] | None = None, timeout: int = DEFAULT_TEST_TIMEOUT_SECONDS,
) -> list[str]:
    """Return at most *splits* ``uv run pytest`` commands over *tests*, balanced by duration.

    A test file weighs the seconds *durations* records for it; one with
    no record weighs its size times the median seconds per byte of the
    recorded files (its size alone when nothing is recorded, as the
    balance was before durations were kept; a file recorded as 0 s, or
    empty, says nothing of that rate).  The longest-weighing files
    are placed first, each into the lightest split so far, and of two as
    light into the one with fewer files, so that files which weigh
    nothing are spread too.  A file that a sibling removed since it was
    selected is left out: pytest refuses a whole command over one
    missing path.  Paths are in
    POSIX form and quoted as shell words: the commands run through the
    Bash tool, which is bash on Windows too, where a backslash would be
    eaten, and a space or a ``;`` in a path would end the argument.

    Args:
        tests: The test files to run.
        splits: The most commands to return (fewer when there are fewer tests).
        root: The repo root the paths are printed relative to.
        durations: Seconds by path relative to *root*
            (:func:`~kiss.scripts.durations.load_durations`).
        timeout: The per-test ``--timeout`` of every command; ``0`` leaves it out.
    """
    known = durations or {}
    sizes = _sizes(tests)
    seconds = {t: known.get(t.relative_to(root).as_posix()) for t in sizes}
    rates = [s / sizes[t] for t, s in seconds.items() if s and sizes[t]]
    rate = statistics.median(rates) if rates else 1.0
    weights = {t: s if s is not None else sizes[t] * rate for t, s in seconds.items()}
    buckets: list[list[Path]] = [[] for _ in range(max(1, min(splits, len(sizes))))]
    # The seconds and the files of each split so far.
    loads = [(0.0, 0)] * len(buckets)
    for test in sorted(sizes, key=lambda t: (-weights[t], t)):
        index = loads.index(min(loads))
        buckets[index].append(test)
        loads[index] = (loads[index][0] + weights[test], loads[index][1] + 1)
    flag = f"--timeout={timeout} " if timeout > 0 else ""
    return [
        f"uv run pytest -q -p no:cacheprovider {flag}"
        + shlex.join(t.relative_to(root).as_posix() for t in sorted(bucket))
        for bucket in buckets
        if bucket
    ]


def main(argv: list[str] | None = None) -> int:
    """Print the impacted test files, or the split pytest commands with ``--splits``."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "paths", nargs="*", help="changed files (default: git diff HEAD + untracked)"
    )
    parser.add_argument("--splits", type=int, default=0, help="print N pytest commands as JSON")
    parser.add_argument(
        "--depth", type=int, default=DEFAULT_DEPTH,
        help=f"import hops from a change to a test (default {DEFAULT_DEPTH}; 0 = unbounded)",
    )
    parser.add_argument(
        "--owned", action="store_true",
        help="only the given test files and the tests named for the given modules "
             "(test_<module>*.py), no import hops; needs paths",
    )
    parser.add_argument(
        "--timeout", type=int, default=DEFAULT_TEST_TIMEOUT_SECONDS,
        help=f"per-test timeout of each split (default {DEFAULT_TEST_TIMEOUT_SECONDS} s; 0 = none)",
    )
    args = parser.parse_args(argv)
    if args.owned and not args.paths:
        parser.error("--owned needs the files you changed: in a tree shared with siblings, "
                     "git diff holds their edits too")
    try:
        changed = [Path(p) for p in args.paths] or changed_files()
    except (OSError, subprocess.SubprocessError) as error:
        print(f"impacted-tests: cannot list the changed files: {error}", file=sys.stderr)
        return 1
    tests = owned_tests(changed) if args.owned else impacted_tests(changed, depth=args.depth)
    if args.splits:
        commands = split_commands(
            tests, args.splits, durations=load_durations(durations_path()), timeout=args.timeout,
        )
        print(json.dumps(commands))
    else:
        # Written as bytes, each name as the file system has it: a name
        # that is not UTF-8 is no text a strict stdout would encode.
        listing = "".join(f"{test.relative_to(PROJECT_ROOT).as_posix()}\n" for test in tests)
        sys.stdout.buffer.write(os.fsencode(listing))
    return 0


if __name__ == "__main__":
    sys.exit(main())

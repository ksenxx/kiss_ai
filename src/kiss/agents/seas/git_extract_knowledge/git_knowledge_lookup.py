# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Exact lookups over a knowledge store, each returning the text an agent reads.

The store of a source (``git_knowledge_store``) holds every file of the last
index run with its exact bytes, its definitions and the tables extracted
from it, and the history as commits and changes.  The functions here answer
from the store alone: none of them opens the source directory, so they work
when the checkout or the folder is gone (``git_knowledge_index.open_store``
finds the store by the path the source had or by the name of its memory).

A *path* argument names files of the last snapshot: one file, every file
below a directory, or the files matching a glob (:func:`glob_match`).  An
absolute path below the root the source had is accepted too.  The name of a
file may begin or end with white space, so a path is taken as it is given
first, and without the white space around it only when that names nothing.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from pathlib import Path

from kiss.agents.seas.git_extract_knowledge.git_knowledge_index import (
    SYMLINK_MODE,
    KnowledgeError,
    module_names,
    split_lines,
)
from kiss.agents.seas.git_extract_knowledge.git_knowledge_store import (
    DataTable,
    FileRow,
    KnowledgeStore,
    Page,
    Symbol,
)
from kiss.core.processes import child_environ

SQL_SECONDS = 20.0
"""Seconds a statement of :func:`sql` may run."""

GREP_SECONDS = 120.0
"""Seconds a search of :func:`grep` may run."""

READ_LINES = 2000
"""Lines :func:`read` returns when no range is asked."""

READ_CHARS = 1_000_000
"""Characters of file content one :func:`read` returns."""

GREP_LINE_CHARS = 400
"""Characters shown of a line :func:`grep` reports; a longer one is shown around the match."""

TREE_ENTRIES = 2000
"""Lines one :func:`tree` returns."""

OUTLINE_FILES = 100
"""Files one :func:`outline` describes."""

SYMBOL_LINES = 400
"""Source lines :func:`symbol` shows of one definition."""

SYMBOL_DEFINITIONS = 40
"""Definitions one :func:`symbol` shows."""

SQL_CELL_CHARS = 500
"""Characters shown of one value of a row :func:`sql` returns."""

LISTED = 50
"""Paths or names listed in one part of an answer; the rest is counted."""

_RANGE_RE = re.compile(r"(\d+)(?:\s*(-)\s*(\d+)?)?")
_PART_RE = re.compile(r" part (\d+)/\d+$")
_SQL_HELP = (
    "One read-only SELECT (or WITH ... SELECT) is run. Tables: files, symbols, imports, "
    "data_tables, pages, blocks, and one table per row of data_tables"
)


# ----- paths ----------------------------------------------------------------------


def glob_match(pattern: str, path: str) -> bool:
    """Whether the path glob *pattern* matches *path*.

    Name by name: ``*``, ``?`` and ``[...]`` match within one name as in a shell,
    a name ``**`` matches any number of directories, none included.  A pattern
    without a slash matches the file name in any directory.
    """
    names = pattern.split("/") if "/" in pattern else ["**", pattern]
    return _names_match(names, path.split("/"))


def _names_match(pattern: list[str], names: list[str]) -> bool:
    """Whether the names of a glob, *pattern*, match the names of a path, *names*."""
    if not pattern:
        return not names
    if pattern[0] == "**":
        return any(_names_match(pattern[1:], names[skip:]) for skip in range(len(names) + 1))
    return (
        bool(names) and fnmatchcase(names[0], pattern[0])
        and _names_match(pattern[1:], names[1:])
    )


def _is_glob(path: str) -> bool:
    """Whether *path* holds a character that makes it a glob."""
    return any(character in path for character in "*?[")


def _relative(store: KnowledgeStore, path: str) -> str:
    """*path* as the store names paths: below the root of the source, without a
    leading ``./`` or a slash at either end (``''``: the root itself)."""
    root = store.get_meta("repo").rstrip("/")
    if root and (path == root or path.startswith(root + "/")):
        path = path[len(root):]
    while path.startswith("./"):
        path = path[2:]
    path = path.strip("/")
    return "" if path == "." else path


def _spellings(store: KnowledgeStore, path: str) -> list[str]:
    """The names *path* can stand for (:func:`_relative`), in the order they are tried:
    the path as it is given, since the name of a file may begin or end with white
    space, then the path without the white space around it."""
    return list(dict.fromkeys([_relative(store, path), _relative(store, path.strip())]))


def _rows(store: KnowledgeStore, name: str) -> list[FileRow]:
    """The files of the last snapshot at or below *name*, else those the glob *name*
    matches."""
    rows = store.file_rows(under=name)
    if not rows and _is_glob(name):
        rows = [row for row in store.file_rows() if glob_match(name, row.path)]
    return rows


def _named(store: KnowledgeStore, path: str) -> tuple[str, list[FileRow]]:
    """``(name, files)`` of the first spelling of *path* (:func:`_spellings`) that names
    files of the last snapshot (:func:`select_files`); the last spelling and no file
    when none does."""
    names = _spellings(store, path)
    for name in names:
        rows = _rows(store, name)
        if rows:
            return name, rows
    return names[-1], []


def select_files(store: KnowledgeStore, path: str) -> list[FileRow]:
    """Return the files of the last snapshot that *path* names, in path order.

    Every file for an empty path; the file, or the files below the directory, of
    that name; else the files matching the glob (:func:`glob_match`).  *path* is
    taken as it is given, and only when that names nothing, without the white
    space around it.  An empty list when *path* names nothing.
    """
    return _named(store, path)[1]


def _files(store: KnowledgeStore, path: str) -> list[FileRow]:
    """The files *path* names (:func:`select_files`).

    Raises:
        KnowledgeError: When *path* names no file.
    """
    name, rows = _named(store, path)
    if rows:
        return rows
    known = store.file_rows()
    if not known:
        raise KnowledgeError("the store holds no files: index the source first")
    name = name.rsplit("/", 1)[-1].lower()
    near = [row.path for row in known if name in row.path.lower()][:10]
    hint = f"; similar paths: {', '.join(near)}" if near else "; tree lists the files"
    raise KnowledgeError(f"no file matches {path!r}{hint}")


def _listed(items: list[str], indent: str = "  ") -> list[str]:
    """The first :data:`LISTED` of *items*, one per line, and a line counting the rest."""
    lines = [f"{indent}{item}" for item in items[:LISTED]]
    if len(items) > LISTED:
        lines.append(f"{indent}… {len(items) - LISTED} more")
    return lines


def _clip(text: str, limit: int) -> str:
    """*text*, cut to *limit* characters with a mark when it is longer."""
    return text if len(text) <= limit else f"{text[:limit]} …"


def _table_line(table: DataTable) -> str:
    """One line that tells of a data table: its sql name, label, rows and columns."""
    columns = _clip(", ".join(f"{name} {kind}" for name, kind in table.columns), 2000)
    cut = "; only its first rows or columns are stored" if table.truncated else ""
    return f"sql table {table.name} ({table.label}): {table.rows} rows{cut}; columns: {columns}"


def _file_facts(row: FileRow) -> str:
    """The facts of the file *row* on one line: type, lines, size, state and page."""
    facts = [row.language or row.file_class, f"{row.lines} lines", f"{row.size} bytes"]
    if row.mode == SYMLINK_MODE:
        facts.append("symbolic link")
    if not row.stored:
        facts.append(f"not stored: {row.reason}")
    elif row.binary and row.file_class != "binary":
        facts.append("binary")
    facts.append(f"page {row.page}" if row.page else "no page")
    return ", ".join(facts)


# ----- read -----------------------------------------------------------------------


def _line_range(lines: str, total: int) -> tuple[int, int]:
    """The first and last line (1-based) that the range *lines* asks of a text of
    *total* lines: ``A-B``, ``A-`` (to the end), ``A`` (one line); the first
    :data:`READ_LINES` lines when empty.

    Raises:
        KnowledgeError: When *lines* is no such range or starts after the last line.
    """
    spec = lines.strip()
    if not spec:
        return 1, min(total, READ_LINES)
    match = _RANGE_RE.fullmatch(spec)
    try:
        first = last = int(match[1]) if match else 0
        if match and match[2]:  # ``A-B`` or ``A-``
            last = int(match[3]) if match[3] else max(total, first)
    except ValueError:  # more digits than Python converts to a number
        first = last = 0
    if first < 1 or last < first:
        raise KnowledgeError(f"lines must be 'A-B', 'A-' or 'A' with 1 <= A <= B, got {lines!r}")
    if first > total:
        raise KnowledgeError(f"the file has {total} lines; {lines!r} starts after the last one")
    return first, min(last, total)


def read(store: KnowledgeStore, path: str, lines: str = "") -> str:
    """Return the file at *path* as it was in the last snapshot, its lines numbered.

    The answer begins with the facts of the file (language, class, mode, size,
    blob, covering page, the sql tables extracted from it).  A text file follows
    as its exact lines, ``<number><tab><line>``; a file from which a text was
    extracted (a document, a notebook) as that text, announced as ``extracted
    text``; of any other binary file and of a file whose content is not stored, the
    answer says so.

    Args:
        store: The store of the source.
        path: One file.
        lines: ``A-B``, ``A-`` or ``A`` (1-based); empty: the first
            :data:`READ_LINES` lines.  At most :data:`READ_CHARS` characters are
            returned, and the answer names the lines left out.

    Raises:
        KnowledgeError: When *path* names no file or several, or *lines* is no
            range of the file.
    """
    _line_range(lines, sys.maxsize)  # what is no range is refused whatever the file holds
    rows = _files(store, path)
    if len(rows) > 1:
        names = ", ".join(row.path for row in rows[:20]) + (" …" if len(rows) > 20 else "")
        raise KnowledgeError(f"{path!r} names {len(rows)} files; read one of them: {names}")
    row = rows[0]
    out = [
        f"file: {row.path}",
        f"language: {row.language or 'unknown'}; class: {row.file_class}; mode: {row.mode}; "
        f"size: {row.size} bytes; lines: {row.lines}",
        f"blob: {row.sha or '(none)'}; page: {row.page or '(none)'}",
    ]
    if row.mode == SYMLINK_MODE:
        out.append("symbolic link: its content is the path it points to")
    if row.reason and row.stored:
        out.append(f"note: {row.reason}")
    out.extend(_table_line(table) for table in store.data_tables(row.path))
    text = store.text_of(row)
    if text is None:
        out.append(
            "content: binary, no text to show; export writes the exact bytes" if row.stored
            else f"content: not stored ({row.reason})"
        )
        return "\n".join(out)
    content = split_lines(text)
    if not content:
        return "\n".join([*out, "lines: none (the file is empty)"])
    if "\r\n" in text:
        out.append("line endings: CRLF (the lines are shown without the carriage return)")
    first, last = _line_range(lines, len(content))
    shown: list[str] = []
    used = 0
    for number in range(first, last + 1):
        line = content[number - 1]
        if shown and used + len(line) > READ_CHARS:
            break
        if len(line) > READ_CHARS:
            line = (
                f"{line[:READ_CHARS]} … (line cut: {READ_CHARS} of {len(line)} characters; "
                "export the file for all of it)"
            )
        shown.append(f"{number:>6}\t{line}")
        used += len(line)
    end = first + len(shown) - 1
    out.append(
        f"{'extracted text, ' if row.extracted else ''}lines {first}-{end} of {len(content)}:"
    )
    out.extend(shown)
    if end < last or (not lines.strip() and end < len(content)):
        more = min(len(content), end + READ_LINES)
        out.append(
            f"… not shown: lines {end + 1}-{len(content)}; read on with lines='{end + 1}-{more}'"
        )
    return "\n".join(out)


# ----- grep -----------------------------------------------------------------------


def _match_lines(regex: re.Pattern[str], text: str) -> Iterator[tuple[int, int, int]]:
    """Yield ``(line number, start of the line, start of the match)`` for every line of
    *text* on which a match of *regex* starts, once per line.  The end of a text that
    ends with a newline is on no line: a match there (``^$``, ``\\Z``) is none."""
    number = 1
    counted = position = 0
    while position < len(text):
        match = regex.search(text, position)
        if match is None or (match.start() == len(text) and text.endswith("\n")):
            return
        at = match.start()
        number += text.count("\n", counted, at)
        counted = at
        yield number, text.rfind("\n", 0, at) + 1, at
        position = text.find("\n", at) + 1
        if not position:  # the match is on the last line
            return


def _around(line: str, column: int) -> str:
    """*line*, or the :data:`GREP_LINE_CHARS` characters of it around *column* when it
    is longer."""
    if len(line) <= GREP_LINE_CHARS:
        return line
    begin = max(0, min(column - GREP_LINE_CHARS // 4, len(line) - GREP_LINE_CHARS))
    end = begin + GREP_LINE_CHARS
    return ("… " if begin else "") + line[begin:end] + (" …" if end < len(line) else "")


def _grep_lines(
    path: str, text: str, kept: list[tuple[int, int, int]], context: int,
) -> list[str]:
    """The answer lines of the matches *kept* of one file (:func:`_match_lines`):
    ``path:line:text`` per match and, with *context*, ``path-line-text`` for the lines
    around it, the groups parted by ``--``."""
    if not context:
        lines = []
        for number, start, at in kept:
            end = text.find("\n", start)
            line = text[start:end if end >= 0 else len(text)]
            lines.append(f"{path}:{number}:{_around(line, at - start)}")
        return lines
    content = split_lines(text)
    columns = {number: at - start for number, start, at in kept}
    wanted = sorted({
        near for number in columns
        for near in range(max(1, number - context), min(len(content), number + context) + 1)
    })
    lines = []
    for index, number in enumerate(wanted):
        if index and number > wanted[index - 1] + 1:
            lines.append("--")
        mark = ":" if number in columns else "-"
        lines.append(
            f"{path}{mark}{number}{mark}{_around(content[number - 1], columns.get(number, 0))}"
        )
    return lines


def grep(
    store: KnowledgeStore, pattern: str, path: str = "", ignore_case: bool = False,
    context: int = 0, limit: int = 200, count: bool = False,
) -> str:
    """Search the text of every file of the last snapshot for a regular expression.

    The search is exhaustive: it reads the stored text of every file *path* names
    (every file when empty), of a document or a notebook the text extracted from it,
    not an index of words.  A line is reported once, on a match that starts on it:
    ``path:line:text``; with *context*, the lines around it follow as
    ``path-line-text``.  The answer always ends with
    ``N matches in M files (shown K)``, whose totals are exact whatever the limit.

    The search runs in a process of its own, which is stopped after
    :data:`GREP_SECONDS`: a pattern that backtracks for minutes holds the
    interpreter, and no thread of this process could stop it.

    Args:
        store: The store of the source.
        pattern: A Python regular expression; ``^`` and ``$`` match at every line.
        path: The files searched (file, directory or glob).
        ignore_case: Whether letters match in either case.
        context: Lines shown before and after each matching line.
        limit: Most matching lines shown (with *count*: most files listed).
        count: Whether to list ``path:matches`` per file instead of the lines.

    Raises:
        KnowledgeError: When *pattern* is empty or no regular expression, *path*
            names no file, *context* or *limit* is negative, or the search was
            stopped.
    """
    if not pattern:
        raise KnowledgeError("grep needs a pattern")
    if context < 0 or limit < 0:
        raise KnowledgeError("context and limit cannot be negative")
    flags = re.MULTILINE | (re.IGNORECASE if ignore_case else 0)
    try:
        re.compile(pattern, flags)
    # A repeat count or a nesting beyond what ``re`` takes is not its ``re.error``.
    except (re.error, OverflowError, RecursionError, ValueError) as exc:
        raise KnowledgeError(f"{pattern!r} is no regular expression: {exc}") from exc
    _files(store, path)  # raises when the path names no file
    search = {
        "store": str(store.path), "pattern": pattern, "flags": int(flags), "path": path,
        "context": context, "limit": limit, "count": count,
    }
    # The child imports this module from where this process found it.
    env = {**child_environ(), "PYTHONPATH": os.pathsep.join(filter(None, sys.path))}
    try:
        child = subprocess.run(
            [sys.executable, "-m", __name__], input=json.dumps(search).encode(),
            capture_output=True, timeout=GREP_SECONDS, env=env, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise KnowledgeError(
            f"grep was stopped after {GREP_SECONDS:g} s: simplify the pattern or name a path"
        ) from exc
    if child.returncode:
        error = child.stderr.decode(errors="replace").strip()[-2000:]
        raise KnowledgeError(f"grep failed (exit {child.returncode}): {error}")
    return child.stdout.decode()


def _search(
    store: KnowledgeStore, regex: re.Pattern[str], rows: list[FileRow], context: int,
    limit: int, count: bool,
) -> str:
    """Search the text of the files *rows* for *regex* and return the answer of
    :func:`grep`, whose other arguments the rest are."""
    out: list[str] = []
    matches = files = shown = 0
    for row, text in store.iter_texts(rows):
        text = text.replace("\r\n", "\n")
        kept: list[tuple[int, int, int]] = []
        found = 0
        for hit in _match_lines(regex, text):
            found += 1
            if not count and shown + len(kept) < limit:
                kept.append(hit)
        if not found:
            continue
        matches += found
        files += 1
        if count and files <= limit:
            out.append(f"{row.path}:{found}")
            shown += found
        elif kept:
            if context and out:
                out.append("--")
            out.extend(_grep_lines(row.path, text, kept, context))
            shown += len(kept)
    unstored = sum(not row.stored for row in rows)
    if unstored:
        out.append(f"not searched: {unstored} files whose content is not stored")
    out.append(f"{matches} matches in {files} files (shown {shown})")
    return "\n".join(out)


def _grep_child() -> None:
    """The process :func:`grep` starts: read the search from stdin and print its answer."""
    search = json.load(sys.stdin)
    store = KnowledgeStore(search["store"])
    answer = _search(
        store, re.compile(search["pattern"], search["flags"]), _files(store, search["path"]),
        search["context"], search["limit"], search["count"],
    )
    sys.stdout.buffer.write(answer.encode())


# ----- tree, outline, symbol ----------------------------------------------------------


@dataclass
class _Directory:
    """A directory :func:`tree` draws, with the totals of the files below it."""

    directories: dict[str, _Directory] = field(default_factory=dict)
    files: list[tuple[str, FileRow]] = field(default_factory=list)
    count: int = 0
    size: int = 0
    lines: int = 0


def _totals(directory: _Directory) -> str:
    """The totals of *directory* on one line."""
    return f"{directory.count} files, {directory.lines} lines, {directory.size} bytes"


def _add(root: _Directory, path: str, row: FileRow) -> None:
    """Add the file *row*, which is at *path* below *root*, to the tree of *root*."""
    *directories, name = path.split("/")
    above = [root]
    for directory in directories:
        above.append(above[-1].directories.setdefault(directory, _Directory()))
    for node in above:
        node.count += 1
        node.size += row.size
        node.lines += row.lines
    above[-1].files.append((name, row))


def _draw(directory: _Directory, indent: str, depth: int, out: list[str]) -> None:
    """Append the entries of *directory* to *out*, its directories first, *depth*
    levels deep, until *out* holds :data:`TREE_ENTRIES` lines."""
    for name, child in sorted(directory.directories.items()):
        if len(out) > TREE_ENTRIES:
            return
        out.append(f"{indent}{name}/  {_totals(child)}")
        if depth > 1:
            _draw(child, indent + "  ", depth - 1, out)
    out.extend(f"{indent}{name}  {_file_facts(row)}" for name, row in directory.files)


def tree(store: KnowledgeStore, path: str = "", depth: int = 2) -> str:
    """List the directories and files below *path* in the last snapshot.

    A directory is drawn *depth* levels deep, each directory with the number, the
    lines and the bytes of the files below it, each file with its language (or
    class), lines, size, whether it is binary or not stored, and the memory page
    that covers it.  A glob lists the files it matches, with their whole paths.

    Args:
        store: The store of the source.
        path: A directory (empty: the root), a file or a glob.
        depth: Levels of directories drawn, at least 1.

    Raises:
        KnowledgeError: When *path* names no file or *depth* is below 1.
    """
    if depth < 1:
        raise KnowledgeError("depth must be at least 1")
    base, rows = _named(store, path)
    if not rows:
        _files(store, path)  # raises: the path names no file
    below = f"{base}/" if base else ""
    if not all(row.path.startswith(below) for row in rows):  # one file, or a glob's matches
        out = [f"{row.path}  {_file_facts(row)}" for row in rows]
    else:
        root = _Directory()
        for row in rows:
            _add(root, row.path[len(below):], row)
        out = [f"{base or '.'}/  {_totals(root)}"]
        _draw(root, "  ", depth, out)
    if len(out) > TREE_ENTRIES:
        out[TREE_ENTRIES:] = [
            f"… cut after {TREE_ENTRIES} lines: name a directory below or lower the depth"
        ]
    return "\n".join(out)


def outline(store: KnowledgeStore, path: str) -> str:
    """Return the outline of the file at *path*, or of every file *path* names.

    Per file: its facts, the modules it imports, the files that import it (Python),
    the sql tables extracted from it, and its definitions in line order as
    ``kind qualified-name  signature  lines a-b  first docstring line``, each
    indented below the definition it is in.

    Args:
        store: The store of the source.
        path: A file, a directory or a glob; at most :data:`OUTLINE_FILES` files
            are described.

    Raises:
        KnowledgeError: When *path* names no file.
    """
    rows = _files(store, path)
    out: list[str] = []
    for row in rows[:OUTLINE_FILES]:
        out.append(f"{row.path}  {_file_facts(row)}")
        imports = store.imports_of(row.path)
        if imports:
            out.append("  imports: " + ", ".join(imports))
        if row.language == "Python":
            importers = store.importers_of(module_names(row.path))
            users = [user for user in importers if user != row.path]
            if users:
                out.append(f"  imported by ({len(users)}): " + ", ".join(users[:LISTED]))
        out.extend(f"  {_table_line(table)}" for table in store.data_tables(row.path))
        around: list[Symbol] = []  # the definitions the current one is in, outermost first
        for found in store.symbols_of(row.path):
            # One that starts on the same line is beside it (``a, b = 1, 2``), not in it.
            while around and not around[-1].line < found.line <= around[-1].end_line:
                around.pop()
            indent = "  " * (len(around) + 1)
            around.append(found)
            doc = f"  {found.doc}" if found.doc else ""
            out.append(
                f"{indent}{found.kind} {found.qualname}  {found.signature}  "
                f"lines {found.line}-{found.end_line}{doc}"
            )
    if len(rows) > OUTLINE_FILES:
        out.append(f"… {len(rows) - OUTLINE_FILES} more files: name a directory below")
    return "\n".join(out)


def symbol(store: KnowledgeStore, name: str, path: str = "") -> str:
    """Return every definition called *name*, each with its whole source.

    *name* is a plain name (``deposit``) or a qualified one (``Ledger.deposit``); a
    heading of a document is a definition too, whose source is its section.  Each
    definition is shown as ``path:first-last  kind qualified-name  signature`` and
    its numbered lines (:data:`SYMBOL_LINES` at most).  When nothing is called
    *name*, the answer says so and lists the definitions whose name contains it.

    Args:
        store: The store of the source.
        name: The name.
        path: Restrict to the files it names (file, directory or glob).

    Raises:
        KnowledgeError: When *name* is empty or *path* names no file.
    """
    name = name.strip()
    if not name:
        raise KnowledgeError("symbol needs a name")
    found = store.symbols_named(name)
    if _relative(store, path):
        within = {row.path for row in _files(store, path)}
        found = [definition for definition in found if definition.path in within]
    if not found:
        similar = [
            f"{near.kind} {near.qualname}  {near.path}:{near.line}"
            for near in store.symbols_like(name, LISTED)
        ]
        hint = "; names that contain it:\n" + "\n".join(_listed(similar)) if similar else ""
        return f"no definition is called {name!r}{hint}"
    out = [f"{len(found)} definitions of {name}"]
    content: list[str] = []
    read_path = ""
    for definition in found[:SYMBOL_DEFINITIONS]:
        if definition.path != read_path:
            read_path = definition.path
            row = store.file_row(read_path)
            content = split_lines((store.text_of(row) if row else None) or "")
        last = min(definition.end_line, definition.line + SYMBOL_LINES - 1, len(content))
        out.append(
            f"\n{definition.path}:{definition.line}-{definition.end_line}  {definition.kind} "
            f"{definition.qualname}  {definition.signature}"
        )
        out.extend(
            f"{number:>6}\t{content[number - 1]}" for number in range(definition.line, last + 1)
        )
        if last < definition.end_line:
            out.append(
                f"… not shown: lines {last + 1}-{definition.end_line}; read them with read"
            )
    if len(found) > SYMBOL_DEFINITIONS:
        out.append(f"\n… {len(found) - SYMBOL_DEFINITIONS} more definitions: name a path")
    return "\n".join(out)


# ----- history --------------------------------------------------------------------


def _commit_date(head: str) -> tuple[datetime, str, str]:
    """``(time, date as written, author)`` of the commit whose block begins with *head*
    (the earliest time when the date cannot be read)."""
    fields: dict[str, str] = {}
    for line in head.split("\n")[1:3]:
        name, _, value = line.partition(": ")
        fields[name] = value
    date = fields.get("date", "")
    try:
        moment = datetime.fromisoformat(date).astimezone(UTC)
    except (ValueError, OverflowError):
        moment = datetime.min.replace(tzinfo=UTC)
    return moment, date, fields.get("author", "").partition(" <")[0]


def _changed(store: KnowledgeStore, path: str) -> tuple[str, list[tuple[str, str, str]]]:
    """``(name, changes)`` of the first spelling of *path* (:func:`_spellings`) that is
    the whole source (``''``, without its changes), that a commit touched or that names
    files of the last snapshot (one that no commit holds yet has no history, and does
    not get the one of the next spelling): the ``(commit, path, title)`` of the
    ``change`` blocks at or below that name, else of those the glob matches.  The last
    spelling and no change when none is."""
    names = _spellings(store, path)
    for name in names:
        changes = store.changes(name) if name else []
        if not changes and _is_glob(name):
            changes = [change for change in store.changes() if glob_match(name, change[1])]
        if changes or not name or _rows(store, name):
            return name, changes
    return names[-1], []


def history(store: KnowledgeStore, path: str = "", limit: int = 30) -> str:
    """List the commits (of a plain folder: the snapshots) that touch *path*, newest
    first by author date.

    Each commit is one line, ``id  date  author  subject``; when *path* is given,
    the files it changed there follow with their added and deleted lines.  The
    patch of a file in a commit is the block ``change:<id>:<path>``.  *path* may
    name files that no longer exist: the history remembers them.

    Args:
        store: The store of the source.
        path: A file, a directory or a glob; empty: the whole source.
        limit: Most commits listed, at least 1.

    Raises:
        KnowledgeError: When *limit* is below 1, or no commit touches *path* and no
            file is at *path*.
    """
    if limit < 1:
        raise KnowledgeError("limit must be at least 1")
    base, changes = _changed(store, path)
    touched: dict[str, list[str]] = {}
    if base and not changes:
        _files(store, path)  # raises when nothing is at the path either
    for commit, _, title in changes:
        part = _PART_RE.search(title)
        if part is None or part[1] == "1":  # a long patch continues in more blocks
            touched.setdefault(commit, []).append(_PART_RE.sub("", title).partition(" ")[2])
    commits = []
    for commit, title, head in store.commit_heads():
        if not base or commit in touched:
            moment, date, author = _commit_date(head)
            commits.append((moment, commit, date, author, title.partition(" ")[2]))
    commits.sort(reverse=True)
    out = []
    for _, commit, date, author, subject in commits[:limit]:
        out.append(f"{commit}  {date}  {author}  {subject}")
        out.extend(_listed(touched.get(commit, []), "    "))
    what = "commits" if store.get_meta("kind") != "folder" else "snapshots"
    out.append(
        f"{len(commits)} {what} touch {base or 'the source'} (shown {min(limit, len(commits))})"
    )
    return "\n".join(out)


# ----- sql ------------------------------------------------------------------------


def _cell(value: object) -> str:
    """*value* of an sql row as one field of a tab-separated line."""
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    text = str(value).replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n")
    return _clip(text.replace("\r", "\\r"), SQL_CELL_CHARS)


def sql(store: KnowledgeStore, query: str, limit: int = 200) -> str:
    """Run one read-only ``SELECT`` over the tables of the store and return its rows.

    The tables: one ``t_<n>`` per table extracted from a data file (``data_tables``
    names its file, label and columns), ``files``, ``symbols``, ``imports``,
    ``pages`` and ``blocks``.  The statement runs on a read-only connection that
    refuses everything but reading, and is interrupted after :data:`SQL_SECONDS`.

    Args:
        store: The store of the source.
        query: The statement.
        limit: Most rows returned, at least 1; the answer says when there are more.

    Returns:
        The column names and the rows as tab-separated lines (``NULL`` for no value,
        tabs and newlines inside a value escaped), then the number of rows, then a
        note for each table that the statement reads (through a view or a sub-select
        too) and that holds only a part of its file.

    Raises:
        KnowledgeError: When the statement is refused, wrong or interrupted, or
            *limit* is below 1.
    """
    if limit < 1:
        raise KnowledgeError("limit must be at least 1")
    try:
        columns, rows, more, read = store.select(query, limit, SQL_SECONDS)
    except (sqlite3.Error, sqlite3.Warning) as exc:
        tables = ", ".join(
            f"{table.name} = {table.path} ({table.label})" for table in store.data_tables()[:LISTED]
        )
        stopped = f"stopped after {SQL_SECONDS:g} s" if "interrupted" in str(exc) else ""
        raise KnowledgeError(
            f"sql failed: {stopped or exc}. {_SQL_HELP}: {tables or 'none yet'}"
        ) from exc
    out = ["\t".join(columns)]
    out.extend("\t".join(_cell(value) for value in row) for row in rows)
    out.append(
        f"{len(rows)} rows" + ("; there are more: raise limit or narrow the query" if more else "")
    )
    out.extend(
        f"note: {table.name} holds only the first rows or columns of {table.label} in "
        f"{table.path}, which has {table.rows} rows: export the file for all of them"
        for table in store.data_tables()
        if table.truncated and table.name in read
    )
    return "\n".join(out)


# ----- export ---------------------------------------------------------------------


def _export_file(
    dest: Path, memory: Path, row: FileRow, data: bytes, made: set[Path],
) -> str:
    """Write the file *row* with the content *data* below *dest*.

    No link is followed on the way: a directory of the path that is a link in
    *dest* stops the file, and a link or file in its place is replaced.  A file
    whose place is inside the memory directory is refused before any directory is
    made for it.

    Args:
        dest: The destination directory (resolved).
        memory: The memory directory, into which nothing is written.
        row: The file.
        data: Its bytes (of a symbolic link: its target).
        made: The directories made so far, added to.

    Returns:
        ``''``, or why the file was not written.
    """
    parts = row.path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return "its path is not a plain relative path"
    place = dest.joinpath(*parts[:-1])
    if place == memory or memory in place.parents:
        return "its place is inside the memory directory"
    directory = dest
    try:
        for part in parts[:-1]:
            directory = directory / part
            if directory not in made:
                if directory.is_symlink():
                    return f"{directory} is a link"
                directory.mkdir(exist_ok=True)
                made.add(directory)
        target = directory / parts[-1]
        if target.is_symlink() or target.is_file():
            target.unlink()
        if row.mode == SYMLINK_MODE:
            os.symlink(os.fsdecode(data), target)
        else:
            target.write_bytes(data)
            target.chmod(0o755 if row.mode == "100755" else 0o644)
    except OSError as exc:
        return exc.strerror or str(exc)
    return ""


def export(store: KnowledgeStore, dest: str, path: str = "") -> str:
    """Write the stored files below the directory *dest*, byte for byte.

    Every file *path* names (every file when empty) is written at its path below
    *dest* with its exact bytes; an executable file is made executable and a
    symbolic link is made a link to the same target.  Nothing is written outside
    *dest*, and nothing into the memory directory of the source.  The answer names
    the files that were not written: those whose content is not stored, and those
    whose place in *dest* is taken by a link or a directory.

    Args:
        store: The store of the source.
        dest: Absolute path of the directory to write into, taken as it is given (a
            space that ends it is part of the name); made when missing.
        path: The files exported (file, directory or glob).

    Raises:
        KnowledgeError: When *dest* is relative (as a ``~user`` whose home directory is
            not known), has a NUL character, is no directory, or is the memory directory
            or inside it, or *path* names no file.
    """
    target = Path(os.path.expanduser(dest))
    if "\0" in dest or not target.is_absolute():
        raise KnowledgeError(f"{dest!r} is not the absolute path of a directory")
    target = target.resolve()
    memory = store.path.parent.resolve()
    if target == memory or memory in target.parents:
        raise KnowledgeError(f"{dest!r} is inside the memory directory {memory}: export elsewhere")
    rows = _files(store, path)
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise KnowledgeError(f"{dest!r} is no directory: {exc.strerror or exc}") from exc
    written = size = 0
    left: list[str] = []
    made: set[Path] = set()
    for row in rows:
        data = store.blob(row.sha) if row.stored else None
        problem = (
            f"not stored: {row.reason}" if data is None
            else _export_file(target, memory, row, data, made)
        )
        if problem:
            left.append(f"{row.path} ({problem})")
        else:
            written += 1
            size += row.size
    out = [f"exported {written} files ({size} bytes) to {target}"]
    if left:
        out.append(f"not exported: {len(left)} files")
        out.extend(_listed(left))
    return "\n".join(out)


# ----- coverage -------------------------------------------------------------------


def source_digest(store: KnowledgeStore, sources: str) -> str:
    """Return a digest of the files that *sources* names, as they are in the last snapshot.

    *sources* is a comma-separated list of paths (files, directories, globs).  The
    digest is another when one of the files changed, appeared or went away: a
    curated page that records it in its ledger entry (``Page.digest``, with
    *sources* as ``Page.source``) is found stale by :func:`coverage` from then on.
    """
    digest = hashlib.sha1()
    for source in sorted(part.strip() for part in sources.split(",") if part.strip()):
        digest.update(f"{source}\0".encode())
        for row in select_files(store, source):
            digest.update(f"{row.path}\0{row.sha}\n".encode())
    return digest.hexdigest()


def _stale(store: KnowledgeStore, pages: list[Page], rows: list[FileRow]) -> list[str]:
    """One line per page of *pages* whose source is gone or changed: a ``file`` page
    whose file is no longer among *rows*, a ``dir`` page whose directory holds no
    file, a ``curated`` page whose declared sources have another digest than recorded
    (:func:`source_digest`)."""
    paths = {row.path for row in rows}
    directories = {"", "."}
    for path in paths:
        parts = path.split("/")[:-1]
        directories.update("/".join(parts[:depth]) for depth in range(1, len(parts) + 1))
    stale = []
    for page in pages:
        if page.family == "file" and page.source not in paths:
            stale.append(f"{page.name} (its file {page.source} is gone)")
        elif page.family == "dir" and page.source.strip("/") not in directories:
            stale.append(f"{page.name} (its directory {page.source} is gone)")
        elif (
            page.family == "curated" and page.digest and page.source
            and source_digest(store, page.source) != page.digest
        ):
            stale.append(f"{page.name} (its sources changed: {page.source})")
    return stale


def _counted(counts: Counter[str]) -> str:
    """*counts* on one line, the most frequent first (``none`` when empty)."""
    return ", ".join(f"{name} {count}" for name, count in counts.most_common()) or "none"


def coverage(store: KnowledgeStore) -> str:
    """Report how completely the store and the memory pages cover the source.

    The files of the last snapshot by class; how many are stored, and each file
    that is not with the reason; the files whose content is stored but not indexed
    as text, by reason; the data tables; the memory pages by family; the files no
    page covers; and the pages that are stale (:func:`_stale`).
    """
    rows = store.file_rows()
    kind = store.get_meta("kind") or "git"
    head = "snapshot" if kind == "folder" else "HEAD"
    classes = Counter(row.file_class for row in rows)
    unstored = [f"{row.path} ({row.reason})" for row in rows if not row.stored]
    reasons = Counter(row.reason for row in rows if row.stored and row.reason)
    tables = store.data_tables()
    pages = store.pages()
    families = Counter(page.family for page in pages)
    uncovered = [row.path for row in rows if not row.page]
    stale = _stale(store, pages, rows)
    out = [
        f"source: {store.get_meta('repo') or '(unknown)'} ({kind}); {head} "
        f"{store.get_meta('head') or '(none)'}; indexed {store.get_meta('indexed_at') or 'never'}",
        f"files: {len(rows)}, {sum(row.size for row in rows)} bytes, "
        f"{sum(row.lines for row in rows)} lines",
        "by class: " + _counted(classes),
        f"stored: {len(rows) - len(unstored)}; not stored: {len(unstored)}",
        *_listed(unstored),
        "stored without indexed text: " + _counted(reasons),
        f"data tables: {len(tables)} from {len({table.path for table in tables})} files",
        f"pages: {len(pages)}" + "".join(
            f", {family} {count}" for family, count in sorted(families.items())
        ),
        f"files without a page: {len(uncovered)}",
        *_listed(uncovered),
        f"stale pages: {len(stale)}",
        *_listed(stale),
    ]
    if store.get_meta("unfinished"):
        out.append("warning: the last index run did not finish; index the source again")
    return "\n".join(out)


if __name__ == "__main__":
    _grep_child()

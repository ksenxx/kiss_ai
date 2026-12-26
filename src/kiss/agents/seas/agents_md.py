# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The user's standing instructions in ``~/.kiss/AGENTS.md``.

``RelentlessAgent.perform_task`` appends the whole of
``$KISS_HOME/AGENTS.md`` (``~/.kiss/AGENTS.md`` by default) to the
system prompt of every Sorcar task, so a line written there is an
instruction the agent follows in every later task.  This module is the
storage layer shared by the ``/remember`` and ``/forget`` agents
(:mod:`kiss.agents.seas.remember.remember_sea`, :mod:`kiss.agents.seas.forget.forget_sea`):
each instruction is one Markdown bullet line (``- <instruction>``), the
file is created with a short heading on first use, and any other text
the user wrote in the file by hand is left byte for byte as it was
(undecodable bytes and whatever line endings each line has included).
Every update runs under an inter-process lock (``AGENTS.md.lock``
beside the file), so two tasks remembering at once cannot lose each
other's line, and the new content is moved into place atomically, so a
task reading the file for its system prompt never sees it half-written.
"""

from __future__ import annotations

import re
from pathlib import Path

from kiss.core.config import agents_md_path
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.utils import atomic_write_bytes, atomic_write_text, read_bytes_if_file

HEADER = ["# User instructions", ""]
"""The lines written above the first bullet when ``/remember`` creates the file."""

# The run of spaces after the marker is possessive: a marker with nothing but
# spaces behind it is then refused in one pass, not once from each space.
_BULLET = re.compile(r"^\s*[-*+]\s++(.*\S)\s*$")
_LEADING_MARKERS = re.compile(r"^(?:[-*+](?:\s+|$))+")


def normalize(instruction: str) -> str:
    """Return *instruction* as one line: whitespace collapsed, bullet markers dropped.

    Args:
        instruction: The text the user typed after ``/remember`` or ``/forget``,
            or the text of a stored bullet line.

    Returns:
        The single-line instruction text, or ``""`` when nothing but
        whitespace and bullet markers was given.
    """
    text = " ".join(instruction.split())
    return _LEADING_MARKERS.sub("", text)


def _key(instruction: str) -> str:
    """Return the comparison key of an instruction: normalized and case-folded."""
    return normalize(instruction).casefold()


def _read_lines(path: Path) -> list[str]:
    """Return the file's lines, each with its own line terminator.

    Every byte of the file is in exactly one returned line: undecodable
    bytes survive as surrogate escapes and terminators are kept as they
    are (``\\n``, ``\\r\\n`` or ``\\r``, mixed or missing on the last
    line), so :func:`_write_lines` puts unchanged lines back byte for
    byte.  No file (:func:`~kiss.core.utils.read_bytes_if_file`) reads as
    no lines.
    """
    text = (read_bytes_if_file(path) or b"").decode("utf-8", errors="surrogateescape")
    return text.splitlines(keepends=True)


def _terminator(line: str) -> str:
    """Return the line terminator ending *line* (``""`` when it has none)."""
    return line[len(line.rstrip("\r\n")):]


def _newline(lines: list[str]) -> str:
    """Return the terminator new lines should use: the file's last one, else ``\\n``."""
    for line in reversed(lines):
        if _terminator(line):
            return _terminator(line)
    return "\n"


def _write_lines(path: Path, lines: list[str]) -> None:
    """Replace the file's content with *lines* (terminators included) atomically.

    The text is staged in a sibling file and moved over the real one
    (:func:`atomic_write_text`), so a task reading ``AGENTS.md`` for its
    system prompt at the same moment sees either the old or the new
    content, never a truncated file.  On Windows the move waits out a
    reader that has the file open at that instant, which would otherwise
    fail the whole ``/remember`` with a sharing violation, and it leaves
    the file without its name for a moment (261 ms were seen on a loaded
    machine): a reader waits that out only while it finds the staged
    file under the name :func:`atomic_write_text` gives it
    (:func:`read_bytes_waiting_for_writer`).  The file is created
    readable like any file the user writes, and a link at *path* is
    replaced, not followed.
    """
    atomic_write_text(
        path, "".join(lines), create_mode=0o666, errors="surrogateescape", follow_symlink=False
    )


def _bullet_text(line: str) -> str | None:
    """Return the text of a bullet *line*, or ``None`` when it is not a bullet."""
    match = _BULLET.match(line.rstrip("\r\n"))
    return match.group(1) if match else None


def _instructions(lines: list[str]) -> list[str]:
    """Return the text of every bullet line in *lines*, in order."""
    return [text for text in map(_bullet_text, lines) if text is not None]


def read_instructions() -> list[str]:
    """Return the instructions stored in the file: every bullet line's text, in order."""
    return _instructions(_read_lines(agents_md_path()))


def _format_list(instructions: list[str], path: Path) -> str:
    """Return *instructions* numbered one per line, or a sentence when empty."""
    if not instructions:
        return f"No instructions are stored in {path}."
    return "\n".join(f"{i}. {text}" for i, text in enumerate(instructions, 1))


def list_instructions() -> str:
    """List the standing instructions currently stored in ~/.kiss/AGENTS.md.

    Returns:
        One numbered line per instruction, exactly as stored, or a
        sentence saying the file holds no instructions.
    """
    return _format_list(read_instructions(), agents_md_path())


def _edit(old: str, new: str, backup: Path | None = None) -> str:
    """Delete the bullet line(s) whose text equals *old* and append the bullet *new*.

    Either text may be empty (nothing to delete, nothing to append); both
    are normalized.  The file is read once and written once under its
    lock, so the two changes are one: when no stored instruction matches
    *old* the file stays as it is, *new* included.  With *backup*, a
    path where no file is yet, the file is first copied there as this
    edit found it, under the same lock and in one step: the copy holds
    what the edit removes, whoever wrote it and however late.

    Returns:
        What was forgotten, then what was remembered (or that it already
        is); or the error naming the instructions that are stored.
    """
    path = agents_md_path()
    reports = []
    with exclusive_file_lock(path.with_name(path.name + ".lock")):
        lines = _read_lines(path)
        if old:
            kept = []
            removed = []
            for line in lines:
                stored = _bullet_text(line)
                if stored is not None and _key(stored) == old.casefold():
                    removed.append(stored)
                else:
                    kept.append(line)
            if not removed:
                return (
                    f"Error: no instruction in {path} matches: {old}\n"
                    f"Stored instructions:\n{_format_list(_instructions(lines), path)}"
                )
            lines = kept
            reports.append(f"Forgot from {path}: {removed[0]}")
        if new and any(_key(existing) == new.casefold() for existing in _instructions(lines)):
            reports.append(f"Already remembered in {path}: {new}")
            new = ""
        if new:
            newline = _newline(lines)
            if not lines:
                lines = [f"{line}{newline}" for line in HEADER]
            elif not _terminator(lines[-1]):
                lines[-1] += newline  # the bullet must start on a line of its own
            lines.append(f"- {new}{newline}")
            reports.append(f"Remembered in {path}: {new}")
        if old or new:
            if backup is not None and path.is_file() and not backup.exists():
                backup.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_bytes(backup, path.read_bytes())
            _write_lines(path, lines)
    return " ".join(reports)


def add_instruction(instruction: str, backup: Path | None = None) -> str:
    """Append *instruction* as a bullet line to the file.

    Args:
        instruction: The instruction text; collapsed to one line.
        backup: Where to copy the file before it changes, unless a file
            is there already (see :func:`_edit`).

    Returns:
        A one-line report: added, already present, or rejected as empty.
    """
    text = normalize(instruction)
    if not text:
        return "Error: the instruction is empty; nothing was remembered."
    return _edit("", text, backup)


def remove_instruction(instruction: str, backup: Path | None = None) -> str:
    """Delete the bullet line(s) whose text equals *instruction*.

    The comparison ignores case, surrounding whitespace, bullet markers
    and the amount of whitespace between words.

    Args:
        instruction: The stored instruction text to remove.
        backup: Where to copy the file before it changes, unless a file
            is there already (see :func:`_edit`).

    Returns:
        A one-line report of what was removed, or an error naming the
        instructions that are stored when none matches.
    """
    text = normalize(instruction)
    if not text:
        return "Error: the instruction is empty; nothing was forgotten."
    return _edit(text, "", backup)


def replace_instruction(old: str, new: str, backup: Path | None = None) -> str:
    """Replace the bullet line(s) whose text equals *old* with the bullet *new*, in one step.

    Unlike :func:`remove_instruction` followed by :func:`add_instruction`,
    nothing changes unless both can be done: a task whose *old* another
    task has replaced meanwhile adds no second replacement, and an empty
    *new* does not cost the stored instruction.

    Args:
        old: The stored instruction text to replace (compared as
            :func:`remove_instruction` compares it).
        new: The instruction text to store instead; collapsed to one line.
        backup: Where to copy the file before it changes, unless a file
            is there already (see :func:`_edit`).

    Returns:
        A one-line report of what was removed and what was added, or an
        error: an empty text, or no stored instruction matching *old*
        (with the instructions that are stored).
    """
    gone, text = normalize(old), normalize(new)
    if not gone or not text:
        return "Error: the instruction is empty; nothing was replaced."
    return _edit(gone, text, backup)

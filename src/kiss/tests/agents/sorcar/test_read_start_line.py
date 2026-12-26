# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for the ``start_line`` parameter on ``UsefulTools.Read``.

The Read tool previously had no way to start at a specific line, so a
model that had already inspected the first ``max_lines`` of a large file
could not page forward without resorting to forbidden shell substitutes
like ``sed -n`` or ``tail -n +``. These tests pin the new ``start_line``
contract:

* ``start_line=1`` (default) reads from the top → backward compatible.
* ``start_line=N`` returns the file starting at the Nth 1-indexed line.
* Reading past EOF returns a clear sentinel, not an empty string.
* ``start_line=0`` or a negative value is rejected with an explicit error.
* The truncation footer reports lines that remain after the returned
  window (lines skipped *before* ``start_line`` are not double-counted).

All tests use real files on disk — no mocks.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from kiss.agents.sorcar.useful_tools import UsefulTools
from kiss.core.config import DEFAULT_CONFIG
from kiss.tests.conftest import source_pinned_env

# Prints ``[[shown, peak bytes], ...]`` for the ``[[path, start_line, max_lines], ...]`` of
# argv[1]: each window is Read once unmeasured (the first call's lazy imports), then again.
_MEASURE_READS = """
import json, sys, tracemalloc
from kiss.agents.sorcar.useful_tools import UsefulTools
tools, out = UsefulTools(), []
for path, start, count in json.loads(sys.argv[1]):
    tools.Read(path, max_lines=count, start_line=start)
    tracemalloc.start()
    shown = tools.Read(path, max_lines=count, start_line=start, force=True)
    out.append([shown, tracemalloc.get_traced_memory()[1]])
    tracemalloc.stop()
print(json.dumps(out))
"""


def _make_numbered(p: Path, n: int) -> None:
    """Write a file with lines ``line-1``..``line-N`` (one per line)."""
    p.write_text("".join(f"line-{i}\n" for i in range(1, n + 1)))


def test_start_line_default_is_one(tmp_path: Path) -> None:
    """Omitting ``start_line`` is equivalent to ``start_line=1``."""
    p = tmp_path / "f.txt"
    _make_numbered(p, 5)

    assert UsefulTools().Read(str(p)) == UsefulTools().Read(str(p), start_line=1)


def test_start_line_skips_prefix(tmp_path: Path) -> None:
    """``start_line=3`` returns the file starting at the third line."""
    p = tmp_path / "f.txt"
    _make_numbered(p, 5)

    out = UsefulTools().Read(str(p), start_line=3)

    assert out == "line-3\nline-4\nline-5\n"


def test_start_line_with_max_lines_window(tmp_path: Path) -> None:
    """``start_line`` + ``max_lines`` return an interior window with a footer."""
    p = tmp_path / "f.txt"
    _make_numbered(p, 10)

    out = UsefulTools().Read(str(p), start_line=4, max_lines=3)

    assert out.startswith("line-4\nline-5\nline-6\n")
    assert "[truncated: 4 more lines;" in out
    assert "line-7" not in out


def test_start_line_at_last_line(tmp_path: Path) -> None:
    """``start_line`` equal to the line count returns just that line."""
    p = tmp_path / "f.txt"
    _make_numbered(p, 5)

    out = UsefulTools().Read(str(p), start_line=5)

    assert out == "line-5\n"


def test_start_line_past_eof_returns_sentinel(tmp_path: Path) -> None:
    """A ``start_line`` past EOF returns an explicit error sentinel."""
    p = tmp_path / "f.txt"
    _make_numbered(p, 3)

    out = UsefulTools().Read(str(p), start_line=10)

    assert "start_line" in out
    assert "3" in out
    assert "line-1" not in out


def test_start_line_zero_is_rejected(tmp_path: Path) -> None:
    """``start_line=0`` is an error (1-indexed contract)."""
    p = tmp_path / "f.txt"
    _make_numbered(p, 3)

    out = UsefulTools().Read(str(p), start_line=0)

    assert out.lower().startswith("error")
    assert "start_line" in out


def test_start_line_negative_is_rejected(tmp_path: Path) -> None:
    """Negative ``start_line`` is rejected (no Python-style backward indexing)."""
    p = tmp_path / "f.txt"
    _make_numbered(p, 3)

    out = UsefulTools().Read(str(p), start_line=-2)

    assert out.lower().startswith("error")
    assert "start_line" in out


def test_start_line_empty_file_still_sentinel(tmp_path: Path) -> None:
    """Empty file behaviour is unchanged regardless of ``start_line``."""
    p = tmp_path / "f.txt"
    p.write_text("")

    assert UsefulTools().Read(str(p), start_line=5) == "(file is empty)"


def test_start_line_does_not_double_truncate_footer(tmp_path: Path) -> None:
    """The footer counts only lines after the returned window, not the prefix."""
    p = tmp_path / "f.txt"
    _make_numbered(p, 100)

    out = UsefulTools().Read(str(p), start_line=50, max_lines=10)

    assert "line-50\n" in out
    assert "line-59\n" in out
    assert "line-60" not in out
    assert "[truncated: 41 more lines;" in out


def test_start_line_counts_the_lines_grep_and_sed_count(tmp_path: Path) -> None:
    """Only ``\\n`` ends a line: ``start_line`` is the number ``grep -n`` and an Edit report give.

    ``str.splitlines`` also split at a form feed (a page break in a
    source file) and at U+2028, which moved every later line a number down.
    """
    p = tmp_path / "f.py"
    p.write_text("a = 1\x0cb = 2\nc = '\u2028'\nd = 4\n", encoding="utf-8")
    tools = UsefulTools()

    assert tools.Read(str(p), start_line=2, max_lines=1).startswith("c = '\u2028'\n")
    assert tools.Read(str(p), start_line=3) == "d = 4\n"
    assert "past EOF (file has 3 lines)" in tools.Read(str(p), start_line=4)
    # Review 2026-11-11 S4-5: a lone carriage return ended a line too (the file was decoded
    # with universal newlines); it stays in its line, and ``\r\n`` is shown as ``\n``.
    p.write_bytes(b"a\rb\nc\r\nd\n")
    assert tools.Read(str(p)) == "a\rb\nc\nd\n"
    assert tools.Read(str(p), start_line=2, max_lines=1).startswith("c\n")
    assert "past EOF (file has 3 lines)" in tools.Read(str(p), start_line=4)


def test_a_window_of_a_big_file_costs_the_window_not_the_file(tmp_path: Path) -> None:
    """Read keeps what it returns, not the file: its memory follows the window asked for.

    S16/F4: the file was read whole and split into a list of all its
    lines before the window was taken: 35 times its size for a log of
    short lines, whatever ``max_lines`` said.  A file of one line was
    held whole to show the start of it, and so was (review of S16/F4)
    each line of a file long enough for an outline: one the outline
    does not list, and one it lists clipped.  Read in pieces of 65,536
    characters, a long line keeps the ends the file gives it: a
    ``\\r\\n`` two pieces share is one ``\\n``, and a ``\\r`` alone
    stays where it is, at the end of a piece, of the file or of both.
    """
    lines, budget = 1 << 18, DEFAULT_CONFIG.tool_output_default_chars
    line = "x" * 15 + "\n"
    fit = budget // len(line)
    many, one, ends = (tmp_path / name for name in ("many.log", "one.json", "ends.txt"))
    many.write_bytes(line.replace("\n", "\r\n").encode() * lines)
    one.write_bytes(b"x" * (4 << 20))
    long, defs = tmp_path / "long.log", tmp_path / "defs.py"
    long.write_bytes(b"y" * (4 << 20) + b"\n" * 2001)
    defs.write_bytes(b"def big(): " + b"x" * (4 << 20) + b"\n" + b"def e(): pass\n" * 2001)
    outline = (
        f"{defs}: 2,002 lines, {defs.stat().st_size:,} chars. Too long to send whole; outline "
        f"of its 2002 definitions/headings (line: text):\n1: def big(): {'x' * (budget - 11)}"
        f" [line clipped to {budget} chars]\n"
        + "".join(f"{number}: def e(): pass\n" for number in range(2, 401))
        + "... 1602 more entries\n\nRead a range with Read(file_path, start_line=N, max_lines=M), "
        'or locate text with Bash("grep -n PATTERN FILE").'
    )
    a, b = "a" * 65535, "b" * 65535
    ends.write_bytes(f"{a}\r\n{b}\rc\n\r".encode())
    more = "\n[truncated: {} more lines; Read(file_path, start_line={}, max_lines=N) continues]"
    clipped = f"\n[line clipped to {budget} chars; grep or cut for the rest]\n"
    cases = [
        (many, 1, 1, line + more.format(lines - 1, 2)),
        (many, lines - 1, 2, line * 2),
        (many, 1, 2000, line * fit + more.format(lines - fit, fit + 1)),
        (one, 1, 2000, "x" * budget + clipped),
        (long, 1, 2000, "y" * budget + clipped + more.format(2000, 2)),
        (defs, 1, 2000, outline),
    ]
    # Measured in a child interpreter of its own: no other thread's allocations are charged
    # to Read and no tracer of this process (PYTHONTRACEMALLOC) is reset or stopped.
    env = source_pinned_env()
    env.pop("PYTHONTRACEMALLOC", None)
    argument = json.dumps([[str(path), start, count] for path, start, count, _ in cases])
    child = subprocess.run(
        [sys.executable, "-c", _MEASURE_READS, argument],
        capture_output=True, text=True, timeout=300, env=env, check=False,
    )
    assert child.returncode == 0, child.stderr[-2000:]
    for (path, start, count, expected), (shown, peak) in zip(
        cases, json.loads(child.stdout), strict=True
    ):
        assert shown == expected, (path.name, start, count, shown[:200])
        assert peak < 1 << 20, f"Read({path.name}, {start}, {count}) allocated {peak} bytes"
    tools = UsefulTools()
    assert tools.Read(str(ends), max_lines=5) == f"{a}\n{b}\rc\n\r"
    ends.write_bytes(f"{a}\r".encode())
    assert tools.Read(str(ends), max_lines=5) == f"{a}\r"


def test_start_line_preserves_trailing_newline_handling(tmp_path: Path) -> None:
    """A windowed read into a file without trailing newline keeps the last line."""
    p = tmp_path / "f.txt"
    p.write_text("a\nb\nc")

    out = UsefulTools().Read(str(p), start_line=2)

    assert out == "b\nc"

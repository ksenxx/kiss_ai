# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of three hand-off digest failures.

* A one-line ``name(k=v)`` snippet in the model's prose parses as a call;
  the executor appends the real call reprs after the prose, so the
  phantom came first, its ``[name]: `` paragraph was missing, and the
  result matcher gave up: no call of that turn got its result (and the
  turn's errors vanished from the open-errors section).
* :func:`describe_written_files` checked ``is_file()`` and then called
  ``stat()``: a file deleted in between (a background job, a sibling
  sub-agent) raised ``FileNotFoundError`` out of the whole digest.
* Python the parser gives up on (``MemoryError``, ``RecursionError``) in
  a written file or a one-line snippet, and a literal too long to
  print, raised out of the whole digest as well (sweep 2026-11-11).
"""

from __future__ import annotations

import functools
import itertools
import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.handoff_digest import (
    describe_written_files,
    handoff_digest,
    parse_tool_calls,
)
from kiss.tests.agents.sorcar.test_handoff_digest import _call
from kiss.tests.server.pause import LineStep

PARSER_STACK = 8 << 20
"""Bytes of stack of the thread the deep sources are digested on.

The length of the sum ``ast.parse`` gives up on is the interpreter's:
Python 3.13 counts nested nodes (10,000, whatever the stack: a thread
with 512 KiB crashes at 5,000 terms), 3.14 measures the stack its
thread has left (34,770 terms fit in 8 MiB, 200,000 under ``ulimit -s
unlimited``).  A 20,000-term sum parsed on the main thread was thus
refused by 3.13 and taken by 3.14.  On a thread whose stack size is
set here, :data:`SUM_TERMS` terms are too many for both.
"""
SUM_TERMS = 200_000
"""Terms of the sum the parser gives up on: over five times what :data:`PARSER_STACK` holds."""


def _turn_with_prose_snippets() -> list[dict[str, Any]]:
    """A turn whose prose holds call-shaped snippets before the two real calls."""
    prose = (
        "Configure it with:\n```python\nsetup(debug=True)\n```\n"
        "and finish the line:\n```python\nresult = compute(\n```\n"
        "The cleanup would be:\n" + _call("Bash", command="rm -rf build") + "\nRunning:\n"
    )
    return [
        {"role": "user", "content": "Fix the build."},
        {
            "role": "model",
            "content": prose + _call("Bash", command="ls") + "\n"
            + _call("Read", file_path="a.py") + "\n```text\nusage\n```\n",
        },
        {"role": "user", "content": "[Bash]: a.py\nb.py\n\n[Read]: Error: no such file"},
    ]


def test_prose_snippets_do_not_take_the_turns_results() -> None:
    calls = parse_tool_calls(_turn_with_prose_snippets())
    assert [(c.name, c.args, c.result) for c in calls] == [
        ("Bash", {"command": "ls"}, "a.py\nb.py"),
        ("Read", {"file_path": "a.py"}, "Error: no such file"),
    ]
    digest = handoff_digest(_turn_with_prose_snippets(), [])
    assert "## Last failing tool calls\n- Read(file_path=a.py)\n  Error: no such file" in digest
    assert "## Last 2 of 2 tool calls (oldest first)\n1. Bash(command=ls) -> a.py" in digest
    assert "setup(" not in digest and "rm -rf" not in digest


def test_calls_without_a_results_message_keep_empty_results() -> None:
    """A turn the session never got results for keeps every parsed call."""
    turn = _turn_with_prose_snippets()[:2]
    turn.append({"role": "user", "content": "a steering message, not tool results"})
    assert [c.name for c in parse_tool_calls(turn)] == [
        "setup", "result = compute", "Bash", "Bash", "Read",
    ]
    assert all(c.result == "" for c in parse_tool_calls(turn))


def _describe_into(lines: list[str], path: Path) -> None:
    """Append the lines :func:`describe_written_files` gives for *path* to *lines*."""
    lines.extend(describe_written_files([path]))


def test_a_file_deleted_while_it_is_described_is_reported_gone(tmp_path: Path) -> None:
    """The file is deleted before each line of the call in turn: it is there or gone, no error."""
    path = tmp_path / "out.txt"
    seen: set[str] = set()
    for step in itertools.count():
        path.write_bytes(b"x\n")
        hold = LineStep(step, describe_written_files.__code__)
        lines: list[str] = []
        describe = functools.partial(_describe_into, lines, path)
        worker = threading.Thread(target=hold.run, args=(describe,))
        worker.start()
        assert hold.held.wait(10)
        path.unlink()
        hold.release()
        worker.join(10)
        assert not worker.is_alive()
        (line,) = lines
        seen.add(line)
        if not hold.reached:
            break
    assert seen == {f"- {path} (2 bytes)", f"- {path} (no longer exists)"}
    # A path that is now a directory is no longer the file the task wrote.
    path.mkdir()
    assert describe_written_files([path]) == [f"- {path} (no longer exists)"]


def _settle[T](future: Future[T], function: Callable[..., T], args: tuple[Any, ...]) -> None:
    try:
        future.set_result(function(*args))
    except BaseException as exc:
        future.set_exception(exc)


def _on_parser_stack[T](function: Callable[..., T], *args: Any) -> T:
    """Return ``function(*args)`` run on a thread with :data:`PARSER_STACK` bytes of stack.

    The stack size applies to threads started while it is set, so it is
    restored right after the start; the thread is a daemon, so a hung
    parser fails the wait without blocking the session's exit.
    """
    future: Future[T] = Future()
    previous = threading.stack_size(PARSER_STACK)
    try:
        threading.Thread(target=_settle, args=(future, function, args), daemon=True).start()
    finally:
        threading.stack_size(previous)
    return future.result(timeout=300)


@pytest.fixture
def default_int_digits() -> Iterator[None]:
    """Pin the interpreter's default 4300-digit ``int`` to ``str`` limit for the test.

    ``PYTHONINTMAXSTRDIGITS=0`` (or a limit past the literal's 6,021 digits)
    would let ``str`` of the test's hexadecimal literal succeed.
    """
    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        yield
    finally:
        sys.set_int_max_str_digits(previous)


@pytest.mark.usefixtures("default_int_digits")
def test_source_the_parser_gives_up_on_costs_only_its_own_detail(tmp_path: Path) -> None:
    """Python too deep to parse, or a literal too long to print, leaves the digest standing.

    ``ast.parse`` raises ``MemoryError`` (its stack overflowed) on an
    ``elif`` chain of some 6,000 arms or as many unary signs, and
    ``RecursionError`` on a long sum (how long: :data:`PARSER_STACK`);
    an integer literal past the interpreter's 4300-digit limit evaluates
    (a hexadecimal one) but ``str`` of it raises ``ValueError``.  Each
    escaped ``handoff_digest``, and the next session got the plain
    ``Agent failed`` fallback instead of the summary.
    """
    arms = "".join(f"    elif x == {i}:\n        return {i}\n" for i in range(1, 8000))
    chain = tmp_path / "dispatch.py"
    chain.write_text(f"def dispatch(x):\n    if x == 0:\n        return 0\n{arms}")
    total = tmp_path / "total.py"
    total.write_text("def total():\n    return " + "+".join(["1"] * SUM_TERMS) + "\n")
    plain = tmp_path / "plain.py"
    plain.write_text("def plain():\n    return 1\n")
    assert _on_parser_stack(describe_written_files, [chain, total, plain]) == [
        f"- {chain} ({chain.stat().st_size:,} bytes)",
        f"- {plain} ({plain.stat().st_size} bytes): plain",
        f"- {total} ({total.stat().st_size:,} bytes)",
    ]
    snippets = (
        "```python\nverify(n=0x" + "F" * 5000 + ", e=65537)\n```\n"
        "```python\nnegate(x=" + "-" * 200000 + "1)\n```\n"
        "```python\nadd(x=" + "+".join(["1"] * SUM_TERMS) + ")\n```\n"
    )
    messages = [
        {"role": "user", "content": "Generate the tables."},
        {"role": "model", "content": "Roughly:\n" + snippets + _call("Bash", command="ls")},
    ]
    assert [(c.name, c.args) for c in _on_parser_stack(parse_tool_calls, messages)] == [
        ("verify", {}), ("negate", {}), ("add", {}), ("Bash", {"command": "ls"}),
    ]
    digest = _on_parser_stack(handoff_digest, messages, [chain, total, plain])
    assert f"- {plain} ({plain.stat().st_size} bytes): plain" in digest
    assert "1. verify() -> \n2. negate() -> \n3. add() -> \n4. Bash(command=ls) -> " in digest

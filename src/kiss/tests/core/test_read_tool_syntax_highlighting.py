# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the *Read*-tool syntax-highlighting invariant.

Invariant
=========
In a :class:`ConsolePrinter` terminal — the default rendering of
every agent run without an explicit printer, e.g. a programmatic
Python-API run — the output of the ``Read`` tool MUST be rendered
with syntax highlighting derived from the file extension — exactly
the same colouring the ``_format_tool_call`` panel uses for the
``Write`` / ``Edit`` tools.  Concretely, when a model issues
``Read(file_path="/tmp/x.py")`` the body that lands between the
opening and closing ``RESULT`` rules in the terminal must be produced
by :class:`rich.syntax.Syntax`, NOT by a plain ``file.write``.

These tests assert that contract end-to-end:

1. They drive :class:`kiss.core.print_to_console.ConsolePrinter`
   exactly the way the agentic loop (``KISSAgent._handle_function_call``)
   does — first a ``tool_call`` event for the ``Read`` call, then a
   ``tool_result`` event carrying the file contents AND the same
   ``tool_input`` (file_path / start_line) as the call.
2. They inspect the captured terminal output for the unambiguous
   marker that :class:`rich.syntax.Syntax(line_numbers=True)` was
   used — a leading line-number column (e.g. ``" 1 "``, ``" 2 "``)
   in front of each rendered line of the file body.  A plain
   ``file.write`` cannot produce a numbered gutter, so its absence
   in the previous implementation was the violation; its presence
   here proves the fix.
3. A negative-control test exercises ``Bash`` and the three
   non-content sentinels (``Error: ...``, ``(file is empty)``, the
   ``Read binary file ...`` header) — none of those must be
   syntax-highlighted, so the gutter must NOT appear.
4. *Agent-flow* tests run the real Sorcar ``Read`` tool on a real
   file through a real :class:`KISSAgent` and ``ConsolePrinter`` to
   prove that the ``tool_input`` propagation to ``printer.print``
   (which is what makes the highlighting possible at all) is in place.

The tests use a wide terminal width so rich never wraps the line
gutter onto a second visual line, which would defeat the simple
``" 1 "`` substring check.
"""

from __future__ import annotations

import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.useful_tools import UsefulTools
from kiss.core.kiss_agent import KISSAgent
from kiss.core.print_to_console import ConsolePrinter
from kiss.tests.core.models.openai_sse_harness import (
    Reply,
    Request,
    ScriptedOpenAIServer,
    delta_chunk,
)

_WIDE = 200


def _make_printer() -> tuple[ConsolePrinter, io.StringIO]:
    """Return a ``ConsolePrinter`` whose Rich console is wide enough.

    Rich's :class:`Console` snapshots the terminal width at
    construction time from the file object, so we have to overwrite
    ``_console`` with a fresh wide one before the printer renders
    anything.
    """
    from rich.console import Console

    buf = io.StringIO()
    p = ConsolePrinter(file=buf)
    p._console = Console(highlight=False, file=buf, width=_WIDE, force_terminal=False)
    return p, buf


def _between_result_rules(out: str) -> str:
    """Return the substring strictly between the opening ``RESULT`` /
    ``FAILED`` rule and the next horizontal rule that closes the
    result panel.

    A rule line is the all-``─`` row Rich draws (it always contains
    at least three ``─`` characters in a row and nothing else but the
    optional centred label).  We use a permissive regex so the result
    panel boundary is identified regardless of label, padding, or
    terminal width.
    """
    rule_re = re.compile(r"^[\s─]*(?:RESULT|FAILED)?[\s─]*$")
    lines = out.splitlines()
    open_idx = None
    for i, line in enumerate(lines):
        if "RESULT" in line or "FAILED" in line:
            open_idx = i
            break
    assert open_idx is not None, f"no RESULT/FAILED rule in output:\n{out}"
    close_idx = None
    for j in range(open_idx + 1, len(lines)):
        if lines[j].strip() and rule_re.fullmatch(lines[j]):
            close_idx = j
            break
    assert close_idx is not None, f"no closing rule in output:\n{out}"
    return "\n".join(lines[open_idx + 1 : close_idx])


def _has_line_gutter(body: str) -> bool:
    """True iff at least two consecutive numbered lines appear.

    Rich's ``Syntax(line_numbers=True)`` renders the gutter as
    right-aligned integers followed by whitespace at the start of
    each rendered line.  We look for two consecutive integers
    (``1`` and ``2``) on different lines at the start (ignoring
    leading whitespace) — a plain ``file.write`` of arbitrary file
    content cannot accidentally produce that pattern for the
    source snippets used in these tests.
    """
    lines = body.splitlines()
    seen_1 = any(re.match(r"^\s*1(?:\s|$)", line) for line in lines)
    seen_2 = any(re.match(r"^\s*2(?:\s|$)", line) for line in lines)
    return seen_1 and seen_2


class TestReadSyntaxHighlightingInvariant(unittest.TestCase):
    """The core invariant: Read output gets a syntax-highlighting
    gutter, everything else (Bash, sentinels) does not."""

    def test_read_python_file_has_line_gutter(self) -> None:
        p, buf = _make_printer()
        p.print(
            "Read",
            type="tool_call",
            tool_input={"file_path": "/tmp/x.py"},
        )
        p.print(
            "def foo():\n    return 42\n",
            type="tool_result",
            tool_name="Read",
            tool_input={"file_path": "/tmp/x.py"},
        )
        body = _between_result_rules(buf.getvalue())
        assert _has_line_gutter(body), (
            "Read tool_result for a .py file rendered WITHOUT a "
            "syntax-highlighting line-number gutter (invariant "
            f"violated).\n\nResult-panel body:\n{body}"
        )
        assert "def foo" in body, body
        assert "return 42" in body, body

    def test_read_javascript_file_has_line_gutter(self) -> None:
        p, buf = _make_printer()
        p.print(
            "Read",
            type="tool_call",
            tool_input={"file_path": "/tmp/x.js"},
        )
        p.print(
            "function foo() {\n  return 42;\n}\n",
            type="tool_result",
            tool_name="Read",
            tool_input={"file_path": "/tmp/x.js"},
        )
        body = _between_result_rules(buf.getvalue())
        assert _has_line_gutter(body), body
        assert "function foo" in body, body

    def test_read_markdown_file_has_line_gutter(self) -> None:
        p, buf = _make_printer()
        p.print(
            "Read",
            type="tool_call",
            tool_input={"file_path": "/tmp/x.md"},
        )
        p.print(
            "# title\n\nsome body text\n",
            type="tool_result",
            tool_name="Read",
            tool_input={"file_path": "/tmp/x.md"},
        )
        body = _between_result_rules(buf.getvalue())
        assert _has_line_gutter(body), body

    def test_read_json_file_has_line_gutter(self) -> None:
        p, buf = _make_printer()
        p.print(
            "Read",
            type="tool_call",
            tool_input={"file_path": "/tmp/x.json"},
        )
        p.print(
            '{\n  "a": 1,\n  "b": 2\n}\n',
            type="tool_result",
            tool_name="Read",
            tool_input={"file_path": "/tmp/x.json"},
        )
        body = _between_result_rules(buf.getvalue())
        assert _has_line_gutter(body), body

    def test_read_yaml_file_has_line_gutter(self) -> None:
        p, buf = _make_printer()
        p.print(
            "Read",
            type="tool_call",
            tool_input={"file_path": "/tmp/x.yaml"},
        )
        p.print(
            "a: 1\nb: 2\n",
            type="tool_result",
            tool_name="Read",
            tool_input={"file_path": "/tmp/x.yaml"},
        )
        body = _between_result_rules(buf.getvalue())
        assert _has_line_gutter(body), body

    def test_read_unknown_extension_still_has_gutter(self) -> None:
        """``lang_for_path`` returns ``"text"`` for unknown extensions
        (or no extension at all); the line-number gutter must still
        appear so the user gets a consistent visual treatment for
        every Read result."""
        p, buf = _make_printer()
        p.print(
            "Read",
            type="tool_call",
            tool_input={"file_path": "/tmp/x.txt"},
        )
        p.print(
            "first line\nsecond line\nthird line\n",
            type="tool_result",
            tool_name="Read",
            tool_input={"file_path": "/tmp/x.txt"},
        )
        body = _between_result_rules(buf.getvalue())
        assert _has_line_gutter(body), body
        assert "first line" in body, body

    def test_read_start_line_offset_carries_into_gutter(self) -> None:
        """When the model passes ``start_line=10`` the gutter must
        start at 10, not 1, so the line numbers shown to the user
        match the line numbers in the file."""
        p, buf = _make_printer()
        p.print(
            "Read",
            type="tool_call",
            tool_input={"file_path": "/tmp/x.py", "start_line": 10},
        )
        p.print(
            "line ten\nline eleven\n",
            type="tool_result",
            tool_name="Read",
            tool_input={"file_path": "/tmp/x.py", "start_line": 10},
        )
        body = _between_result_rules(buf.getvalue())
        assert any(
            re.match(r"^\s*10(?:\s|$)", line) for line in body.splitlines()
        ), body
        assert "line ten" in body, body

    def test_bash_tool_result_has_no_line_gutter(self) -> None:
        """``Bash`` output is plain command-line text — it must NOT
        be syntax-highlighted with a line gutter."""
        p, buf = _make_printer()
        p.print(
            "Bash",
            type="tool_call",
            tool_input={"command": "echo hi"},
        )
        p.print(
            "first line\nsecond line\n",
            type="tool_result",
            tool_name="Bash",
            tool_input={"command": "echo hi"},
        )
        body = _between_result_rules(buf.getvalue())
        assert "first line" in body, body
        assert not _has_line_gutter(body), (
            "Bash tool_result rendered WITH a line gutter — only "
            "Read output should be syntax-highlighted.\n\nBody:\n"
            + body
        )

    def test_read_error_message_is_not_highlighted(self) -> None:
        p, buf = _make_printer()
        p.print(
            "Read",
            type="tool_call",
            tool_input={"file_path": "/tmp/missing.py"},
        )
        p.print(
            "Error: File not found: /tmp/missing.py",
            type="tool_result",
            tool_name="Read",
            tool_input={"file_path": "/tmp/missing.py"},
        )
        # A one-line body: Syntax would number it "1 Error: ...", which
        # _has_line_gutter (two numbered lines) cannot see.
        body = _between_result_rules(buf.getvalue())
        assert body == "Error: File not found: /tmp/missing.py", body

    def test_read_empty_file_sentinel_is_not_highlighted(self) -> None:
        p, buf = _make_printer()
        p.print(
            "Read",
            type="tool_call",
            tool_input={"file_path": "/tmp/empty.py"},
        )
        p.print(
            "(file is empty)",
            type="tool_result",
            tool_name="Read",
            tool_input={"file_path": "/tmp/empty.py"},
        )
        body = _between_result_rules(buf.getvalue())
        assert body == "(file is empty)", body

    def test_read_binary_header_is_not_highlighted(self) -> None:
        """A binary-attachment header is metadata, not source code."""
        p, buf = _make_printer()
        p.print(
            "Read",
            type="tool_call",
            tool_input={"file_path": "/tmp/x.png"},
        )
        header = (
            "Read binary file /tmp/x.png as image/png "
            "(123 bytes); content attached below.\n"
        )
        p.print(
            header,
            type="tool_result",
            tool_name="Read",
            tool_input={"file_path": "/tmp/x.png"},
        )
        body = _between_result_rules(buf.getvalue())
        assert "Read binary file" in body, body
        assert not _has_line_gutter(body), body

    def test_read_failed_tool_result_is_not_highlighted(self) -> None:
        """An ``is_error=True`` tool_result is an error envelope — it
        must use the ``FAILED`` rule and skip highlighting."""
        p, buf = _make_printer()
        p.print(
            "Read",
            type="tool_call",
            tool_input={"file_path": "/tmp/x.py"},
        )
        p.print(
            "def foo():\n    return 42\n",
            type="tool_result",
            tool_name="Read",
            tool_input={"file_path": "/tmp/x.py"},
            is_error=True,
        )
        out = buf.getvalue()
        assert "FAILED" in out, out
        body = _between_result_rules(out)
        assert not _has_line_gutter(body), body

    def test_read_without_tool_input_falls_back_to_plain(self) -> None:
        """Backward-compat: legacy callers that don't forward
        ``tool_input`` on the tool_result event must still get a
        readable (plain) panel rather than a crash."""
        p, buf = _make_printer()
        p.print(
            "Read",
            type="tool_call",
            tool_input={"file_path": "/tmp/x.py"},
        )
        p.print(
            "def foo():\n    return 42\n",
            type="tool_result",
            tool_name="Read",
        )
        body = _between_result_rules(buf.getvalue())
        assert "def foo" in body, body
        assert not _has_line_gutter(body), body



def _streamed_tool_call(name: str, arguments: dict[str, Any]) -> Reply:
    """A streamed Chat Completions turn that calls *name* with *arguments*."""
    call = {
        "index": 0,
        "id": f"call_{name}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }
    return Reply(
        sse_chunks=[
            delta_chunk("chatcmpl-r", "gpt-4o-mini", {"role": "assistant", "tool_calls": [call]}),
            delta_chunk("chatcmpl-r", "gpt-4o-mini", {}, finish_reason="tool_calls"),
            b"data: [DONE]\n\n",
        ]
    )


def _run_read(work_dir: str, read_arguments: dict[str, Any]) -> str:
    """Run a real agent whose model calls the Sorcar ``Read`` with *read_arguments*.

    The local model endpoint streams that one ``Read`` call (an agent with a
    printer streams), then ``finish``; the agent prints to a wide console.

    Returns:
        The captured console output.
    """
    replies = iter(
        [
            _streamed_tool_call("Read", read_arguments),
            _streamed_tool_call("finish", {"result": "read"}),
        ]
    )

    def respond(request: Request) -> Reply:
        return next(replies)

    printer, buf = _make_printer()
    with ScriptedOpenAIServer(respond, joined=True) as server:
        base_url = server.base_url
        result = KISSAgent("read highlighting").run(
            model_name="gpt-4o-mini",
            prompt_template="Read the file.",
            tools=[UsefulTools(work_dir=work_dir).Read],
            max_steps=5,
            max_budget=1.0,
            printer=printer,
            model_config={"base_url": base_url, "api_key": "sk-test"},
        )
    assert result == "read", result
    return buf.getvalue()


class TestAgentForwardsToolInputOnReadResult(unittest.TestCase):
    """End-to-end check that the agent forwards ``tool_input`` on the
    ``tool_result`` event — the very wire that makes the
    syntax-highlighting branch reachable in the printer.
    """

    def test_execute_tool_emits_tool_input_on_read_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "hello.py")
            Path(path).write_text("a = 1\nb = 2\nc = 3\nd = 4\n")
            out = _run_read(tmp, {"file_path": path, "start_line": 3})

        # The gutter starts at the offset only if start_line reached the printer.
        body = _between_result_rules(out)
        assert "c = 3" in body and "b = 2" not in body, body
        numbers = [line.split()[0] for line in body.splitlines() if line.strip()]
        assert numbers[:2] == ["3", "4"], body


class TestAgentExceptionPathDoesNotHighlight(unittest.TestCase):
    """When the Read tool *raises*, the agent builds a ``"Failed to call
    Read with {...}: …"`` diagnostic and forwards it as a
    ``tool_result``.  That string is NOT real source code, so it must
    NOT be rendered with the syntax-highlighting line gutter — it
    must surface the red ``FAILED`` rule instead so the user
    immediately sees the failure."""

    def test_read_raise_renders_failed_rule_not_gutter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.py")
            Path(path).write_text("def foo():\n    return 42\n")
            # An argument Read does not take makes the real call raise TypeError.
            out = _run_read(tmp, {"file_path": path, "bogus": 1})

        assert "FAILED" in out, (
            "Agent did not surface FAILED rule for a raising Read "
            f"tool call.\n\nOutput:\n{out}"
        )
        assert "Failed to call Read" in out, out
        body = _between_result_rules(out)
        assert not _has_line_gutter(body), (
            "Agent exception path mis-rendered the 'Failed to call …' "
            "diagnostic as syntax-highlighted Python source.\n\nBody:\n"
            + body
        )


if __name__ == "__main__":
    unittest.main()

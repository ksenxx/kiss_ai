# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the generate_api_docs script.

The tests run an unmodified copy of the script in a checkout of their own: its
``src/kiss`` holds the documented modules, the last of them with a few fixture
definitions appended for the signature edge cases.  The ``API.md`` it writes at
that checkout's root is what the tests read.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
from markdown_it import MarkdownIt

from kiss.scripts import generate_api_docs
from kiss.tests.conftest import source_pinned_env

FIXTURES = f'''

def fixture_long_default(x="{"a" * 100}"): ...


def fixture_varargs(*args): ...


def fixture_positional(a, b: int = 1, /, c=2, *, d, **kw) -> None: ...


class FixtureFoo:
    """A foo."""

    def keeps(self, a=0, /, b=1): ...

    def only_self(self, /, b): ...
'''
"""Appended to the last documented module: what each signature renders as is asserted below."""

MODULES = [
    ".".join(("kiss", *Path(rel).with_suffix("").parts)) for rel in generate_api_docs.INCLUDE_FILES
]


@dataclass
class Generated:
    """One run of the command in its own checkout."""

    root: Path
    run: subprocess.CompletedProcess[str]
    mode_before: int
    markdown: str


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Generated:
    """Run the copied script once in a fresh checkout whose ``API.md`` holds an older document."""
    root = tmp_path_factory.mktemp("checkout")
    package = root / "src" / "kiss"
    script = package / "scripts" / "generate_api_docs.py"
    script.parent.mkdir(parents=True)
    shutil.copy(generate_api_docs.__file__, script)
    for rel in generate_api_docs.INCLUDE_FILES:
        (package / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(generate_api_docs.KISS_SRC / rel, package / rel)
    last = package / generate_api_docs.INCLUDE_FILES[-1]
    last.write_text(last.read_text(encoding="utf-8") + FIXTURES, encoding="utf-8")
    output = root / "API.md"
    output.write_text("the document of the run before\n")
    output.chmod(0o640)
    mode_before = output.stat().st_mode
    os.link(output, root / "earlier")
    run = subprocess.run(
        [sys.executable, str(script)], cwd=root, env=source_pinned_env(),
        capture_output=True, text=True, timeout=120, check=False,
    )
    return Generated(root, run, mode_before, output.read_text(encoding="utf-8"))


def test_the_command_renames_a_whole_document_over_api_md_at_its_root(
    generated: Generated,
) -> None:
    """Audit SC1: written in place, ``API.md`` was empty, then partial, while a generator
    filled it, and two generators left a mix of their documents.  It is renamed into place
    whole at the checkout's root, keeps its mode, and its other name keeps the old document.
    """
    assert (generated.run.returncode, generated.run.stderr) == (0, "")
    assert generated.run.stdout == f"Generated API.md ({len(MODULES)} modules)\n"
    assert (generated.root / "earlier").read_text() == "the document of the run before\n"
    assert (generated.root / "API.md").stat().st_mode == generated.mode_before
    assert sorted(entry.name for entry in generated.root.iterdir()) == ["API.md", "earlier", "src"]


def test_the_document_holds_the_public_api_with_its_signatures(generated: Generated) -> None:
    """The documented classes are there, and each signature reads as it is called."""
    md = generated.markdown
    assert md.startswith("# KISS Framework API Reference") and "Table of Contents" in md
    for name in ("KISSAgent", "RelentlessAgent", "SorcarAgent"):
        assert f"`class {name}" in md
    # A ``@name.setter`` is not a second method, called with the value:
    # the property is one entry, marked as one that can be assigned.
    assert "<br/>`budget_used() -> float` *(property, settable)*" in md
    assert "budget_used(value" not in md
    assert "<br/>`def fixture_long_default(x = ...)`" in md  # a long default is cut
    assert "<br/>`def fixture_varargs(*args)`" in md
    # Audit SC1: the parameters before ``/`` were left out of the signature.
    assert "<br/>`def fixture_positional(a, b: int = 1, /, c = 2, *, d, **kw) -> None`" in md
    # The ``self`` of a method is not part of its call, with or without the marker.
    assert "`class FixtureFoo` — A foo." in md
    assert "- **keeps**<br/>`keeps(a = 0, /, b = 1)`" in md
    assert "- **only_self**<br/>`only_self(b)`" in md


def test_table_of_contents_links_reach_the_module_headings(generated: Generated) -> None:
    """Rendered as CommonMark, the contents list is one working link per module."""
    html = MarkdownIt("commonmark").render(generated.markdown)
    toc, body = html.split("</details>", 1)
    links = re.findall(r'<li><a href="#([^"]+)"><code>([^<]+)</code></a></li>', toc)
    headings = re.findall(r'<h\d><a id="([^"]+)"></a><code>([^<]+)</code>', body)
    assert "<pre>" not in toc
    assert [name for _, name in links] == MODULES
    assert headings == links
    assert len({target for target, _ in links}) == len(MODULES)

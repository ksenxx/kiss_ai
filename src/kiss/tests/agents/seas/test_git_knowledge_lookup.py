# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the file tables, the folder index and the lookups of
``/git_extract_knowledge``.

Every test builds a real git repository or a real folder in ``tmp_path``, indexes
it into a real sqlite store under a ``$KISS_HOME`` of its own and asks the store.
Limits (``MAX_STORED_BYTES``, ``SQL_SECONDS``, ...) are module constants that a
test lowers instead of creating 64 MiB files or waiting for minutes.

Together with ``test_git_extract_knowledge_sea.py`` the tests reach every branch
of the code this work added to the four modules; none needed a test double.
"""

from __future__ import annotations

import io
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import warnings
import zipfile
from contextlib import closing
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas.git_extract_knowledge import git_knowledge_folder as folder
from kiss.agents.seas.git_extract_knowledge import git_knowledge_index as index
from kiss.agents.seas.git_extract_knowledge import git_knowledge_lookup as lookup
from kiss.agents.seas.git_extract_knowledge.git_knowledge_extract import Table
from kiss.agents.seas.git_extract_knowledge.git_knowledge_index import KnowledgeError
from kiss.agents.seas.git_extract_knowledge.git_knowledge_store import (
    SCHEMA_VERSION,
    Block,
    FileEntry,
    FileRow,
    KnowledgeStore,
    Page,
)
from kiss.core.memoryfield import folders
from kiss.tests.agents.seas.conftest import git, hermetic_git_env, init_repo
from kiss.tests.conftest import posix_only

pytestmark = posix_only("links, executable bits, file modes and named pipes are indexed")

LEDGER = '''\
"""Ledger of a shop."""
import os
from . import util
from .util import helper as tool

MAX = 3
"""The most entries of a ledger."""


def audited(function):
    return function


class Ledger:
    """A ledger."""

    rate: float = 0.5

    class Entry:
        """One line of the ledger."""

        def total(self) -> int:
            return 1

    @staticmethod
    @audited
    def make() -> "Ledger":
        return Ledger()

    async def deposit(self, amount: int, *, note: str = "") -> None:
        """Add money.

        More words.
        """
        self.total = amount


def helper(x):
    return tool(x) * MAX
'''
BROKEN = (
    "import json\n\nclass Half:\n    def method(self):\n        return (\n\n"
    "def after():\n    pass\n"
)
GUIDE = "# Guide\n\n## Install\n\nrun it now\n\n## Use\n\nTODO later\n"
DOCX_BODY = (
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
    "<w:p><w:r><w:t>Warranty terms</w:t></w:r></w:p>"
    "<w:p><w:r><w:t>Two years on every ledger.</w:t></w:r></w:p></w:body></w:document>"
)
PLAIN_PDF = (
    b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>> endobj\n"
    b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>> endobj\n"
    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R"
    b"/Resources<</Font<</F1<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>>>>> endobj\n"
    b"4 0 obj<</Length 70>>stream\n"
    b"BT /F1 12 Tf 72 720 Td 14 TL (Refund terms) Tj T* (Thirty days.) Tj ET\nendstream endobj\n"
    b"trailer<</Size 5/Root 1 0 R>>\nstartxref\n0\n%%EOF\n"
)
"""A PDF written without compression: no byte of it is NUL, as in a text file."""
NOTEBOOK = (
    b'{"cells": [{"cell_type": "markdown", "source": ["# Sales\\n", "by region"]}, '
    b'{"cell_type": "code", "source": "total = 6 * 7", "outputs": [{"text": "42\\n"}]}], '
    b'"nbformat": 4}'
)
"""A Jupyter notebook of two cells, on one line."""
FIRST, SECOND = 1_700_000_000, 1_700_086_400
"""The author times of the two commits of :func:`_shop`."""


def _docx(body: str) -> bytes:
    """A Word document whose main part is *body*."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("word/document.xml", body)
    return data.getvalue()


SHOP: dict[str, bytes] = {
    "src/pkg/__init__.py": b"LOW, [MID, *REST] = 0, [1, 2]\nLOW.bit = 1\n",
    "src/pkg/ledger.py": LEDGER.encode(),
    "src/pkg/util.py": b"def helper(y):\n    return y\n",
    "src/broken.py": BROKEN.encode(),
    "web/app.js": (
        b"import x from './dep.js';\nimport {\n  y,\n} from './y.js';\n"
        b"function go() {\n  return 1;\n}\n"
    ),
    "web/main.go": b'package main\n\nimport "fmt"\n\nfunc init() {\n}\n\nfunc init() {\n}\n',
    "web/lib.rs": b"use std::io::{Read};\n\nfn run() {\n}\n",
    "docs/guide.md": b"# Guide\n\n## Install\n\nrun it\n\n## Use\n\nTODO later\n",
    "docs/spec.docx": _docx(DOCX_BODY),
    "data/orders.csv": b"id,name,amount\n1,ann,10\n2,bob,20\n3,cy,5\n",
    "data/people.csv": b"id,city\n1,Paris\n2,Rome\n",
    "bin.dat": bytes(range(256)) * 4,
    "crlf.txt": b"one\r\ntwo\r\n",
    "latin1.txt": b"caf\xe9 cr\xe8me\n",
    "empty.txt": b"",
    "run.sh": b"#!/bin/sh\necho hi\n",
    "données/naïve café.txt": "ünïcödé\n".encode(),
}
"""The files of the first commit of :func:`_shop`, beside the link ``link.md``."""


@pytest.fixture(autouse=True)
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A ``$KISS_HOME`` of the test's own, and git without the user's configuration."""
    home = tmp_path / "kiss-home"
    home.mkdir()
    monkeypatch.setenv("KISS_HOME", str(home))
    hermetic_git_env(monkeypatch)
    return home


def _write(root: Path, files: dict[str, bytes]) -> None:
    """Write *files* (path -> content) below *root*."""
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)


def _commit(repo: Path, message: str, when: int) -> str:
    """Commit everything in *repo* at the author time *when* and return the commit id."""
    git(repo, "add", "-A")
    dates = {"GIT_AUTHOR_DATE": f"@{when} +0000", "GIT_COMMITTER_DATE": f"@{when} +0000"}
    git(repo, "commit", "-q", "-m", message, env=dates)
    return git(repo, "rev-parse", "HEAD")


def _shop(tmp_path: Path) -> Path:
    """A ``shop`` repository of two commits: code, documents, data and odd files."""
    repo = tmp_path / "work" / "shop"
    init_repo(repo)
    _write(repo, SHOP)
    (repo / "run.sh").chmod(0o755)
    os.symlink("docs/guide.md", repo / "link.md")
    _commit(repo, "first commit", FIRST)
    (repo / "docs" / "guide.md").write_bytes(GUIDE.encode())
    _commit(repo, "edit the guide", SECOND)
    return repo


def _index(root: Path | str) -> tuple[index.IndexReport, KnowledgeStore]:
    """Index the source at *root* (a path or a clone URL) as the tool does; return the
    report and the store."""
    source = index.resolve_source(str(root))
    store = KnowledgeStore(source.memory_dir / index.STORE_NAME)
    with index.index_lock(store):
        return index.index_source(source, store), store


def _tracked(repo: Path) -> list[str]:
    """The paths git tracks in *repo*."""
    return sorted(filter(None, git(repo, "ls-files", "-z").split("\0")))


def _content(path: Path) -> bytes:
    """What git stores of the work tree file *path*: its bytes, of a link its target."""
    return os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()


def _same(exported: Path, original: Path) -> bool:
    """Whether *exported* is the file *original*: a link to the same target, or a regular
    file of the same bytes and executable bit."""
    if exported.is_symlink() != original.is_symlink() or _content(exported) != _content(original):
        return False
    return exported.is_symlink() or os.access(exported, os.X_OK) == os.access(original, os.X_OK)


def _fails(call: object, *args: object, **kwargs: object) -> str:
    """The message of the :class:`KnowledgeError` that ``call(*args, **kwargs)`` raises."""
    with pytest.raises(KnowledgeError) as raised:
        call(*args, **kwargs)  # type: ignore[operator]
    return str(raised.value)


def test_export_writes_every_stored_file_byte_for_byte(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invariant L: every tracked file has a row whose blob id is git's; the stored bytes
    are the file's, and ``export`` rebuilds the work tree from the store alone: binary,
    CRLF, non-UTF-8, empty, executable, link and unicode-named files alike.  A file above
    the size limit is not stored, and every answer about it says so."""
    monkeypatch.setattr(index, "MAX_STORED_BYTES", 4096)
    monkeypatch.setattr(index, "MAX_CONTENT_BYTES", 4096)
    repo = _shop(tmp_path)
    (repo / "big.txt").write_bytes(b"0123456789abcdefghi\n" * 250)
    _commit(repo, "a big file", SECOND + 1)
    # A replacement object stands in for no blob: the bytes kept under an id are that object's.
    git(repo, "replace", git(repo, "rev-parse", ":run.sh"), git(repo, "rev-parse", ":crlf.txt"))
    report, store = _index(repo)
    tracked = _tracked(repo)
    rows = {row.path: row for row in store.file_rows()}
    assert sorted(rows) == tracked and len(tracked) == len(SHOP) + 2
    for path, row in rows.items():
        data = _content(repo / path)
        assert (row.sha, row.size) == (git(repo, "rev-parse", f":{path}"), len(data)), path
        assert store.blob(row.sha) == (data if row.stored else None), path
    assert [path for path, row in rows.items() if not row.stored] == ["big.txt"]
    assert rows["big.txt"].reason == "too large (5000 bytes)"
    assert (rows["run.sh"].mode, rows["link.md"].mode) == ("100755", "120000")
    assert report.notes == ["not stored: big.txt (too large (5000 bytes))"]
    assert "content: not stored (too large (5000 bytes))" in lookup.read(store, "big.txt")
    assert lookup.tree(store, "big.txt").endswith("not stored: too large (5000 bytes), no page")
    assert "not searched: 1 files whose content is not stored" in lookup.grep(store, "0123")

    out = tmp_path / "out "  # taken as it is given, with the space that ends its name
    stored = sum(row.size for row in rows.values() if row.stored)
    assert lookup.export(store, str(out)) == (
        f"exported {len(tracked) - 1} files ({stored} bytes) to {out}\n"
        "not exported: 1 files\n  big.txt (not stored: too large (5000 bytes))"
    )
    assert not (out / "big.txt").exists()
    stored_paths = [path for path in tracked if path != "big.txt"]
    assert [path for path in stored_paths if not _same(out / path, repo / path)] == []

    # A second export replaces what is there, follows no link and leaves a directory alone.
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "kept.txt").write_text("kept")
    (out / "run.sh").unlink()
    os.symlink(outside / "kept.txt", out / "run.sh")
    shutil.rmtree(out / "src")
    os.symlink(outside, out / "src")
    (out / "empty.txt").unlink()
    (out / "empty.txt").mkdir()
    answer = lookup.export(store, str(out), "*.txt") + lookup.export(store, str(out), "run.sh")
    assert "empty.txt (Is a directory)" in answer and "exported 1 files (18 bytes)" in answer
    assert _same(out / "run.sh", repo / "run.sh") and _same(out / "crlf.txt", repo / "crlf.txt")
    answer = lookup.export(store, str(out), "src/**/*.py")
    assert answer.startswith("exported 0 files (0 bytes)")
    assert f"({out / 'src'} is a link)" in answer
    assert sorted(os.listdir(outside)) == ["kept.txt"]
    assert (outside / "kept.txt").read_text() == "kept"

    for no_path in ("out", f"{out}\0x"):  # relative; a NUL, at which the file system raised
        assert "is not the absolute path of a directory" in _fails(lookup.export, store, no_path)
    inside = store.path.parent / "sub"
    assert "is inside the memory directory" in _fails(lookup.export, store, str(inside))
    assert "is no directory" in _fails(lookup.export, store, str(out / "crlf.txt"))
    assert "no file matches 'nope'" in _fails(lookup.export, store, str(out), "nope")
    # A file whose path leads into the memory directory, or out of the destination, stays.
    store.put_files(
        [
            FileEntry(FileRow(path, rows["run.sh"].sha, "100644", 18, 2, "", "other", True, False))
            for path in ("shop/new/pages.md", "../escape.txt")  # as no index run names a file
        ],
        index.now_iso(),
    )
    answer = lookup.export(store, str(home / "memories"), "shop")
    assert "shop/new/pages.md (its place is inside the memory directory)" in answer
    answer = lookup.export(store, str(tmp_path / "deep" / "out"), "..")
    assert "../escape.txt (its path is not a plain relative path)" in answer
    assert not (tmp_path / "deep" / "escape.txt").exists()
    assert not (store.path.parent / "new").exists()  # refused before anything is made


def test_every_lookup_answers_after_the_source_is_deleted(tmp_path: Path) -> None:
    """Invariant M: the path of a source that is gone, a directory that was inside it and
    the name of its memory all open its store, and every lookup answers from it."""
    repo = _shop(tmp_path)
    report, indexed = _index(repo)
    assert (report.kind, report.mode, report.files_total) == ("git", "full", len(SHOP) + 1)
    assert report.files_read == report.files_indexed == len(SHOP) + 1 and report.notes == []
    head = git(repo, "rev-parse", "HEAD")
    first = git(repo, "rev-parse", "HEAD~1")
    dates = {sha: git(repo, "log", "-1", "--format=%aI", sha) for sha in (head, first)}
    shutil.rmtree(repo)
    stores = [index.open_store(spec) for spec in (str(repo), f" {repo}/src/pkg ", "shop")]
    assert {store.path for store in stores} == {indexed.path}
    store = stores[0]

    assert lookup.read(store, "crlf.txt") == (
        "file: crlf.txt\n"
        "language: Text; class: doc; mode: 100644; size: 10 bytes; lines: 2\n"
        f"blob: {store.file_row('crlf.txt').sha}; page: (none)\n"  # type: ignore[union-attr]
        "line endings: CRLF (the lines are shown without the carriage return)\n"
        "lines 1-2 of 2:\n     1\tone\n     2\ttwo"
    )
    assert lookup.grep(store, "TODO|^two$") == (
        "crlf.txt:2:two\ndocs/guide.md:9:TODO later\n2 matches in 2 files (shown 2)"
    )
    assert lookup.tree(store, "src", depth=1) == (
        f"src/  4 files, 51 lines, {len(LEDGER) + len(BROKEN) + 70} bytes\n"
        f"  pkg/  3 files, 43 lines, {len(LEDGER) + 70} bytes\n"
        f"  broken.py  Python, 8 lines, {len(BROKEN)} bytes, no page"
    )
    assert lookup.outline(store, "docs/guide.md") == (
        f"docs/guide.md  Markdown, 9 lines, {len(GUIDE)} bytes, no page\n"
        "  heading Guide  # Guide  lines 1-9\n"
        "    heading Guide > Install  ## Install  lines 3-5\n"
        "    heading Guide > Use  ## Use  lines 7-9"
    )
    assert lookup.symbol(store, "Install") == (
        "1 definitions of Install\n\ndocs/guide.md:3-5  heading Guide > Install  ## Install\n"
        "     3\t## Install\n     4\t\n     5\trun it now"
    )
    assert lookup.history(store, "docs/guide.md") == (
        f"{head}  {dates[head]}  Test User  edit the guide\n    docs/guide.md (+1 -1)\n"
        f"{first}  {dates[first]}  Test User  first commit\n    docs/guide.md (+9 -0)\n"
        "2 commits touch docs/guide.md (shown 2)"
    )
    assert lookup.sql(store, "SELECT city FROM t_2 ORDER BY id") == "city\nParis\nRome\n2 rows"
    out = tmp_path / "rebuilt"
    assert lookup.export(store, str(out), "data") == f"exported 2 files (63 bytes) to {out}"
    assert (out / "data" / "orders.csv").read_bytes() == SHOP["data/orders.csv"]
    assert lookup.coverage(store).startswith(
        f"source: {repo} (git); HEAD {head}; indexed {store.get_meta('indexed_at')}\n"
        f"files: {len(SHOP) + 1}, "
    )
    found = store.search("warranty ledger", k=1)
    assert [hit.block.key for hit in found] == ["chunk:docs/spec.docx:1"]
    for other in stores[1:]:
        assert lookup.tree(other) == lookup.tree(store)

    assert "the name of its memory (shop)" in _fails(index.open_store, "nope")
    for spec in ("a/b", "..", "", str(tmp_path / "never" / "indexed"), "https://x.test/y.git"):
        assert f"no knowledge store for {spec!r}" in _fails(index.open_store, spec)
    empty = KnowledgeStore(tmp_path / "empty" / index.STORE_NAME)
    assert _fails(lookup.tree, empty) == "the store holds no files: index the source first"


def test_grep_reads_every_stored_text_and_counts_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``grep`` is a regular expression search over the whole stored text, the text of
    documents included: by glob, with context, counting, in either case; its totals are
    exact when fewer lines are shown, and a pattern that never ends is stopped."""
    repo = _shop(tmp_path)
    wide = "x" * 500 + " NEEDLE " + "y" * 500
    _write(repo, {
        "wide.txt": f"{wide}\n{'a' * 40}\n".encode(), "docs/terms.pdf": PLAIN_PDF,
        "docs/book.ipynb": NOTEBOOK, "docs/book.json": NOTEBOOK,
    })
    _commit(repo, "a wide file", SECOND + 1)
    store = _index(repo)[1]
    assert lookup.grep(store, r"^(?:async )?def \w+\(", "src/pkg") == (
        "src/pkg/ledger.py:10:def audited(function):\n"
        "src/pkg/ledger.py:38:def helper(x):\n"
        "src/pkg/util.py:1:def helper(y):\n"
        "3 matches in 2 files (shown 3)"
    )
    assert lookup.grep(store, "HELPER", "*.py", ignore_case=True, count=True) == (
        "src/pkg/ledger.py:2\nsrc/pkg/util.py:1\n3 matches in 2 files (shown 3)"
    )
    assert lookup.grep(store, "helper", "*.py", count=True, limit=1) == (
        "src/pkg/ledger.py:2\n3 matches in 2 files (shown 2)"
    )
    assert lookup.grep(store, "warranty|two years", ignore_case=True) == (
        "docs/spec.docx:1:Warranty terms\ndocs/spec.docx:2:Two years on every ledger.\n"
        "2 matches in 1 files (shown 2)"
    )
    # What an extractor reads from a file is the text of that file, be its bytes text (a
    # PDF without a NUL byte, a notebook) or not; the store keeps the bytes as they are,
    # and a file of the same bytes that is no notebook keeps its own line.
    assert lookup.grep(store, "^Thirty|^total =|nbformat", "docs") == (
        f"docs/book.ipynb:6:total = 6 * 7\ndocs/book.json:1:{NOTEBOOK.decode()}\n"
        "docs/terms.pdf:3:Thirty days.\n3 matches in 3 files (shown 3)"
    )
    assert lookup.read(store, "docs/terms.pdf").split("\n")[3:] == [
        "extracted text, lines 1-3 of 3:", "     1\t--- page 1 ---", "     2\tRefund terms",
        "     3\tThirty days.",
    ]
    rows = {row.path: row for row in store.file_rows()}
    assert [
        (rows[path].lines, rows[path].extracted, store.blob(rows[path].sha) == data)
        for path, data in (("docs/book.ipynb", NOTEBOOK), ("docs/book.json", NOTEBOOK))
    ] == [(8, True, True), (1, False, True)]
    assert store.blob(rows["docs/terms.pdf"].sha) == PLAIN_PDF
    assert lookup.grep(store, "^## |^two", "*.[mt]*", context=1) == (
        "crlf.txt-1-one\ncrlf.txt:2:two\n--\n"
        "docs/guide.md-2-\ndocs/guide.md:3:## Install\ndocs/guide.md-4-\n--\n"
        "docs/guide.md-6-\ndocs/guide.md:7:## Use\ndocs/guide.md-8-\n"
        "3 matches in 2 files (shown 3)"
    )
    assert lookup.grep(store, "^## ", context=2).count("--") == 0  # one group: the lines meet
    # The end of a text, after its last newline, is on no line: nothing matches there.
    assert [lookup.grep(store, pattern, "crlf.txt", context=1) for pattern in ("^$", r"\Z")] == [
        "0 matches in 0 files (shown 0)"
    ] * 2
    every = lookup.grep(store, "^", limit=3).split("\n")
    counts = [row.lines for row in store.file_rows() if row.lines]
    assert every[:3] == ["crlf.txt:1:one", "crlf.txt:2:two", "data/orders.csv:1:id,name,amount"]
    assert every[3:] == [f"{sum(counts)} matches in {len(counts)} files (shown 3)"]
    assert lookup.grep(store, "^", limit=0) == every[-1].replace("shown 3", "shown 0")
    shown = lookup.grep(store, "NEEDLE").split("\n")[0]
    assert shown == f"wide.txt:1:… {'x' * 99} NEEDLE {'y' * 293} …"  # 400 characters of 1008
    assert lookup.grep(store, "^x", "wide.txt").startswith(f"wide.txt:1:{'x' * 400} …\n")

    assert _fails(lookup.grep, store, "") == "grep needs a pattern"
    assert "cannot be negative" in _fails(lookup.grep, store, "a", context=-1)
    assert "cannot be negative" in _fails(lookup.grep, store, "a", limit=-1)
    assert "'(' is no regular expression" in _fails(lookup.grep, store, "(")
    bombs = ("a{4294967296}", "a{" + "9" * 4301 + "}", "(" * 550 + "a" + ")" * 550)
    for bomb in bombs:  # no ``re.error`` of ``re``: Overflow, Value and RecursionError
        assert " is no regular expression: " in _fails(lookup.grep, store, bomb)
    assert "no file matches 'nope/'" in _fails(lookup.grep, store, "a", "nope/")
    with monkeypatch.context() as patch:
        patch.setattr(lookup, "GREP_SECONDS", 1.0)
        started = time.monotonic()
        assert "grep was stopped after 1 s" in _fails(lookup.grep, store, "(a+)+b", "wide.txt")
        assert time.monotonic() - started < 30

    # A search that dies says so with its error: it is never an answer of no matches.
    damaged = store.file_row("wide.txt").sha  # type: ignore[union-attr]
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute("UPDATE blobs SET data = x'00' WHERE sha = ?", (damaged,))
    died = _fails(lookup.grep, store, "NEEDLE")
    assert died.startswith("grep failed (exit 1): ") and "zlib.error" in died


def test_sql_reads_the_extracted_tables_and_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``sql`` joins the tables extracted from data files, refuses every statement that is
    no reading, and interrupts a query that does not end."""
    store = _index(_shop(tmp_path))[1]
    tables = [(table.name, table.path, table.label, table.rows) for table in store.data_tables()]
    assert tables == [("t_1", "data/orders.csv", "rows", 3), ("t_2", "data/people.csv", "rows", 2)]
    join = "SELECT o.name, p.city, o.amount FROM t_1 o JOIN t_2 p ON p.id = o.id ORDER BY o.id"
    assert lookup.sql(store, join) == "name\tcity\tamount\nann\tParis\t10\nbob\tRome\t20\n2 rows"
    assert lookup.sql(
        store, "WITH big AS (SELECT * FROM t_1 WHERE amount > 5) SELECT sum(amount) FROM big"
    ) == "sum(amount)\n30\n1 rows"
    assert lookup.sql(store, "SELECT id FROM t_1 ORDER BY id", limit=2) == (
        "id\n1\n2\n2 rows; there are more: raise limit or narrow the query"
    )
    cells = "SELECT NULL AS n, 'a' || char(9) || char(10) || char(13) || '\\' AS t, x'00ff' AS b"
    assert lookup.sql(store, cells) == "n\tt\tb\nNULL\ta\\t\\n\\r\\\\\t<2 bytes>\n1 rows"
    long = lookup.sql(store, "SELECT printf('%0600d', 7) AS wide").split("\n")[1]
    assert long == "0" * 500 + " …"
    assert lookup.sql(store, "SELECT count(*) FROM blocks WHERE kind = 'file'").split("\n")[1] == (
        str(len(SHOP) + 1)
    )

    listed = "t_1 = data/orders.csv (rows), t_2 = data/people.csv (rows)"
    for write in (
        "DELETE FROM files", "DROP TABLE t_1", "UPDATE t_1 SET amount = 0",
        "INSERT INTO t_2 VALUES (9, 'Oslo')", "CREATE TABLE x (y)", "PRAGMA user_version = 3",
        f"ATTACH DATABASE '{tmp_path / 'other.db'}' AS other", "SELECT 1; DELETE FROM files",
    ):
        message = _fails(lookup.sql, store, write)
        assert message.startswith("sql failed: ") and message.endswith(listed), write
    assert "no such table: nope" in _fails(lookup.sql, store, "SELECT * FROM nope")
    assert len(store.file_rows()) == len(SHOP) + 1 and not (tmp_path / "other.db").exists()
    assert lookup.sql(store, "SELECT count(*) FROM t_1").split("\n")[1] == "3"
    assert _fails(lookup.sql, store, "SELECT 1", limit=0) == "limit must be at least 1"
    monkeypatch.setattr(lookup, "SQL_SECONDS", 0.5)
    endless = (
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n"
    )
    started = time.monotonic()
    assert "sql failed: stopped after 0.5 s. " in _fails(lookup.sql, store, endless)
    assert time.monotonic() - started < 20


def test_the_store_makes_a_sql_table_of_any_table(tmp_path: Path) -> None:
    """The store names and types the columns by SQLite's rules itself.  The extractors
    hand in unique names and plain values, so only a table given to ``put_files`` directly
    has the names and values stored here: repeated, empty and NUL-holding names, more
    columns than SQLite takes, values that are no number or text, rows of other widths.
    A table that holds less than its file is truncated wherever the rest was dropped,
    and a SQL answer says so for the truncated tables that its statement reads."""
    store = KnowledgeStore(tmp_path / "memory" / index.STORE_NAME)
    entry = index.file_entry("odd.csv", folder.blob_id(b"x\n1\n"), "100644", b"x\n1\n", None)
    rows: list[tuple[Any, ...]] = [
        (1, 2**70, True, b"\0", Decimal("1.5"), "beyond the columns"), (2.5, None),
    ]
    odd = Table("odd", ("a", "A", "", "a", "x\0y"), rows, 5)
    wide = Table("wide", tuple(f"c{number}" for number in range(2001)), [(7,) * 2001], 1)
    header = ",".join(f"c{number}" for number in range(1001)).encode()
    files = {  # one column more than the extractor keeps; a record that it cannot read
        "wider.csv": header + b"\n" + b"1," * 1000 + b"1\n",
        "cut.csv": b'a,b\n1,2\n3,"unfinished\n',
    }
    read = [
        index.file_entry(name, folder.blob_id(data), "100644", data, None)
        for name, data in files.items()
    ]
    tables = [odd, Table("none", (), [], 0), wide]
    store.put_files([replace(entry, tables=tables), *read], "2026-01-01")
    (wider,), (cut,) = store.data_tables("wider.csv"), store.data_tables("cut.csv")
    assert (wider.name, len(wider.columns), wider.rows, wider.truncated) == ("t_3", 1000, 1, True)
    assert (cut.name, cut.rows, cut.truncated) == ("t_4", 2, True)
    first, second = store.data_tables("odd.csv")
    assert (first.name, first.label, first.rows, first.truncated) == ("t_1", "odd", 5, True)
    assert first.columns == (
        ("a", "REAL"), ("A_2", "TEXT"), ("column_3", "INTEGER"), ("a_3", "TEXT"), ("xy", "TEXT"),
    )
    assert store.select("SELECT * FROM t_1", 10, 5.0) == (
        ["a", "A_2", "column_3", "a_3", "xy"],
        [(1.0, "1180591620717411303424", 1, b"\0", "1.5"), (2.5, None, None, None, None)],
        False, {"t_1"},
    )
    assert (second.name, second.label, len(second.columns), second.truncated) == (
        "t_2", "wide", 2000, True,
    )
    assert store.select("SELECT c0, c1999 FROM t_2", 10, 5.0)[1] == [(7, 7)]
    # An answer computed over a table that holds only a part of its file says so.
    assert lookup.sql(store, "SELECT count(*) FROM t_1").split("\n")[1:] == [
        "2", "1 rows",
        "note: t_1 holds only the first rows or columns of odd in odd.csv, which has 5 rows: "
        "export the file for all of them",
    ]
    assert lookup.sql(store, "SELECT count(*) FROM files").split("\n")[1:] == ["3", "1 rows"]
    # The note is for the tables that SQLite reads, not for the words of the statement.
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute("CREATE VIEW first_rows AS SELECT a FROM t_1")
    noted = {
        'SELECT count(*) FROM main."T_1"': ["t_1"],
        "SELECT count(*) FROM (SELECT a FROM T_1), t_2": ["t_1", "t_2"],
        "SELECT count(*) FROM first_rows": ["t_1"],
        "SELECT count(*) FROM files /* t_1 */": [],
        "SELECT 't_1', count(*) FROM files": [],
        "WITH t_1 AS (SELECT 1 AS x) SELECT count(*) FROM t_1": [],
        "SELECT count(*) FROM files AS t_1": [],
    }
    for query, read_tables in noted.items():
        answer = lookup.sql(store, query).split("\n")
        assert [line.split()[1] for line in answer if line[:6] == "note: "] == read_tables, query
    # A statement that SQLite does not explain is not run: what it reads would not be known.
    # ``; SELECT`` (an empty statement first) was run, and read the table without a note.
    refused = {
        "; SELECT count(*) FROM T_1": 'near ";"', ";;SELECT * FROM first_rows": 'near ";"',
        "EXPLAIN SELECT count(*) FROM t_1": 'near "EXPLAIN"', "": "incomplete input",
    }
    for query, error in refused.items():
        assert _fails(lookup.sql, store, query).startswith(f"sql failed: {error}"), query


def _warn(rounds: int) -> None:
    """Warn *rounds* times, as a thread beside an index run may."""
    for number in range(rounds):
        warnings.warn(f"elsewhere {number}", UserWarning, stacklevel=1)  # each one is new
        time.sleep(0.001)


def test_symbols_span_their_source_and_carry_their_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recwarn: pytest.WarningsRecorder,
) -> None:
    """Python definitions come from the syntax tree: nested classes, decorators and async
    functions with their whole span, qualified name, signature and docstring; a file that
    does not parse and the other languages fall back on the line patterns."""
    repo = _shop(tmp_path)
    _write(repo, {
        "src/odd.py": b"@(\n    staticmethod\n)\ndef spread():\n    pass\n",
        "src/cr.py": b"def one():\r    return 1\r\rdef two():\r    return 2\r",
        "src/mixed.py": (
            b"import os\r\rclass Box:\r    size = 1\n    def area(self):\r        return os.sep\n\n"
            b"@(\r    staticmethod\r\n)\rdef last():\r    pass\n"
        ),
    })
    _commit(repo, "odd files", SECOND + 1)
    store = _index(repo)[1]
    assert lookup.outline(store, "src/pkg/ledger.py") == (
        f"src/pkg/ledger.py  Python, 39 lines, {len(LEDGER)} bytes, no page\n"
        "  imports: os, src.pkg, src.pkg.util, src.pkg.util.helper\n"
        "  variable MAX  MAX = 3  lines 6-7  The most entries of a ledger.\n"
        "  def audited  def audited(function)  lines 10-11\n"
        "  class Ledger  class Ledger  lines 14-35  A ledger.\n"
        "    variable Ledger.rate  rate: float = 0.5  lines 17-17\n"
        "    class Ledger.Entry  class Entry  lines 19-23  One line of the ledger.\n"
        "      def Ledger.Entry.total  def total(self) -> int  lines 22-23\n"
        "    def Ledger.make  def make() -> 'Ledger'  lines 25-28\n"
        "    def Ledger.deposit  async def deposit(self, amount: int, *, note: str='') -> None"
        "  lines 30-35  Add money.\n"
        "  def helper  def helper(x)  lines 38-39"
    )
    assert lookup.outline(store, "src/broken.py") == (
        f"src/broken.py  Python, 8 lines, {len(BROKEN)} bytes, no page\n"
        "  imports: json\n"
        "  class Half  class Half:  lines 3-5\n"
        "    def Half.method  def method(self):  lines 4-5\n"
        "  def after  def after():  lines 7-8"
    )
    assert lookup.outline(store, "src/pkg/util.py").split("\n")[1:] == [
        "  imported by (1): src/pkg/ledger.py", "  def helper  def helper(y)  lines 1-2",
    ]
    assert lookup.outline(store, "src/pkg/__init__.py").split("\n")[1:] == [
        "  imported by (1): src/pkg/ledger.py",  # which imports the package by its directory
        "  variable LOW  LOW, [MID, *REST] = 0, [1, 2]  lines 1-1",  # side by side: one line
        "  variable MID  LOW, [MID, *REST] = 0, [1, 2]  lines 1-1",
        "  variable REST  LOW, [MID, *REST] = 0, [1, 2]  lines 1-1",
    ]
    assert lookup.outline(store, "data/people.csv").split("\n")[1:] == [
        "  sql table t_2 (rows): 2 rows; columns: id INTEGER, city TEXT",
    ]
    imports = {path: store.imports_of(path) for path in ("web/app.js", "web/main.go", "web/lib.rs")}
    # A line names the module it imports: the import that app.js spreads over lines has none.
    assert imports == {
        "web/app.js": ["./dep.js"], "web/main.go": ["fmt"], "web/lib.rs": ["std::io"],
    }
    assert [found.qualname for found in store.symbols_of("web/app.js")] == ["go"]
    # A decorator in parentheses begins at its ``@``.  Python ends a line at a lone carriage
    # return too, the lookups only at a newline: a definition is at the line of the lookups
    # that holds its first character, so a file of carriage returns alone has all on line 1.
    assert [
        (found.qualname, found.line, found.end_line)
        for path in ("src/odd.py", "src/cr.py") for found in store.symbols_of(path)
    ] == [("spread", 1, 5), ("one", 1, 1), ("two", 1, 1)]
    assert lookup.symbol(store, "two") == (
        "1 definitions of two\n\nsrc/cr.py:1-1  def two  def two()\n"
        "     1\tdef one():\r    return 1\r\rdef two():\r    return 2\r"
    )
    assert [
        (found.qualname, found.line, found.end_line, found.signature)
        for found in store.symbols_of("src/mixed.py")
    ] == [
        ("Box", 1, 2, "class Box"), ("Box.size", 1, 1, "size = 1"),
        ("Box.area", 2, 2, "def area(self)"), ("last", 4, 5, "def last()"),
    ]
    assert store.imports_of("src/mixed.py") == ["os"]
    # What the compiler warns about in a source (an invalid escape) is ignored through one
    # narrow filter that stays: the other threads lose no warning while a source is parsed.
    escape = 'def pattern():\n    return "\\d"\n'
    assert index.python_symbols("escape.py", escape) is not None  # makes the setting
    filters = list(warnings.filters)
    recwarn.clear()
    thread = threading.Thread(target=_warn, args=(50,))
    thread.start()
    while thread.is_alive():
        parsed = index.python_symbols("escape.py", escape)
        assert parsed is not None and [found.qualname for found in parsed[0]] == ["pattern"]
    thread.join()
    heard = [str(warning.message) for warning in recwarn.list]
    assert heard == [f"elsewhere {number}" for number in range(50)]
    assert list(warnings.filters) == filters
    monkeypatch.setattr(lookup, "OUTLINE_FILES", 2)
    assert lookup.outline(store, "web").split("\n")[-1] == "… 1 more files: name a directory below"

    assert lookup.symbol(store, "Ledger.make") == (
        "1 definitions of Ledger.make\n\n"
        "src/pkg/ledger.py:25-28  def Ledger.make  def make() -> 'Ledger'\n"
        "    25\t    @staticmethod\n    26\t    @audited\n"
        '    27\t    def make() -> "Ledger":\n    28\t        return Ledger()'
    )
    both = lookup.symbol(store, " helper ")
    assert both.startswith("2 definitions of helper\n\nsrc/pkg/ledger.py:38-39  def helper  ")
    assert "\n\nsrc/pkg/util.py:1-2  def helper  def helper(y)\n     1\tdef helper(y):" in both
    assert lookup.symbol(store, "helper", "src/pkg/util.py").startswith("1 definitions of helper")
    assert lookup.symbol(store, "DEPOS") == (
        "no definition is called 'DEPOS'; names that contain it:\n"
        "  def Ledger.deposit  src/pkg/ledger.py:30"
    )
    assert lookup.symbol(store, "nothing_like_it") == "no definition is called 'nothing_like_it'"
    assert _fails(lookup.symbol, store, " ") == "symbol needs a name"
    assert "no file matches 'nope'" in _fails(lookup.symbol, store, "helper", "nope")
    monkeypatch.setattr(lookup, "SYMBOL_LINES", 2)
    monkeypatch.setattr(lookup, "SYMBOL_DEFINITIONS", 1)
    assert lookup.symbol(store, "Ledger").split("\n")[2:] == [
        "src/pkg/ledger.py:14-35  class Ledger  class Ledger",
        "    14\tclass Ledger:", '    15\t    """A ledger."""',
        "… not shown: lines 16-35; read them with read",
    ]
    assert lookup.symbol(store, "helper").endswith("\n\n… 1 more definitions: name a path")
    monkeypatch.setattr(lookup, "SYMBOL_DEFINITIONS", 2)
    assert lookup.symbol(store, "init").split("\n")[2:] == [  # two of one file
        "web/main.go:5-6  func init  func init() {", "     5\tfunc init() {", "     6\t}", "",
        "web/main.go:8-9  func init  func init() {", "     8\tfunc init() {", "     9\t}",
    ]


def test_read_and_tree_show_the_files_as_they_are_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``read`` returns the exact numbered lines of a range and says what it leaves out;
    ``tree`` draws directories with their totals; both take a path as the source names
    it, as an absolute path below the source, or as a glob."""
    repo = _shop(tmp_path)
    store = _index(repo)[1]
    assert lookup.read(store, "src/pkg/ledger.py", "25-28").split("\n")[3:] == [
        "lines 25-28 of 39:", "    25\t    @staticmethod", "    26\t    @audited",
        '    27\t    def make() -> "Ledger":', "    28\t        return Ledger()",
    ]
    assert lookup.read(store, f"{repo}/src/pkg/ledger.py", " 38 - ").split("\n")[3:] == [
        "lines 38-39 of 39:", "    38\tdef helper(x):", "    39\t    return tool(x) * MAX",
    ]
    assert lookup.read(store, "./run.sh", "2").split("\n")[1:] == [
        "language: Shell; class: code; mode: 100755; size: 18 bytes; lines: 2",
        f"blob: {git(repo, 'rev-parse', ':run.sh')}; page: (none)",
        "lines 2-2 of 2:", "     2\techo hi",
    ]
    assert lookup.read(store, "latin1.txt").split("\n")[-1] == "     1\tcaf\ufffd cr\ufffdme"
    assert lookup.read(store, "empty.txt").split("\n")[-1] == "lines: none (the file is empty)"
    for path, lines in (("empty.txt", "0"), ("bin.dat", "-1"), ("src/pkg/ledger.py", "9-3")):
        with pytest.raises(KnowledgeError, match="lines must be 'A-B', 'A-' or 'A'"):
            lookup.read(store, path, lines)  # no range, whatever the file holds
    assert lookup.read(store, "link.md").split("\n")[1:] == [
        "language: unknown; class: other; mode: 120000; size: 13 bytes; lines: 1",
        f"blob: {git(repo, 'rev-parse', ':link.md')}; page: (none)",
        "symbolic link: its content is the path it points to",
        "lines 1-1 of 1:", "     1\tdocs/guide.md",
    ]
    assert lookup.read(store, "bin.dat").split("\n")[3:] == [
        "note: binary", "content: binary, no text to show; export writes the exact bytes",
    ]
    assert lookup.read(store, "docs/spec.docx").split("\n")[1:] == [
        f"language: unknown; class: doc; mode: 100644; size: {len(SHOP['docs/spec.docx'])} bytes; "
        "lines: 2",
        f"blob: {git(repo, 'rev-parse', ':docs/spec.docx')}; page: (none)",
        "extracted text, lines 1-2 of 2:",
        "     1\tWarranty terms", "     2\tTwo years on every ledger.",
    ]
    assert lookup.read(store, "data/orders.csv").split("\n")[3] == (
        "sql table t_1 (rows): 3 rows; columns: id INTEGER, name TEXT, amount INTEGER"
    )
    for lines in ("0", "5-2", "x", "3-x", "9" * 4301, "1-" + "9" * 4301):  # ``int`` takes 4300
        assert "lines must be 'A-B', 'A-' or 'A'" in _fails(lookup.read, store, "run.sh", lines)
    assert _fails(lookup.read, store, "run.sh", "3-") == (
        "the file has 2 lines; '3-' starts after the last one"
    )
    assert _fails(lookup.read, store, "web") == (
        "'web' names 3 files; read one of them: web/app.js, web/lib.rs, web/main.go"
    )
    assert _fails(lookup.read, store, "LEDGER.txt") == (
        "no file matches 'LEDGER.txt'; tree lists the files"
    )
    assert _fails(lookup.read, store, "src/Ledger") == (
        "no file matches 'src/Ledger'; similar paths: src/pkg/ledger.py"
    )
    monkeypatch.setattr(lookup, "READ_LINES", 2)
    assert lookup.read(store, "docs/guide.md").split("\n")[3:] == [
        "lines 1-2 of 9:", "     1\t# Guide", "     2\t",
        "… not shown: lines 3-9; read on with lines='3-4'",
    ]
    monkeypatch.setattr(lookup, "READ_CHARS", 8)
    assert lookup.read(store, "docs/guide.md", "3-9").split("\n")[3:] == [
        "lines 3-3 of 9:",
        "     3\t## Insta … (line cut: 8 of 10 characters; export the file for all of it)",
        "… not shown: lines 4-9; read on with lines='4-5'",
    ]

    top = lookup.tree(store).split("\n")
    files = store.file_rows()
    assert top[0] == (
        f"./  {len(files)} files, {sum(row.lines for row in files)} lines, "
        f"{sum(row.size for row in files)} bytes"
    )
    assert top[1:4] == [
        "  data/  2 files, 7 lines, 63 bytes",
        "    orders.csv  data, 4 lines, 40 bytes, no page",
        "    people.csv  data, 3 lines, 23 bytes, no page",
    ]
    source = top.index(f"  src/  4 files, 51 lines, {len(LEDGER) + len(BROKEN) + 70} bytes")
    assert top[source + 1:source + 3] == [
        f"    pkg/  3 files, 43 lines, {len(LEDGER) + 70} bytes",
        f"    broken.py  Python, 8 lines, {len(BROKEN)} bytes, no page",
    ]
    assert top[-3:] == [
        "  latin1.txt  Text, 1 lines, 11 bytes, no page",
        "  link.md  other, 1 lines, 13 bytes, symbolic link, no page",
        "  run.sh  Shell, 2 lines, 18 bytes, no page",
    ]
    docx = len(SHOP["docs/spec.docx"])
    assert f"    spec.docx  doc, 2 lines, {docx} bytes, binary, no page" in top
    assert lookup.tree(store, f"{repo}/src/", 1) == lookup.tree(store, "src", 1)
    assert lookup.tree(store, "data/*.csv").split("\n") == [
        "data/orders.csv  data, 4 lines, 40 bytes, no page",
        "data/people.csv  data, 3 lines, 23 bytes, no page",
    ]
    assert lookup.tree(store, "run.sh") == "run.sh  Shell, 2 lines, 18 bytes, no page"
    assert _fails(lookup.tree, store, "", 0) == "depth must be at least 1"
    monkeypatch.setattr(lookup, "TREE_ENTRIES", 3)
    assert lookup.tree(store, depth=9).split("\n")[3:] == [
        "… cut after 3 lines: name a directory below or lower the depth"
    ]

    # The name of a file may begin or end with white space: a path names what it says,
    # and only when that is nothing, the same without the white space around it; in a
    # repository as in a plain folder.
    spaced = {
        " lead.txt": b"lead\n", "lead.txt": b"plain\n", "trail.txt ": b"trail\n",
        "dir /in.txt": b"in\n", "deep/x.txt": b"x\n",
    }
    plain = tmp_path / "plain"
    _write(plain, spaced)
    _write(repo, spaced)
    _commit(repo, "names with spaces", SECOND + 1)
    for root, what in ((repo, "commits"), (plain, "snapshots")):
        store = _index(root)[1]
        paths = (
            " lead.txt", "./ lead.txt", "lead.txt", "  lead.txt ", f"{root}/trail.txt ",
            f" {root}/dir /in.txt ",
        )
        assert [lookup.read(store, path).split("\n")[-1][7:] for path in paths] == [
            "lead", "lead", "plain", "plain", "trail", "in",
        ]
        assert _fails(lookup.read, store, " trail.txt") == (
            "no file matches ' trail.txt'; similar paths: trail.txt "
        )
        assert lookup.outline(store, " lead.txt") == " lead.txt  Text, 1 lines, 5 bytes, no page"
        found = [lookup.grep(store, "^[a-z]+$", path) for path in (" lead.txt", " lead.*", "dir ")]
        assert found == [
            f"{line}\n1 matches in 1 files (shown 1)"
            for line in (" lead.txt:1:lead", " lead.txt:1:lead", "dir /in.txt:1:in")
        ]
        assert lookup.grep(store, "^[a-z]+$", " lead.* ").startswith("lead.txt:1:plain\n")
        out = tmp_path / f"spaced-{what}"
        assert lookup.export(store, str(out), "trail.txt ").startswith("exported 1 files (6 bytes)")
        assert lookup.export(store, str(out), " lead.txt").startswith("exported 1 files (5 bytes)")
        assert lookup.export(store, str(out), " deep ").startswith("exported 1 files (2 bytes)")
        assert sorted(path.name for path in out.iterdir()) == [" lead.txt", "deep", "trail.txt "]
        assert [lookup.history(store, path).split("\n")[1:] for path in paths[:1] + paths[3:5]] == [
            ["     lead.txt (+1 -0)", f"1 {what} touch  lead.txt (shown 1)"],
            ["    lead.txt (+1 -0)", f"1 {what} touch lead.txt (shown 1)"],
            ["    trail.txt  (+1 -0)", f"1 {what} touch trail.txt  (shown 1)"],
        ]
        assert lookup.tree(store, " deep ").split("\n") == [
            "deep/  1 files, 1 lines, 2 bytes", "  x.txt  Text, 1 lines, 2 bytes, no page",
        ]
        assert lookup.tree(store, "dir ").startswith("dir /  1 files, 1 lines, 3 bytes\n")
    # A file that no commit holds yet (it is staged) has no history, and does not get the
    # one of the file that is named the same without the white space.
    _write(repo, {" lead.txt ": b"staged\n"})
    git(repo, "add", "--", " lead.txt ")
    store = _index(repo)[1]
    assert lookup.read(store, " lead.txt ").split("\n")[-1][7:] == "staged"
    assert lookup.history(store, " lead.txt ") == "0 commits touch  lead.txt  (shown 0)"


def test_a_git_run_stores_the_differences_alone(tmp_path: Path) -> None:
    """A later run reads the files whose content changed and no other: the rows, symbols
    and tables of changed, added, removed and renamed files follow, the bytes no file has
    any more are dropped, and a table keeps its sql name."""
    repo = _shop(tmp_path)
    store = _index(repo)[1]
    before = {row.path: row.sha for row in store.file_rows()}
    _write(repo, {
        "crlf.txt": b"one\r\nthree\r\n",
        "data/stock.csv": b"item,count\nnail,7\n",
        "data/orders.csv": SHOP["data/orders.csv"] + b"4,di,40\n",
    })
    git(repo, "rm", "-q", "bin.dat", "src/pkg/util.py")
    git(repo, "mv", "web/app.js", "web/moved.js")
    (repo / "docs" / "guide.md").chmod(0o755)
    head = _commit(repo, "change, add, remove and rename", SECOND + 60)
    report, store = _index(repo)
    assert (report.mode, report.head, report.files_removed) == ("incremental", head, 3)
    assert report.changed_paths == [
        "crlf.txt", "data/orders.csv", "data/stock.csv", "docs/guide.md", "web/moved.js",
    ]
    assert report.files_read == report.files_indexed == 5 and report.commits_indexed == 1
    rows = {row.path: row for row in store.file_rows()}
    assert sorted(rows) == _tracked(repo)
    assert [
        path for path, row in rows.items() if row.sha != git(repo, "rev-parse", f":{path}")
    ] == []
    assert rows["docs/guide.md"].mode == "100755"
    assert rows["web/moved.js"].sha == before["web/app.js"]  # renamed: the same bytes
    assert store.blob(before["web/app.js"]) == SHOP["web/app.js"]
    gone = ("bin.dat", "src/pkg/util.py", "crlf.txt", "data/orders.csv")
    assert [path for path in gone if store.blob(before[path]) is not None] == []
    assert store.symbols_of("web/app.js") == [] and store.imports_of("web/app.js") == []
    assert [found.path for found in store.symbols_named("go")] == ["web/moved.js"]
    assert [found.path for found in store.symbols_named("helper")] == ["src/pkg/ledger.py"]
    current = ["file", "chunk", "symbol"]
    assert store.search("helper", kinds=current, path_prefix="src/pkg/util.py") == []
    tables = {table.path: table.name for table in store.data_tables()}
    assert tables == {"data/orders.csv": "t_1", "data/people.csv": "t_2", "data/stock.csv": "t_3"}
    assert lookup.sql(store, "SELECT name FROM t_1 WHERE id = 4") == "name\ndi\n1 rows"
    assert lookup.history(store, "src/pkg/util.py").split("\n")[::2] == [  # of a file that is gone
        git(repo, "log", "-1", "--format=%H  %aI  %an  %s", commit)
        for commit in ("HEAD", "HEAD~2")
    ] + [
        "2 commits touch src/pkg/util.py (shown 2)",
    ]
    assert lookup.history(store, "src/pkg/util.py", limit=1).split("\n")[1:] == [
        "    src/pkg/util.py (+0 -2)", "2 commits touch src/pkg/util.py (shown 1)",
    ]
    out = tmp_path / "out"
    lookup.export(store, str(out))
    assert [path for path in _tracked(repo) if not _same(out / path, repo / path)] == []
    again = _index(repo)[0]
    assert (again.files_indexed, again.commits_indexed, again.head) == (0, 0, head)


def _as_the_previous_schema_left_it(store: KnowledgeStore) -> None:
    """Make the file of *store* what the version before the file tables wrote: the ``meta``
    and ``blocks`` tables alone, whose definitions did not change, and no ``schema`` meta."""
    with closing(sqlite3.connect(store.path)) as conn, conn:
        added = [name for (name,) in conn.execute("SELECT name FROM data_tables")]
        added += ["files", "blobs", "texts", "symbols", "imports", "data_tables", "pages"]
        for table in added:
            conn.execute(f'DROP TABLE "{table}"')
        conn.execute("DELETE FROM meta WHERE key IN ('schema', 'kind', 'table_seq')")


def _told(store: KnowledgeStore) -> dict[str, str]:
    """The ``last commit`` line of the ``file`` block of every file in *store*, by path:
    the third line after the path (which may hold a newline), ``""`` for a block that
    has none."""
    lines = {
        block.path: block.text.removeprefix(f"path: {block.path}\n").split("\n")[2]
        for block in store.iter_blocks("file")
    }
    return {path: line * line.startswith("last commit: ") for path, line in lines.items()}


def _last_commits(repo: Path) -> dict[str, str]:
    """The ``last commit`` line of every tracked file of *repo* (a submodule is none), as
    git tells it, by the path as a store spells it."""
    listed = subprocess.run(  # byte for byte: a name may begin with a newline or be no UTF-8
        ["git", "-C", str(repo), "ls-files", "-s", "-z"], capture_output=True, check=True,
    ).stdout
    told = {}
    for mode, _, name in (entry.partition(b"\t") for entry in listed.split(b"\0")[:-1]):
        if not mode.startswith(b"160000 "):
            sha, date = git(
                repo, "--literal-pathspecs", "log", "-1", "--format=%H %aI", "--",
                os.fsdecode(name),
            ).split()
            told[name.decode(errors="backslashreplace")] = f"last commit: {sha[:12]} ({date})"
    return told


def test_a_store_of_the_previous_schema_is_filled_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A store that holds blocks and no file tables is the one of the same repository: the
    next run keeps its history, reads every file once and answers every lookup after.
    No commit of that run tells the last one of a file, and a run looks up only so many
    (here none): the history that the store holds tells it of every file, and none waits
    for a lookup."""
    repo = _shop(tmp_path)
    first, store = _index(repo)
    commits = store.keys("commit")
    assert (_told(store), first.notes) == (_last_commits(repo), [])
    _as_the_previous_schema_left_it(store)
    old = KnowledgeStore(store.path)
    assert (old.get_meta("schema"), old.keys("commit"), old.file_rows()) == ("", commits, [])
    assert _fails(lookup.tree, old) == "the store holds no files: index the source first"
    lookups = index.MAX_LAST_TOUCH_LOOKUPS
    monkeypatch.setattr(index, "MAX_LAST_TOUCH_LOOKUPS", 0)
    report, store = _index(repo)
    assert (report.mode, report.files_indexed, report.commits_indexed) == (
        "incremental", len(SHOP) + 1, 0,
    )
    assert (_told(store), index.pending_touches(store)) == (_last_commits(repo), [])
    assert (report.changed_paths, report.notes) == ([], [index.REFILL_NOTE])
    assert (store.get_meta("schema"), store.keys("commit")) == (SCHEMA_VERSION, commits)
    assert [row.path for row in store.file_rows()] == _tracked(repo)
    assert lookup.sql(store, "SELECT count(*) FROM t_1").split("\n")[1] == "3"
    assert lookup.symbol(store, "Ledger.Entry.total").startswith("1 definitions of ")
    out = tmp_path / "out"
    lookup.export(store, str(out))
    assert [path for path in _tracked(repo) if not _same(out / path, repo / path)] == []
    again = _index(repo)[0]
    assert (again.files_indexed, again.notes) == (0, [])

    # A store of schema 2 does not tell which texts were extracted: it gets that column
    # when it is opened, its documents keep their text, and the next run reads every file.
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute("ALTER TABLE files DROP COLUMN extracted")
        conn.execute("UPDATE meta SET value = '2' WHERE key = 'schema'")
    opened = KnowledgeStore(store.path)
    assert lookup.read(opened, "docs/spec.docx").endswith("     2\tTwo years on every ledger.")
    # Of the files that run writes, the changed ones are told apart: one with new content
    # and one that stopped being a link to what it now holds (the same blob) tell the new
    # commit.  The others are told by the commits that the store holds, not by their
    # blocks: one whose block names another commit is put right, and one that no stored
    # commit changed (a record that was cut short names no file beyond the cut) waits for
    # its lookup.
    block = opened.get("file:bin.dat")
    assert block is not None
    wrong = block.text.replace(block.text.split("\n")[3], "last commit: abc (monday)")
    opened.upsert([replace(block, text=wrong)], "stamp")
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute("DELETE FROM blocks WHERE kind = 'change' AND path = 'run.sh'")
    (repo / "link.md").unlink()
    _write(repo, {"link.md": b"docs/guide.md", "crlf.txt": b"three\r\n"})
    _commit(repo, "the link is a file", SECOND + 60)
    report, store = _index(repo)
    assert (report.files_indexed, report.notes) == (len(SHOP) + 1, [index.REFILL_NOTE])
    assert report.changed_paths == ["crlf.txt", "link.md", "run.sh"]
    assert _told(store) == {**_last_commits(repo), "run.sh": ""}
    assert index.pending_touches(store) == ["run.sh"]
    monkeypatch.setattr(index, "MAX_LAST_TOUCH_LOOKUPS", lookups)
    assert _index(repo)[0].changed_paths == ["run.sh"]
    assert (_told(store), index.pending_touches(store)) == (_last_commits(repo), [])

    # A store of a later schema, or of one that is no number, was written by a newer
    # version of this code and may hold what this one cannot read: nothing opens it,
    # under any of its names, and no run fills it again (which would overwrite it), also
    # when the schema was raised after this process had opened the store.
    notes = tmp_path / "notes"
    _write(notes, {"a.txt": b"one\n"})
    plain = _index(notes)[1]
    kept = store.counts(), store.file_shas()
    newer = str(int(SCHEMA_VERSION) + 1)
    reads = f"this version reads schema {SCHEMA_VERSION} and older"
    for schema in (newer, "999", "3.5", "four"):
        store.set_meta(schema=schema)
        refused = [
            _fails(KnowledgeStore, store.path), _fails(index.open_store, "shop"),
            _fails(index.open_store, str(repo / "docs")), _fails(_index, repo),
            _fails(index.index_locked, repo, store),
        ]
        assert refused == [
            f"the knowledge store {store.path} was written by a newer version of "
            f"/git_extract_knowledge (schema {schema}; {reads}) "
            "and is left as it is: update KISS Sorcar to use it"
        ] * 5
    assert (store.counts(), store.file_shas(), store.get_meta("unfinished")) == (*kept, "")
    # Its newer writer may have ended without closing it, the last change still in the
    # write-ahead log: a refusal moves no page of the log into the file.
    crashed = (
        "import os, sqlite3, sys\n"
        "conn = sqlite3.connect(sys.argv[1])\n"
        "conn.execute(\"UPDATE meta SET value = '998' WHERE key = 'schema'\")\n"
        "conn.commit()\n"
        "os._exit(0)\n"
    )
    subprocess.run([sys.executable, "-c", crashed, str(store.path)], check=True)
    log = store.path.with_name(store.path.name + "-wal")
    left = store.path.read_bytes(), log.read_bytes()
    assert left[1]
    for error in (
        _fails(KnowledgeStore, store.path), _fails(index.open_store, "shop"),
        _fails(index.index_locked, repo, store),
    ):
        assert f"(schema 998; {reads})" in error
    assert (store.path.read_bytes(), log.read_bytes()) == left
    empty = tmp_path / "empty.sqlite3"  # a file that holds no table yet is a new store
    empty.touch()
    assert KnowledgeStore(empty).get_meta("schema") == ""
    assert index.open_store(str(notes / "sub")).path == plain.path  # the store beside it opens
    plain.set_meta(schema=newer)
    assert f"(schema {newer}; this version reads" in _fails(
        folder.index_folder_locked, notes, plain
    )
    assert (plain.get_meta("unfinished"), plain.get_meta("snapshot_open")) == ("", "")


ANY_BYTES = sys.platform != "darwin"
"""Whether a file name may hold a byte that is no UTF-8 (macOS refuses to create one)."""

ODD = (
    "tab\tname.txt", "new\nline.txt", "\nlead.txt", "a" * 40 + "\x1f",
    *(["caf\udce9.txt"] if ANY_BYTES else []),
)
"""File names with a tab, with a newline inside and in front, one that reads as the line
git writes of a commit, and, where the system takes it, one with a byte that is no UTF-8."""


def test_a_merge_is_the_last_commit_of_the_files_it_changed_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The last commit of a file is the newest commit of HEAD's history that changed it, as
    ``git log -1`` tells it.  A merge is the one of a file it changed itself (a conflict it
    resolved, an edit made while merging); a file it took over from a branch names the
    commit of that branch, also when a run before has stored that commit and when a store
    of an older version is filled anew.  A file that is staged and in no commit yet names
    the commit that deleted the one of its name."""
    repo = tmp_path / "work" / "mill"
    init_repo(repo)
    plain = ("rules.txt", "a.txt", "b.txt", "keep.txt", "late.txt", "lit\\xe9.txt")
    _write(repo, {name: b"base\n" for name in (*plain, *ODD)})
    # A submodule whose name a store would spell as it spells the last of the plain files.
    submodule = "lit\udce9.txt" if ANY_BYTES else "module"
    (repo / submodule).mkdir()
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{'1' * 40},{submodule}")
    base = _commit(repo, "base", FIRST)
    git(repo, "checkout", "-qb", "side")
    _write(repo, {"a.txt": b"side\n", "rules.txt": b"side\n"})
    _commit(repo, "side: a and the rules", FIRST + 60)
    _write(repo, {"b.txt": b"side\n"})
    _commit(repo, "side: b", FIRST + 120)
    git(repo, "checkout", "-q", "main")
    _write(repo, {"rules.txt": b"main\n"})
    _commit(repo, "main: the rules", FIRST + 180)
    git(repo, "merge", "-q", "side", check=False)  # stops: both lines changed the rules
    _write(repo, {name: b"merged\n" for name in ("rules.txt", *ODD)})
    merge = _commit(repo, "merge side", FIRST + 240)
    for branch, files in (  # the first run stores their commits as those of other refs
        ("topic", {name: b"topic\n" for name in ("keep.txt", "new.txt", plain[-1], ODD[-1])}),
        ("spare", {"late.txt": b"spare\n"}),
    ):
        git(repo, "checkout", "-qb", branch, merge)
        _write(repo, files)
        _commit(repo, f"{branch}: its files", FIRST + 300)
    _write(repo, {"late.txt": b"spare again\n"})
    _commit(repo, "spare: late again", FIRST + 330)
    git(repo, "checkout", "-q", "main")
    store = _index(repo)[1]
    assert (_told(store), index.pending_touches(store)) == (_last_commits(repo), [])

    # A merge of a branch whose commit a run before has stored: the run reads the merge
    # alone, and a lookup finds the commit that changed the files it brings in, also the
    # one of a file that the store cannot spell as git names it, and that of the file
    # itself where a submodule would be spelt alike.
    git(repo, "merge", "-q", "--no-ff", "-m", "merge topic", "topic")
    clean = git(repo, "rev-parse", "HEAD")
    assert index.merge_changes(repo, [clean, merge, base]) == {
        clean: set(),
        merge: {"rules.txt", *(name.replace("\udce9", "\\xe9") for name in ODD)},
    }
    assert index.merge_changes(repo, []) == {}  # not HEAD's, which git reads for no commit
    with pytest.raises(KnowledgeError, match="git log failed"):
        index.merge_changes(repo, ["0" * 40])  # a commit that git has not
    store = _index(repo)[1]
    assert (_told(store), index.pending_touches(store)) == (_last_commits(repo), [])
    # Beyond the lookups of a run (here none) such a file names the merge for the time
    # being, the newer of two that bring it in, and waits for the next run.
    lookups = index.MAX_LAST_TOUCH_LOOKUPS
    monkeypatch.setattr(index, "MAX_LAST_TOUCH_LOOKUPS", 0)
    for tip in ("spare~1", "spare"):
        git(repo, "merge", "-q", "--no-ff", "-m", f"merge {tip}", tip)
    sha, date = git(repo, "log", "-1", "--format=%H %aI").split()
    store = _index(repo)[1]
    waiting = {**_last_commits(repo), "late.txt": f"last commit: {sha[:12]} ({date})"}
    assert (_told(store), index.pending_touches(store)) == (waiting, ["late.txt"])
    monkeypatch.setattr(index, "MAX_LAST_TOUCH_LOOKUPS", lookups)
    report, store = _index(repo)
    assert (report.changed_paths, _told(store), index.pending_touches(store)) == (
        ["late.txt"], _last_commits(repo), [],
    )

    # A store of an older version, whose blocks name the merge for the files it brought
    # in, is filled anew: every file that is as the store holds it is told its last commit
    # by the commits the store holds, without a lookup.  A commit of a branch that is not
    # merged is none of them, and a file that changed since names the commit the run reads.
    git(repo, "checkout", "-qb", "draft")
    _write(repo, {"rules.txt": b"draft\n"})
    _commit(repo, "draft: the rules", FIRST + 360)
    git(repo, "checkout", "-q", "main")
    _write(repo, {"a.txt": b"main\n"})
    _commit(repo, "main: a", FIRST + 420)
    store = _index(repo)[1]
    block = store.get("file:b.txt")
    assert block is not None
    named = block.text.replace(_told(store)["b.txt"], f"last commit: {merge[:12]} (then)")
    store.upsert([replace(block, text=named)], "stamp")
    _write(repo, {"tab\tname.txt": b"again\n"})
    _commit(repo, "main: the tab file", FIRST + 480)
    monkeypatch.setattr(index, "MAX_LAST_TOUCH_LOOKUPS", 0)
    store.set_meta(schema="3")
    for changed in (["tab\tname.txt"], []):  # the second run: of a store without file tables
        report, store = _index(repo)
        told = report.changed_paths, report.notes, _told(store), index.pending_touches(store)
        assert told == (changed, [index.REFILL_NOTE], _last_commits(repo), [])
        _as_the_previous_schema_left_it(store)

    # A file that a commit deleted and that is staged again is none of HEAD's files: the
    # lookup finds that commit by the name the file is staged under, which is not the
    # one the store spells.
    monkeypatch.setattr(index, "MAX_LAST_TOUCH_LOOKUPS", lookups)
    git(repo, "rm", "-q", ODD[-1])
    _commit(repo, "main: without the last", FIRST + 540)
    _index(repo)
    _write(repo, {ODD[-1]: b"back\n"})
    git(repo, "add", "-A")
    store = _index(repo)[1]
    assert (_told(store), index.pending_touches(store)) == (_last_commits(repo), [])


def _age(*paths: Path) -> None:
    """Date *paths* a minute back: a folder run reads a younger file again the next time."""
    old = time.time() - 60
    for path in paths:
        os.utime(path, (old, old), follow_symlinks=False)


NOTES: dict[str, bytes] = {
    "README.md": b"# Notes\n\nhello world\n",
    "sub/a.py": b"import os\n\ndef f(x):\n    return x\n",
    "data.csv": b"id,name\n1,ann\n2,bob\n",
    "bin.dat": b"\0\1\2" * 10,
    "big.txt": b"0123456789abcdefghi\n" * 1250,
    "long.txt": b"one line\n",
    "spec.docx": _docx(DOCX_BODY),
    "secret.txt": b"hidden\n",
    "sub/node_modules/x/junk.js": b"junk",
    "sub/__pycache__/a.pyc": b"junk",
    ".DS_Store": b"junk",
    "nested/.git/HEAD": b"ref: refs/heads/main\n",
    "nested/f.txt": b"in a repository of its own\n",
}
"""The files of the folder of :func:`test_a_folder_is_indexed_as_snapshots_of_its_files`."""


def test_a_folder_is_indexed_as_snapshots_of_its_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plain folder is walked without following links, junk and nested repositories
    left out; a run reads the files whose size, time or mode changed and records what it
    found as a snapshot with the diff of every file, which history and search find."""
    monkeypatch.setattr(index, "MAX_STORED_BYTES", 20_000)
    root = tmp_path / "work" / "My Notes"
    _write(root, NOTES)
    os.symlink("README.md", root / "link")
    os.symlink("sub", root / "dirlink")
    os.mkfifo(root / "pipe")
    if ANY_BYTES:
        (root / "caf\udce9.txt").write_bytes(b"no UTF-8 name\n")
    (root / "sub" / "a.py").chmod(0o755)
    (root / "secret.txt").chmod(0)
    _age(*root.rglob("*"))
    report, store = _index(root)
    head, first_time = report.head, store.get_meta("indexed_at")
    files = [
        "README.md", "big.txt", "bin.dat", "data.csv", "dirlink", "link", "long.txt", "pipe",
        "secret.txt", "spec.docx", "sub/a.py",
    ]
    assert (report.kind, report.slug, report.mode) == ("folder", "my-notes", "full")
    assert report.changed_paths == files == [row.path for row in store.file_rows()]
    assert report.files_read == len(files) - 2  # all but the pipe and the unreadable file
    assert report.new_commits == [f"{head} 11 added, 0 changed, 0 removed"]
    assert report.notes == [
        "left out: nested/ (nested git repository, index it separately)",
        *(["left out: 'caf\\udce9.txt' (the name is not valid UTF-8)"] if ANY_BYTES else []),
        "not stored: big.txt (too large (25000 bytes))",
        "not stored: pipe (not a regular file)",
        "not stored: secret.txt (unreadable: Permission denied)",
    ]
    rows = {row.path: row for row in store.file_rows()}
    assert rows["big.txt"].sha == folder.blob_id(NOTES["big.txt"])  # hashed, not kept
    assert [rows[path].mode for path in ("sub/a.py", "link", "dirlink")] == [
        "100755", "120000", "120000",
    ]
    assert store.blob(rows["dirlink"].sha) == b"sub"
    assert store.blob(rows["bin.dat"].sha) == NOTES["bin.dat"]
    assert folders.registered_folders() == {str(root): "my-notes"}
    assert "source: a plain folder (no git repository)" in store.get("repo").text  # type: ignore[union-attr]
    assert "\nnested/ (nested git repository, index it separately)\n" in (
        store.get("dir:.").text  # type: ignore[union-attr]
    )
    told = index.format_report(report)
    assert "folder: " in told and "; read now: 9" in told

    # Nothing changed: no file is read, no snapshot is recorded.  A directory that cannot
    # be listed (no permission) or searched (read permission alone) loses nothing: its
    # files stay as they are stored.
    for mode in (0, 0o400):
        (root / "sub").chmod(mode)
        report = _index(root)[0]
        (root / "sub").chmod(0o755)
        assert (report.mode, report.files_read, report.files_indexed) == ("incremental", 0, 0)
        assert (report.head, report.new_commits, report.files_removed) == (head, [], 0)
        assert "not walked: sub (Permission denied)" in report.notes
        assert store.file_row("sub/a.py") == rows["sub/a.py"]
    assert store.keys("commit") == [f"commit:{head}"]

    _write(root, {
        "README.md": b"# Notes\n\nhello there world\nmore\n",
        "new.txt": b"fresh\n",
        "long.txt": b"".join(b"line %d\n" % number for number in range(2000)),
        "spec.docx": _docx(DOCX_BODY.replace("Two years", "Three years")),
    })
    (root / "sub" / "a.py").unlink()
    (root / "secret.txt").chmod(0o644)
    _age(root / "README.md", root / "new.txt", root / "long.txt", root / "spec.docx")
    report, store = _index(root)
    snap, time_now = report.head, store.get_meta("indexed_at")
    assert report.new_commits == [f"{snap} 1 added, 4 changed, 1 removed"]
    assert (report.previous_head, report.files_read, report.files_removed) == (head, 5, 1)
    assert report.changed_paths == ["README.md", "long.txt", "new.txt", "secret.txt", "spec.docx"]
    assert lookup.history(store, "README.md") == (
        f"{snap}  {time_now}  folder snapshot  1 added, 4 changed, 1 removed\n"
        "    README.md (+2 -1)\n"
        f"{head}  {first_time}  folder snapshot  11 added, 0 changed, 0 removed\n"
        "    README.md (+3 -0)\n"
        "2 snapshots touch README.md (shown 2)"
    )
    found = store.search("hello there world", k=1, kinds=["change"])
    assert [hit.block.key for hit in found] == [f"change:{snap}:README.md"]
    assert found[0].block.text.endswith(
        "--- a/README.md\n+++ b/README.md\n@@ -1,3 +1,4 @@\n # Notes\n \n"
        "-hello world\n+hello there world\n+more"
    )
    texts = {key.rpartition(":")[2]: store.get(key).text for key in store.keys("change")[-6:]}  # type: ignore[union-attr]
    assert texts["sub/a.py"].endswith(
        "file: sub/a.py (+0 -4)\n--- a/sub/a.py\n+++ /dev/null\n@@ -1,4 +0,0 @@\n"
        "-import os\n-\n-def f(x):\n-    return x"
    )
    assert texts["new.txt"].endswith("--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1 @@\n+fresh")
    assert texts["spec.docx"].endswith("-Two years on every ledger.\n+Three years on every ledger.")
    assert texts["secret.txt"].endswith(
        "file: secret.txt (+- --)\ncontent not compared (binary, not stored, or larger than "
        "1048576 bytes)"
    )
    cut = texts["long.txt"].split("\n")[-1]
    assert cut.startswith("… patch cut: ") and cut.endswith(" characters shown")
    assert len(texts["long.txt"]) <= index.MAX_PATCH_CHARS + 200
    assert store.file_row("sub/a.py") is None and store.symbols_named("f") == []
    assert store.blob(rows["sub/a.py"].sha) is None and store.blob(rows["README.md"].sha) is None
    assert lookup.read(store, "secret.txt").endswith("lines 1-1 of 1:\n     1\thidden")
    assert lookup.grep(store, "^line 1999$", "long.txt", count=True).startswith("long.txt:1\n")
    out = tmp_path / "out"
    assert lookup.export(store, str(out)).startswith("exported 9 files (")
    kept = [path for path in rows if path not in ("big.txt", "pipe", "sub/a.py")] + ["new.txt"]
    assert [path for path in kept if not _same(out / path, root / path)] == []

    # A file written in the last seconds may change again within its time stamp: it is
    # read once more, and a file that was read and is the same only has its time recorded.
    _write(root, {"young.txt": b"now\n"})
    assert _index(root)[0].files_read == 1
    report = _index(root)[0]
    assert (report.files_read, report.files_indexed, report.new_commits) == (1, 0, [])
    _write(root, {"young.txt": b"new\n"})  # an edit of the same size, dated at the time 0
    os.utime(root / "young.txt", ns=(0, 0))
    assert _index(root)[0].changed_paths == ["young.txt"]
    _age(root / "young.txt")
    assert [_index(root)[0].files_read for _ in range(2)] == [1, 0]

    # A row tells the file as it is now: one that cannot be read any more, an unreadable
    # file where a pipe was, and a pipe where an empty file of the same date was.
    (root / "young.txt").chmod(0)
    (root / "pipe").unlink()
    (root / "pipe").write_bytes(b"data\n")
    (root / "pipe").chmod(0)
    (root / "void").touch()
    os.utime(root / "void", ns=(1, 1))
    report = _index(root)[0]
    assert report.new_commits == [f"{report.head} 1 added, 2 changed, 0 removed"]
    (root / "void").unlink()
    os.mkfifo(root / "void")
    os.utime(root / "void", ns=(1, 1))
    store = _index(root)[1]
    assert [
        (row.size, row.stored, row.reason)
        for row in store.file_rows() if row.path in ("pipe", "void", "young.txt")
    ] == [
        (5, False, "unreadable: Permission denied"), (0, False, "not a regular file"),
        (4, False, "unreadable: Permission denied"),
    ]


def test_a_folder_run_that_died_is_completed_by_the_next(tmp_path: Path) -> None:
    """A run keeps, with each file it writes, the row the file had in the snapshot before:
    one that died half way left its snapshot open, and the next run completes it under
    the same name with every change since that snapshot, each told once and against the
    file as it was then.  A store of another schema is filled from every file and keeps
    its snapshots; another folder of the same name takes the memory over."""
    import resource  # Unix only, as the module is

    root = tmp_path / "work" / "notes"
    _write(root, {
        "a.txt": b"first\n", "b.txt": b"beta\n", "e.txt": b"echo\n", "f.txt": b"fox\n",
        "k.txt": b"keep\n", "z.bin": b"small\n",
    })
    _age(*root.iterdir())
    first, store = _index(root)
    # Before the run that dies: a file changed, one removed, one added; one more changed
    # and one more added, both to be undone.
    _write(root, {
        "a.txt": b"first\nsecond\n", "c.txt": b"gamma\n", "g.txt": b"gone\n",
        "k.txt": b"kept?\n", "z.bin": os.urandom(8 << 20),
    })
    (root / "b.txt").unlink()
    _age(*root.iterdir())
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (4 << 20, hard))  # no room for z.bin in the store
    try:
        with pytest.raises(sqlite3.OperationalError):
            _index(root)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    snap = store.get_meta("snapshot_open")
    assert snap and store.get_meta("head") == first.head
    assert store.get(f"commit:{snap}") is None
    assert lookup.read(store, "a.txt").endswith("     2\tsecond")  # written before it died
    kept = store.base_rows()
    assert lookup.coverage(store).endswith(
        "warning: the last index run did not finish; index the source again"
    )
    # After it: each of the three once more, and the two undone.
    _write(root, {
        "a.txt": b"first\nsecond\nthird\n", "d.txt": b"delta\n", "e.txt": b"echo\nmore\n",
        "k.txt": b"keep\n", "z.bin": b"small now\n",
    })
    (root / "f.txt").unlink()
    (root / "g.txt").unlink()
    _age(*root.iterdir())
    report, store = _index(root)
    assert (report.head, report.previous_head) == (snap, first.head)
    assert report.new_commits == [f"{snap} 2 added, 3 changed, 2 removed"]
    assert store.get(f"commit:{snap}").text.endswith(  # type: ignore[union-attr]
        "message:\n2 added, 3 changed, 2 removed\n"
        "files changed (7):\n  added deleted path\n"
        "      2     0 a.txt\n      0     1 b.txt\n      1     0 c.txt\n      1     0 d.txt\n"
        "      1     0 e.txt\n      0     1 f.txt\n      1     1 z.bin"
    )
    patches = {
        key.rpartition(":")[2]: store.get(key).text.partition("\nfile: ")[2]  # type: ignore[union-attr]
        for key in store.keys("change") if key.startswith(f"change:{snap}:")
    }
    assert patches == {
        "a.txt": "a.txt (+2 -0)\n--- a/a.txt\n+++ b/a.txt\n@@ -1 +1,3 @@\n first\n+second\n+third",
        "b.txt": "b.txt (+0 -1)\n--- a/b.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-beta",
        "c.txt": "c.txt (+1 -0)\n--- /dev/null\n+++ b/c.txt\n@@ -0,0 +1 @@\n+gamma",
        "d.txt": "d.txt (+1 -0)\n--- /dev/null\n+++ b/d.txt\n@@ -0,0 +1 @@\n+delta",
        "e.txt": "e.txt (+1 -0)\n--- a/e.txt\n+++ b/e.txt\n@@ -1 +1,2 @@\n echo\n+more",
        "f.txt": "f.txt (+0 -1)\n--- a/f.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-fox",
        "z.bin": "z.bin (+1 -1)\n--- a/z.bin\n+++ b/z.bin\n@@ -1 +1 @@\n-small\n+small now",
    }
    # The run that died kept the row of the snapshot before with each file it wrote (not
    # with the write that failed), and the store their bytes until the snapshot closed.
    assert {path: row and row.sha for path, row in kept.items()} == {
        "a.txt": folder.blob_id(b"first\n"), "c.txt": None, "g.txt": None,
        "k.txt": folder.blob_id(b"keep\n"),
    }
    assert store.base_rows() == {} and store.blob(folder.blob_id(b"first\n")) is None
    # A file that is back as it was keeps the snapshot before as its last change.
    assert f"last commit: {first.head} " in store.get("file:k.txt").text  # type: ignore[union-attr]
    assert "did not finish" not in lookup.coverage(store)
    assert lookup.history(store).split("\n")[-1] == "2 snapshots touch the source (shown 2)"
    report = _index(root)[0]  # nothing changed: no snapshot
    assert (report.head, report.files_indexed, report.new_commits) == (snap, 0, [])

    # As the version before left it: its data tables call a cut table complete, and a file
    # that did not change since was never read again.  The report names no changed file.
    # Each file keeps the last change that its block told on the line after the path, the
    # language and the size: a block that tells none there (it quotes such a line further
    # down) and a file whose block is gone tell none after.
    told = _told(store)
    quoting = store.get("file:a.txt")
    assert quoting is not None
    lines = quoting.text.split("\n")
    store.upsert([replace(quoting, text="\n".join([*lines[:3], *lines[4:], lines[3]]))], "stamp")
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute("DELETE FROM blocks WHERE key = 'file:k.txt'")
    store.set_meta(schema="3")
    report, store = _index(root)
    assert (report.files_read, report.files_indexed, report.new_commits) == (6, 6, [])
    assert (report.changed_paths, report.notes) == ([], [index.REFILL_NOTE])
    assert (report.head, len(store.keys("commit")), len(store.keys("change"))) == (snap, 2, 13)
    assert f"last commit: {snap} " in store.get("file:c.txt").text  # type: ignore[union-attr]
    assert _told(store) == {**told, "a.txt": "", "k.txt": ""} and all(told.values())

    other = tmp_path / "elsewhere" / "notes"
    _write(other, {"only.txt": b"other\n"})
    report, store = _index(other)
    assert (report.mode, report.previous_head, report.files_total) == ("full", "", 1)
    assert store.keys("commit") == [f"commit:{report.head}"]
    assert [row.path for row in store.file_rows()] == ["only.txt"]
    assert folders.registered_folders() == {str(root): "notes", str(other): "notes"}
    assert folders.folder_memory_domains(other / "deep" / "er") == {
        "notes": f"memory of the folder {other}"
    }
    assert folders.folder_memory_domains(tmp_path) == {}
    assert _fails(_index, other / "only.txt").endswith("is not a directory or a repository URL")
    # A notebook is compared as it is read: as the text of its cells.
    _write(other, {"book.ipynb": NOTEBOOK})
    _index(other)
    _write(other, {"book.ipynb": NOTEBOOK.replace(b"6 * 7", b"6 * 9")})
    changed = store.get(f"change:{_index(other)[0].head}:book.ipynb")
    assert changed.text.endswith("-total = 6 * 7\n+total = 6 * 9\n # %% [output]\n 42")  # type: ignore[union-attr]
    # A store of the schema before is of this one once every row was written again.  A run
    # that cannot list a directory keeps the rows of the files below it, and called the
    # store current: the table of a file that never changed again stayed as the version
    # before had left it, cut and called complete.
    _write(other, {"deep/cut.csv": b'a,b\n1,2\n3,"unfinished\n'})
    _age(*other.rglob("*"))
    _index(other)
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute("UPDATE data_tables SET truncated = 0")
    store.set_meta(schema="3")
    (other / "deep").chmod(0)
    try:
        report = _index(other)[0]
    finally:
        (other / "deep").chmod(0o755)
    (table,) = store.data_tables("deep/cut.csv")
    assert (report.files_read, store.get_meta("schema"), table.truncated) == (2, "3", False)
    report = _index(other)[0]
    (table,) = store.data_tables("deep/cut.csv")
    assert (report.files_read, store.get_meta("schema")) == (3, SCHEMA_VERSION)
    assert table.truncated and _index(other)[0].files_read == 0
    shutil.rmtree(other)
    source = index.Source(other, "folder", "notes", store.path.parent)
    assert _fails(index.index_source, source, store) == f"{other} is not a directory"


def _add_changes(store: KnowledgeStore, files: range) -> None:
    """Record twenty changes of each of the files ``f<n>.txt`` for the numbers *files*."""
    store.upsert(
        (
            Block("change", f"change:{sha:040x}:f{n}.txt", "", "", f"f{n}.txt", f"{sha:040x}")
            for n in files for sha in range(20)
        ),
        "2026-01-01T00:00:00Z",
    )


def _changes_cost(store: KnowledgeStore) -> float:
    """The processor time of asking the changes of a hundred files, the least of three."""
    costs = []
    for _ in range(3):
        started = time.process_time()
        for n in range(100):
            assert len(store.changes(f"f{n}.txt")) == 20
        costs.append(time.process_time() - started)
    return min(costs)


def test_the_changes_of_a_path_cost_the_same_in_a_larger_store(tmp_path: Path) -> None:
    """The changes of one file are found through the index on the path, so their cost does
    not grow with the changes of the other files.  It did: the store walked every change
    it holds, 1.3 s per file in a repository of a million changes, which made the plan of
    the pages of its 21 000 files a matter of hours."""
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    _add_changes(store, range(100))
    small = _changes_cost(store)
    _add_changes(store, range(100, 3000))  # thirty times the changes
    assert len(store.changes()) == 60_000
    assert _changes_cost(store) < 5 * small  # the walk cost twenty times as much


def test_history_and_coverage_tell_what_commits_and_pages_cover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``history`` lists the commits of a file, a directory or a glob, each file once
    however many blocks hold its patch; ``coverage`` counts the files by class and by
    page, and names the pages whose source changed or is gone."""
    monkeypatch.setattr(index, "MAX_PATCH_CHARS", 300)
    monkeypatch.setattr(lookup, "LISTED", 3)
    repo = _shop(tmp_path)
    head, first = git(repo, "rev-parse", "HEAD"), git(repo, "rev-parse", "HEAD~1")
    # Its block names no date within the characters a history reads of a commit.
    long_name = {"GIT_AUTHOR_NAME": "n" * 500}
    git(repo, "commit", "-q", "--allow-empty", "-m", "long name", env=long_name)
    odd = git(repo, "rev-parse", "HEAD")
    store = _index(repo)[1]
    assert len(store.keys("change")) > len(SHOP) + 2  # the patch of ledger.py is in parts
    whole = lookup.history(store).split("\n")
    assert [line.split("  ")[0] for line in whole[:3]] == [head, first, odd]
    assert whole[3:] == ["3 commits touch the source (shown 3)"]
    assert lookup.history(store, "src/pkg").split("\n")[1:] == [
        "    src/pkg/__init__.py (+2 -0)", "    src/pkg/ledger.py (+39 -0)",
        "    src/pkg/util.py (+2 -0)", "1 commits touch src/pkg (shown 1)",
    ]
    assert lookup.history(store, "src").split("\n")[3:] == [
        "    src/pkg/ledger.py (+39 -0)", "    … 1 more", "1 commits touch src (shown 1)",
    ]
    assert lookup.history(store, "docs/*.md", limit=1).split("\n")[1:] == [
        "    docs/guide.md (+1 -1)", "2 commits touch docs/*.md (shown 1)",
    ]
    assert _fails(lookup.history, store, "", 0) == "limit must be at least 1"
    assert "no file matches 'nope'" in _fails(lookup.history, store, "nope")

    rows = store.file_rows()
    assert lookup.coverage(store).split("\n") == [
        f"source: {repo} (git); HEAD {odd}; indexed {store.get_meta('indexed_at')}",
        f"files: {len(rows)}, {sum(row.size for row in rows)} bytes, "
        f"{sum(row.lines for row in rows)} lines",
        "by class: code 8, doc 6, data 2, binary 1, other 1",
        f"stored: {len(rows)}; not stored: 0",
        "stored without indexed text: binary 1",
        "data tables: 2 from 2 files",
        "pages: 0",
        f"files without a page: {len(rows)}",
        "  bin.dat", "  crlf.txt", "  data/orders.csv", f"  … {len(rows) - 3} more",
        "stale pages: 0",
    ]
    digest = lookup.source_digest(store, "docs, data/*.csv")
    assert digest == lookup.source_digest(store, " data/*.csv ,docs,, ")
    overview = Page("overview", "curated", "docs, data/*.csv", 0, digest, "s", "m", "2026-01-01")
    pages = [
        Page("file-crlf", "file", "crlf.txt"), Page("file-gone", "file", "gone.txt"),
        Page("dir-src-pkg", "dir", "src/pkg/"), Page("dir-gone", "dir", "old/dir"),
        Page("dir-root", "dir", "."), Page("glossary", "curated"), overview,
    ]
    for page in pages:
        store.put_page(page)
    assert store.set_file_page("file-crlf", ["crlf.txt", "nope.txt"]) == 1
    assert store.set_file_page("dir-src-pkg", [row.path for row in store.file_rows("src/pkg")]) == 3
    assert (store.page("overview"), store.page("nope")) == (overview, None)
    assert [page.name for page in store.pages("dir")] == ["dir-gone", "dir-root", "dir-src-pkg"]
    assert lookup.coverage(store).split("\n")[6:] == [
        "pages: 7, curated 2, dir 3, file 2",
        f"files without a page: {len(rows) - 4}",
        "  bin.dat", "  data/orders.csv", "  data/people.csv", f"  … {len(rows) - 7} more",
        "stale pages: 2",
        "  dir-gone (its directory old/dir is gone)", "  file-gone (its file gone.txt is gone)",
    ]
    assert "ledger.py  Python, 39 lines, " in lookup.tree(store, "src/pkg")
    assert lookup.tree(store, "src/pkg").count(", page dir-src-pkg") == 3

    # A page stays with its file through a change; one whose sources changed is stale.
    _write(repo, {"data/people.csv": b"id,city\n1,Paris\n", "crlf.txt": b"three\r\n"})
    _commit(repo, "fewer people", SECOND + 120)
    store = _index(repo)[1]
    assert store.file_row("crlf.txt").page == "file-crlf"  # type: ignore[union-attr]
    assert lookup.coverage(store).split("\n")[-4:] == [
        "stale pages: 3",
        "  dir-gone (its directory old/dir is gone)", "  file-gone (its file gone.txt is gone)",
        "  overview (its sources changed: docs, data/*.csv)",
    ]
    assert store.delete_page("file-crlf") and not store.delete_page("file-crlf")
    assert store.file_row("crlf.txt").page == ""  # type: ignore[union-attr]


def test_a_source_is_a_repository_a_folder_or_a_clone_url(tmp_path: Path, home: Path) -> None:
    """A path inside a work tree names its repository, any other directory a plain folder,
    a URL the checkout kept of it; the store of each is found again without the source."""
    repo = _shop(tmp_path)
    source = index.resolve_source(f" {repo / 'src' / 'pkg'} ")
    assert source == index.Source(repo, "git", "shop", home / "memories" / "shop")
    plain = tmp_path / "work" / "general"
    plain.mkdir()
    assert index.resolve_source(str(plain)) == index.Source(
        plain, "folder", "general-repo", home / "memories" / "general-repo",
    )
    assert "is a relative path" in _fails(index.resolve_source, "work/shop")
    assert "is not a directory or a repository URL" in _fails(index.resolve_source, str(repo / "x"))
    assert "no knowledge store for" in _fails(index.open_store, str(plain))  # not indexed yet

    url = repo.as_uri()
    report, store = _index(url)
    checkout = index.checkouts_dir() / "shop"
    assert (report.repo, report.slug, report.kind) == (str(checkout), "shop", "git")
    # Another repository of the same name is cloned beside it: each URL names its own
    # store, and a store that cannot be read is passed over.
    twin = tmp_path / "twin" / "shop"
    init_repo(twin)
    _write(twin, {"only.txt": b"twin\n"})
    _commit(twin, "the twin", FIRST)
    urls = [url, twin.as_uri()]
    stores = [store.path, _index(urls[1])[1].path]
    _write(home / "memories" / "damaged", {index.STORE_NAME: b"no database"})
    assert len(set(stores)) == 2
    assert [index.open_store(name).path for name in urls] == stores
    # A store of the version before the ``origin`` meta is the one of the URL that its
    # checkout was cloned from, and with the checkout gone it may be: it was called never
    # indexed.
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute("DELETE FROM meta WHERE key = 'origin'")
    assert [index.open_store(name).path for name in urls] == stores
    shutil.rmtree(checkout)  # the store answers for the URL without a clone
    assert index.open_store(urls[1]).path == stores[1]
    untold = _fails(index.open_store, url)
    assert untold.startswith(f"cannot tell which memory {url!r} belongs to: ") and (
        f"the store of {store.path.parent.name} does not say which URL its checkout was "
        "cloned from"
    ) in untold
    store.set_meta(origin=url)
    assert [index.open_store(name).path for name in urls] == stores
    assert lookup.read(index.open_store(url), "run.sh").endswith("     2\techo hi")
    # A newer version wrote it: found by its URL, and refused.
    store.set_meta(schema=str(int(SCHEMA_VERSION) + 1))
    assert "written by a newer version" in _fails(index.open_store, url)
    assert index.open_store(urls[1]).path == stores[1]  # the twin is not in its way
    store.set_meta(schema=SCHEMA_VERSION)
    # A URL that no store names may be the one of the store that cannot be read: it is not
    # called never indexed until that store is gone.
    other = "https://example.invalid/other.git"
    assert _fails(index.open_store, other) == (
        f"cannot tell which memory {other!r} belongs to: the store of damaged cannot be read "
        "(file is not a database). Pass the name of the memory instead."
    )
    shutil.rmtree(home / "memories" / "damaged")
    assert "no knowledge store for" in _fails(index.open_store, other)
    assert "'https://example.invalid/nope.git'" not in _fails(index.open_store, "shop2")

    # A registry that is no table of folders names none.
    registry = folders.registry_path()
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text("[1, 2]")
    assert folders.registered_folders() == {} and folders.folder_memory_domains(plain) == {}
    # Nor does an entry whose root is no folder below the root of the file system, or
    # whose name no memory can have; that root is no folder to index either.
    registry.write_text(
        f'{{"/": "everything", "relative": "notes", "{plain}": ["a"], "{plain}/b": 7,'
        f' "{plain}/c": null, "{plain}/d": "Not A Name", "{plain}/e": "general",'
        f' "{repo}": "shop"}}'
    )
    assert folders.registered_folders() == {str(repo): "shop"}
    assert folders.folder_memory_domains(plain / "d") == {}
    assert "is the root of the file system" in _fails(index.resolve_source, "/")
    registry.write_text("{broken")
    assert folders.registered_folders() == {}
    assert _index(plain)[0].files_total == 0 and folders.registered_folders() == {
        str(plain): "general-repo"
    }

    # A path at or below an indexed directory names its store, whether it exists or not:
    # a directory of a folder, and a linked work tree that was indexed and then removed.
    (plain / "sub").mkdir()
    assert [
        index.open_store(str(path)).path.parent.name for path in (plain / "sub", plain / "no" / "x")
    ] == ["general-repo"] * 2
    tree = tmp_path / "tree"
    git(repo, "worktree", "add", "-q", str(tree), "-b", "feature")
    assert _index(tree)[1].path == stores[0]  # in the memory of its repository
    git(repo, "worktree", "remove", "--force", str(tree))
    # The store answers for the removed work tree, and for any work tree of its repository.
    opened = [index.open_store(str(path)).path for path in (tree / "src", repo / "src")]
    assert opened == [stores[0]] * 2

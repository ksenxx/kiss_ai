# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the generated memory pages of ``/git_extract_knowledge``
(``kiss/agents/seas/git_extract_knowledge/git_knowledge_pages.py``).

Nothing is replaced by a double: the sources are real git repositories and folders in
``tmp_path``, indexed by ``index_source``; the pages are read back from the memory
directory, the ledger from the store.  A model call is ``ModelCalls.ask`` of a task that
runs on the scripted local model server, as the SEA makes it.  The calls of one run
arrive in no fixed order, so the server's handler here (:class:`PageWriter`) answers a
prompt by its subject instead of walking a script.

One branch of the module is not taken here: an outline entry without a signature
(``_outline_lines``).  The indexer gives every definition the line of its header, so only
a store filled by other means could hold one.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sqlite3
import sys
import threading
import time
import zipfile
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Any

import openpyxl  # type: ignore[import-untyped]
import pytest

from kiss.agents.seas.git_extract_knowledge import git_knowledge_index as index
from kiss.agents.seas.git_extract_knowledge import git_knowledge_lookup as lookup
from kiss.agents.seas.git_extract_knowledge import git_knowledge_pages as pages
from kiss.agents.seas.git_extract_knowledge.git_knowledge_lookup import source_digest
from kiss.agents.seas.git_extract_knowledge.git_knowledge_store import KnowledgeStore
from kiss.agents.seas.memory_jobs import ModelCalls
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.core.memoryfield import consolidate
from kiss.core.memoryfield.index import hashed_embedding
from kiss.core.memoryfield.pages import MemoryDir, now_iso
from kiss.core.memoryfield.tools import MemoryTools
from kiss.core.models.model_info import calculate_cost
from kiss.tests.agents.seas.conftest import git, hermetic_git_env, init_repo
from kiss.tests.agents.sorcar.local_model_server import MODEL, ScriptedHandler, serve, text_body
from kiss.tests.conftest import posix_only

pytestmark = posix_only("a symbolic link is among the files of the source")

PRICE = calculate_cost(MODEL, 500, 100)
"""What one reply of the server costs: ``text_body`` reports 500 prompt and 100 output tokens."""

OCT_5, OCT_6, NOV_1, NOV_2 = 1_759_665_600, 1_759_752_000, 1_762_000_000, 1_762_086_400
"""Author times of the commits: noon UTC of 2025-10-05 and 10-06, and two days of November."""

LEDGER = '''\
"""Ledger of a shop."""
import os

MAX_ENTRIES = 3


class Ledger:
    """Keeps the money of the shop."""

    def deposit(self, amount: int) -> None:
        """Add money to the ledger."""
        self.total = amount

    def withdraw(self, amount: int) -> None:
        self.total = -amount


def audit(ledger: Ledger) -> bool:
    """Check that the ledger adds up."""
    return os.path.exists("audit") or ledger is not None


def _private() -> None:
    return None
'''
BIG = (
    "".join(f"def f{i}():\n    return {i}\n\n\n" for i in range(4))
    + "class K:\n" + "".join(f"    def m{i}(self):\n        return {i}\n\n" for i in range(10))
    + "\n" + "".join(f"def g{i}():\n    return {i}\n\n\n" for i in range(5))
)
"""A module of 68 lines: four functions (lines 1-16), a class of ten methods that starts at
line 17 (the method ``m6`` at line 36), five functions."""
NOTEBOOK = json.dumps({
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": ["# Sales study\n", "Monthly totals."]},
        {"cell_type": "code", "metadata": {}, "execution_count": 1, "outputs": [],
         "source": ["total = 1 + 2\n", "print(total)"]},
    ],
    "metadata": {}, "nbformat": 4, "nbformat_minor": 5,
}, indent=1)
NOTES = "".join(f"note {i}\n" for i in range(25))
LONG_NAME = "docs/notes-of-the-release-that-went-out-in-the-spring-of-the-year.txt"
SHOP: dict[str, str] = {
    "src/pkg/ledger.py": LEDGER,
    "src/pkg/use.py": "from pkg.ledger import Ledger\n\n" + "V = Ledger()\n" * 20,
    "src/pkg/api.py": "".join(
        f"def endpoint_with_a_long_name_{i:02d}():\n    return {i}\n\n\n" for i in range(60)
    ),
    "src/pkg/tiny.py": "def tiny():\n    return 1\n",
    "tests/test_ledger.py": "from pkg.ledger import Ledger\n\n\n" + "".join(
        f"def test_case_{i}():\n    assert Ledger()\n\n\n" for i in range(6)
    ),
    "docs/guide.md": "# Guide\n\n" + "".join(f"## Step {i}\n\nDo step {i}.\n\n" for i in range(8)),
    "docs/wide.txt": ("x" * 400 + "\n") * 200,
    LONG_NAME: "".join(f"release note {i}\n" for i in range(21)),
    "data/orders.csv": "id,name,amount\n1,ann,10\n2,bob,20\n3,cy,5\n",
    "data/wide.csv": ",".join(f"c{i}" for i in range(32)) + "\n" + ",".join("7" * 32) + "\n",
    "data/broken.json": "{\n" + "".join(f'  "k{i}": {i},\n' for i in range(22)) + "\n",
    "data/plain.db": "".join(f"not a database, line {i}\n" for i in range(21)),
    "study.ipynb": NOTEBOOK,
    "web/app.min.js": "".join(f"var v{i}={i};\n" for i in range(30)),
    "blank.txt": "\n" * 25,
    "notes.txt": NOTES,
    "f" * 64: "".join(f"line {i}\n" for i in range(21)),
    "测试": "".join(f"行 {i}\n" for i in range(21)),
}
"""The text files of :func:`shop`: code, tests, documents, data and files with odd names."""

FILE_PAGES = [
    "blank.txt", "data/broken.json", "data/orders.csv", "data/plain.db", "data/stock.db",
    "data/wide.csv", "docs/guide.md", LONG_NAME, "docs/spec.docx", "docs/wide.txt", "f" * 64,
    "notes.txt", "src/pkg/api.py", "src/pkg/ledger.py", "src/pkg/use.py", "study.ipynb",
    "tests/test_ledger.py", "测试",
]
"""The files of the shop that get a page of their own, in the order of the plan.  The page
of their directory covers the others: a two-line module, a minified script, a binary file
and a symbolic link."""

DIRS = ["src/pkg/", "data/", "docs/", "src/", "tests/", "web/", "./ (root directory)"]
"""The titles of the directory pages of the shop in the order of the plan: deepest first."""

SUBJECTS = sorted(
    [f"the file `{path}`" for path in FILE_PAGES] + ["the commits of 2025-10"]
    + [f"the directory `{title}`" for title in DIRS]
)
"""What the 26 prompts of a first run over the shop are about."""

LEDGER_PAGE, GUIDE_PAGE = "kb-file-src-pkg-ledger-py-750fd8fc", "kb-file-docs-guide-md-792c5649"
NOTES_PAGE, ORDERS_PAGE = "kb-file-notes-txt-83348d28", "kb-file-data-orders-csv-70dea6d3"
PKG_PAGE, WEB_PAGE = "kb-dir-src-pkg-8bbf0928", "kb-dir-web-ca84d134"
UP_TO_DATE = (
    "generated pages to write: 0\nhand-written pages whose sources changed: 0\n"
    "hand-written pages whose sources are recorded from now on: 0\n"
    "ledger entries removed because their page is gone: 0"
)
"""What ``stale`` reports when every page matches the source."""


class PageWriter(ScriptedHandler):
    """Answer a prompt with a page about its subject, whatever the order of the calls.

    Attributes:
        silent: Part of a subject -> how many of the first replies to its prompt have no
            ``SUMMARY:`` line.
        blank: Part of a subject -> how many of the first replies to its prompt have
            nothing after ``SUMMARY:`` on its line.
        refused: Part of a subject -> how many of the first requests with its prompt are
            refused with an HTTP 400, which the model layer raises.
        long: Part of the subjects whose reply is longer than a page may be.
    """

    silent: dict[str, int] = {}
    blank: dict[str, int] = {}
    refused: dict[str, int] = {}
    long = "no subject"

    def do_POST(self) -> None:  # noqa: N802
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        subject = _subject(request)
        cls = type(self)
        with cls.lock:
            if cls.closed:
                self.close_connection = True
                return
            cls.requests.append(request)
            asked = cls.requests.count(request)
        facts = "\n".join(
            f"Fact {n} about {subject}." for n in range(1, 400 if cls.long in subject else 3)
        )
        status, body = 200, text_body(f"**SUMMARY:** Model on {subject}.\n\n## Purpose\n{facts}\n")
        if asked <= _times(cls.refused, subject):
            status, body = 400, b'{"error": {"message": "refused by the test"}}'
        elif asked <= _times(cls.silent, subject):
            body = text_body("I need more context to write this page.")
        elif asked <= _times(cls.blank, subject):
            body = text_body(f"SUMMARY: \n## Purpose\n{facts}\n")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _subject(request: dict[str, Any]) -> str:
    """What the page that *request* asks for is about, in the words of its prompt."""
    prompt = str(request["messages"][0]["content"])
    return prompt.partition("This page is about ")[2].partition(".\n")[0]


def _times(table: dict[str, int], subject: str) -> int:
    """The number *table* gives for the first of its keys that *subject* contains, else 0."""
    return next((count for part, count in table.items() if part in subject), 0)


def _spent(caller: ChatSorcarAgent) -> float:
    """What the task of *caller* spent so far, which is what the SEA hands to ``generate``."""
    return float(caller._budget_status()[0])


@contextmanager
def model() -> Iterator[tuple[Callable[[str], str], Callable[[], float], list[dict[str, Any]]]]:
    """Serve :class:`PageWriter` and yield ``(ask, spent, requests)``: one model call of a
    task that runs on the served model, what that task spent so far, and every request
    the server received."""
    with serve([], PageWriter) as (url, requests):
        caller = ChatSorcarAgent("pages-test")
        caller.model_name = MODEL
        caller.model_config = {"base_url": url, "api_key": "local"}
        caller.max_budget = 5.0
        calls = ModelCalls(caller, "Write the pages.")
        yield partial(calls.ask, MODEL), partial(_spent, caller), requests


class Meter:
    """A model whose every call costs a dollar, which is known when the call ends.

    The first call ends when a second worker is about to call the model: when that worker
    asks what was spent, which it then learns, or else when it calls.  That is the order
    of a first call that takes long and of a page that was handed to a worker before the
    budget was reached.

    Attributes:
        calls: The calls that ended.
    """

    def __init__(self) -> None:
        self.run = threading.get_ident()  # the thread of the run: the others are its workers
        self.lock = threading.Lock()
        self.arrived: Counter[str] = Counter()
        self.calls = 0
        self.second = threading.Event()
        self.ended = threading.Event()

    def _is_first(self, kind: str) -> bool:
        """Count one arrival of *kind* and return whether it is the first of its kind."""
        with self.lock:
            self.arrived[kind] += 1
            return self.arrived[kind] == 1

    def spent(self) -> float:
        """What the calls cost so far.  A worker that is not the first one to ask lets the
        first call end and waits for its cost."""
        if threading.get_ident() != self.run and not self._is_first("worker"):
            self.second.set()
            self.ended.wait(60)
        return float(self.calls)

    def ask(self, prompt: str) -> str:
        """One call; the first one ends when a second worker is about to call."""
        if self._is_first("call"):
            self.second.wait(60)
        self.second.set()
        with self.lock:
            self.calls += 1
        self.ended.set()
        return "SUMMARY: Metered.\n## Purpose\nText."


def _until(holds: Callable[[], bool], late: list[str], what: str) -> None:
    """Wait until *holds* does, which is asked every millisecond, for a minute at most.
    A wait that the time ended is noted in *late* by *what* it waited for: the test
    asserts that *late* is empty, so that none of its steps is taken by time alone."""
    deadline = time.monotonic() + 60
    while not (held := holds()) and time.monotonic() < deadline:
        time.sleep(0.001)
    if not held:
        late.append(what)


def _frames(thread: threading.Thread) -> Iterator[FrameType]:
    """The frames of *thread* as they are now, the innermost first."""
    frame = sys._current_frames().get(thread.ident or 0)
    while frame is not None:
        yield frame
        frame = frame.f_back


def _in_generator(thread: threading.Thread) -> bool:
    """Whether *thread* runs code of the generator, as a worker of a run does from the
    page it takes until it has told the run that the call of the page ended."""
    return any(frame.f_globals is vars(pages) for frame in _frames(thread))


def _is_drafting(thread: threading.Thread) -> bool:
    """Whether *thread* drafts a page."""
    return any(frame.f_code is pages._draft.__code__ for frame in _frames(thread))


class Staged:
    """A model for a run of several workers, which sets when a call ends and when the run
    goes on, as the model and the machine otherwise do.

    The subjects of *groups* are the pages in the order in which their calls end.  A call
    ends once the calls of its group have all come, so that they are in flight together,
    and the memory holds the pages of the subjects before it, which the run has written
    by then.  The calls for the subjects of *down* fail.

    The run asks what was spent before it starts a page.  ``spent`` holds it there until
    nothing is in flight: the pages that it started before, in the order of *groups*,
    have had their calls, and no worker is in the generator any more, where it tells the
    run that its call has ended.

    Attributes:
        calls: The subjects of the calls in the order in which they came.
        late: The waits that the time ended (:func:`_until`): none, the test asserts.
    """

    def __init__(self, memory: MemoryDir, groups: list[list[str]], down: set[str]) -> None:
        self.memory, self.down = memory, down
        self.order = [subject for group in groups for subject in group]
        self.together = {subject: set(group) for group in groups for subject in group}
        self.run = threading.current_thread()
        self.workers: set[threading.Thread] = set()
        self.calls: list[str] = []
        self.late: list[str] = []
        self.checks = 0

    def ask(self, prompt: str) -> str:
        """One call, which ends in its turn."""
        subject = prompt.partition("This page is about ")[2].partition(".\n")[0]
        self.workers.add(threading.current_thread())
        self.calls.append(subject)
        _until(partial(self._in_turn, subject), self.late, f"the turn of {subject}")
        if subject in self.down:
            raise ConnectionError("the model is down")
        return "SUMMARY: Staged.\n## Purpose\nText."

    def _in_turn(self, subject: str) -> bool:
        """Whether the call for *subject* may end; one that no group names may at once."""
        return subject not in self.together or (
            self.together[subject] <= set(self.calls)
            and len(self.memory.page_names()) >= self.order.index(subject)
        )

    def spent(self) -> float:
        """What the calls cost: nothing.  The run is held until nothing is in flight."""
        if threading.current_thread() is self.run:
            self.checks += 1
            _until(self._quiet, self.late, f"nothing in flight at check {self.checks}")
        return 0.0

    def _quiet(self) -> bool:
        """Whether nothing is in flight.  The run starts a page after each check but its
        first; only the pages of the groups are waited for."""
        started = self.order[:max(0, self.checks - 2)]
        calls = sum(1 + (subject in self.down) for subject in started)
        return len(self.calls) >= calls and not any(map(_in_generator, tuple(self.workers)))


class Late:
    """A model that is down, for a run of two workers: its second call, the retry for the
    first page, ends while the run drafts the second page.

    The run asks what was spent before it starts a page.  Before the second page,
    ``spent`` has a thread take the store for itself, as a connection in exclusive
    locking mode does: the run then waits where it drafts that page from the store.  The
    retry fails once the run is there, and the thread gives the store back when the
    worker has told the run that the call ended.

    Attributes:
        calls: The number of calls that came.
        late: The waits that the time ended (:func:`_until`): none, the test asserts.
    """

    def __init__(self, store: KnowledgeStore) -> None:
        self.store = store
        self.run = self.worker = threading.current_thread()
        self.calls = self.checks = 0
        self.late: list[str] = []

    def ask(self, prompt: str) -> str:
        """One call, which fails."""
        self.worker = threading.current_thread()
        self.calls += 1
        if self.calls == 2:
            _until(partial(_is_drafting, self.run), self.late, "the run drafts a page")
        raise ConnectionError("the model is down")

    def spent(self) -> float:
        """What the calls cost: nothing."""
        if threading.current_thread() is self.run:
            self.checks += 1
            if self.checks == 3:  # the first page is started, the second one is next
                taken = threading.Event()
                threading.Thread(target=self._take, args=(taken,)).start()
                _until(taken.is_set, self.late, "the store is taken")
        return 0.0

    def _take(self, taken: threading.Event) -> None:
        """Take the store until the worker has told the run that the retry ended."""
        with closing(sqlite3.connect(self.store.path, timeout=60)) as conn:
            conn.execute("PRAGMA locking_mode=EXCLUSIVE")
            conn.execute("BEGIN IMMEDIATE")
            taken.set()
            _until(self._told, self.late, "the worker tells the run")

    def _told(self) -> bool:
        """Whether the worker has told the run that the retry ended."""
        return self.calls == 2 and not _in_generator(self.worker)


@pytest.fixture(autouse=True)
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A ``$KISS_HOME`` of the test's own, and git without the user's configuration."""
    home = tmp_path / "kiss-home"
    home.mkdir()
    monkeypatch.setenv("KISS_HOME", str(home))
    hermetic_git_env(monkeypatch)
    return home


def _write(root: Path, files: dict[str, str]) -> None:
    """Write *files* (path -> text) below *root*."""
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")


def _docx(paragraphs: list[str]) -> bytes:
    """A Word document of *paragraphs*, with the same bytes whenever it is made."""
    body = "".join(f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>" for text in paragraphs)
    space = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr(
            zipfile.ZipInfo("word/document.xml", (2025, 1, 1, 0, 0, 0)),
            f'<w:document xmlns:w="{space}"><w:body>{body}</w:body></w:document>',
        )
    return data.getvalue()


def _commit(repo: Path, message: str, when: int) -> str:
    """Commit everything in *repo* at the author time *when* and return the commit id."""
    git(repo, "add", "-A")
    dates = {"GIT_AUTHOR_DATE": f"@{when} +0000", "GIT_COMMITTER_DATE": f"@{when} +0000"}
    git(repo, "commit", "-q", "-m", message, env=dates)
    return git(repo, "rev-parse", "HEAD")


def shop(tmp_path: Path) -> Path:
    """A ``shop`` repository of two commits in October 2025: :data:`SHOP`, a Word document,
    a SQLite database, a binary file and a symbolic link; the second commit adds the
    ledger's ``audit``."""
    repo = tmp_path / "work" / "shop"
    init_repo(repo)
    _write(repo, {**SHOP, "src/pkg/ledger.py": LEDGER.partition("def audit")[0]})
    spec = _docx(["Warranty terms", "Two years on every ledger."])
    (repo / "docs" / "spec.docx").write_bytes(spec)
    with closing(sqlite3.connect(repo / "data" / "stock.db")) as conn, conn:
        conn.execute("CREATE TABLE stock (item TEXT, qty INTEGER)")
        conn.executemany("INSERT INTO stock VALUES (?, ?)", [("pen", 4), ("ink", None)])
    (repo / "logo.bin").write_bytes(bytes(range(256)) * 4)
    os.symlink("docs/guide.md", repo / "link.md")
    _commit(repo, "first commit", OCT_5)
    _write(repo, {"src/pkg/ledger.py": LEDGER})
    _commit(repo, "audit the ledger", OCT_6)
    return repo


def _index(root: Path) -> tuple[KnowledgeStore, MemoryDir]:
    """Index the source at *root* as the tool does; return its store and its memory."""
    source = index.resolve_source(str(root))
    store = KnowledgeStore(source.memory_dir / index.STORE_NAME)
    with index.index_lock(store):
        index.index_source(source, store)
    return store, MemoryDir(source.memory_dir)


def _asked(requests: list[dict[str, Any]]) -> list[str]:
    """The subjects of *requests*, sorted."""
    return sorted(_subject(request) for request in requests)


def _prompts(requests: list[dict[str, Any]]) -> dict[str, str]:
    """The prompt of each of *requests* by its subject."""
    return {_subject(request): str(request["messages"][0]["content"]) for request in requests}


def _counts(run: pages.PageRun) -> tuple[int, int, int, int, int]:
    """The pages *run* wrote, left unchanged, deleted, wrote by code after a failure, and
    did not attempt."""
    return run.written, run.unchanged, run.deleted, run.failed, run.pending


def _is_in(thread: threading.Thread, method: Callable[..., Any], name: str) -> bool:
    """Whether *thread* is in *method*, of the memory or of the store, for the page *name*:
    it does what the method does, or waits for the lock that the method takes."""
    return any(
        frame.f_code is method.__code__ and frame.f_locals["name"] == name
        for frame in _frames(thread)
    )


def _store_meanwhile(
    store: KnowledgeStore, agent: MemoryDir, names: tuple[str, str, str, str],
    held: threading.Event, run: threading.Thread, late: list[str],
) -> None:
    """An agent at work during the run of the thread *run*; *names* are the pages
    ``(gone, stored, raced, swapped)``.  It holds the write lock of *store*, which it
    tells by *held*, so that the run waits where it drops the ledger entry of the page
    *gone*, which it has deleted; the agent then stores a page of its own under *stored*.
    Next it takes the lock of the memory and lets the run go on, which so waits where it
    deletes the page *raced*, with the text of that page read: the agent deletes the page
    first.  In the same way it puts other bytes under *swapped* when the run has read
    that page and not yet deleted it.  Between the two, the run waits for the store once
    more.  A wait of the agent that the time ended is noted in *late* (:func:`_until`)."""
    gone, stored, raced, swapped = names
    with closing(sqlite3.connect(store.path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        held.set()
        deleting = partial(_is_in, run, MemoryDir.delete)
        dropping = partial(_is_in, run, KnowledgeStore.delete_page)
        _until(partial(dropping, gone), late, f"the run drops the entry of {gone}")
        agent.write(stored, "An agent was first.", extra={"writer": "agent"})
        for name in (raced, swapped):
            page = agent.root / f"{name}.md"
            with agent._mutation_lock():
                conn.rollback()
                _until(partial(deleting, name), late, f"the run deletes {name}")
                page.unlink()
                if name == swapped:
                    page.write_text("An agent was first.\n", encoding="utf-8")
                conn.execute("BEGIN IMMEDIATE")
            _until(partial(dropping, name), late, f"the run drops the entry of {name}")


def test_first_run_writes_every_page_and_an_unchanged_source_costs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = shop(tmp_path)
    first, second = git(repo, "rev-parse", "HEAD~1"), git(repo, "rev-parse", "HEAD")
    blob = git(repo, "rev-parse", "HEAD:src/pkg/ledger.py")[:12]
    store, memory = _index(repo)
    plans = pages.plan_pages(store)
    names = [plan.name for plan in plans]
    assert [plan.title for plan in plans] == [*FILE_PAGES, "history 2025-10", *DIRS]
    assert [plan.family for plan in plans] == ["file"] * 18 + ["history"] + ["dir"] * 7
    assert {
        LEDGER_PAGE, PKG_PAGE, "kb-root", "kb-history-2025-10", "kb-file-0b5d7ed5",
        f"kb-file-{'f' * 60}-c94ef4d0",
        "kb-file-of-the-release-that-went-out-in-the-spring-of-the-year-txt-9d443cdd",
    } <= set(names)
    assert all(map(pages.is_generated, names)) and not pages.is_generated("overview")
    assert pages.stale(store, memory).startswith(
        "generated pages to write: 26\n  kb-file-blank-txt-af5757ab (blank.txt)\n"
    )
    monkeypatch.setattr(PageWriter, "long", "`notes.txt`")
    with model() as (ask, spent, requests):
        run = pages.generate(store, memory, ask, model=MODEL, spent=spent)
        assert _counts(run) == (26, 0, 0, 0, 0) and run.model == MODEL and run.errors == ()
        assert run.cost == pytest.approx(26 * PRICE)
        assert pages.format_run(run).startswith(
            "pages written: 26, unchanged: 0, deleted: 0, failed: 0, pending: 0\n"
            f"model: {MODEL}; cost ${26 * PRICE:.4f}; "
        )
        assert _asked(requests) == SUBJECTS
        again = pages.generate(store, memory, ask, model=MODEL, spent=spent)
        assert _counts(again) == (0, 26, 0, 0, 0) and again.cost == 0.0 and len(requests) == 26
    assert pages.stale(store, memory) == UP_TO_DATE

    assert sorted(memory.page_names()) == sorted(names)
    for name in names:
        page = memory.read(name)
        assert page.frontmatter["writer"] == pages.WRITER and page.frontmatter["verified"]
        assert len(page.body.encode()) <= pages.MAX_BODY_BYTES and len(page.raw.encode()) <= 8192
    page = memory.read(LEDGER_PAGE)
    assert [page.frontmatter[key] for key in ("title", "summary", "sources")] == [
        "src/pkg/ledger.py", "Model on the file `src/pkg/ledger.py`.", "src/pkg/ledger.py",
    ]
    assert page.body == (
        f"`src/pkg/ledger.py`: Python code, 24 lines, 470 bytes, blob `{blob}`. "
        f"Directory page: `{PKG_PAGE}`.\n\n"
        "## Definitions\n- `MAX_ENTRIES` variable L4\n"
        "- `Ledger` class L7-L15: `deposit` L10-L12, `withdraw` L14-L15\n"
        "- `audit` def L18-L20\n- `_private` def L23-L24\n\n"
        "Imports: os\n\nImported by (2): src/pkg/use.py, tests/test_ledger.py\n\n"
        f"## Last changes\n- `{second[:12]}` 2025-10-06 Test User: audit the ledger\n"
        f"- `{first[:12]}` 2025-10-05 Test User: first commit\n\n"
        "Exact content, with the commands of the page `knowledge-lookup`: "
        "`read-file <repo> src/pkg/ledger.py`; `outline <repo> src/pkg/ledger.py`; "
        "`grep <repo> PATTERN --path src/pkg/ledger.py`; `history <repo> src/pkg/ledger.py`.\n\n"
        "## Purpose\nFact 1 about the file `src/pkg/ledger.py`.\n"
        "Fact 2 about the file `src/pkg/ledger.py`.\n"
    )
    bodies = {plan.title: memory.read(plan.name).body for plan in plans}
    for title, text in [
        ("data/orders.csv", "## Tables\n- sql table `t_1` (`rows`): 3 rows, 3 columns\n"
                            "  - `id` INTEGER: 3 values, 3 distinct, min 1, max 3\n"),
        ("data/orders.csv", "  - row: id=3, name=cy, amount=5\n"),
        ("data/orders.csv", "; `sql <repo> 'SELECT * FROM t_1 LIMIT 20'`."),
        ("data/stock.db", "`data/stock.db`: data, 1 line of extracted text, "),
        ("data/stock.db", "  - `qty` INTEGER: 1 value, 1 distinct, min 4, max 4\n"
                          "  - row: item=pen, qty=4\n  - row: item=ink, qty=NULL\n"),
        ("data/wide.csv", "(`rows`): 1 row, 32 columns\n"),
        ("data/wide.csv", "  - … 2 more columns: `outline <repo> data/wide.csv`\n  - row: c0=7, "),
        ("data/broken.json", " Note of the indexer: json: JSONDecodeError: "),
        ("src/pkg/api.py", "- `endpoint_with_a_long_name_51` def L205-L206\n"
                           "- … 8 more: `outline <repo> src/pkg/api.py`\n"),
        ("docs/guide.md", "- `Guide` heading L1-L33: `Step 0` L3-L5, `Step 1` L7-L9, "),
        ("docs/spec.docx", "`docs/spec.docx`: doc, 2 lines of extracted text, "),
        ("study.ipynb", "`study.ipynb`: Jupyter code, 7 lines of extracted text, 350 bytes, "),
        ("测试", "`read-file <repo> '测试'`; `outline <repo> '测试'`; "),
        ("src/pkg/", "`src/pkg/`: directory, 4 files below it. This page lists 0 directories and "
                     "4 files directly in it. Parent directory page: `kb-dir-src-f27fede2`.\n"),
        ("src/pkg/", "- `ledger.py`: Model on the file `src/pkg/ledger.py`.\n- `tiny.py`: Python "
                     "code, 2 lines, 25 bytes. defines tiny. starts: def tiny(): / return 1\n"),
        ("web/", "- `app.min.js`: JavaScript code, 30 lines, 340 bytes. generated. "
                 "starts: var v0=0; / var v1=1; / var v2=2;\n"),
        ("src/", "This page lists 1 directory and 0 files directly in it. "),
        ("src/", "- `pkg/`: 4 files. Model on the directory `src/pkg/`.\n"),
        ("tests/", ", 1 file below it. This page lists 0 directories and 1 file directly in it. "),
        ("./ (root directory)",
         f"`./`: root directory of the git repository `{repo.resolve()}`, 22 files below it. This "
         "page lists 5 directories and 7 files directly in it.\n\n## Entries\n"
         "- `blank.txt`: Model on the file `blank.txt`.\n"
         "- `data/`: 5 files. Model on the directory `data/`.\n"),
        ("./ (root directory)", "- `link.md`: other, 1 line, 13 bytes. symbolic link to "
                                "docs/guide.md\n- `logo.bin`: binary, 1024 bytes\n"),
        ("./ (root directory)", ": `tree <repo>`; `grep <repo> PATTERN`; `history <repo>`. `tree` "
                                "names the page that covers each file.\n"),
        ("history 2025-10",
         "`history 2025-10`: 2 commits from 2025-10-05 to 2025-10-06 (UTC) by Test User (2).\n\n"
         f"## Commits\n- `{first[:12]}` 2025-10-05: first commit (Test User)\n"
         f"- `{second[:12]}` 2025-10-06: audit the ledger (Test User)\n\n"),
        ("history 2025-10", f": `history <repo>`; `read <repo> commit:{second}`. `read <repo> "
                            "change:<commit>:<path>` returns the patch of a file.\n"),
        ("notes.txt", "`history <repo> notes.txt`.\n\n## Purpose\nFact 1 about the file"),
    ]:
        assert text in bodies[title], (title, text)
    cut = bodies["notes.txt"]  # the reply was longer than a page: whole lines, then the mark
    assert cut.endswith(" about the file `notes.txt`.\n… cut here: the page is full\n")
    assert pages.MAX_BODY_BYTES - 60 < len(cut.encode()) <= pages.MAX_BODY_BYTES
    assert pages.lookup_hint("export", "data") == "export <repo> DEST --path data"
    # a path that begins like an option of the command line is printed so that it is none
    assert pages.lookup_hint("grep", "-opt/x.py") == "grep <repo> PATTERN --path ./-opt/x.py"

    prompts = _prompts(requests)
    for subject, text in [
        ("the file `src/pkg/ledger.py`", "You are writing one page of a knowledge memory about a "
                                         "git repository. Readers answer questions about it"),
        ("the file `src/pkg/ledger.py`", "\n## Purpose\n(what the file is for)\n"),
        ("the file `src/pkg/ledger.py`",
         "\nFacts (computed by code, exact):\n`src/pkg/ledger.py`: Python code, 24 lines, "),
        ("the file `src/pkg/ledger.py`",
         "Outline of these lines (each definition with its lines, signature and first docstring "
         "line):\n- `MAX_ENTRIES` variable L4: `MAX_ENTRIES = 3`\n"
         "- `Ledger` class L7-L15: `class Ledger`. Keeps the money of the shop.\n"
         "- `Ledger.deposit` def L10-L12: `def deposit(self, amount: int) -> None`. "
         "Add money to the ledger.\n"),
        ("the file `src/pkg/ledger.py`", "Lines 1-24 of `src/pkg/ledger.py`, each after its "
                                         'number:\n1| """Ledger of a shop."""\n2| import os\n'),
        ("the file `tests/test_ledger.py`", "\n## What is covered\n"),
        ("the file `data/orders.csv`", "\n## How to query it\n"),
        ("the file `data/orders.csv`", "First lines of `data/orders.csv`, each after its number:\n"
                                       "1| id,name,amount\n2| 1,ann,10\n"),
        ("the file `data/stock.db`", "First lines of the text extracted from `data/stock.db`, each "
                                     "after its number:\n1| CREATE TABLE stock (item TEXT, qty"),
        ("the file `study.ipynb`", "Lines 1-7 of the text extracted from `study.ipynb`, each after "
                                   "its number:\n1| # %% [markdown]\n2| # Sales study\n"),
        ("the file `docs/spec.docx`", "Lines 1-2 of the text extracted from `docs/spec.docx`, each "
                                      "after its number:\n1| Warranty terms\n2| Two years on"),
        ("the file `docs/wide.txt`", f"\n148| {'x' * 400}\n[52 more lines are not shown]\n"),
        ("the directory `src/pkg/`", "\n## What is where\n"),
        ("the directory `src/pkg/`", "Children, one per line (name: what it is):\n"
                                     "- `api.py`: Model on the file `src/pkg/api.py`.\n"),
        ("the commits of 2025-10", "\n## Notable changes\n"),
        ("the commits of 2025-10", f"The commits, oldest first:\ncommit {first}\n"
                                   "author: Test User <test@example.com>\n"),
        ("the commits of 2025-10", f"\n[the rest is not shown]\n\ncommit {second}\n"),
    ]:
        assert text in prompts[subject], (subject, text)

    covering = {row.path: row.page for row in store.file_rows()}
    assert set(covering.values()) <= set(names) and [
        covering[path] for path in ("src/pkg/tiny.py", "web/app.min.js", "link.md", "logo.bin")
    ] == [PKG_PAGE, WEB_PAGE, "kb-root", "kb-root"]
    assert all(covering[plan.source] == plan.name for plan in plans if plan.family == "file")
    ledger = {entry.name: (entry.digest, entry.model, entry.part) for entry in store.pages()}
    assert ledger == {plan.name: (plan.digest, MODEL, 1) for plan in plans}


def test_a_changed_source_rewrites_only_the_pages_it_touches(tmp_path: Path) -> None:
    repo = shop(tmp_path)
    store, memory = _index(repo)
    with model() as (ask, spent, requests):
        pages.generate(store, memory, ask, model=MODEL, spent=spent)
        _write(repo, {"src/pkg/ledger.py": LEDGER + "\n\ndef close() -> None:\n    return None\n"})
        (repo / "data" / "orders.csv").unlink()
        (repo / "web" / "app.min.js").unlink()
        third = _commit(repo, "close the ledger", NOV_1)
        _index(repo)
        # the branch moved to the new commit, so the page of October, which says where the
        # branch is, is written again with the pages of what changed
        assert pages.stale(store, memory) == (
            f"generated pages to write: 7\n  {LEDGER_PAGE} (src/pkg/ledger.py)\n"
            "  kb-history-2025-10 (history 2025-10)\n"
            f"  kb-history-2025-11 (history 2025-11)\n  {PKG_PAGE} (src/pkg/)\n"
            "  kb-dir-data-a17c9aaa (data/)\n  kb-dir-src-f27fede2 (src/)\n"
            "  kb-root (./ (root directory))\n" + UP_TO_DATE.partition("\n")[2]
        )
        memory.delete(ORDERS_PAGE)  # by hand, before the run: only the ledger still names it
        run = pages.generate(store, memory, ask, model=MODEL, spent=spent)
        assert _counts(run) == (7, 18, 1, 0, 0)  # the run deleted one page, the one of web/
        assert _asked(requests[26:]) == [
            "the commits of 2025-10", "the commits of 2025-11",
            "the directory `./ (root directory)`",
            "the directory `data/`", "the directory `src/`", "the directory `src/pkg/`",
            "the file `src/pkg/ledger.py`",
        ]
        names = set(memory.page_names())
        assert names == {entry.name for entry in store.pages()} and len(names) == 25
        assert not names & {ORDERS_PAGE, WEB_PAGE}
        body = memory.read(LEDGER_PAGE).body
        assert f"## Last changes\n- `{third[:12]}` 2025-11-01 Test User: close the ledger\n" in body
        assert "- `_private` def L23-L24\n- `close` def L27-L28\n" in body
        assert memory.read("kb-history-2025-11").body.startswith(
            "`history 2025-11`: 1 commit on 2025-11-01 (UTC) by Test User (1).\n\n## Commits\n"
        )
        root = memory.read("kb-root").body
        assert "20 files below it. This page lists 4 directories and 7 files" in root
        assert "`web/`" not in root and pages.stale(store, memory) == UP_TO_DATE

        # a generated page that is gone is written again, and the page that lists it after it;
        # a page nothing plans is deleted when the generator wrote it, and only then: the
        # ledger also names a page that is not there when the run begins and that an agent
        # stores before the run comes to it, a name that a link has, and two pages that the
        # run has read and not yet deleted when an agent deletes the one and puts other
        # bytes under the name of the other; none of the four is counted as deleted, what
        # is there stays, and the run says which page it meant to delete and did not
        memory.delete(NOTES_PAGE)
        gone, late, link, raced, swapped = (f"kb-file-gone-{digit * 8}" for digit in "01234")
        for name in (gone, raced, swapped):
            memory.write(name, "left over", extra={"writer": pages.WRITER})
        os.symlink(f"{gone}.md", memory.root / f"{link}.md")
        for name in (gone, late, link, raced, swapped):
            store.put_page(replace(store.pages("file")[0], name=name, source="gone.txt"))
        memory.write("kb-of-mine", "a page someone wrote by hand")
        # a file that is staged and in no commit has no last changes, and the changes that an
        # index run which died left without their commit are not among those of a file
        _write(repo, {"draft.txt": NOTES})
        git(repo, "add", "draft.txt")
        _index(repo)
        _write(repo, {"notes.txt": NOTES + "more\n"})
        git(repo, "commit", "-q", "-m", "more notes", "notes.txt")
        dead = next(index.iter_commits(repo, [git(repo, "rev-parse", "HEAD")]))
        store.upsert(index.change_blocks(dead), now_iso())
        held = threading.Event()
        waits: list[str] = []  # those of the agent that the time ended: none
        agent = threading.Thread(target=_store_meanwhile, args=(
            store, MemoryDir(memory.root), (gone, late, raced, swapped), held,
            threading.current_thread(), waits,
        ))
        agent.start()
        assert held.wait(60)
        run = pages.generate(store, memory, ask, model=MODEL, spent=spent)
        agent.join()
        assert waits == [] and _counts(run) == (3, 23, 1, 1, 0)
        assert run.errors == (
            f"{swapped} changed while it was being deleted (or is not UTF-8: then delete it); "
            "the next run looks at it again",
        )
        assert memory.read(late).body == memory.read(swapped).body == "An agent was first.\n"
        assert (memory.root / f"{link}.md").is_symlink() and raced not in memory.page_names()
        assert not any(store.page(name) for name in (late, link, raced, swapped))
        assert _asked(requests[33:]) == [
            "the directory `./ (root directory)`", "the file `draft.txt`", "the file `notes.txt`",
        ]
        assert "## Last changes" not in memory.read("kb-file-draft-txt-7f953c9a").body
        assert "Test User: first commit\n\nExact content" in memory.read(NOTES_PAGE).body
    assert {"kb-of-mine", NOTES_PAGE} <= set(memory.page_names())
    assert gone not in memory.page_names() and store.page(gone) is None


def test_a_failing_model_leaves_pages_written_by_code_for_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = shop(tmp_path)
    store, memory = _index(repo)
    api_page, use_page = "kb-file-src-pkg-api-py-546e882f", "kb-file-src-pkg-use-py-fbf74006"
    monkeypatch.setattr(
        PageWriter, "silent", {"pkg/ledger.py": 2, "pkg/api.py": 2, "`notes.txt`": 1}
    )
    monkeypatch.setattr(PageWriter, "blank", {"pkg/use.py": 2})  # the heading is no summary
    monkeypatch.setattr(PageWriter, "refused", {"guide.md": 2, "orders.csv": 1})
    with model() as (ask, spent, requests):
        run = pages.generate(store, memory, ask, model=MODEL, spent=spent)
        # a second call for six pages; the three refused calls cost nothing
        assert _counts(run) == (22, 0, 0, 4, 0) and len(requests) == 32
        assert run.cost == pytest.approx(29 * PRICE)
        errors = sorted(run.errors)
        assert errors[0].startswith(f"{GUIDE_PAGE}: BadRequestError: ")
        assert "refused by the test" in errors[0] and errors[1:] == [
            f"{api_page}: the reply has no SUMMARY line",
            f"{LEDGER_PAGE}: the reply has no SUMMARY line",
            f"{use_page}: the reply has no SUMMARY line",
        ]
        assert (
            "\nfailed pages, which the next run tries again (one whose model call failed was "
            "written by code):\n  kb-file-"
        ) in pages.format_run(run)
        page = memory.read(LEDGER_PAGE)
        summary = "Python code, 24 lines: MAX_ENTRIES, Ledger, audit, _private"
        assert page.frontmatter["summary"] == summary
        assert (
            "## Outline\n- `MAX_ENTRIES` variable L4: `MAX_ENTRIES = 3`\n"
            "- `Ledger` class L7-L15: `class Ledger`. Keeps the money of the shop.\n"
        ) in page.body
        assert '\n\n## First lines\n````\n"""Ledger of a shop."""\nimport os\n' in page.body
        assert page.body.endswith("\ndef _private() -> None:\n    return None\n````\n")
        guide = memory.read(GUIDE_PAGE)
        assert guide.frontmatter["summary"] == (
            "Markdown doc, 34 lines: Guide: Step 0, Step 1, Step 2, Step 3, Step 4, Step 5, "
            "Step 6, Step 7"
        )
        assert "## Outline" not in guide.body and "## First lines\n````\n# Guide\n" in guide.body
        cut = str(memory.read(api_page).frontmatter["summary"])
        assert cut.startswith("Python code, 240 lines: endpoint_with_a_long_name_00, ")
        assert cut.endswith("…") and len(cut) <= 200
        assert f"- `ledger.py`: {summary}\n" in memory.read(PKG_PAGE).body
        by_code = {entry.name for entry in store.pages() if not entry.model}
        assert by_code == {LEDGER_PAGE, GUIDE_PAGE, api_page, use_page}

        retry = pages.generate(store, memory, ask, model=MODEL, spent=spent)  # and their parents
        assert _counts(retry) == (8, 18, 0, 0, 0) and len(requests) == 40
        assert {entry.model for entry in store.pages()} == {MODEL}
        assert memory.read(LEDGER_PAGE).frontmatter["summary"] == (
            "Model on the file `src/pkg/ledger.py`."
        )


def test_a_model_that_keeps_failing_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model that fails for page after page is down or refuses the caller: the run stops
    asking and leaves the other pages pending, where it would write each of them by code
    after two failed calls.  A page that the model writes in between ends the row.  The
    row is counted in the order in which the calls ended, the run looks at what has ended
    before it starts a page, and a run that has stopped starts no page again."""
    store, memory = _index(shop(tmp_path))
    monkeypatch.setattr(pages, "FAILED_IN_A_ROW", 3)
    stop = (
        "the model failed for 3 pages in a row: the run stopped asking and left the "
        "other pages pending"
    )
    # four workers and a model that is down: its calls fail at once, one after the other
    # with nothing in flight, so the run starts three pages and not a fourth
    first = [f"the file `{path}`" for path in FILE_PAGES[:3]]
    down = Staged(memory, [[subject] for subject in first], set(first))
    run = pages.generate(
        store, memory, down.ask, model="down", workers=4, spent=down.spent, max_budget=1.0
    )
    assert down.late == [] and down.calls == [subject for subject in first for _ in range(2)]
    assert _counts(run) == (0, 0, 0, 3, 23) and run.errors[3:] == (stop,)

    failing = [*FILE_PAGES[:2], *FILE_PAGES[3:6]]  # two in a row, one written, three in a row
    monkeypatch.setattr(PageWriter, "refused", {f"`{path}`": 2 for path in failing})
    with model() as (ask, spent, requests):
        run = pages.generate(store, memory, ask, model=MODEL, workers=1, spent=spent)
        assert _counts(run) == (1, 0, 0, 5, 20) and len(requests) == 11
        assert _asked(requests[:11]) == sorted(
            [f"the file `{path}`" for path in failing] * 2 + [f"the file `{FILE_PAGES[2]}`"]
        )
        assert len(run.errors) == 6 and run.errors[5] == stop
        assert pages.format_run(run).endswith(
            f"\n  {stop}\npending pages were not attempted (budget or limit reached, "
            "or the model kept failing): run again"
        )
        after = pages.generate(store, memory, ask, model=MODEL, spent=spent)
        assert _counts(after) == (25, 1, 0, 0, 0) and after.errors == ()

    # eight workers, whose calls are in flight together and end in another order than
    # they began in: the files of a, b and c fail, and a page that the model writes ends
    # before the third of them, so the run goes on.  Of the directories, three fail in a
    # row: the run stops with two calls in flight, of which one writes its page and the
    # other fails; it does not start the root for that, and says once, last, why it stopped
    repo = tmp_path / "work" / "row"
    init_repo(repo)
    _write(repo, {f"{name}/notes.txt": NOTES for name in "abcde"})
    _commit(repo, "first commit", OCT_5)
    store, memory = _index(repo)
    file, folder = "the file `{}/notes.txt`".format, "the directory `{}/`".format
    waves = [[*map(file, "abdce"), "the commits of 2025-10"], [*map(folder, "abcde")]]
    staged = Staged(memory, waves, {*map(file, "abc"), *map(folder, "abce")})
    run = pages.generate(store, memory, staged.ask, model="staged", workers=8)
    assert _counts(run) == (4, 0, 0, 7, 1) and len(staged.calls) == 18 and staged.late == []
    assert ["".join(line.split("-")[1:3]) for line in run.errors[:-1]] == [
        "filea", "fileb", "filec", "dira", "dirb", "dirc", "dire",
    ]
    assert run.errors[-1] == stop and run.errors.count(stop) == 1
    monkeypatch.setattr(lookup, "LISTED", 5)  # a long list of failed pages is cut; that line is not
    assert f"\n  … 2 more\n  {stop}\npending pages were not " in pages.format_run(run)

    # a call that ends while the run drafts the next page counts as well: the last thing
    # that the run does before it starts a call is to look at the calls that have ended.
    # Here one failed page stops the run: the retry for the file of a/ ends while the run
    # drafts the page of the file of b/, which it does not start
    monkeypatch.setattr(pages, "FAILED_IN_A_ROW", 1)
    late = Late(store)
    run = pages.generate(
        store, memory, late.ask, model="late", workers=2, spent=late.spent, max_budget=1.0
    )
    assert (late.late, late.calls, _counts(run)) == ([], 2, (0, 4, 0, 1, 7))


def test_the_budget_stops_a_run_and_the_next_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = shop(tmp_path)
    store, memory = _index(repo)
    broken = "kb-file-data-broken-json-14432a94"
    monkeypatch.setattr(PageWriter, "silent", {"orders.csv": 1})
    with model() as (ask, spent, requests):
        run = pages.generate(
            store, memory, ask, model=MODEL, workers=1, spent=spent, max_budget=2.5 * PRICE
        )
        # the third call reaches the budget and its reply is no page: it is not asked again
        assert _counts(run) == (2, 0, 0, 1, 23) and run.cost == pytest.approx(3 * PRICE)
        assert run.errors == (f"{ORDERS_PAGE}: budget reached before the retry",)
        assert _asked(requests) == [f"the file `{path}`" for path in FILE_PAGES[:3]]
        assert pages.format_run(run).endswith(
            "\npending pages were not attempted (budget or limit reached, or the model kept "
            "failing): run again"
        )
        assert {row.path for row in store.file_rows() if row.page} == set(FILE_PAGES[:3])
        assert pages.stale(store, memory).startswith(
            "generated pages to write: 23\n  kb-file-data-plain-db-86d9dbcf (data/plain.db)\n"
        )
        rest = pages.generate(store, memory, ask, model=MODEL, spent=spent)
        assert _counts(rest) == (24, 2, 0, 0, 0) and len(requests) == 27

        # two pages are lost; a run that stops after the first leaves the root page, which
        # lists the other, as it is, and the next run writes what is left
        memory.delete(broken)
        memory.delete(NOTES_PAGE)
        assert pages.stale(store, memory).endswith(
            f"\nledger entries removed because their page is gone: 2\n  {broken}\n  {NOTES_PAGE}"
        )
        one = pages.generate(store, memory, ask, model=MODEL, spent=spent, limit=1)
        assert _counts(one) == (1, 23, 0, 0, 2)
        assert _asked(requests[27:]) == ["the file `data/broken.json`"]
        last = pages.generate(store, memory, ask, model=MODEL, spent=spent)
        assert _counts(last) == (3, 23, 0, 0, 0)
        assert _asked(requests[28:]) == [
            "the directory `./ (root directory)`", "the directory `data/`", "the file `notes.txt`",
        ]

        # no call starts once the budget is reached: a page that a worker got before the
        # first call ended, and whose call would start after it, waits for the next run
        memory.delete(broken)
        memory.delete(NOTES_PAGE)
        meter = Meter()
        metered = pages.generate(
            store, memory, meter.ask, model="meter", workers=2, spent=meter.spent, max_budget=1.0
        )
        assert (meter.calls, metered.cost, metered.errors) == (1, 1.0, ())
        assert _counts(metered) == (1, 23, 0, 0, 2)  # the other page, and a directory above
        assert [entry.model for entry in store.pages()].count("meter") == 1
        rest = pages.generate(store, memory, ask, model=MODEL, spent=spent)
        assert _counts(rest) == (3, 23, 0, 0, 0)
    assert pages.stale(store, memory) == UP_TO_DATE


def test_long_files_big_directories_and_busy_months_get_several_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    limits = {"PART_LINES": 20, "MAX_PARTS": 3, "DIR_ENTRIES": 3, "HISTORY_COMMITS": 2}
    for name, value in {**limits, "PROFILE_SECONDS": 0.0}.items():
        monkeypatch.setattr(pages, name, value)
    repo = tmp_path / "work" / "big"
    init_repo(repo)
    _write(repo, {
        "big.py": BIG,
        "long.txt": "".join(f"line {i}\n" for i in range(50)),
        "blank.txt": "\n" * 25,
        "test_big.py": "".join(f"def test_{i}():\n    assert {i}\n\n" for i in range(10)),
        "rows.csv": "n,word\n" + "".join(f"{i},w{i % 7}\n" for i in range(4000)),
        **{f"many/f{i}.txt": f"file {i}\n" for i in range(7)},
    })
    (repo / "manual.docx").write_bytes(_docx([f"Paragraph {i}" for i in range(30)]))
    book = openpyxl.Workbook()
    book.remove(book.worksheets[0])
    sheet = book.create_sheet("Prices")
    for cells in (["item", "price"], ["pen", 2], ["ink", 5]):
        sheet.append(cells)
    book.save(repo / "book.xlsx")
    first = _commit(repo, "first", NOV_1)
    _write(repo, {"many/f0.txt": "file zero\n"})
    _commit(repo, "second", NOV_2)
    _write(repo, {"many/f1.txt": "file one\n"})
    third = _commit(repo, "third", NOV_2 + 60)
    store, memory = _index(repo)
    plans = pages.plan_pages(store)
    names = [plan.name for plan in plans]
    big, many = "kb-file-big-py-d60c5bd6", "kb-dir-many-f2547020"
    # a part of code ends before a function or class of the module, the last takes the rest;
    # text is cut by lines, a document by the lines of its extracted text; a test file, a
    # workbook and a csv file get one page whatever their length
    assert [plan.title for plan in plans] == [
        "big.py (part 1 of 3, lines 1-16)", "big.py (part 2 of 3, lines 17-35)",
        "big.py (part 3 of 3, lines 36-68)", "blank.txt (part 1 of 2, lines 1-20)",
        "blank.txt (part 2 of 2, lines 21-25)", "book.xlsx", "long.txt (part 1 of 3, lines 1-20)",
        "long.txt (part 2 of 3, lines 21-40)", "long.txt (part 3 of 3, lines 41-50)",
        "manual.docx (part 1 of 2, lines 1-20)", "manual.docx (part 2 of 2, lines 21-30)",
        "rows.csv", "test_big.py", "history 2025-11 (part 1 of 2)", "history 2025-11 (part 2 of 2)",
        "many/ (part 1 of 3)", "many/ (part 2 of 3)", "many/ (part 3 of 3)",
        "./ (root directory) (part 1 of 3)", "./ (root directory) (part 2 of 3)",
        "./ (root directory) (part 3 of 3)",
    ]
    assert names[:3] == [big, f"{big}-p2", f"{big}-p3"] and names[13:] == [
        "kb-history-2025-11", "kb-history-2025-11-p2", many, f"{many}-p2", f"{many}-p3",
        "kb-root", "kb-root-p2", "kb-root-p3",
    ]

    run = pages.generate(store, memory, None)  # no model: code writes every page
    assert _counts(run) == (21, 0, 0, 0, 0) and run.model == "" and run.cost == 0.0
    assert pages.format_run(run).startswith(
        "pages written: 21, unchanged: 0, deleted: 0, failed: 0, pending: 0\n"
        "model: none (pages written by code); cost $0.0000; "
    )
    assert {entry.model for entry in store.pages()} == {""}
    assert [memory.read(name).frontmatter["summary"] for name in names] == [
        "Python code, 68 lines: f0, f1, f2, f3",
        "Lines 17-35 of `big.py`: K: m0, m1, m2, m3, m4, m5",
        "Lines 36-68 of `big.py`: m6, m7, m8, m9, g0, g1, g2, g3, g4",
        "Text doc, 25 lines",
        "Lines 21-25 of `blank.txt`",
        "Data: tables Prices (2 rows: item, price)",
        "Text doc, 50 lines: line 0",
        "Lines 21-40 of `long.txt`: line 20",
        "Lines 41-50 of `long.txt`: line 40",
        "Doc, 30 lines of extracted text: Paragraph 0",
        "Lines 21-30 of `manual.docx`: Paragraph 20",
        "Data, 4001 lines: tables rows (4000 rows: n, word)",
        "Python test, 30 lines: test_0, test_1, test_2, test_3, test_4, test_5, test_6, test_7, "
        "test_8, test_9",
        "2 commits in 2025-11: second; first",
        "1 commit in 2025-11: third",
        "Directory many/ (part 1 of 3) with 0 directories and 3 files: f0.txt, f1.txt, f2.txt",
        "Directory many/ (part 2 of 3) with 0 directories and 3 files: f3.txt, f4.txt, f5.txt",
        "Directory many/ (part 3 of 3) with 0 directories and 1 file: f6.txt",
        "Directory ./ (part 1 of 3) with 0 directories and 3 files: big.py, blank.txt, book.xlsx",
        "Directory ./ (part 2 of 3) with 1 directory and 2 files: long.txt, manual.docx, many/",
        "Directory ./ (part 3 of 3) with 0 directories and 2 files: rows.csv, test_big.py",
    ]
    bodies = {plan.title.partition(" (")[0] + f"#{plan.part}": memory.read(plan.name).body
              for plan in plans}
    for key, text in [
        ("big.py#1", f" This page is part 1 of 3; part N from 2 on is the page `{big}-pN`. "
                     "Lines of the parts: 1: L1-L16, 2: L17-L35, 3: L36-L68. Directory page: "
                     "`kb-root`.\n"),
        ("big.py#1", f"## Last changes\n- `{first[:12]}` 2025-11-01 Test User: first\n\n"),
        ("big.py#1", ": `read-file <repo> big.py --lines 1-16`; `outline <repo> big.py`; "),
        ("big.py#1", "\n\n## Outline\n- `f0` def L1-L2: `def f0()`\n"),
        ("big.py#1", "\n\n## First lines\n````\ndef f0():\n    return 0\n"),
        ("big.py#2", f" is part 2 of 3: lines 17-35. The file as a whole: page `{big}`. "),
        ("big.py#2", "## Definitions\n- `K` class L17-L46: `m0` L18-L19, `m1` L21-L22, "),
        ("big.py#3", "## Definitions\n- `K.m6` def L36-L37\n"),
        ("book.xlsx#1", "- sql table `t_1` (`Prices`): 2 rows, 2 columns\n"
                        "  - `item` TEXT: 2 values, 2 distinct, min ink, max pen\n"),
        ("rows.csv#1", "- sql table `t_2` (`rows`): 4000 rows, 2 columns\n"
                       "  - columns: `n` INTEGER, `word` TEXT; no profile (interrupted)\n"),
        ("rows.csv#1", "\n\n## First lines\n````\nn,word\n0,w0\n"),
        ("manual.docx#2", "`manual.docx`: doc, 30 lines of extracted text, "),
        ("manual.docx#2", "`read-file <repo> manual.docx --lines 21-30`"),
        ("manual.docx#2", "\n\n## First lines\n````\nParagraph 20\n"),
        ("many/#2", " It is part 2 of 3 of the directory, in name order: `f3.txt` to `f5.txt`. "
                    "Parent directory page: `kb-root`.\n"),
        ("many/#2", "- `f3.txt`: Text doc, 1 line, 7 bytes. starts: file 3\n"),
        ("./#2", ", 14 files below it. This page lists 1 directory and 2 files directly in it. It "
                 "is part 2 of 3 of the directory, in name order: `long.txt` to `many/`.\n\n"),
        ("./#2", "- `many/`: 7 files. Directory many/ (part 1 of 3) with 0 directories and 3 "),
        ("history 2025-11#1", "`history 2025-11 (part 1 of 2)`: 2 commits from 2025-11-01 to "
                              "2025-11-02 (UTC) by Test User (2).\n"),
        ("history 2025-11#2",
         "`history 2025-11 (part 2 of 2)`: 1 commit on 2025-11-02 (UTC) by Test User (1).\n\n"
         f"## Commits\n- `{third[:12]}` 2025-11-02: third (Test User)\n"),
    ]:
        assert text in bodies[key], (key, text)
    assert "## Last changes" not in bodies["big.py#2"]  # on the first page of a file only
    assert "lines" not in bodies["book.xlsx#1"].partition("\n")[0]  # a workbook has no text
    assert "## First lines" not in bodies["book.xlsx#1"]

    with model() as (ask, spent, requests):  # a model writes again what code wrote
        run = pages.generate(store, memory, ask, model=MODEL, spent=spent)
        assert _counts(run) == (21, 0, 0, 0, 0) and len(requests) == 21
    prompts = _prompts(requests)
    whole = "the file `big.py`; the page is part 1 of 3 and quotes lines 1-16, but its summary is "
    for subject, text in [
        (f"{whole}about the whole file", " that says what this file is and does.\n"),
        (f"{whole}about the whole file",
         "Outline of the whole file (each definition with its lines, signature and first docstring "
         "line):\n- `f0` def L1-L2: `def f0()`\n"),
        (f"{whole}about the whole file", "- `g4` def L65-L66: `def g4()`\n\nLines 1-16 of "
                                         "`big.py`, each after its number:\n1| def f0():\n"),
        ("the file `big.py`, lines 17-35 (part 2 of 3)", " what lines 17-35 of the file hold.\n"),
        ("the file `big.py`, lines 17-35 (part 2 of 3)",
         "\n\nOutline of these lines (each definition with its lines, signature and first "
         "docstring line):\n- `K` class L17-L46: `class K`\n"),
        ("the file `big.py`, lines 36-68 (part 3 of 3)", "\n[13 more lines are not shown]\n"),
        ("the file `manual.docx`, lines 21-30 (part 2 of 2)",
         "Lines 21-30 of the text extracted from `manual.docx`, each after its number:\n21| Para"),
        ("the directory `many/`, part 2 of 3 of its children", " what this directory holds.\n"),
        ("the directory `./ (root directory)`, part 3 of 3 of its children",
         "- `rows.csv`: Model on the file `rows.csv`.\n"),
        ("the commits of 2025-11, part 2 of 2 (oldest first)", f"oldest first:\ncommit {third}\n"),
    ]:
        assert text in prompts[subject], (subject, text)
    assert "each after its number" not in prompts["the file `book.xlsx`"]
    again = pages.generate(store, memory, None)  # and code leaves alone what a model wrote
    assert _counts(again) == (0, 21, 0, 0, 0) and {e.model for e in store.pages()} == {MODEL}


def test_a_plain_folder_gets_pages_and_a_limit_leaves_the_rest_for_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pages, "ENTRIES_BYTES", 60)  # no room to say what an entry is
    folder = tmp_path / "work" / "papers"
    listing = "".join(f"item {i}\n" for i in range(21))
    _write(folder, {"notes.txt": NOTES, "sub/list.txt": listing, "sub/tiny.txt": "one\n"})
    store, memory = _index(folder)
    plans = pages.plan_pages(store)
    month, sub = plans[2].source, plans[3].name
    assert [plan.title for plan in plans] == [
        "notes.txt", "sub/list.txt", f"history {month}", "sub/", "./ (root directory)",
    ]
    with model() as (ask, spent, requests):
        run = pages.generate(store, memory, ask, model=MODEL, spent=spent, limit=2)
        assert _counts(run) == (2, 0, 0, 0, 3) and len(requests) == 2
        assert {row.path: row.page for row in store.file_rows()} == {
            "notes.txt": NOTES_PAGE, "sub/list.txt": plans[1].name, "sub/tiny.txt": "",
        }
        rest = pages.generate(store, memory, ask, model=MODEL, spent=spent)
        assert _counts(rest) == (3, 2, 0, 0, 0)
        prompts = _prompts(requests)
        _write(folder, {"notes.txt": NOTES + "one more\n"})
        _index(folder)  # a second snapshot: the file, its month and the root are written again
        assert pages.generate(store, memory, ask, model=MODEL, spent=spent).written == 3
    assert all(" a knowledge memory about a folder of files. " in text for text in prompts.values())
    assert "The snapshots, oldest first:\n" in prompts[f"the snapshots of {month}"]
    # the prompt says what each entry is; the page, which has no room for that, names them
    entry = "- `tiny.txt`: Text doc, 1 line, 4 bytes. starts: one\n"
    assert entry in prompts["the directory `sub/`"]
    assert "\n\n## Entries\n- `list.txt`\n- `tiny.txt`\n\nExact content" in memory.read(sub).body
    assert [row.page for row in store.file_rows()] == [NOTES_PAGE, plans[1].name, sub]
    assert memory.read("kb-root").body.startswith(
        f"`./`: root directory of the folder `{folder.resolve()}`, 3 files below it. "
    )
    history = "\n".join(memory.read(entry.name).body for entry in store.pages("history"))
    counted = re.findall(r"^`history [\d-]+`: (\d) snapshots? .* \(UTC\) by ", history, re.M)
    assert sum(map(int, counted)) == 2 and "\n\n## Snapshots\n- `snap-" in history


def _wordy(prompt: str) -> str:
    """A model that writes more than a page holds: a summary of 200 characters of three
    bytes each (of four bytes each for a month of history) and sections of 13,000 bytes,
    which begin, for the file ``-dash.txt``, with a character that UTF-8 cannot encode."""
    sign = "𝄞" if "This page is about the snapshots of " in prompt else "概"
    odd = "\ud800" if "This page is about the file `-dash.txt`" in prompt else ""
    return f"SUMMARY: {sign * 200}\n## Purpose\n{odd}" + "长句子。\n" * 1000


def _entry_list(body: str) -> str:
    """The list of children in the directory page *body*, which ends before the commands."""
    return body.partition("\n\n## Entries\n")[2].partition("\n\nExact content, ")[0]


def _filling(odd: bool, prompt: str) -> str:
    """A model that fills a page with lines of two bytes, which begin one byte later when
    *odd*, after a summary that takes 1,200 bytes of the frontmatter."""
    return f"SUMMARY: {'概' * 200}\n## Purpose{'!' * odd}\n" + "a\n" * 5000


def test_names_and_paths_of_any_length_are_on_pages_of_at_most_8192_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = tmp_path / "work" / "wide"
    folder.mkdir(parents=True)
    store, memory = _index(folder)
    # a source without a file has its root page, which says so
    assert [plan.title for plan in pages.plan_pages(store)] == ["./ (root directory)"]
    assert _counts(pages.generate(store, memory, None)) == (1, 0, 0, 0, 0)
    assert memory.read("kb-root").body.startswith(
        f"`./`: root directory of the folder `{folder.resolve()}`, 0 files below it. This page "
        "lists 0 directories and 0 files directly in it.\n\n## Entries\nThe source holds no "
        "file.\n\nExact content, "
    )
    assert store.pages("dir")[0].summary == (
        "Directory ./ with 0 directories and 0 files: the source holds no file"
    )

    names = [f"{i:03}-" + "n" * 100 + ".txt" for i in range(100)]
    deep = "/".join(["目录" * 12] * 3)
    _write(folder, dict.fromkeys(names, "one\n"))
    _write(folder, {f"{deep}/长文件.md": NOTES, "-dash.txt": NOTES})
    _index(folder)
    plans = pages.plan_pages(store)
    assert [plan.title for plan in plans[-3:]] == [
        f"./ (root directory) (part {number} of 3)" for number in (1, 2, 3)
    ]
    run = pages.generate(store, memory, _wordy, model="wordy")
    assert _counts(run) == (9, 0, 0, 0, 0) and len(plans) == 9
    # every page is a file of at most 8,192 bytes, which a reply that was cut fills
    sizes = [len((memory.root / f"{plan.name}.md").read_bytes()) for plan in plans]
    assert all(8192 - 13 <= size <= 8192 for size in sizes), sizes

    # every name is on a part of its directory, in a list that is whole, and what the list
    # says of an entry is cut by bytes
    parts = [memory.read(plan.name).body for plan in plans[-3:]]
    listed = [_entry_list(body) for body in parts]
    assert [len(entries.split("\n")) for entries in listed] == [39, 38, 25]
    assert all(len(entries.encode()) <= pages.ENTRIES_BYTES for entries in listed)
    assert all(f"- `{name}`" in "\n".join(listed) for name in ["-dash.txt", *names])
    assert listed[2].endswith(f"\n- `{'目录' * 12}/`: 1 file. {'概' * 17}…")
    assert all(body.endswith("\n长句子。\n… cut here: the page is full\n") for body in parts)

    # a path longer than a page shows is cut on its own page, which says where the whole
    # path is; the summary of a page is cut by bytes as well
    cut = f"{'目录' * 12}/{'目录' * 7}…"
    page = memory.read(plans[1].name)
    assert (page.frontmatter["title"], page.frontmatter["sources"]) == (cut, cut)
    assert page.body.startswith(
        f"`{cut}`: Markdown doc, 25 lines, 190 bytes, blob `{store.file_rows()[-1].sha[:12]}`. "
        "The path is cut at `…`: `tree <repo> '**'` lists every file with its whole path and "
        "its page. Directory page: `kb-dir-"
    )
    whole = [line for line in lookup.tree(store, "**").split("\n") if f"{deep}/长文件.md" in line]
    assert len(whole) == 1 and plans[1].name in whole[0]
    assert memory.read(plans[2].name).frontmatter["summary"] == "𝄞" * 149 + "…"
    assert memory.read("kb-root").frontmatter["summary"] == "概" * 200

    # a name that begins with a dash is no option in the commands of its page, and what
    # UTF-8 cannot encode in a reply is replaced
    dash = memory.read(plans[0].name).body
    assert ": `read-file <repo> ./-dash.txt`; `outline <repo> ./-dash.txt`; " in dash
    assert "\n\n## Purpose\n?长句子。\n" in dash
    assert lookup.read(store, "./-dash.txt").endswith("\n    25\tnote 24")

    # a page is written once, into a file whose size is known before: lines of two bytes
    # fill it to the last line that fits, one byte or two below the limit, whether the page
    # is written again (with the key that someone added to its frontmatter) or is new
    first = plans[0].name
    memory.write(first, dash, extra={"reviewed": "by hand"})
    measured: dict[tuple[bool, bool], list[int]] = {}
    for new, odd in [(False, False), (False, True), (True, False), (True, True)]:
        monkeypatch.setattr(pages, "GENERATOR_VERSION", f"{new} {odd}")  # every page again
        for plan in plans if new else ():
            memory.delete(plan.name)
        run = pages.generate(store, memory, partial(_filling, odd), model="filling")
        assert _counts(run) == (9, 0, 0, 0, 0)
        assert (memory.read(first).frontmatter.get("reviewed") == "by hand") is not new
        files = [memory.root / f"{plan.name}.md" for plan in plans]
        measured[new, odd] = [len(file.read_bytes()) for file in files]
    for new in (False, True):
        filled = [{even, odd} for even, odd in zip(measured[new, False], measured[new, True])]
        assert filled == [{8190, 8191}] * 9, (new, measured)

    # a frontmatter that someone filled leaves no room for a body: the page fails alone,
    # and stays as it is
    stored = memory.write(first, "Soon.", extra={"note": "x" * 8192}).raw
    monkeypatch.setattr(pages, "GENERATOR_VERSION", "the next one")
    run = pages.generate(store, memory, None)
    assert _counts(run) == (8, 0, 0, 1, 0) and run.errors == (
        f"{first}: ValueError: the frontmatter of the stored page leaves no room for a body; "
        "delete the page",
    )
    assert memory.read(first).raw == stored


def test_two_sources_never_share_a_page_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pages, "HASH_DIGITS", 0)  # no hash in a name: `a.b` and `a-b` share one
    folder = tmp_path / "work" / "twins"
    _write(folder, {
        "a.b": NOTES, "a-b": NOTES + "more\n", "solo.txt": NOTES, "x.y/in.txt": NOTES,
        "x.y/sub/tiny.txt": "one\n", "x-y/tiny.txt": "two\n",
    })
    store, memory = _index(folder)
    sha = {path: hashlib.sha1(path.encode()).hexdigest() for path in ("a.b", "a-b", "x.y", "x-y")}
    named = {plan.title: plan.name for plan in pages.plan_pages(store)}
    month = next(title for title in named if title.startswith("history ")).partition(" ")[2]
    # the sources that would share a name are named with the whole hash, the others are not
    assert named == {
        "a-b": f"kb-file-a-b-{sha['a-b']}", "a.b": f"kb-file-a-b-{sha['a.b']}",
        "solo.txt": "kb-file-solo-txt", "x.y/in.txt": "kb-file-x-y-in-txt",
        f"history {month}": f"kb-history-{month}", "x.y/sub/": "kb-dir-x-y-sub",
        "x-y/": f"kb-dir-x-y-{sha['x-y']}", "x.y/": f"kb-dir-x-y-{sha['x.y']}",
        "./ (root directory)": "kb-root",
    }
    assert _counts(pages.generate(store, memory, None)) == (9, 0, 0, 0, 0)
    assert set(memory.page_names()) == set(named.values())
    # and the pages name each other by those names
    below = f"irectory page: `kb-dir-x-y-{sha['x.y']}`."
    assert f" D{below}" in memory.read("kb-file-x-y-in-txt").body
    assert f" Parent d{below}" in memory.read("kb-dir-x-y-sub").body
    assert {row.path: row.page for row in store.file_rows()} == {
        "a-b": named["a-b"], "a.b": named["a.b"], "solo.txt": "kb-file-solo-txt",
        "x-y/tiny.txt": named["x-y/"], "x.y/in.txt": "kb-file-x-y-in-txt",
        "x.y/sub/tiny.txt": "kb-dir-x-y-sub",
    }

    # a source that comes later renames the page of the one whose name it would share: the
    # pages that name the old page are written again, so no page names a page that is gone
    later = tmp_path / "work" / "later"
    _write(later, {"x.y/in.txt": NOTES, "x.y/sub/tiny.txt": "one\n"})
    store, memory = _index(later)
    assert _counts(pages.generate(store, memory, None)) == (5, 0, 0, 0, 0)
    assert "`kb-dir-x-y`" in memory.read("kb-file-x-y-in-txt").body
    _write(later, {"x-y/tiny.txt": "two\n"})
    _index(later)
    every = [f"{plan.name} ({plan.title})" for plan in pages.plan_pages(store)]
    assert len(every) == 6 and pages.stale(store, memory).startswith(
        "generated pages to write: 6\n  " + "\n  ".join(every) + "\nhand-written pages "
    )
    assert _counts(pages.generate(store, memory, None)) == (6, 0, 1, 0, 0)
    names = memory.page_names()
    bodies = "".join(memory.read(name).body for name in names)
    assert set(re.findall(r"`(kb-[^`]*)`", bodies)) == {"kb-root", f"kb-dir-x-y-{sha['x.y']}"}
    assert "kb-dir-x-y" not in names and {"kb-root", f"kb-dir-x-y-{sha['x.y']}"} <= set(names)
    assert pages.stale(store, memory) == UP_TO_DATE


def _hand_written(report: str) -> str:
    """What the *report* of ``stale`` says of the pages that the generator does not write."""
    return report[report.index("hand-written pages whose sources changed"):]


def _meddled(agent: MemoryDir, taken: dict[str, str], prompt: str) -> str:
    """A model that is asked while an agent is at work: *agent* stores a page of its own under
    the name that *taken* gives for the file that *prompt* is about."""
    name = taken.get(prompt.partition("This page is about the file `")[2].partition("`")[0])
    if name:
        agent.write(name, "An agent was first.", extra={"writer": "agent"})
    return "SUMMARY: A model wrote this.\n## Purpose\nText."


def test_hand_written_pages_are_reported_when_their_sources_change(tmp_path: Path) -> None:
    repo = shop(tmp_path)
    store, memory = _index(repo)
    for name, sources in [
        ("overview", ""), ("faq", ""), ("glossary", ""), ("design", "docs/guide.md"),
        ("architecture", "tests, nope"),
    ]:
        memory.write(name, f"What an agent wrote: {name}.", extra={"sources": sources})
    declared = "src/pkg, docs/guide.md, https://example.com/x, nothing/here"
    untracked = "name no file of the source and are not tracked"
    assert pages.record_curated(store, "overview", declared) == (
        f"warning: these sources of overview {untracked}: https://example.com/x, nothing/here"
    )
    assert pages.record_curated(store, "faq", "data/*.csv") == ""
    assert pages.record_curated(store, "lost", "nothing") == (
        f"warning: these sources of lost {untracked}: nothing"
    )
    assert pages.record_curated(store, "kb-root", "src") == (  # a name of the generator's
        "warning: kb-root is the name of a generated page (kb-*) and is not recorded as "
        "hand-written"
    )
    ledger = {
        entry.name: (entry.source, entry.part, entry.digest) for entry in store.pages("curated")
    }
    assert ledger == {
        "overview": ("src/pkg, docs/guide.md", 0, source_digest(store, "src/pkg, docs/guide.md")),
        "faq": ("data/*.csv", 0, source_digest(store, "data/*.csv")),
        "lost": ("", 0, ""),
    }
    # a page is recorded with the sources that it declared, however they are spaced, and not
    # with others; a page that was never recorded is not
    assert pages.is_recorded(store, "overview", declared.replace(", ", " ,"))
    assert not pages.is_recorded(store, "overview", "src/pkg")
    assert not pages.is_recorded(store, "glossary", "")
    # pages that name sources and are not in the ledger are recorded; an entry without a
    # page is dropped; a page without sources is none of the generator's business
    assert _hand_written(pages.stale(store, memory)) == (
        "hand-written pages whose sources changed: 0\n"
        "hand-written pages whose sources are recorded from now on: 2\n"
        f"  architecture (warning: these sources of architecture {untracked}: nope)\n  design\n"
        "ledger entries removed because their page is gone: 1\n  lost"
    )

    _write(repo, {
        "src/pkg/ledger.py": LEDGER + "# audited\n", "src/pkg/new.py": "NEW = 1\n",
        "data/more.csv": "a,b\n1,2\n",
    })
    (repo / "src" / "pkg" / "tiny.py").unlink()
    _commit(repo, "change the sources", NOV_1)
    _index(repo)
    # the generator leaves the pages of an agent and their entries, and a page that someone
    # wrote under a name of its own too: the directory then says what the file is by itself
    memory.write(GUIDE_PAGE, "A guide that someone wrote by hand.")
    taken = f"{GUIDE_PAGE} exists and was not written by the generator; rename or delete it"
    run = pages.generate(store, memory, None)
    assert (run.deleted, run.failed, run.errors) == (0, 1, (taken,))
    assert f"\n  {taken}" in pages.format_run(run) and store.page(GUIDE_PAGE) is None
    assert memory.read(GUIDE_PAGE).body == "A guide that someone wrote by hand.\n"
    assert "\n- `guide.md`: Markdown doc, 34 lines, 193 bytes\n" in memory.read(
        "kb-dir-docs-71ab8b6a"
    ).body
    assert len(store.pages("curated")) == 4
    assert {"overview", "faq", "glossary", "design", "architecture"} <= set(memory.page_names())
    assert pages.stale(store, memory) == (
        f"generated pages to write: 1\n  {GUIDE_PAGE} (docs/guide.md)\n"
        "hand-written pages whose sources changed: 2\n"
        "  faq: data/more.csv (added)\n"
        "  overview: src/pkg/ledger.py (changed), src/pkg/new.py (added), "
        "src/pkg/tiny.py (removed)\n"
        "hand-written pages whose sources are recorded from now on: 0\n"
        "ledger entries removed because their page is gone: 0"
    )
    assert pages.record_curated(store, "overview", "src/pkg") == ""  # the page was revised
    assert _hand_written(pages.stale(store, memory)).startswith(
        "hand-written pages whose sources changed: 1\n  faq: data/more.csv (added)\nhand-written "
    )

    # a generated page that changed hands stays when its source goes, without its entry, and
    # so does one whose bytes are not UTF-8, in its body or in its frontmatter, which then
    # names no writer; a link that became a file of the same bytes is a changed source, and
    # a source recorded before the modes were (by its blob alone) is not
    plain = "kb-file-data-plain-db-86d9dbcf"
    memory.write(plain, "Mine now.", extra={"writer": "agent"})
    notes = memory.root / f"{NOTES_PAGE}.md"
    damaged = notes.read_bytes() + b"\xff\n"
    notes.write_bytes(damaged)
    torn = memory.root / "kb-file-gone-00000000.md"  # the damage is in its frontmatter
    memory.write(torn.stem, "left over", extra={"writer": pages.WRITER})
    torn.write_bytes(torn.read_bytes().replace(b"uuid: ", b"uuid:\xff", 1))
    memory.write("linked", "About the link.")
    assert pages.record_curated(store, "linked", "link.md") == ""
    guide = git(repo, "rev-parse", "HEAD:docs/guide.md")
    store.set_meta(**{"page_sources:design": json.dumps({"docs/guide.md": guide})})
    (repo / "data" / "plain.db").unlink()
    (repo / "notes.txt").unlink()
    (repo / "link.md").unlink()
    (repo / "link.md").write_text("docs/guide.md", encoding="utf-8")
    _commit(repo, "the link becomes a file", NOV_2)
    _index(repo)
    run = pages.generate(store, memory, None)
    assert run.deleted == 0 and store.page(plain) is None and store.page(NOTES_PAGE) is None
    assert memory.read(plain).body == "Mine now.\n" and notes.read_bytes() == damaged
    kept = [  # the run says which pages it could not delete, and so does the next
        f"{name} changed while it was being deleted (or is not UTF-8: then delete it); "
        "the next run looks at it again" for name in (torn.stem, NOTES_PAGE)
    ]
    assert (run.failed, run.errors) == (3, (*kept, taken)) and b"uuid:\xff" in torn.read_bytes()
    assert _hand_written(pages.stale(store, memory)).startswith(
        "hand-written pages whose sources changed: 2\n  faq: data/more.csv (added)\n"
        "  linked: link.md (changed)\nhand-written "
    )

    # a page that an agent stores while the model is asked is not written over, whether the
    # run had read a page of the generator under that name or none; the next run reads it
    named = {plan.title: plan.name for plan in pages.plan_pages(store)}
    blank, study = named["blank.txt"], named["study.ipynb"]
    memory.delete(study)
    meddled = partial(
        _meddled, MemoryDir(memory.root), {"blank.txt": blank, "study.ipynb": study}
    )
    run = pages.generate(store, memory, meddled, model="meddled")
    changed = (
        " changed while it was being written (or is not UTF-8: then delete it); the next run "
        "looks at it again"
    )
    assert sorted(run.errors) == sorted([*kept, taken, blank + changed, study + changed])
    assert memory.read(blank).body == memory.read(study).body == "An agent was first.\n"
    notes.unlink()  # by hand, as the line says
    torn.unlink()
    run = pages.generate(store, memory, meddled, model="meddled")
    assert sorted(run.errors) == sorted(
        f"{name} exists and was not written by the generator; rename or delete it"
        for name in (GUIDE_PAGE, blank, study)
    )


def _numbered(replies: list[str], prompt: str) -> str:
    """A model whose summary is another one in every reply: it numbers them in *replies*."""
    replies.append(prompt)
    return f"SUMMARY: Reply {len(replies)}.\n## Purpose\nText."


def _sql(store: KnowledgeStore, statement: str) -> None:
    """Run *statement* on the database of *store*."""
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute(statement)


def test_a_page_that_cannot_be_written_fails_alone_and_the_next_run_writes_it(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "work" / "papers"
    _write(folder, {
        name: "".join(f"{name} line {i}\n" for i in range(21))
        for name in ("a.txt", "b.txt", "c.txt", "sub/d.txt")
    })
    store, memory = _index(folder)
    plans = pages.plan_pages(store)
    a, b, c, d = (plan.name for plan in plans[:4])
    sub, blob = plans[-2].name, store.file_rows()[0].sha
    # the text of a.txt cannot be read, the ledger refuses the entry of the page of c.txt
    # and the page of sub/ cannot be written: a directory is in its place
    with closing(sqlite3.connect(store.path)) as conn, conn:
        stored = conn.execute("SELECT data FROM blobs WHERE sha = ?", (blob,)).fetchone()[0]
        conn.execute("UPDATE blobs SET data = x'00' WHERE sha = ?", (blob,))
        conn.execute(
            f"CREATE TRIGGER closed BEFORE INSERT ON pages WHEN NEW.name = '{c}' "
            "BEGIN SELECT RAISE(ABORT, 'the ledger is closed'); END"
        )
    (memory.root / f"{sub}.md").mkdir(parents=True)
    run = pages.generate(store, memory, None)
    assert _counts(run) == (len(plans) - 3, 0, 0, 3, 0)
    errors = sorted(run.errors)
    assert errors[0].startswith(f"{sub}: ") and "Error: " in errors[0]
    assert errors[1].startswith(f"{a}: error: Error -5 while decompressing data")
    assert errors[2] == f"{c}: IntegrityError: the ledger is closed"
    assert (
        "\nfailed pages, which the next run tries again (one whose model call failed was "
        f"written by code):\n  {a}: error: "
    ) in pages.format_run(run)
    # every other page is written, the root with what it knows of the three
    written = {plan.name for plan in plans} - {a, c, sub}
    assert {entry.name for entry in store.pages()} == written
    assert set(memory.page_names()) == written | {c}  # the file first, then the ledger
    facts, summary = "Text doc, 21 lines, 284 bytes", "Text doc, 21 lines: "
    assert (
        f"## Entries\n- `a.txt`: {facts}\n- `b.txt`: {summary}b.txt line 0\n"
        f"- `c.txt`: {facts}\n- `sub/`: 1 file.\n\n"
    ) in memory.read("kb-root").body
    assert [row.page for row in store.file_rows()] == ["", b, "", d]

    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute("UPDATE blobs SET data = ? WHERE sha = ?", (stored, blob))
        conn.execute("DROP TRIGGER closed")
    (memory.root / f"{sub}.md").rmdir()
    again = pages.generate(store, memory, None)  # the three pages, and the root that lists them
    assert _counts(again) == (4, len(plans) - 4, 0, 0, 0) and again.errors == ()
    assert (
        f"## Entries\n- `a.txt`: {summary}a.txt line 0\n- `b.txt`: {summary}b.txt line 0\n"
        f"- `c.txt`: {summary}c.txt line 0\n"
        "- `sub/`: 1 file. Directory sub/ with 0 directories and 1 file: d.txt\n\n"
    ) in memory.read("kb-root").body
    assert [row.page for row in store.file_rows()] == [a, b, c, d]

    # no entry vouches for a file that it does not describe.  A model writes the pages one
    # by one, the page of b.txt in its second reply; then the file of that page is lost and
    # its entry is not.  While the ledger refuses every entry of the page, the page is not
    # written; while it refuses the new entry alone, the page is written and its old entry,
    # which was taken back before, has no digest: `stale` reports the page, and the next
    # run writes it again and the root after it, which quotes its summary
    numbered = partial(_numbered, [])
    run = pages.generate(store, memory, numbered, model="numbered", workers=1)
    assert _counts(run) == (len(plans), 0, 0, 0, 0)
    ledger = store.pages()
    closed = (
        f"CREATE TRIGGER closed BEFORE INSERT ON pages WHEN NEW.name = '{b}' %s"
        "BEGIN SELECT RAISE(ABORT, 'the ledger is closed'); END"
    )
    refused = ((0, len(plans) - 1, 0, 1, 0), (f"{b}: IntegrityError: the ledger is closed",))
    memory.delete(b)
    _sql(store, closed % "")
    run = pages.generate(store, memory, numbered, model="numbered", workers=1)
    assert (_counts(run), run.errors) == refused
    assert b not in memory.page_names() and store.pages() == ledger
    _sql(store, "DROP TRIGGER closed")
    _sql(store, closed % "AND NEW.digest != '' ")
    run = pages.generate(store, memory, numbered, model="numbered", workers=1)
    assert (_counts(run), run.errors) == refused
    assert memory.read(b).frontmatter["summary"] == "Reply 9."
    assert [(entry.name, entry.summary) for entry in store.pages() if not entry.digest] == [
        (b, "Reply 2."),
    ]
    assert pages.stale(store, memory) == (
        f"generated pages to write: 1\n  {b} (b.txt)\n" + UP_TO_DATE.partition("\n")[2]
    )
    _sql(store, "DROP TRIGGER closed")
    run = pages.generate(store, memory, numbered, model="numbered", workers=1)
    assert _counts(run) == (2, len(plans) - 2, 0, 0, 0)
    assert memory.read(b).frontmatter["summary"] == "Reply 10."
    assert {entry.name: entry.summary for entry in store.pages()}[b] == "Reply 10."
    assert "\n- `b.txt`: Reply 10.\n" in memory.read("kb-root").body
    assert pages.stale(store, memory) == UP_TO_DATE


def _quoting_refs(prompt: str) -> str:
    """A model whose page quotes the refs of the commits in *prompt*."""
    return "SUMMARY: Refs.\n## Themes\n" + "\n".join(re.findall(r"^refs: .*$", prompt, re.M))


def test_a_page_is_written_again_when_what_it_says_changed_and_its_content_did_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pages, "DIR_ENTRIES", 3)
    repo = tmp_path / "work" / "facts"
    init_repo(repo)
    module = "".join(f"V{i} = {i}\n" for i in range(21))
    _write(repo, {
        "notes.txt": NOTES, "data.csv": "id,name\n1,ann\n", "mod.py": module,
        **{f"sub/{name}.txt": "one\n" for name in "abcd"},
    })
    os.symlink("notes.txt", repo / "link.md")
    _commit(repo, "first commit", OCT_5)
    git(repo, "tag", "v1")
    store, memory = _index(repo)
    plans = pages.plan_pages(store)
    data, mod, notes, october, sub = (plan.name for plan in plans[:5])
    assert [plan.title for plan in plans[3:]] == [
        "history 2025-10", "sub/ (part 1 of 2)", "sub/ (part 2 of 2)",
        "./ (root directory) (part 1 of 2)", "./ (root directory) (part 2 of 2)",
    ]
    assert _counts(pages.generate(store, memory, _quoting_refs)) == (8, 0, 0, 0, 0)
    table = store.data_tables("data.csv")[0].name
    assert f"`sql <repo> 'SELECT * FROM {table} LIMIT 20'`" in memory.read(data).body
    assert "tag: v1" in memory.read(october).body
    assert memory.read(sub).body.startswith("`sub/`: directory, 4 files below it. ")
    assert memory.read(notes).body.startswith("`notes.txt`: Text doc, 25 lines, ")
    link = "\n- `link.md`: other, 1 line, 9 bytes. symbolic link to notes.txt\n"
    assert link in memory.read("kb-root").body

    # what every page says changes, and no file has other bytes than before: a file joins
    # the second part of sub/, the notes become a link and the link a file, the data file
    # is away for one index run (its table gets another name), the module is a directory
    # for two commits and then the file it was, and the tag goes
    _write(repo, {"sub/e.txt": "one\n"})
    for name in ("notes.txt", "link.md", "data.csv"):
        (repo / name).unlink()
    os.symlink(NOTES, repo / "notes.txt")
    (repo / "link.md").write_text("notes.txt", encoding="utf-8")
    _commit(repo, "swap the link and the notes", NOV_1)
    _index(repo)
    (repo / "mod.py").unlink()
    _write(repo, {"data.csv": "id,name\n1,ann\n", "mod.py/old.txt": "one\n"})
    _commit(repo, "split the module\n\nrefs: no branch, a line of the message", NOV_1 + 60)
    _write(repo, {"mod.py/old.txt": "two\n"})
    _commit(repo, "change a part of it", NOV_1 + 120)
    (repo / "mod.py" / "old.txt").unlink()
    (repo / "mod.py").rmdir()
    _write(repo, {"mod.py": module})
    _commit(repo, "join it again", NOV_2)
    git(repo, "tag", "-d", "v1")
    _index(repo)
    renamed = store.data_tables("data.csv")[0].name
    assert renamed != table
    every = [f"{plan.name} ({plan.title})" for plan in pages.plan_pages(store)]
    assert len(every) == 9 and pages.stale(store, memory).startswith(
        "generated pages to write: 9\n  " + "\n  ".join(every) + "\nhand-written pages "
    )
    assert _counts(pages.generate(store, memory, _quoting_refs)) == (9, 0, 0, 0, 0)
    assert f"`sql <repo> 'SELECT * FROM {renamed} LIMIT 20'`" in memory.read(data).body
    assert "tag: v1" not in memory.read(october).body
    assert memory.read(sub).body.startswith("`sub/`: directory, 5 files below it. ")
    assert memory.read(notes).body.startswith("`notes.txt`: other, 25 lines, ")
    link = "\n- `link.md`: Markdown doc, 1 line, 9 bytes. starts: notes.txt\n"
    assert link in memory.read("kb-root").body
    # the last changes of a file are the commits that changed its path or what was below a
    # directory of that name, as `git log -- mod.py` and the history lookup list them
    last = memory.read(mod).body.partition("## Last changes\n")[2].partition("\n\n")[0]
    assert [line.rpartition(": ")[2] for line in last.split("\n")] == [
        "join it again", "change a part of it", "split the module",
    ]
    logged = [sha[:12] for sha in git(repo, "log", "-3", "--format=%H", "--", "mod.py").split()]
    listed = [line for line in lookup.history(store, "mod.py", 3).split("\n") if line[:1] != " "]
    assert [line[3:15] for line in last.split("\n")] == logged == [line[:12] for line in listed[:3]]
    assert pages.stale(store, memory) == UP_TO_DATE


def test_check_memory_measures_whether_a_search_finds_the_covering_page(tmp_path: Path) -> None:
    # every file has at most one public definition, so the searches are the same ones
    # whichever files and definitions the seeded sample picks
    repo = tmp_path / "work" / "calc"
    init_repo(repo)
    filler = "".join(f"# step {i}\n" for i in range(20))
    twin = "".join(f"shared line {i}\n" for i in range(21))
    _write(repo, {
        "calc.py": 'def add_numbers(a, b):\n    """Add two numbers and return the sum."""\n'
                   f"    return a + b\n{filler}",
        "shapes.py": 'def circle_area(radius):\n    """Compute the area of a circle."""\n'
                     f"    return 3 * radius * radius\n{filler}",
        "tiny.py": "def tiny():\n    return 1\n",
        "twin_a.txt": twin, "twin_b.txt": twin,
        "测试": "".join(f"行 {i}\n" for i in range(21)),
    })
    _commit(repo, "first", OCT_5)
    store, memory = _index(repo)
    tools = MemoryTools(memory.root.parent, embed=hashed_embedding, domains={"calc": ""})
    calc, no_page = "kb-file-calc-py-2385732f", "expected a page (no page covers the file yet)"
    report = pages.check_memory(store, tools, "calc")
    assert report.startswith(
        "checked 6 of 6 files with 11 searches of the memory calc\n"
        "path: 0 of 6 found in the first 5 results\nname: 0 of 3 found in the first 5 results\n"
        "docstring: 0 of 2 found in the first 5 results\nrecall: 0 of 11\nmisses: 11\n"
    )
    assert report.count(f": {no_page}, found nothing") == 11

    pages.generate(store, memory, None, limit=1)  # the page of calc.py alone
    report = pages.check_memory(store, tools, "calc")
    assert (
        "\npath: 1 of 6 found in the first 5 results\nname: 1 of 3 found in the first 5 results\n"
        "docstring: 1 of 2 found in the first 5 results\nrecall: 3 of 11\nmisses: 8\n"
    ) in report
    assert f"\n  path 'shapes.py' of shapes.py: {no_page}, found {calc}\n" in report
    assert f"\n  name 'circle_area' of shapes.py: {no_page}, found nothing\n" in report

    pages.generate(store, memory, None)
    # the embedding of the tests keeps no word of a name that is not ASCII: the page of
    # that file is found by its words
    assert pages.check_memory(store, tools, "calc") == (
        "checked 6 of 6 files with 11 searches of the memory calc\n"
        "path: 6 of 6 found in the first 5 results\nname: 3 of 3 found in the first 5 results\n"
        "docstring: 2 of 2 found in the first 5 results\nrecall: 11 of 11\nmisses: 0"
    )
    assert pages.check_memory(store, tools, "calc", 2).startswith("checked 2 of 6 files with ")
    with pytest.raises(ValueError, match="unknown memory 'nope'"):
        pages.check_memory(store, tools, "nope")

    # the pages of two files with the same content are near-duplicates, which a
    # consolidation of the memory leaves to the generator
    twins = ["kb-file-twin-a-txt-275a3839", "kb-file-twin-b-txt-f786b789"]
    families = consolidate.families(tools.indexes["calc"])
    assert [[page.name for page in family.pages] for family in families] == [twins]
    assert families[0].skip == (
        f"holds a generated knowledge page ({', '.join(twins)}), which its generator maintains"
    )

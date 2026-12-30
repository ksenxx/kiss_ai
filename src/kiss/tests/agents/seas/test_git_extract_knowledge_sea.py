# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the ``/git_extract_knowledge`` SEA.

Every test builds a real git repository with ``git`` and indexes it into
the test session's temporary ``KISS_HOME`` (see ``conftest.py``); the
block store, the memory pages, the cron job file and the CLI are all
the real ones.  The agent-level test runs a real
:class:`ChatSorcarAgent` ReAct loop against the scripted local
chat-completions server configured from the SEA's methods, so the
index report and the page write really flow through tool results.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import io
import os
import re
import shlex
import shutil
import signal
import socket
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Container, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import yaml

from kiss.agents.seas.git_extract_knowledge import git_extract_knowledge_sea as sea
from kiss.agents.seas.git_extract_knowledge import git_knowledge_index as index
from kiss.agents.seas.git_extract_knowledge import git_knowledge_pages as pages
from kiss.agents.seas.git_extract_knowledge.git_extract_knowledge_sea import (
    GitExtractKnowledgeSea,
)
from kiss.agents.seas.git_extract_knowledge.git_knowledge_store import (
    KINDS,
    WRITE_BATCH,
    Block,
    KnowledgeStore,
    query_tokens,
)
from kiss.agents.sorcar import cron_agent, sea_commands
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.cron_agent import compute_next_run, cron_job, load_jobs, save_jobs
from kiss.agents.sorcar.sea_apply import apply_sea
from kiss.core import config as config_module
from kiss.core import stop_signal
from kiss.core.config import kiss_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.memoryfield import index as vector_index
from kiss.core.memoryfield.pages import MemoryDir
from kiss.core.models import model_info
from kiss.core.models.model_info import calculate_cost
from kiss.core.processes import pid_alive
from kiss.core.tool_interrupt import inject_async_exception
from kiss.core.tool_verdict import ALLOW
from kiss.core.utils import rmtree_force
from kiss.tests.agents.seas.conftest import (
    JUDGE,
    git,
    judge_model,
    prompts,
    registered,
    run_sea,
)
from kiss.tests.agents.seas.sea_contract import (
    assert_worker_contract,
    system_message,
    tool_names,
    tool_results,
)
from kiss.tests.agents.seas.test_recommendations_sea import _wait_until_asking_for
from kiss.tests.agents.sorcar.local_model_server import (
    MODEL,
    finish_body,
    text_body,
    tool_call_body,
)
from kiss.tests.conftest import IS_WINDOWS, posix_only, wait_for
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer

_SEA_PATH = Path(sea.__file__).resolve()

BANK_PY = '''"""Ledger of bank accounts."""
import os
from decimal import Decimal


def open_account(owner):
    """Create an account for *owner*."""
    return {"owner": owner, "balance": Decimal(0)}


class Ledger:
    """Holds every account."""

    def deposit(self, account, amount):
        account["balance"] += amount
'''
WITHDRAW = "\n\ndef withdraw(account, amount):\n    account['balance'] -= amount\n"


def _init(root: Path, name: str, *init_args: str) -> Path:
    """Create an empty repository *name* under *root* whose commits are by Alice.

    *init_args* are extra ``git init`` options (``--object-format=sha256``).
    """
    repo = root / name
    repo.mkdir(parents=True)
    git(root, "init", "-q", "-b", "main", *init_args, str(repo))
    git(repo, "config", "user.email", "alice@example.com")
    git(repo, "config", "user.name", "Alice")
    return repo


def _make_repo(root: Path, name: str = "ledger") -> Path:
    """Create a repository with three commits, a tag, a branch and mixed file kinds."""
    repo = _init(root, name)
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "docs").mkdir()
    (repo / "README.md").write_text("# Bank Ledger\n\nA ledger tracks accounts.\n")
    (repo / "src" / "pkg" / "bank.py").write_text(BANK_PY)
    (repo / "docs" / "guide.md").write_text("# Guide\n\n## Deposits\nUse the ledger.\n")
    (repo / "docs" / "readme.bin").write_bytes(b"\x00\xff")  # a binary README is not quoted
    (repo / "logo.bin").write_bytes(b"\x00\x01\x02binary")
    (repo / "app.min.js").write_text("var a=1;" * 50)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "initial ledger\n\nStarts the accounts domain.")
    (repo / "src" / "pkg" / "bank.py").write_text(BANK_PY + WITHDRAW)
    git(repo, "commit", "-q", "-am", "add withdraw")
    git(repo, "tag", "-a", "v0.1", "-m", "first release")
    git(repo, "branch", "feature/audit")
    (repo / "docs" / "notes.txt").write_text("interest rates\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "notes on interest")
    return repo


def _remove(tree: Path) -> None:
    """Remove the directory *tree*, its read-only files too; what cannot be removed stays.

    Git writes the objects of a clone read-only and Windows deletes no read-only file:
    a plain ``rmtree`` left the checkout of a URL there, and the next test that resolved
    a repository of its name got the directory named after the hash of its URL.
    """
    with contextlib.suppress(OSError):
        rmtree_force(tree)


def _forget(slug: str) -> None:
    """Drop the memory and the URL-spec checkout of repository *slug*: both are keyed by
    name in the session home, so earlier tests of the process share them."""
    shutil.rmtree(kiss_home() / "memories" / slug, ignore_errors=True)
    _remove(kiss_home() / "knowledge" / "checkouts" / slug)


@pytest.fixture(autouse=True)
def _leave_no_repository_memory_behind() -> Iterator[None]:
    """Remove the memories and URL-spec checkouts the test created in the session home.

    They are keyed by repository name there, not by the test's temporary
    directory, and one block store alone holds tens of megabytes (``giant``):
    left behind, they stayed for every later test of the process.
    """
    roots = [kiss_home() / "memories", kiss_home() / "knowledge" / "checkouts"]
    before = [set(os.listdir(root)) if root.is_dir() else set() for root in roots]
    yield
    for root, kept in zip(roots, before):
        created = set(os.listdir(root)) - kept if root.is_dir() else set()
        for entry in (root / name for name in created):
            if entry.is_dir():
                _remove(entry)
            else:  # the ``<slug>.lock`` beside a memory
                entry.unlink(missing_ok=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A fresh ``ledger`` repository whose memory (shared by slug) starts empty."""
    _forget("ledger")
    return _make_repo(tmp_path)


def _memory_dir(repo: Path) -> Path:
    return index.memory_location(repo)[1]


def _store(repo: Path) -> KnowledgeStore:
    return KnowledgeStore(index.store_path(repo))


def _store_sql(repo: Path, statement: str) -> None:
    """Run *statement* on the database of the store of *repo*, as any SQLite client can."""
    with contextlib.closing(sqlite3.connect(index.store_path(repo))) as conn, conn:
        conn.execute(statement)


def _index(repo: Path, store: KnowledgeStore) -> index.IndexReport:
    """Index *repo* into *store* under the store's index lock, as the tool does."""
    with index.index_lock(store):
        return index.index_locked(repo, store)


def _keys(hits: list[Any]) -> list[str]:
    return [hit.block.key for hit in hits]


def test_sea_methods_follow_the_contract(tmp_path: Path) -> None:
    """The settings pin the run: full tools + knowledge tools, no web, no memory."""
    agent = GitExtractKnowledgeSea()
    # The full toolset keeps ``run_parallel`` for the per-repository
    # indexing sub-agents; ``system_prompt`` is a hook the daemon applies
    # (checked below through ``apply_sea``).
    assert_worker_contract(sea, agent, {"tool_profile": "full"})
    description = agent.description()
    assert "a git repository or a plain folder" in description and "at 03:00" in description
    # Which files get a page of their own is said as the pages module decides it.
    own_page = f"per file of {pages.MIN_PAGE_LINES} lines or more and per document or data file"
    assert own_page in description and "shorter files are described there" in description
    names = [tool.__name__ for tool in agent.tools([])]
    assert names == [
        "index_repo",
        "knowledge_status",
        "generate_pages",
        "stale_pages",
        "check_memory",
        "knowledge_search",
        "knowledge_read",
        "knowledge_read_file",
        "knowledge_grep",
        "knowledge_tree",
        "knowledge_outline",
        "knowledge_symbol",
        "knowledge_history",
        "knowledge_sql",
        "knowledge_export",
        "knowledge_coverage",
        "list_knowledge_pages",
        "read_knowledge_page",
        "search_knowledge_pages",
        "write_knowledge_page",
        "delete_knowledge_page",
        "schedule_daily_update",
    ]
    assert [tool.__name__ for tool in agent.tools([print])] == ["print", *names]
    # ``system_prompt`` REPLACES the assembled prompt with the filled template.
    prompt = agent.system_prompt("ASSEMBLED")
    assert "ASSEMBLED" not in prompt
    assert not re.search(r"\{\w+\}", prompt)
    assert f"one per file of {pages.MIN_PAGE_LINES} lines or more" in prompt
    assert f"Bash`, each as `{shlex.quote(sys.executable)} -m {sea.MODULE} <command>" in prompt
    assert f"(default ${sea.PAGES_BUDGET_USD:g})" in prompt
    assert "ABSOLUTE path" in prompt
    # Every tool is named in the prompt, and every CLI command the prompt gives a
    # sub-agent is one the parser takes.
    assert not [name for name in names if f"`{name}" not in prompt]
    commands = re.findall(r"^  ([a-z-]+) <repo>", prompt, re.MULTILINE)
    assert len(commands) == 14 and all(_cli_takes(command) for command in commands)
    assert not _cli_takes("read-files")
    # A page file is in the scratch dir, named as Task Settings names it, not in ``tmp/``.
    assert "`<scratch dir>/conventions.md`, in the Scratch dir of Task Settings" in " ".join(
        prompt.split())
    for page in ("overview", "domain-glossary", "architecture", "history", "faq"):
        assert f"`{page}`" in prompt
    # The real loader accepts the file and stages ``tools`` / ``system_prompt``
    # as the daemon-side hooks (written on every run, so not listed in the
    # returned set) and the settings on their wire fields.
    cmd: dict[str, Any] = {"seaPath": str(_SEA_PATH), "workDir": str(tmp_path)}
    assert apply_sea(cmd) == {"toolProfile", "classifyTasks", "useWebTools", "useMemory"}
    assert [tool.__name__ for tool in cmd["toolsHook"]([])] == names
    assert all(callable(tool) for tool in cmd["toolsHook"]([]))
    for field in ("tools", "toolsFile", "appendBasicTools", "systemPrompt", "prompt"):
        assert field not in cmd, field
    assert cmd["toolProfile"] == "full"
    assert "isParallel" not in cmd
    assert cmd["classifyTasks"] is False and cmd["useWebTools"] is False
    assert cmd["useMemory"] is False
    assert cmd["systemPromptHook"]("ASSEMBLED") == prompt
    # The SEA overrides neither call hook: the staged ones are identities.
    assert cmd["llmCallHook"]([{"role": "user", "content": "x"}]) == [
        {"role": "user", "content": "x"}
    ]
    assert cmd["toolCallHook"]("Bash", {"command": "ls"}) == ALLOW


def test_full_index_builds_every_block_kind_and_the_lookup_page(repo: Path) -> None:
    """The first run indexes files, chunks, symbols, commits, changes, refs, authors, dirs."""
    report = sea.index_repo(str(repo / "src"))  # any directory inside the work tree
    assert not report.startswith("Error"), report
    assert "mode: full" in report
    assert f"repository: {repo}" in report
    store = _store(repo)
    counts = store.counts()
    assert set(counts) == set(KINDS), counts
    assert counts["file"] == 7 and counts["commit"] == 3 and counts["tag"] == 1
    assert counts["branch"] == 2 and counts["author"] == 1 and counts["repo"] == 1

    bank = store.get("file:src/pkg/bank.py")
    assert bank is not None and bank.sha == git(repo, "rev-parse", "HEAD:src/pkg/bank.py")
    assert "language: Python" in bank.text
    assert "symbols: def open_account, class Ledger, def deposit, def withdraw" in bank.text
    assert "from decimal import Decimal" in bank.text
    last = bank.text.split("last commit: ")[1]
    assert last.startswith(git(repo, "rev-parse", "--short=12", "HEAD~1"))
    symbol = store.get("symbol:src/pkg/bank.py:11:Ledger")
    assert symbol is not None and symbol.title == "class Ledger — src/pkg/bank.py:11"
    assert "def deposit(self, account, amount):" in symbol.text
    chunk = store.get("chunk:src/pkg/bank.py:1")
    assert chunk is not None
    assert chunk.title == "src/pkg/bank.py lines 1-19 · open_account, Ledger, deposit, withdraw"
    heading = store.get("symbol:docs/guide.md:3:Deposits")
    assert heading is not None and heading.title.startswith("heading Deposits")
    logo, minified = store.get("file:logo.bin"), store.get("file:app.min.js")
    assert logo is not None and "content: not indexed (binary)" in logo.text
    assert minified is not None and "content: not indexed (generated)" in minified.text
    assert store.get("chunk:logo.bin:1") is None and store.get("chunk:app.min.js:1") is None

    head = git(repo, "rev-parse", "HEAD")
    first = git(repo, "rev-list", "--max-parents=0", "HEAD")
    commit = store.get(f"commit:{first}")
    assert commit is not None
    assert "message:\ninitial ledger\n\nStarts the accounts domain." in commit.text
    assert "parents: (root commit)" in commit.text and "src/pkg/bank.py" in commit.text
    change = store.get(f"change:{git(repo, 'rev-parse', 'HEAD~1')}:src/pkg/bank.py")
    assert change is not None and "+def withdraw(account, amount):" in change.text
    assert change.title.endswith("src/pkg/bank.py (+4 -0)")
    tag = store.get("tag:v0.1")
    assert tag is not None and "message: first release" in tag.text
    assert tag.sha == git(repo, "rev-parse", "HEAD~1")
    main = store.get("branch:main")
    assert store.get("branch:feature/audit") is not None and main is not None
    assert main.sha == head
    author = store.get("author:alice@example.com")
    assert author is not None and author.title == "Alice (3 commits)"
    root, docs = store.get("dir:."), store.get("dir:docs")
    assert root is not None and "files (recursive): 7" in root.text
    assert "README:\n# Bank Ledger" in root.text
    assert "entries:\nREADME.md\napp.min.js\ndocs/\nlogo.bin\nsrc/" in root.text
    assert docs is not None and "README:" not in docs.text
    assert store.get("dir:src/pkg") is not None
    repo_block = store.get("repo")
    assert repo_block is not None and f"HEAD: {head}" in repo_block.text
    assert "commits: 3 on all refs, 3 on HEAD" in repo_block.text
    assert "tags: 1 (latest: v0.1)" in repo_block.text
    assert store.get_meta("head") == head and store.get_meta("mode") == "full"

    memory_dir = _memory_dir(repo)
    assert memory_dir == kiss_home() / "memories" / "ledger"
    lookup = MemoryDir(memory_dir).read(sea.LOOKUP_PAGE)
    # The page has its index row already: a search of a large memory finds it at once.
    slug, tools = sea._memory_tools(memory_dir)
    assert sea.LOOKUP_PAGE in tools.indexes[slug].frontmatters()
    # Addressed by the memory's name: the page is right where the checkout is not.
    command = f"    {shlex.quote(sys.executable)} -m {sea.MODULE} tree ledger --depth 2\n"
    assert command in lookup.body
    assert "Example: `symbol ledger open_account`" in lookup.body  # a definition it has
    assert str(store.path) in lookup.body and head[:12] in lookup.body
    said = " ".join(lookup.body.split())
    assert f"per file of {pages.MIN_PAGE_LINES} lines or more" in said
    assert 'the cron job "git-knowledge daily update: ledger" refreshes the memory' in said
    # The hour is the one a new job gets: the job keeps another that was set by hand.
    assert "every night while the kiss-web daemon runs: by default at 03:00, local time" in said
    # No count that writing the page itself changes: ``status`` has the live numbers.
    assert "full-text blocks (`status ledger` counts them by kind)" in said
    assert "note 0" not in said and "every commit with its per-file patches" in said
    assert "`tag:v1.0`, `branch:main`, `author:<email>`" in said
    # The lookup page itself is mirrored as a note block.
    assert store.get(f"note:{sea.LOOKUP_PAGE}") is not None
    assert "pages mirrored as note blocks: 1" in report


def test_incremental_index_tracks_changes_and_dropped_commits(repo: Path) -> None:
    """A second run indexes only changed files and new commits; a rewrite drops old ones."""
    sea.index_repo(str(repo))
    store = _store(repo)
    before = store.counts()
    # No change: nothing indexed.
    report = _index(repo, store)
    assert report.mode == "incremental" and report.files_indexed == 0
    assert report.commits_indexed == 0 and report.commits_removed == 0
    assert store.counts() == before

    audit = "def audit(ledger):\n    return ledger\n" + "".join(
        f"# audit rule {i}\n" for i in range(600)
    )
    (repo / "src" / "pkg" / "audit.py").write_text(audit)
    (repo / "src" / "pkg" / "bank.py").write_text(BANK_PY)  # withdraw removed again
    git(repo, "rm", "-q", "docs/notes.txt")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "audit module; drop notes")
    head = git(repo, "rev-parse", "HEAD")
    report = _index(repo, store)
    assert report.mode == "incremental"
    assert report.changed_paths == ["src/pkg/audit.py", "src/pkg/bank.py"]
    assert report.files_removed == 1 and report.commits_indexed == 1
    assert report.new_commits[0].endswith(" audit module; drop notes")
    assert store.get("file:docs/notes.txt") is None
    assert store.get("symbol:src/pkg/audit.py:1:audit") is not None
    assert store.get("symbol:src/pkg/bank.py:18:withdraw") is None  # stale symbol gone
    assert store.get(f"commit:{head}") is not None
    counts = store.counts()
    assert counts["commit"] == 4 and counts["file"] == 7
    docs = store.get("dir:docs")  # docs/ still holds guide.md, but notes.txt is gone
    assert docs is not None and "notes.txt" not in docs.text and "guide.md" in docs.text
    # A patch longer than MAX_PATCH_CHARS continues in numbered blocks, nothing is cut.
    first_part = store.get(f"change:{head}:src/pkg/audit.py")
    second_part = store.get(f"change:{head}#2:src/pkg/audit.py")
    assert first_part is not None and second_part is not None
    assert first_part.title.endswith("part 1/2") and "+# audit rule 599" in second_part.text
    assert _keys(store.search("audit rule 599", kinds=["change"]))[0] == second_part.key
    status = sea.knowledge_status(str(repo))
    assert f"last indexed HEAD: {head}" in status
    assert "(incremental run)" in status and "curated pages: knowledge-lookup" in status

    # Notes written by the agent survive every re-index; an amended-away commit is dropped.
    sea.write_knowledge_page(str(repo), "overview", "# Overview\n\nA ledger.", "Overview", "x")
    git(repo, "commit", "-q", "--amend", "-m", "audit module (amended)")
    report = _index(repo, store)
    assert report.mode == "incremental"
    assert report.commits_indexed == 1 and report.commits_removed == 1
    assert store.get(f"commit:{head}") is None
    assert store.get(f"change:{head}:src/pkg/audit.py") is None
    assert store.get(f"commit:{git(repo, 'rev-parse', 'HEAD')}") is not None
    assert store.get("note:overview") is not None
    assert store.counts()["commit"] == 4

    # A file edited and reverted between two runs has the blob the store knows,
    # but its last commit is now the revert: the ``file`` block is refreshed.
    guide = repo / "docs" / "guide.md"
    original = guide.read_text()
    guide.write_text(original + "\ntemporary line\n")
    git(repo, "commit", "-q", "-am", "guide: temporary line")
    guide.write_text(original)
    git(repo, "commit", "-q", "-am", "guide: revert the temporary line")
    revert = git(repo, "rev-parse", "HEAD")
    report = _index(repo, store)
    assert report.commits_indexed == 2 and report.changed_paths == ["docs/guide.md"]
    block = store.get("file:docs/guide.md")
    assert block is not None and f"last commit: {revert[:12]}" in block.text
    assert store.counts()["file"] == 7  # re-indexed, not duplicated


@posix_only("tab and control bytes in file names")
def test_every_ref_merge_and_odd_name_is_indexed(tmp_path: Path) -> None:
    """Branch-only commits, merge resolutions, spaces, non-ASCII, tabs and control bytes."""
    _forget("odd")
    repo = _init(tmp_path, "odd")
    (repo / "rules.txt").write_text("base\n")
    (repo / "space name.txt").write_text("SPACEFACT\n")
    (repo / "café.txt").write_text("UNICODEFACT\n")
    (repo / "tab\tname.txt").write_text("TABFACT\n")
    (repo / "src").mkdir()
    (repo / "src" / "😀.py").write_text("ASTRALFACT = 1\n")
    (repo / "src" / "ascii.py").write_text("ASCIIFACT = 1\n")
    (repo / "long.txt").write_text("x" * 7000 + " LONGTAILFACT\n")
    (repo / "big.csv").write_bytes(b"a,b\n" * 300_000 + b"OVERSIZETAILFACT\n")  # 1.2 MB
    (repo / "policies.lock").write_text("pin = 1\n" * 40 + "LOCKTAILFACT\n")
    # Git calls a file binary from its first 8 KB only: this one gets a real patch
    # that contains a NUL byte, which must not be mistaken for a record boundary.
    (repo / "late_nul.txt").write_bytes(b"a" * 9000 + b"\n\x00\nNULFACT\n")
    git(repo, "add", "-A")
    message = tmp_path / "message.txt"
    message.write_bytes(b"subject with \x1f byte\n\nbody with \x1e and \x1d bytes CTRLFACT\n")
    git(repo, "commit", "-q", "-F", str(message))
    root = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-qb", "side")
    (repo / "rules.txt").write_text("side SIDEFACT\n")
    git(repo, "commit", "-qam", "side change")
    side = git(repo, "rev-parse", "HEAD")
    git(repo, "tag", "side-tag")
    git(repo, "checkout", "-q", "main")
    (repo / "rules.txt").write_text("main\n")
    git(repo, "commit", "-qam", "main change")
    git(repo, "merge", "side", check=False)  # conflicts on rules.txt
    (repo / "rules.txt").write_text("MERGERESOLUTIONFACT\n")
    git(repo, "add", "rules.txt")
    git(repo, "-c", "core.editor=true", "commit", "-q", "--no-edit")
    merge = git(repo, "rev-parse", "HEAD")

    sea.index_repo(str(repo))
    store = _store(repo)
    assert store.counts()["commit"] == 4  # the side branch's commit is indexed too
    side_commit = store.get(f"commit:{side}")
    assert side_commit is not None and "side change" in side_commit.text
    assert _keys(store.search("SIDEFACT", kinds=["change"])) == [f"change:{side}:rules.txt"]
    resolution = store.get(f"change:{merge}:rules.txt")
    assert resolution is not None and "+MERGERESOLUTIONFACT" in resolution.text
    ctrl = store.get(f"commit:{root}")
    assert ctrl is not None and "subject with \x1f byte" in ctrl.text and "CTRLFACT" in ctrl.text
    assert ctrl.title.endswith("subject with \x1f byte")
    for path, fact in (
        ("space name.txt", "SPACEFACT"),
        ("café.txt", "UNICODEFACT"),
        ("tab\tname.txt", "TABFACT"),
    ):
        change = store.get(f"change:{root}:{path}")
        assert change is not None and f"+{fact}" in change.text, path
        assert store.get(f"file:{path}") is not None
    nul_change = store.get(f"change:{root}#2:late_nul.txt")  # the 9,000 a's fill part 1
    assert nul_change is not None and "+\\0\n+NULFACT" in nul_change.text
    assert _keys(store.search("NULFACT", kinds=["change"])) == [nul_change.key]
    assert store.get(f"change:{root}:policies.lock") is not None  # the next file survived too
    assert _keys(store.search("LONGTAILFACT", kinds=["chunk"])) == ["chunk:long.txt:1:p2"]
    assert store.get("chunk:long.txt:1:p1") is not None and store.get("chunk:long.txt:1") is None
    assert store.search("OVERSIZETAILFACT", kinds=["chunk"])
    assert store.search("LOCKTAILFACT", kinds=["chunk"])
    assert store.get("file:big.csv").text.count("lines: 300001") == 1  # type: ignore[union-attr]
    # path_prefix is a real prefix test, also for names outside the BMP.
    under_src = store.search("ASTRALFACT ASCIIFACT", k=10, kinds=["chunk"], path_prefix="src/")
    assert sorted(hit.block.path for hit in under_src) == ["src/ascii.py", "src/😀.py"]
    assert index.unquote_path('"caf\\303\\251 \\t\\"x\\"\\\\"') == 'café \t"x"\\'
    assert index.unquote_path("plain") == "plain"

    # Checking out another branch changes files without any new commit: their
    # last touch is looked up per file.  A staged, never committed file has none.
    git(repo, "checkout", "-q", "side")
    (repo / "tab\tname.txt").chmod(0o755)  # mode-only change of a C-quoted name
    git(repo, "add", "tab\tname.txt")
    git(repo, "commit", "-q", "-m", "tab file executable")
    mode_only = git(repo, "rev-parse", "HEAD")
    (repo / "staged.txt").write_text("STAGEDFACT\n")
    git(repo, "add", "staged.txt")
    report = _index(repo, store)
    # The mode-only change left the blob alone, but the file's last commit moved.
    assert report.changed_paths == ["rules.txt", "staged.txt", "tab\tname.txt"]
    assert report.commits_indexed == 1
    rules = store.get("file:rules.txt")
    assert rules is not None and f"last commit: {side[:12]}" in rules.text
    tab = store.get("file:tab\tname.txt")
    assert tab is not None and f"last commit: {mode_only[:12]}" in tab.text
    staged = store.get("file:staged.txt")
    assert staged is not None and "last commit" not in staged.text
    change = store.get(f"change:{mode_only}:tab\tname.txt")
    assert change is not None and "new mode 100755" in change.text
    # Above MAX_LAST_TOUCH_LOOKUPS unattributed files, the lookups past the budget wait
    # for the next run (none of these staged files has a commit to find anyway).
    for i in range(index.MAX_LAST_TOUCH_LOOKUPS + 1):
        (repo / f"bulk{i}.txt").write_text(f"bulk {i}\n")
    git(repo, "add", "-A")
    report = _index(repo, store)
    assert report.files_indexed == index.MAX_LAST_TOUCH_LOOKUPS + 1
    bulk = store.get("file:bulk0.txt")
    assert bulk is not None and "last commit" not in bulk.text


def test_unshallowed_history_is_indexed_on_the_next_run(tmp_path: Path) -> None:
    """Commits that become reachable later (fetch --unshallow) are indexed then."""
    _forget("shallow")
    origin = _make_repo(tmp_path, "origin")
    shallow = tmp_path / "shallow"
    git(tmp_path, "clone", "-q", "--depth", "1", origin.as_uri(), str(shallow))
    store = _store(shallow)
    assert _index(shallow, store).commits_indexed == 1
    head = git(shallow, "rev-parse", "HEAD")
    boundary = store.get(f"commit:{head}")
    assert boundary is not None and "parents: (root commit)" in boundary.text
    assert store.get(f"change:{head}:README.md") is not None  # diff against nothing
    git(shallow, "fetch", "-q", "--unshallow")
    report = _index(shallow, store)
    # The two revealed ancestors plus the former boundary commit, whose parents
    # and diff changed, are indexed; its invented changes are gone.
    assert report.commits_indexed == 3 and report.commits_removed == 1
    assert store.counts()["commit"] == 3
    repaired = store.get(f"commit:{head}")
    parent = git(shallow, "rev-parse", "HEAD~1")
    assert repaired is not None and f"parents: {parent}" in repaired.text
    assert store.get(f"change:{head}:README.md") is None
    assert store.get(f"change:{head}:docs/notes.txt") is not None
    assert _index(shallow, store).commits_indexed == 0


def test_revealed_history_does_not_age_a_file_s_last_commit(tmp_path: Path) -> None:
    """An unshallowed ancestor touching a file is older than the commit already named.

    Regression: the touched-but-unchanged rule re-indexed the file with the
    newest of the NEW commits, an ancestor here, and the recreation commit
    gave way to the deletion commit.  The per-file lookup decides instead.
    """
    _forget("recreated")
    origin = _init(tmp_path, "origin-recreated")
    (origin / "f.txt").write_text("first\n")
    git(origin, "add", "-A")
    git(origin, "commit", "-q", "-m", "add f")
    git(origin, "rm", "-q", "f.txt")
    (origin / "g.txt").write_text("g\n")
    git(origin, "add", "-A")
    git(origin, "commit", "-q", "-m", "delete f, add g")
    (origin / "f.txt").write_text("first\n")
    git(origin, "add", "-A")
    git(origin, "commit", "-q", "-m", "recreate f")
    recreate = git(origin, "rev-parse", "HEAD")
    shallow = tmp_path / "recreated"
    git(tmp_path, "clone", "-q", "--depth", "2", origin.as_uri(), str(shallow))
    store = _store(shallow)
    _index(shallow, store)
    block = store.get("file:f.txt")
    assert block is not None and f"last commit: {recreate[:12]}" in block.text
    git(shallow, "fetch", "-q", "--unshallow")
    report = _index(shallow, store)
    assert report.commits_indexed == 2  # the revealed root and the re-indexed boundary
    block = store.get("file:f.txt")
    assert block is not None and f"last commit: {recreate[:12]}" in block.text


def test_unshallowing_keeps_the_head_commit_of_a_file_the_boundary_changed(
    tmp_path: Path,
) -> None:
    """Re-indexing the former boundary commit must not attribute a file to it.

    Three commits change ``f.txt``; a depth-2 clone is indexed (f.txt -> HEAD),
    then unshallowed.  The boundary commit is re-indexed and touches f.txt,
    so f.txt is re-indexed too — with the HEAD lookup, not with that older
    commit as its "last commit".
    """
    _forget("thrice")
    origin = _init(tmp_path, "origin-thrice")
    for i in range(3):
        (origin / "f.txt").write_text(f"version {i}\n")
        git(origin, "add", "-A")
        git(origin, "commit", "-q", "-m", f"f version {i}")
    head = git(origin, "rev-parse", "HEAD")
    shallow = tmp_path / "thrice"
    git(tmp_path, "clone", "-q", "--depth", "2", origin.as_uri(), str(shallow))
    store = _store(shallow)
    _index(shallow, store)
    git(shallow, "fetch", "-q", "--unshallow")
    report = _index(shallow, store)
    assert report.commits_indexed == 2 and report.changed_paths == ["f.txt"]
    block = store.get("file:f.txt")
    assert block is not None and f"last commit: {head[:12]}" in block.text


def test_lookups_beyond_the_budget_are_drained_by_the_next_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Touched files past MAX_LAST_TOUCH_LOOKUPS wait in ``pending_touch`` for the next runs."""
    _forget("budget")
    repo = _init(tmp_path, "budget")
    for i in range(3):
        (repo / f"f{i}.txt").write_text(f"file {i}\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "three files")
    store = _store(repo)
    _index(repo, store)
    for i in range(3):  # mode-only: blobs unchanged, all three touched (NTFS has no x bit)
        git(repo, "update-index", "--chmod=+x", f"f{i}.txt")
    git(repo, "commit", "-q", "-m", "executable")
    executable = git(repo, "rev-parse", "HEAD")
    monkeypatch.setattr(index, "MAX_LAST_TOUCH_LOOKUPS", 2)
    report = _index(repo, store)
    assert report.commits_indexed == 1 and report.changed_paths == ["f0.txt", "f1.txt"]
    assert index.pending_touches(store) == ["f2.txt"]
    store.set_meta(pending_touch="{")  # what is no list of paths names no path to look up
    assert index.pending_touches(store) == []
    store.set_meta(pending_touch='["f2.txt"]')
    stale = store.get("file:f2.txt")
    assert stale is not None and f"last commit: {executable[:12]}" not in stale.text
    # A run that dies after its lookups, before the file is written again, leaves the file
    # waiting: the list was stored without it first, and no later run looked at it again.
    with contextlib.closing(sqlite3.connect(store.path)) as db, db:
        db.execute(
            "CREATE TRIGGER refused BEFORE DELETE ON blocks WHEN old.key = 'file:f2.txt'"
            " BEGIN SELECT RAISE(ABORT, 'refused'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="refused"):
        _index(repo, store)
    with contextlib.closing(sqlite3.connect(store.path)) as db, db:
        db.execute("DROP TRIGGER refused")
    assert index.pending_touches(store) == ["f2.txt"]
    report = _index(repo, store)  # nothing new in the repository
    assert report.commits_indexed == 0 and report.changed_paths == ["f2.txt"]
    assert index.pending_touches(store) == []
    drained = store.get("file:f2.txt")
    assert drained is not None and f"last commit: {executable[:12]}" in drained.text
    assert _index(repo, store).changed_paths == []


def test_a_run_that_fails_in_the_commit_stream_loses_no_last_commit(tmp_path: Path) -> None:
    """The run after one that failed while it read the new commits names every file's last one.

    The failed run had deleted a commit dropped from the history, the only record of the
    files it touched, and had stored the newest new commit before git failed on an older
    one: the next run kept the dropped commit as the last one of a file, and took the
    older commit, the newest it read itself, for the last one of a file both had changed.
    """
    _forget("resumed")
    repo = _init(tmp_path, "resumed")
    # The blob damaged below must be the only copy of it: a git that maintains repositories
    # in the background (2.54 on macOS) packs the loose objects of the commits here, and
    # git then reads the whole copy in the pack.
    git(repo, "config", "maintenance.auto", "false")
    (repo / "mode.txt").write_text("m\n")
    (repo / "both.txt").write_text("v0\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "update-index", "--chmod=+x", "mode.txt")  # mode-only: the blob stays
    git(repo, "commit", "-q", "-m", "executable")
    dropped = git(repo, "rev-parse", "HEAD")
    store = _store(repo)
    _index(repo, store)
    block = store.get("file:mode.txt")
    assert block is not None and f"last commit: {dropped[:12]}" in block.text
    git(repo, "reset", "-q", "--hard", base)  # no ref names the mode-only commit any more
    (repo / "both.txt").write_text("v1\n")
    (repo / "damaged.txt").write_text("".join(f"line {i}\n" for i in range(2000)))
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "older")
    older = git(repo, "rev-parse", "HEAD")
    for i in range(WRITE_BATCH - 2):
        (repo / f"bulk{i}.txt").write_text(f"{i}\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "bulk")
    for i in range(WRITE_BATCH - 2):  # with both.txt and the commit block: one whole batch
        (repo / f"bulk{i}.txt").unlink()
    (repo / "both.txt").write_text("v2\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "newer")
    newer = git(repo, "rev-parse", "HEAD")
    blob = git(repo, "rev-parse", f"{older}:damaged.txt")
    damaged = repo / ".git" / "objects" / blob[:2] / blob[2:]
    whole = damaged.read_bytes()
    damaged.chmod(0o644)
    damaged.write_bytes(whole[: len(whole) // 2])  # git writes the newer commit, then fails
    with pytest.raises(index.KnowledgeError, match="git log failed"):
        _index(repo, store)
    assert store.get(f"commit:{newer}") is not None and store.get(f"commit:{older}") is None
    assert store.get(f"commit:{dropped}") is None
    damaged.write_bytes(whole)
    assert _index(repo, store).commits_indexed == 2
    for path, last in (("mode.txt", base), ("both.txt", newer)):
        block = store.get(f"file:{path}")
        assert block is not None and f"last commit: {last[:12]}" in block.text, path
    assert index.pending_touches(store) == []


def test_index_errors_for_bad_specs_and_empty_repositories(tmp_path: Path) -> None:
    """Missing and relative paths, the root of the file system and commit-less repositories
    are reported, not raised.  (A directory outside any repository is a source now: a
    plain folder, see ``test_a_folder_memory_answers_after_the_folder_is_deleted``.)"""
    missing = str(tmp_path / "missing")
    assert sea.index_repo(missing) == f"Error: {missing!r} is not a directory or a repository URL"
    assert "relative path" in sea.index_repo("relative/dir")
    assert "relative path" in sea.index_repo(".")
    assert "is the root of the file system" in sea.index_repo(os.path.abspath(os.sep))
    empty = tmp_path / "empty"
    git(tmp_path, "init", "-q", str(empty))
    assert "has no commits yet" in sea.index_repo(str(empty))
    assert sea.knowledge_status(missing).startswith("No memory yet")
    for lookup in (
        partial(sea.knowledge_search, missing, "x"),
        partial(sea.knowledge_read, missing, "repo"),
        partial(sea.knowledge_read_file, missing, "a.py"),
        partial(sea.knowledge_grep, missing, "x"),
        partial(sea.knowledge_tree, missing),
        partial(sea.knowledge_outline, missing, "a.py"),
        partial(sea.knowledge_symbol, missing, "x"),
        partial(sea.knowledge_history, missing),
        partial(sea.knowledge_sql, missing, "SELECT 1"),
        partial(sea.knowledge_export, missing, str(tmp_path / "out")),
        partial(sea.knowledge_coverage, missing),
        partial(sea.generate_pages, missing, model="none"),
        partial(sea.stale_pages, missing),
        partial(sea.check_memory, missing),
    ):
        assert lookup().startswith(f"Error: no knowledge store for {missing!r}"), lookup
    for page_tool in (
        partial(sea.list_knowledge_pages, missing),
        partial(sea.read_knowledge_page, missing, "overview"),
        partial(sea.search_knowledge_pages, missing, "q"),
        partial(sea.write_knowledge_page, missing, "overview", "x"),
        partial(sea.delete_knowledge_page, missing, "overview"),
        partial(sea.schedule_daily_update, missing),
    ):
        assert page_tool() == f"Error: {missing!r} is not a directory or a repository URL"
    # A name that cannot be a memory's, and a model nobody serves, are errors too.
    assert sea.list_knowledge_pages("no/such").startswith("Error: no knowledge store for")
    assert sea.generate_pages(missing, model="no-such-model-x") == (
        "Error: unknown model 'no-such-model-x'."
    )
    assert not (tmp_path / "out").exists()
    (kiss_home() / "memories" / "Not A Memory").mkdir(parents=True)
    assert sea.list_knowledge_pages("Not A Memory").startswith("Error: Invalid memory name")
    # Text that can name nothing is refused as such by every kind of tool.  Each was an
    # exception out of the tool: a NUL, which the file system and git take for no name
    # (``ValueError``), and half of a surrogate pair, which is how the name of a file that
    # is not UTF-8 is read and which SQLite cannot hold (``UnicodeEncodeError``, for a
    # folder at such a path after the run had indexed it).
    for unnameable, why in (
        (f"{missing}\0x", "has a NUL character"),
        ("https://host.invalid/a\0b.git", "has a NUL character"),
        (f"{missing}\udcff", "is not valid UTF-8 text (surrogates not allowed)"),
    ):
        for tool in (
            sea.index_repo, sea.knowledge_status, sea.knowledge_tree, sea.list_knowledge_pages,
            sea.schedule_daily_update,
        ):
            assert tool(unnameable) == f"Error: {unnameable!r} {why}: it names nothing", tool
    if not IS_WINDOWS:  # which guesses a profile directory for any user name
        # The home of a user who has none is no directory (``RuntimeError``): the text stays
        # as it is, a relative path and the name of no memory.
        nobody = "~no-such-user-of-this-test/shop"
        assert "is a relative path" in sea.index_repo(nobody)
        assert sea.knowledge_status(nobody).startswith("No memory yet")
        for tool in (sea.knowledge_tree, sea.list_knowledge_pages):
            assert tool(nobody).startswith(f"Error: no knowledge store for {nobody!r}"), tool
    # A folder without a file is a source like another: its lookup page says so and lists
    # the commands without examples, which named a ``README.md`` it does not have.
    _forget("bare")
    bare = tmp_path / "bare"
    bare.mkdir()
    assert sea.index_repo(str(bare)).startswith(f"folder: {bare}\n")
    page = MemoryDir(kiss_home() / "memories" / "bare").read(sea.LOOKUP_PAGE).body
    assert "\nThe last index run found no file in the folder: " in page
    assert "Example:" not in page and "README.md" not in page
    assert f"\n    {shlex.quote(sys.executable)} -m {sea.MODULE} status bare\n" in page


def test_url_specs_are_cloned_under_kiss_home_and_kept_in_sync(tmp_path: Path) -> None:
    """A clone URL is cloned once, then fetched and reset to the remote's default branch."""
    _forget("ledger-remote")
    origin = _make_repo(tmp_path, "origin-ledger")
    bare = tmp_path / "ledger-remote.git"
    git(tmp_path, "clone", "-q", "--bare", str(origin), str(bare))
    url = bare.as_uri()
    assert index.is_url(url) and index.is_url("git@github.com:o/r.git")
    assert not index.is_url("/x/y")
    checkout = index.sync_checkout(url)
    assert checkout == (kiss_home() / "knowledge" / "checkouts" / "ledger-remote").resolve()
    assert git(checkout, "rev-parse", "HEAD") == git(origin, "rev-parse", "HEAD")
    assert sea.knowledge_status(url).startswith("No memory yet")
    assert "mode: full" in sea.index_repo(url)
    assert index.memory_location(checkout)[0] == "ledger-remote"
    assert sea.canonical_spec(url) == url
    assert sea.main(["status", url]) == 0  # the CLI passes URLs through untouched

    (origin / "docs" / "more.md").write_text("# More\n")
    git(origin, "add", "-A")
    git(origin, "commit", "-q", "-m", "more docs")
    git(origin, "push", "-q", str(bare), "main")
    assert index.sync_checkout(url) == checkout
    assert git(checkout, "rev-parse", "HEAD") == git(origin, "rev-parse", "HEAD")
    report = _index(checkout, _store(checkout))
    assert report.mode == "incremental" and report.changed_paths == ["docs/more.md"]

    # ``index_repo`` fetches on every call: it took the checkout this process had resolved
    # first, so the nightly refresh of a daemon never saw a commit made after its start.
    # No other tool fetches, in this process or in one that has resolved nothing yet.
    (origin / "docs" / "later.md").write_text("# Later\n")
    git(origin, "add", "-A")
    git(origin, "commit", "-q", "-m", "later docs")
    git(origin, "push", "-q", str(bare), "main")
    indexed, head = git(checkout, "rev-parse", "HEAD"), git(origin, "rev-parse", "HEAD")
    try:
        assert sea.schedule_daily_update(url).startswith("created:")
        out = _spawn_cli(tmp_path, "schedule", url)
        assert out.returncode == 0 and out.stdout.startswith("Already scheduled: "), out.stderr
        [job] = [job for job in load_jobs() if job["name"].endswith(": ledger-remote")]
        assert f"task       = {f'update {url}'!r}" in job["prompt"]
    finally:
        _remove_cron_jobs_named(sea.JOB_NAME_PREFIX + "ledger-remote")
    assert f"last indexed HEAD: {indexed} " in sea.knowledge_status(url)
    assert sea.list_knowledge_pages(url).startswith("ledger-remote/")
    assert git(checkout, "rev-parse", "HEAD") == indexed != head
    if not IS_WINDOWS:  # a directory is closed with chmod
        # Nor when the checkouts cannot be listed: the checkout of a URL is looked for in
        # the two directories it can be cloned into, not in a listing (in which the URL
        # passed for one without a checkout, and the tool fetched into the one it has).
        checkouts = kiss_home() / "knowledge" / "checkouts"
        try:
            with _mode(checkouts, 0o300):
                assert sea.schedule_daily_update(url).startswith("created:")
            with _mode(checkouts, 0):  # nor is a checkout that cannot be looked at none
                refused = sea.schedule_daily_update(url)
        finally:
            _remove_cron_jobs_named(sea.JOB_NAME_PREFIX + "ledger-remote")
        assert refused == (
            f"Error: the nightly job of {url!r} could not be scheduled: [Errno 13] Permission "
            f"denied: {str(checkout / '.git')!r}"
        )
        assert git(checkout, "rev-parse", "HEAD") == indexed
    again = sea.index_repo(url)
    assert "mode: incremental" in again and "docs/later.md" in again
    assert git(checkout, "rev-parse", "HEAD") == _store(checkout).get_meta("head") == head
    assert "# Later" in sea.knowledge_read_file(url, "docs/later.md")

    # Another remote with the same repository name gets its own checkout.
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other = _make_repo(other_dir, "other-origin")
    (other / "ONLY_IN_OTHER").write_text("x\n")
    git(other, "add", "-A")
    git(other, "commit", "-q", "-m", "other")
    other_bare = other_dir / "ledger-remote.git"
    git(other_dir, "clone", "-q", "--bare", str(other), str(other_bare))
    second = index.sync_checkout(other_bare.as_uri())
    assert second != checkout and second.name.startswith("ledger-remote-")
    assert (second / "ONLY_IN_OTHER").exists() and not (checkout / "ONLY_IN_OTHER").exists()
    assert index.sync_checkout(other_bare.as_uri()) == second  # stable on the next call
    # A checkout that was never indexed, and that this process's tools never resolved, is
    # found by its origin: a tool that is not ``index_repo`` does not fetch into it either.
    (other / "LATER").write_text("x\n")
    git(other, "add", "-A")
    git(other, "commit", "-q", "-m", "later")
    git(other, "push", "-q", str(other_bare), "main")
    cloned = git(second, "rev-parse", "HEAD")
    assert not sea.list_knowledge_pages(other_bare.as_uri()).startswith("Error")
    assert git(second, "rev-parse", "HEAD") == cloned != git(other, "rev-parse", "HEAD")
    # What a killed clone left is no checkout, and only ``index_repo`` makes one: a tool that
    # lists or reads pages cloned the URL to learn the name of its memory.
    _forget("third")
    third = tmp_path / "third.git"
    git(tmp_path, "clone", "-q", "--bare", str(origin), str(third))
    left = checkout.with_name("third~cloning")
    git(tmp_path, "clone", "-q", third.as_uri(), str(left))
    never = f"Error: {third.as_uri()!r} has no checkout yet: only index_repo clones a URL"
    for answer in (
        sea.list_knowledge_pages(third.as_uri()),
        sea.read_knowledge_page(third.as_uri(), "overview"),
        sea.write_knowledge_page(third.as_uri(), "early", "x"),
        sea.schedule_daily_update(third.as_uri()),
    ):
        assert answer.startswith(never), answer
    assert left.exists() and not checkout.with_name("third").exists()
    assert "mode: full" in sea.index_repo(third.as_uri())
    assert (checkout.with_name("third") / ".git").exists() and not left.exists()
    assert sea.list_knowledge_pages(third.as_uri()).startswith("third/")
    # A run says which URL its checkout was cloned from with its first write, as it says
    # the directory: one that died in the directory another URL had held left that URL's
    # name on the store, which then answered for it, and not for the URL of its files.
    rmtree_force(checkout.with_name("third"))
    fourth = other_dir / "third.git"
    git(other_dir, "clone", "-q", "--bare", str(other), str(fourth))
    memory = kiss_home() / "memories" / "third"
    _store_at(memory, "ALTER TABLE files RENAME COLUMN language TO tongue")
    assert sea.index_repo(fourth.as_uri()).startswith("Error: the knowledge store of ")
    assert index.find_store(fourth.as_uri()) == memory / index.STORE_NAME
    with pytest.raises(index.NoStoreError):
        index.find_store(third.as_uri())


def test_search_tokenizes_queries_filters_kinds_and_paths(repo: Path) -> None:
    """Any text is a valid query; all-words matches come first, then any-word matches."""
    sea.index_repo(str(repo))
    store = _store(repo)
    tokens = query_tokens('Ledger.deposit("x") OR foo_bar*')
    assert tokens == ["ledger", "deposit", "x", "foo", "bar*"]  # "or" is a stop word
    # The star goes with the token it follows: not with one the last token ends in
    # (``id``), and also before a comma.
    assert query_tokens("id_grid* dep*, x") == ["id", "grid*", "dep*", "x"]
    assert query_tokens("how does the ledger work") == ["ledger", "work"]
    assert query_tokens("What is it") == ["what", "is", "it"]  # nothing else to search for
    assert store.search("", k=5) == [] and store.search("withdraw", k=0) == []
    hits = store.search("withdraw", k=3, kinds=["symbol"])
    # The definition itself ranks first; the symbols whose context lines
    # reach into ``withdraw`` follow.
    assert hits[0].block.key == "symbol:src/pkg/bank.py:18:withdraw" and len(hits) == 3
    assert "[withdraw]" in hits[0].snippet
    # Every word must match first: only "add withdraw" mentions withdraw and
    # touches bank.py; then any-word matches (the initial commit added
    # bank.py) fill the remaining slots.
    hits = store.search("withdraw bank", k=10, kinds=["commit"])
    assert [h.block.title.split(" ", 1)[1] for h in hits] == ["add withdraw", "initial ledger"]
    under_docs = store.search("ledger", k=20, path_prefix="docs/")
    assert under_docs and all(h.block.path.startswith("docs/") for h in under_docs)
    assert {h.block.kind for h in under_docs} == {"file", "chunk", "symbol", "change"}
    prefixed = store.search("dep*", k=5, kinds=["symbol"])
    assert prefixed[0].block.key.rsplit(":", 1)[1].lower().startswith("dep")
    assert all(re.search(r"\bdep", h.block.text.lower()) for h in prefixed)
    # FTS5 syntax in a query is neutralized: these are plain tokens, not operators.
    assert store.search('"unbalanced (parens -zzq^', k=5) == []
    assert [h.block.kind for h in store.search("NOT indexed", k=5, kinds=["file"])] == ["file"] * 3

    # History ranks below the current state: a change block and a chunk block
    # with the same text tie on BM25, and the chunk wins, even over a change
    # whose BM25 score is better (a title match) but not 1/0.6 = 1.7x better.
    store.upsert(
        [
            Block(
                "change",
                "change:deadbeef:src/x.py",
                "x.py in deadbeef",
                "quorum quorum",
                "src/x.py",
                "deadbeef",
            ),
            Block(
                "chunk", "chunk:src/x.py:1", "src/x.py lines 1-2", "quorum quorum", "src/x.py", ""
            ),
            Block(
                "change",
                "change:cafebabe:src/y.py",
                "quorum quorum in y.py",
                "quorum quorum quorum",
                "src/y.py",
                "cafebabe",
            ),
        ],
        "2026-01-01T00:00:00Z",
    )
    ranked = [h.block.key for h in store.search("quorum", k=3)]
    assert ranked == ["chunk:src/x.py:1", "change:cafebabe:src/y.py", "change:deadbeef:src/x.py"]
    only_changes = [h.block.key for h in store.search("quorum", k=3, kinds=["change"])]
    assert only_changes == ["change:cafebabe:src/y.py", "change:deadbeef:src/x.py"]
    # The kinds may be a one-shot iterable: they filter the any-word pass as well.
    assert _keys(store.search("quorum zzzqqq", k=3, kinds=iter(["change"]))) == only_changes
    store.delete(key="change:deadbeef:src/x.py")
    store.delete(key="chunk:src/x.py:1")
    store.delete(key="change:cafebabe:src/y.py")

    text = sea.knowledge_search(str(repo), "withdraw", k=2, kinds="symbol,change")
    assert text.startswith("1. symbol:src/pkg/bank.py:18:withdraw\n")
    assert "change:" in sea.knowledge_search(str(repo), "withdraw", k=6, kinds="symbol,change")
    error = sea.knowledge_search(str(repo), "withdraw", kinds="bogus")
    assert error.startswith("Error: unknown block kinds")
    assert sea.knowledge_search(str(repo), "zzzqqq") == "No blocks match 'zzzqqq'."
    assert sea.knowledge_read(str(repo), "tag:v0.1").startswith("tag:v0.1\ntag v0.1 → ")
    assert sea.knowledge_read(str(repo), "tag:v9") == "No block with key 'tag:v9'."


def test_pages_are_written_to_the_domain_memory_and_mirrored(repo: Path) -> None:
    """Curated pages land where every Sorcar run in the repo finds them, plus note blocks.

    The embeddings are the offline hashed ones (conftest ``_offline_memory_embeddings``).
    """
    sea.index_repo(str(repo))
    result = sea.write_knowledge_page(
        str(repo),
        "domain-glossary",
        "# Glossary\n\n- **Ledger**: holds accounts (src/pkg/bank.py:11).",
        title="Domain glossary",
        summary="Terms of the ledger domain.",
    )
    assert result.startswith("Wrote ledger/domain-glossary.md")
    page = MemoryDir(_memory_dir(repo)).read("domain-glossary")
    assert page.title == "Domain glossary" and "holds accounts" in page.body
    store = _store(repo)
    note = store.get("note:domain-glossary")
    assert note is not None and "holds accounts" in note.text and "Domain glossary" in note.text
    listing = sea.list_knowledge_pages(str(repo))
    assert "domain-glossary" in listing and sea.LOOKUP_PAGE in listing
    assert "holds accounts" in sea.read_knowledge_page(str(repo), "domain-glossary")
    found = sea.search_knowledge_pages(str(repo), "what is a ledger account", k=2)
    assert "domain-glossary" in found
    # The block store finds the page's words too.
    assert store.search("glossary ledger", kinds=["note"])[0].block.key == "note:domain-glossary"

    assert sea.write_knowledge_page(str(repo), "Bad Name", "x").startswith("Error")
    assert sea.write_knowledge_page(str(repo), "empty", "   ").startswith("Error")
    assert sea.read_knowledge_page(str(repo), "nope").startswith("Error")
    # A page edited by another agent's memory_write is re-mirrored at the next index run.
    MemoryDir(_memory_dir(repo)).write("domain-glossary", "# Glossary\n\nRevised by someone else.")
    sea.index_repo(str(repo))
    revised = store.get("note:domain-glossary")
    assert revised is not None and "Revised by someone else" in revised.text
    assert sea.delete_knowledge_page(str(repo), "domain-glossary").startswith("Deleted")
    assert store.get("note:domain-glossary") is None
    assert sea.delete_knowledge_page(str(repo), "domain-glossary").startswith("Error")
    # A name given with its ``.md`` is the same page, mirrored under the same note key.
    written = sea.write_knowledge_page(str(repo), "guide.md", "# Guide\n\nGUIDEFACT")
    assert written.startswith("Wrote")
    assert store.keys("note") == ["note:guide", f"note:{sea.LOOKUP_PAGE}"]
    assert sea.delete_knowledge_page(str(repo), "guide.md").startswith("Deleted")
    assert store.keys("note") == [f"note:{sea.LOOKUP_PAGE}"]
    # A title that arrives with the rest of the tool call in it is cut at the title; the
    # summary it carries is taken when the call has none of its own.
    mangled = 'Real title</title>\n\n<parameter name="summary">Carried\n summary.'
    for title, summary, expected in (
        (mangled, "", ("Real title", "Carried summary.")),
        (mangled, "Given summary.", ("Real title", "Given summary.")),
        ("Cut title</title>", "", ("Cut title", "")),
    ):
        sea.write_knowledge_page(str(repo), "mangled", "# M\n\nbody", title, summary)
        page = MemoryDir(_memory_dir(repo)).read("mangled")
        assert (page.title, page.summary) == expected
        sea.delete_knowledge_page(str(repo), "mangled")


def test_daily_schedule_is_three_in_the_morning_local_time() -> None:
    """The cron scheduler, fed the expression, fires at 03:00 local time, summer or winter.

    The scheduler evaluates cron expressions in the local time of the
    machine it runs on (``cron_agent.compute_next_run``), so the
    expression names the hour directly and follows daylight saving.
    """
    assert sea.daily_update_schedule() == f"0 {sea.DAILY_UPDATE_HOUR} * * *" == "0 3 * * *"
    for stamp in ("2026-07-15T12:00:00+00:00", "2026-01-15T12:00:00+00:00"):
        now = datetime.fromisoformat(stamp).timestamp()
        next_run = compute_next_run(sea.daily_update_schedule(), now)
        assert next_run is not None
        fired = datetime.fromtimestamp(next_run)  # no zone: the machine's local time
        assert (fired.hour, fired.minute) == (sea.DAILY_UPDATE_HOUR, 0), stamp
        assert 0 < next_run - now <= 24 * 3600


def _remove_cron_jobs_named(*names: str) -> None:
    """Remove every cron job called one of *names* from this process's cron store."""
    for job in load_jobs():
        if job["name"] in names:
            cron_job("remove", job_id=job["id"])


def _edit_job(job_id: str, **fields: Any) -> list[dict[str, Any]]:
    """Set *fields* in the stored cron job *job_id*, as an edit by hand (the Schedule panel,
    ``cron_job``) or an older version of the SEA left them; return the jobs as stored then."""
    jobs = load_jobs()
    for job in jobs:
        if job["id"] == job_id:
            job.update(fields)
    save_jobs(jobs)
    return load_jobs()


def test_schedule_daily_update_registers_one_cron_job(repo: Path) -> None:
    """The daily job is a run_agent directive to this SEA; a second call does not duplicate it."""
    name = sea.JOB_NAME_PREFIX + "ledger"
    assert not [job for job in load_jobs() if job["name"] == name]
    try:
        cron_job("create", name="unrelated", command="true", schedule="every 1d")
        # Scheduling from a sub-directory stores the checkout's root, never the raw spec.
        created = yaml.safe_load(sea.schedule_daily_update(str(repo / "docs"), max_budget=2.5))
        job_id = created["created"]["id"]
        jobs = [job for job in load_jobs() if job["name"] == name]
        assert len(jobs) == 1
        job = jobs[0]
        assert job["schedule"] == sea.daily_update_schedule() == "0 3 * * *"
        assert job["model_name"] == sea.DAILY_UPDATE_MODEL == "claude-fable-5-1"
        # The cron job has no budget or time limit of its own: the
        # nested run's travel in the prompt.
        assert "max_budget" not in job and job["timeout"] == 0.0
        assert job["enabled"] is True and job["one_shot"] is False and job["deliver"] == "local"
        assert f"agent      = {str(_SEA_PATH)!r}" in job["prompt"]
        assert f"task       = {f'update {repo}'!r}" in job["prompt"]
        assert f"timeout    = {str(sea.DAILY_UPDATE_TIMEOUT_SECONDS)!r}" in job["prompt"]
        assert "max_budget = '2.5'" in job["prompt"]
        assert f"model      = {sea.DAILY_UPDATE_MODEL!r}" in job["prompt"]
        assert "model_name" not in job["prompt"]
        again = sea.schedule_daily_update(str(repo), max_budget=2.5)
        assert again.startswith(f"Already scheduled: job {job_id} ({name})")
        assert "local time" in again
        assert len([job for job in load_jobs() if job["name"] == name]) == 1
        # The job the previous version of this SEA left (04:00, a budget of $25; here it has
        # no model either) is brought up to date in place, not duplicated: it keeps its id,
        # runs at 03:00 from now on and has this SEA's model, so nothing in it is by hand.
        previous = sea.daily_update_job(str(repo), 25.0)["prompt"]
        _edit_job(job_id, schedule="0 4 * * *", prompt=previous, model_name="")
        updated = sea.schedule_daily_update(str(repo))
        model = f"the model (to {sea.DAILY_UPDATE_MODEL!r}: it had none)"
        assert updated.startswith(
            f"Updated job {job_id}: the prompt, the schedule (from '0 4 * * *' to '0 3 * * *'), "
            f"{model}.\nAlready scheduled: job {job_id} ({name})"
        ) and "Kept" not in updated
        as_wanted = [(job_id, "0 3 * * *", sea.DAILY_UPDATE_MODEL)]
        jobs = [job for job in load_jobs() if job["name"] == name]
        assert [(job["id"], job["schedule"], job["model_name"]) for job in jobs] == as_wanted
        # A job that is as wanted but for its model, of which it has none (the key is not in
        # an older store), gets the model too: no model is not a model set by hand.
        stored = load_jobs()
        del next(job for job in stored if job["id"] == job_id)["model_name"]
        save_jobs(stored)
        updated = sea.schedule_daily_update(str(repo))
        assert updated.startswith(f"Updated job {job_id}: {model}.\nAlready scheduled: ")
        assert "Kept" not in updated
        jobs = [job for job in load_jobs() if job["name"] == name]
        assert [(job["id"], job["schedule"], job["model_name"]) for job in jobs] == as_wanted
        # A job in the format of an older version of this SEA (host-local
        # schedule, no model or budget in the directive, the SEA's file where
        # it was then: one directory up) is recognised and removed too, while
        # the up-to-date job stays.
        older_file = _SEA_PATH.parent.parent / _SEA_PATH.name
        old = yaml.safe_load(
            cron_job(
                "create",
                name=name,
                schedule="0 11 * * *",
                prompt=(
                    "Call the run_agent tool IMMEDIATELY, as your very first action, with "
                    f"these arguments and no others:\n  agent   = {str(older_file)!r}\n"
                    f"  task    = {f'update {repo}'!r}\n  timeout = '14400'\nDo not explore."
                ),
            )
        )
        assert [job for job in load_jobs() if job["id"] == old["created"]["id"]]
        again = sea.schedule_daily_update(str(repo))
        assert again.startswith(
            f"Removed the other job(s) of the source: {old['created']['id']} ({name}).\n"
            f"Already scheduled: job {job_id}"
        )
        assert [job["id"] for job in load_jobs() if job["name"] == name] == [job_id]
        assert f"max_budget = {str(sea.DAILY_UPDATE_BUDGET_USD)!r}" in jobs[0]["prompt"]
        # The unrelated job is untouched.
        assert [job for job in load_jobs() if job["name"] == "unrelated"]
        # A job an older version stored with a budget and a timeout of its
        # own (no run reads them any more) is up to date when its prompt,
        # schedule and model are: it is kept, not replaced.  Without a next run it is told so.
        _edit_job(job_id, max_budget=27.0, timeout=300.0, next_run_at=None)
        kept = sea.schedule_daily_update(str(repo))
        assert kept.startswith(f"Already scheduled: job {job_id} ({name})")
        assert kept.endswith(" local time, next run not set.")
        assert [job["id"] for job in load_jobs() if job["name"] == name] == [job_id]
        # A paused job is reported as paused, not as scheduled to run.
        cron_job("pause", job_id=job_id)
        paused = sea.schedule_daily_update(str(repo))
        assert paused.startswith(f"Paused: job {job_id} ({name})") and "'resume'" in paused
        assert [job["id"] for job in load_jobs() if job["name"] == name] == [job_id]
        # At an hour set by hand (11:00 is 03:00 Pacific on a machine that runs on UTC) it
        # keeps the hour, which the answer says, and the store is left as it is.
        by_hand = _edit_job(job_id, schedule="0 11 * * *")
        paused = sea.schedule_daily_update(str(repo))
        assert paused.startswith(f"Paused: job {job_id} ({name}), schedule '0 11 * * *' ")
        assert paused.endswith(
            "\nKept the schedule '0 11 * * *' set by hand (this SEA's: '0 3 * * *')."
        )
        assert load_jobs() == by_hand
        # Outdated (the 04:00 of the previous version here), it is updated and stays paused:
        # the job that replaced it used to be a new one, which ran.  A command of blanks is
        # none, as cron runs the job: it was no job of the source, which got a second one,
        # and cron's update would have written the prompt into the command.
        _edit_job(job_id, schedule="0 4 * * *", next_run_at=1.0, command=" \t")
        before = time.time()
        paused = sea.schedule_daily_update(str(repo))
        assert paused.startswith(
            f"Updated job {job_id}: the schedule (from '0 4 * * *' to '0 3 * * *').\n"
            f"Paused: job {job_id} ({name})"
        )
        [job] = [job for job in load_jobs() if job["name"] == name]
        assert (job["id"], job["enabled"], job["schedule"]) == (job_id, False, "0 3 * * *")
        assert (job["command"], job["prompt"]) == ("", sea.daily_update_job(str(repo))["prompt"])
        next_runs = [compute_next_run("0 3 * * *", now) for now in (before, time.time())]
        assert job["next_run_at"] in next_runs
        # A job that has lost its schedule gets this SEA's, as one of an older version does.
        stored = load_jobs()
        del next(job for job in stored if job["id"] == job_id)["schedule"]
        save_jobs(stored)
        paused = sea.schedule_daily_update(str(repo))
        lost = f"Updated job {job_id}: the schedule (from '' to '0 3 * * *').\nPaused: job "
        assert paused.startswith(lost + job_id)
        # So does one whose schedule is blank: cron compares a stored field stripped.  (It was
        # a schedule set by hand, and the answer an error for as long as it stayed.)
        _edit_job(job_id, schedule=" \t")
        assert sea.schedule_daily_update(str(repo)).startswith(lost)
        # An outdated job whose own schedule cron refuses is not updated: it is left as it is.
        outdated = _edit_job(job_id, schedule=" every blue moon ", prompt=previous)
        refused = sea.schedule_daily_update(str(repo))
        assert refused.startswith(f"Error: outdated job {job_id} was not updated: ")
        assert "every blue moon" in refused and load_jobs() == outdated
    finally:
        _remove_cron_jobs_named(name, "unrelated")


def test_a_schedule_change_keeps_a_job_edited_meanwhile_and_never_leaves_none(repo: Path) -> None:
    """The repository's jobs are compared and changed in one hold of the cron store lock, an
    outdated one in place: it was removed by the id it had when the jobs were read, though
    the Schedule panel had made it another job since, and before its replacement was
    stored, which a create the store refused then left out for good.

    The branch no test reaches is the refusal of the creation: the schedule is this SEA's
    own and the source has no job, so only a guest of a multi-user machine can be refused
    the job, or a caller that lost a race with the Schedule panel between the two holds of
    the store lock.
    """
    name = sea.JOB_NAME_PREFIX + "ledger"
    schedule = partial(sea.schedule_daily_update, str(repo))
    legacy = cron_agent._legacy_jobs_path()
    try:
        job_id = yaml.safe_load(schedule(max_budget=2.5))["created"]["id"]
        results: list[str] = []
        caller = threading.Thread(target=_collect, args=(schedule, results))
        with cron_agent._jobs_lock(blocking=True):
            caller.start()
            _wait_until_asking_for(caller, kiss_home() / "cron" / "jobs.lock")
            jobs = load_jobs(strict=True)  # the panel's update, as apply_job_action makes it
            [edited] = [job for job in jobs if job["id"] == job_id]
            assert cron_agent._update(edited, "mine now", "0 6 * * *", "my own task") == ""
            save_jobs(jobs)
        caller.join(120)
        assert not caller.is_alive() and results[0].startswith("created:")
        assert [job["prompt"] for job in load_jobs() if job["id"] == job_id] == ["my own task"]
        # An outdated job is updated in place, not removed first.
        [job_id] = [job["id"] for job in load_jobs() if job["name"] == name]
        wanted = sea.daily_update_job(str(repo), 3.5)
        updated = schedule(max_budget=3.5)
        assert updated.startswith(f"Updated job {job_id}: the prompt.\nAlready scheduled: ")
        assert [job["prompt"] for job in load_jobs() if job["name"] == name] == [wanted["prompt"]]
        # An hour and a model set by hand are kept and said, and the store is left as it is:
        # every run of the SEA put the job back to 03:00 and to its own model.
        by_hand = _edit_job(job_id, schedule="0 6 * * *")
        kept = schedule(max_budget=3.5)
        assert kept.startswith(f"Already scheduled: job {job_id} ({name}), schedule '0 6 * * *' ")
        said = "\nKept the schedule '0 6 * * *' set by hand (this SEA's: '0 3 * * *')."
        assert kept.endswith(said) and load_jobs() == by_hand
        by_hand = _edit_job(job_id, model_name="gpt-4.1")
        said = (
            "\nKept the schedule '0 6 * * *' and the model 'gpt-4.1' set by hand "
            "(this SEA's: '0 3 * * *', 'claude-fable-5-1')."
        )
        assert schedule(max_budget=3.5).endswith(said) and load_jobs() == by_hand
        # Outdated by its prompt (another budget), the job gets the prompt and keeps both.  A
        # job under another name that runs this SEA on the source is the source's too, at
        # whatever hour: the first stays and the answer names the other.  (It stayed beside
        # the first unless both ran at one time, and then it was the first that went, with
        # the hour and the model a person had set.)
        wanted = sea.daily_update_job(str(repo), 4.5)
        twin = yaml.safe_load(cron_job(
            "create", name="same work", schedule=wanted["schedule"], prompt=wanted["prompt"]
        ))["created"]["id"]
        updated = schedule(max_budget=4.5)
        assert updated.startswith(
            f"Updated job {job_id}: the prompt.\n"
            f"Removed the other job(s) of the source: {twin} (same work).\n"
            f"Already scheduled: job {job_id} "
        ) and updated.endswith(said)
        doing = [
            (job["id"], job["name"], job["schedule"], job["model_name"]) for job in load_jobs()
            if job["prompt"] == wanted["prompt"]
        ]
        assert doing == [(job_id, name, "0 6 * * *", "gpt-4.1")]
        # So is a copy beside a job that is as wanted, which ran the work a second time.
        copy = yaml.safe_load(cron_job(
            "create", name="copy", schedule="0 7 * * *", prompt=wanted["prompt"]
        ))["created"]["id"]
        [job] = [job for job in load_jobs() if job["id"] == job_id]
        _edit_job(copy, schedule=job["schedule"], next_run_at=job["next_run_at"])
        assert schedule(max_budget=4.5).startswith(
            f"Removed the other job(s) of the source: {copy} (copy).\n"
            f"Already scheduled: job {job_id} "
        )
        # A job is the source's by what its prompt gives run_agent as the agent and as the
        # task, each on the one line that sets it.  A job of another agent with the source's
        # task is not, though this SEA's name is in the name of its file or of a directory;
        # nor is a job with the source's task on another line, or with a second agent.  A
        # build of this SEA is this SEA.  (This SEA's name anywhere in the prompt made a job
        # the source's: it was removed, or, with the source's job paused, it was given this
        # SEA's prompt and the paused job removed.)  The prompt holds the file as Python
        # writes it: with its escapes, when the installation is in a directory that has any.
        file, task = str(_SEA_PATH), repr(f"update {repo}")
        prompts = [
            wanted["prompt"].replace(repr(file), repr(file.removesuffix(".py") + "_reports.py")),
            wanted["prompt"].replace(repr(file), repr(f"/{_SEA_PATH.stem}/sales_report_sea.py")),
            wanted["prompt"].replace(task, f"'report'\n  about      = {task}"),
            wanted["prompt"].replace("  task ", "  agent      = 'sales_report_sea.py'\n  task "),
            wanted["prompt"].replace(repr(file), repr(file + "c")),
        ]
        *others, build = [
            yaml.safe_load(cron_job(
                "create", name="another's", schedule="0 9 * * *", prompt=prompt
            ))["created"]["id"]
            for prompt in prompts
        ]
        theirs = [job for job in load_jobs() if job["id"] in others]
        assert len(theirs) == 4
        assert schedule(max_budget=4.5).startswith(
            f"Removed the other job(s) of the source: {build} (another's).\n"
            f"Already scheduled: job {job_id} "
        )
        cron_job("pause", job_id=job_id)
        assert schedule(max_budget=4.5).startswith(f"Paused: job {job_id} ")
        cron_job("resume", job_id=job_id)
        assert [job for job in load_jobs() if job["name"] == "another's"] == theirs
        # A stored prompt that is no text is no directive, and is not written as text to see
        # that: a call costs what it costs with a text of that size.  (Every job's prompt was
        # written as text first, and a value nested deep takes long to write: this one half
        # a second of processor time, in every call.)
        leaf = "x" * 4_000_000
        nested: Any = leaf
        for _ in range(300):
            nested = [nested]
        costs = []
        for prompt in (leaf, nested):
            _edit_job(others[0], prompt=prompt)
            tries = []
            for _ in range(3):
                started = time.process_time()
                assert schedule(max_budget=4.5).startswith(f"Already scheduled: job {job_id} ")
                tries.append(time.process_time() - started)
            costs.append(min(tries))
        assert costs[1] < costs[0] + 0.1
        _remove_cron_jobs_named("another's")
        # Under a name a person gave it, the job is the source's still: at an hour set by
        # hand it was unknown, and the source got a second job, which ran the work too.
        by_hand = _edit_job(job_id, name="ledger at six")
        kept = schedule(max_budget=4.5)
        assert kept.startswith(f"Already scheduled: job {job_id} (ledger at six), schedule ")
        assert kept.endswith(said) and load_jobs() == by_hand
        # It keeps the name when it is brought up to date.  The model it lost meanwhile is
        # set; a next run that is no time is told as stored.
        _edit_job(job_id, model_name="", next_run_at="not-a-date")
        wanted = sea.daily_update_job(str(repo), 5.5)
        assert schedule(max_budget=5.5) == (
            f"Updated job {job_id}: the prompt, the model (to 'claude-fable-5-1': it had "
            f"none).\nAlready scheduled: job {job_id} (ledger at six), schedule '0 6 * * *' "
            "local time, next run 'not-a-date' (no time).\n"
            "Kept the schedule '0 6 * * *' set by hand (this SEA's: '0 3 * * *')."
        )
        doing = [
            (job["id"], job["name"], job["model_name"]) for job in load_jobs()
            if job["prompt"] == wanted["prompt"]
        ]
        assert doing == [(job_id, "ledger at six", sea.DAILY_UPDATE_MODEL)]
        assert len(load_jobs()) == len(by_hand)
        # Of several, a job that runs stays, not a paused one before it: the call would
        # end the refresh that was running.  With all of them paused the first stays.
        cron_job("pause", job_id=job_id)
        ids = [
            yaml.safe_load(cron_job(
                "create", name=each, schedule=hour, prompt=wanted["prompt"],
            ))["created"]["id"]
            for each, hour in (("copy", "0 7 * * *"), ("same work", "0 8 * * *"))
        ]
        cron_job("pause", job_id=ids[1])
        assert schedule(max_budget=5.5).startswith(
            f"Updated job {ids[0]}: the model (to 'claude-fable-5-1': it had none).\n"
            f"Removed the other job(s) of the source: {job_id} (ledger at six), {ids[1]} "
            f"(same work).\nAlready scheduled: job {ids[0]} (copy), schedule '0 7 * * *' "
        )
        cron_job("pause", job_id=ids[0])
        later = yaml.safe_load(cron_job(
            "create", name="same work", schedule="0 8 * * *", prompt=wanted["prompt"],
        ))["created"]["id"]
        cron_job("pause", job_id=later)
        assert schedule(max_budget=5.5).startswith(
            f"Removed the other job(s) of the source: {later} (same work).\n"
            f"Paused: job {ids[0]} (copy), schedule '0 7 * * *' "
        )
        # A store that cannot be read is an error: nothing of it is compared or saved.
        legacy.write_text("{}")
        assert schedule().startswith("Error: the cron job store cannot be read: ")
    finally:
        legacy.unlink(missing_ok=True)
        _remove_cron_jobs_named(
            name, "mine now", "same work", "copy", "ledger at six", "another's"
        )


def test_cli_drives_the_same_tools(repo: Path) -> None:
    """Fan-out sub-agents and any shell user reach the tools through ``python -m``.

    Two interpreter spawns: the module is runnable, a repo path is relative
    to the shell's directory, and a tool error is the process's exit status
    1.  The sub-commands themselves are covered in-process by
    :func:`test_cli_in_process_covers_every_subcommand`.
    """
    out = _spawn_cli(repo.parent, "index", repo.name)
    assert out.returncode == 0 and "mode: full" in out.stdout, out.stderr
    out = _spawn_cli(repo.parent, "read", str(repo.parent), "repo")  # not a repository
    assert out.returncode == 1 and out.stdout.startswith("Error: "), out.stderr


def _main_output(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str]:
    """Run ``sea.main(args)`` in-process and return its exit code and captured stdout."""
    return sea.main(list(args)), capsys.readouterr().out


def _cli_takes(command: str) -> bool:
    """Whether the CLI has the sub-command *command*: its ``--help`` is the exit status 0,
    and the ``--help`` of a command the CLI does not know the status 2."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return sea.main([command, "--help"]) == 0


def _run_cli(cwd: Path, argv: list[str]) -> subprocess.CompletedProcess[str]:
    """Run *argv* from *cwd* against the test's KISS home and return the completed process."""
    return subprocess.run(
        argv,
        capture_output=True,
        text=True,
        env={**os.environ, "KISS_HOME": str(kiss_home())},
        cwd=cwd,
        timeout=600,
    )


def _spawn_cli(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run ``python -m <sea.MODULE> *args`` from *cwd* and return the completed process."""
    return _run_cli(cwd, [sys.executable, "-m", sea.MODULE, *args])


def test_lookup_page_commands_run_as_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every command of the lookup page works as written, from any directory: each names the
    memory, and a file and a definition the store has (the file's name, with its space,
    quoted for the shell)."""
    _forget("space-repo")
    repo = _make_repo(tmp_path, "space repo")
    steps = "".join(f"def step_{i}():\n    return {i}\n\n\n" for i in range(12))
    (repo / "src" / "pkg" / "audit trail.py").write_text(steps)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "audit trail")
    sea.index_repo(str(repo))
    page = MemoryDir(_memory_dir(repo)).read(sea.LOOKUP_PAGE).body
    # The one command written in full, in a shell of its own.
    program = f"{shlex.quote(sys.executable)} -m {sea.MODULE} "
    [full] = [line.strip() for line in page.splitlines() if line.startswith(f"    {program}")]
    out = _run_cli(tmp_path, shlex.split(full))
    assert out.returncode == 0 and out.stdout.startswith("./  8 files, "), out.stderr
    # Every example, appended to the program as the page says.
    examples = re.findall(r"^  Example: `(.+)`$", page, re.MULTILINE)
    assert [example.split()[0] for example in examples] == [
        "read-file", "grep", "tree", "outline", "symbol", "history", "sql", "export",
        "coverage", "search", "read", "status",
    ]
    monkeypatch.chdir(tmp_path)  # the directory the ``export`` example writes below
    outputs = {}
    for example in examples:
        code, outputs[example.split()[0]] = _main_output(capsys, *shlex.split(example))
        assert code == 0, (example, outputs)
    assert "     1\tdef step_0():" in outputs["read-file"]
    assert "src/pkg/audit trail.py:1-2  def step_0" in outputs["symbol"]
    assert outputs["read"].startswith("file:src/pkg/audit trail.py\n")
    assert f"repository: {repo}\n" in outputs["status"]
    exported = tmp_path / "space-repo-copy" / "src" / "pkg" / "audit trail.py"
    assert exported.read_text() == steps
    # A source whose only file has a name an option parser or a shell would take apart, no
    # line, or a path too long to be preferred: the examples name that file, and run.
    for slug, name, shown in (
        ("dash", "-file.py", "./-file.py"),
        ("quoted", "it's a file.txt", "'it'\"'\"'s a file.txt'"),
        ("hollow", "empty.txt", "empty.txt"),
        ("lengthy", "a" * 81 + ".py", "a" * 81 + ".py"),
    ):
        _forget(slug)
        (tmp_path / slug).mkdir()
        text = "" if slug == "hollow" else "def run():\n    return 1\n"
        (tmp_path / slug / name).write_text(text)
        sea.index_repo(str(tmp_path / slug))
        page = MemoryDir(kiss_home() / "memories" / slug).read(sea.LOOKUP_PAGE).body
        examples = re.findall(r"^  Example: `(.+)`$", page, re.MULTILINE)
        assert f"read-file {slug} {shown} --lines 1-40" in examples, examples
        assert f"export {slug} ./{slug}-copy --path {shown}" in examples, examples
        assert f"read {slug} {shlex.quote(f'file:{name}')}" in examples, examples
        for example in examples:
            code, said = _main_output(capsys, *shlex.split(example))
            assert code == 0, (example, said)
        assert (tmp_path / f"{slug}-copy" / name).read_text() == text
    # So does every lookup the generated pages print, with the memory's name as ``<repo>``.
    assert sea.generate_pages("space-repo", model="none").startswith("pages written: ")
    memory = MemoryDir(_memory_dir(repo))
    hints = {
        hint
        for name in memory.page_names()
        if pages.is_generated(name)
        for hint in re.findall(r"`([a-z-]+ <repo>[^`<]*)`", memory.read(name).body)
    }
    assert "read-file <repo> 'src/pkg/audit trail.py'" in hints
    assert {hint.split()[0] for hint in hints} == {
        "read-file", "outline", "grep", "tree", "history", "read",
    }
    for hint in sorted(hints):
        code, text = _main_output(capsys, *shlex.split(hint.replace("<repo>", "space-repo")))
        assert code == 0, (hint, text)


def test_cli_in_process_covers_every_subcommand(
    repo: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``main`` maps each sub-command to its tool, prints its text and exits 1 on an error,
    also one of its own: a body file it cannot read (a traceback before) and a working
    directory that is gone."""
    cli = partial(_main_output, capsys)
    code, out = cli("index", str(repo))
    assert code == 0 and "mode: full" in out
    code, out = cli("status", str(repo))
    assert code == 0 and "last indexed HEAD" in out
    code, out = cli("search", str(repo), "ledger", "--k", "2", "--kinds", "file")
    assert code == 0 and out.startswith("1. file:")
    code, out = cli("search", str(repo), "withdraw", "--kinds", "symbol", "--k", "1")
    assert code == 0 and out.startswith("1. symbol:src/pkg/bank.py:18:withdraw")
    code, out = cli("search", str(repo), "withdraw", "--path", "docs/")
    assert code == 0 and out.strip() == "No blocks match 'withdraw'."
    code, out = cli("read", str(repo), "repo")
    assert code == 0 and "commits: 3" in out
    code, out = cli("read", str(repo), "author:alice@example.com")
    assert code == 0 and "commits: 3" in out
    body = tmp_path / "faq.md"
    body.write_text("# FAQ\n\nQ: what is a ledger? A: see src/pkg/bank.py:11.\n")
    code, out = cli("write-page", str(repo), "faq", "--title", "FAQ", "--summary",
                    "Questions.", "--file", str(body))
    assert code == 0 and out.startswith("Wrote ledger/faq.md")
    code, out = cli("pages", str(repo))
    assert code == 0 and "ledger/faq  —  FAQ: Questions." in out
    code, out = cli("read-page", str(repo), "faq")
    assert code == 0 and "Q: what is a ledger? A: see src/pkg/bank.py:11." in out
    code, out = cli("delete-page", str(repo), "faq")
    assert code == 0 and out.strip() == "Deleted ledger/faq."
    code, out = cli("read-page", str(repo), "faq")
    assert code == 1 and out.startswith("Error: no memory page named 'ledger/faq'.")
    code, out = cli("read", str(tmp_path), "repo")  # not a repository
    assert code == 1 and out.startswith("Error: ")
    not_run = "Error: write_knowledge_page was not run: "
    code, out = cli("write-page", str(repo), "faq", "--file", str(tmp_path / "none.md"))
    assert code == 1 and out.startswith(f"{not_run}[Errno 2] No such file or directory: ")
    body.write_bytes(b"\xff")
    code, out = cli("write-page", str(repo), "faq", "--file", str(body))
    assert code == 1 and out.startswith(f"{not_run}'utf-8' codec can't decode byte 0xff")
    code, out = cli("write-page", str(repo), "faq", "--file", f"{body}\0")
    # Python calls it a byte or, on Windows, a character.
    assert code == 1 and out.startswith(f"{not_run}embedded null ")
    if not IS_WINDOWS:  # the directory a process is in can be deleted
        gone = tmp_path / "gone"
        gone.mkdir()
        monkeypatch.chdir(gone)
        gone.rmdir()
        code, out = cli("status", "a-relative-path")
        monkeypatch.chdir(tmp_path)
        assert code == 1 and out.startswith("Error: knowledge_status was not run: [Errno 2] ")
    if not IS_WINDOWS:  # a link to a directory needs no privilege
        # A relative path is taken as it is written: ``..`` after a link is the directory
        # above what the link names, not the one the link is in, which was answered for.
        (tmp_path / "far" / "deep").mkdir(parents=True)
        os.symlink(tmp_path / "far" / "deep", repo / "link", target_is_directory=True)
        monkeypatch.chdir(repo)
        code, out = cli("status", "link/../src")
        monkeypatch.chdir(tmp_path)
        (repo / "link").unlink()
        assert code == 0 and out.startswith("No memory yet (")
    try:
        code, out = cli("schedule", str(repo))
        assert code == 0 and out.startswith("created:")
        [created] = [job for job in load_jobs() if job["name"] == sea.JOB_NAME_PREFIX + "ledger"]
        assert f"max_budget = {str(sea.DAILY_UPDATE_BUDGET_USD)!r}" in created["prompt"]
        # ``--max-budget`` is the tool's ``max_budget``: the job takes it, in place.
        code, out = cli("schedule", str(repo), "--max-budget", "7.5")
        assert code == 0 and out.startswith(f"Updated job {created['id']}: the prompt.\n")
        [updated] = [job for job in load_jobs() if job["name"] == sea.JOB_NAME_PREFIX + "ledger"]
        assert updated["id"] == created["id"] and "max_budget = '7.5'" in updated["prompt"]
        code, out = cli("schedule", str(repo), "--max-budget", "0")
        assert (code, out) == (
            1, f"Error: max_budget must be greater than 0 and at most {sea.MOST}, not 0.0.\n"
        )
        # An answer is printed as the stream can write it: half of a surrogate pair in a
        # name the cron store holds made ``print`` raise ``UnicodeEncodeError`` out of ``main``.
        _edit_job(created["id"], name="half \ud800")
        code, out = cli("schedule", str(repo), "--max-budget", "7.5")
        assert code == 0 and out.startswith(
            f"Already scheduled: job {created['id']} (half \\ud800), schedule "
        )
    finally:
        _remove_cron_jobs_named(sea.JOB_NAME_PREFIX + "ledger", "half \ud800")
    # A command line that is none of this CLI is the exit status 2 and argparse's words, not
    # its ``SystemExit`` out of ``main``; a count of more digits than ``int`` reads is one.
    for usage in ([], ["sql", str(repo), "SELECT 1", "--limit", "9" * 4301]):
        with contextlib.redirect_stderr(io.StringIO()) as told:
            assert sea.main(usage) == 2
        assert told.getvalue().startswith("usage: ")


def test_segments_are_linear_and_cap_giant_diffs() -> None:
    """Segments split on NUL across chunk boundaries; an oversized segment keeps its head."""
    small = b"\0A\0B" + b"x" * (3 << 20) + b"\0C"
    assert list(index._segments(io.BytesIO(small))) == [b"", b"A", b"B" + b"x" * (3 << 20), b"C"]
    assert list(index._segments(io.BytesIO(b""))) == []
    huge = b"\0HEAD\n" + b"p" * (index.MAX_RECORD_BYTES + (3 << 20)) + b"\0Z"
    records = list(index._segments(io.BytesIO(huge)))
    assert records[0] == b"" and records[-1] == b"Z"
    kept = records[1]
    assert kept.startswith(b"HEAD\n") and len(kept) < len(huge)
    assert index.MAX_RECORD_BYTES <= len(kept) <= index.MAX_RECORD_BYTES + (2 << 20)


def test_git_failures_and_odd_inputs_are_reported(
    repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every git failure surfaces as ``KnowledgeError``; odd stream inputs are handled."""
    with pytest.raises(index.KnowledgeError, match="exit 128"):
        index.run_git(repo, "rev-parse", "--verify", "no-such-ref")
    with pytest.raises(index.KnowledgeError, match="is not a git work tree"):
        index.memory_location(tmp_path)
    with pytest.raises(index.KnowledgeError, match="git log failed"):
        list(index.iter_commits(repo, ["0" * 40]))
    assert list(index.iter_commits(repo, [])) == []
    with pytest.raises(index.KnowledgeError, match="unexpected git log record"):
        index._parse_header("garbage")
    for name in ("0" * 40, git(repo, "rev-parse", "HEAD")):  # no such object; a commit
        with pytest.raises(index.KnowledgeError, match=f"has no blob {name}"):
            list(index.read_blobs(repo, [name]))
    # An empty commit has neither numstat nor patch: one commit block, no change blocks.
    header = "\x1f".join(
        [
            "a" * 40,
            "",
            "Bob",
            "bob@x",
            "2026-01-01T00:00:00Z",
            "2026-01-01T00:00:00Z",
            "1767225600",
            "",
            "empty\n",
        ]
    )
    empty = index._parse_header(header)
    index._parse_diff(empty, "\n")
    assert empty.numstat == [] and empty.patches == {} and empty.subject == "empty"
    blocks = index.commit_blocks(empty)
    assert [block.kind for block in blocks] == ["commit"] and "files changed" not in blocks[0].text
    # Directories with more entries than shown are cut with a count.
    many = index.dir_blocks({f"d/f{i}.txt": "x" for i in range(index.MAX_DIR_ENTRIES + 1)}, {})
    text = next(block.text for block in many if block.key == "dir:d")
    assert "… 1 more entries" in text
    # Without a git executable every command fails loudly.
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(index.KnowledgeError, match="failed in"):
        index.run_git(repo, "status")
    with pytest.raises(index.KnowledgeError, match="git cat-file failed in"):
        list(index.read_blobs(repo, ["0" * 40]))


def test_submodule_gitlinks_are_not_files(tmp_path: Path) -> None:
    """A submodule entry (mode 160000) is skipped by the file scan."""
    outer = _make_repo(tmp_path, "outer")
    inner = _make_repo(tmp_path, "inner")
    git(
        outer,
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        "-q",
        str(inner),
        "vendor/inner",
    )
    git(outer, "commit", "-q", "-m", "add submodule")
    files = index.ls_files(outer)
    assert ".gitmodules" in files and not any(path.startswith("vendor/inner") for path in files)


def test_symbols_are_found_across_language_families() -> None:
    """The definition-line patterns cover the common languages."""
    cases = {
        "Python": (
            "async def fetch(x):\nclass Node:\n",
            [(1, "def", "fetch"), (2, "class", "Node")],
        ),
        "TypeScript": (
            "export default class App {}\nexport const run = async (x: number) => x;\n"
            "function helper() {}\n",
            [(1, "class", "App"), (2, "function", "run"), (3, "function", "helper")],
        ),
        "Go": (
            "func (s *Server) Start() error {\ntype Config struct {\n",
            [(1, "func", "Start"), (2, "struct", "Config")],
        ),
        "Rust": (
            "pub async fn serve() {}\nimpl Server {\n",
            [(1, "fn", "serve"), (2, "impl", "Server")],
        ),
        "Java": (
            "public final class Main {\n    public static void main(String[] a) {\n",
            [(1, "class", "Main"), (2, "method", "main")],
        ),
        "Kotlin": (
            "data class User(val id: Int)\n    suspend fun load() {}\n",
            [(1, "class", "User"), (2, "fun", "load")],
        ),
        "C": (  # keywords are not names
            "static int parse_args(int argc, char **argv)\n{\nelse if (x) {\nstruct node {\n",
            [(1, "function", "parse_args"), (4, "struct", "node")],
        ),
        "Ruby": (
            "module Bank\n  def deposit!(x)\n",
            [(1, "module", "Bank"), (2, "def", "deposit!")],
        ),
        "PHP": (
            "final class Account {\n    public function balance() {}\n",
            [(1, "class", "Account"), (2, "function", "balance")],
        ),
        "Shell": (
            "function build() {\nrun_tests () {\n",
            [(1, "function", "build"), (2, "function", "run_tests")],
        ),
        "Lua": (
            "local function tick()\nfunction M.start()\n",
            [(1, "function", "tick"), (2, "function", "M.start")],
        ),
        "Markdown": (
            "# Title\ntext\n## Part ##\n# \n#  \n",  # blank headings: as the pattern named them
            [(1, "heading", "Title"), (3, "heading", "Part"), (5, "heading", " ")],
        ),
        "JSON": ('{"def": 1}\n', []),
    }
    for language, (source, expected) in cases.items():
        assert index.find_symbols(source.splitlines(), language) == expected, language
    # A long run of spaces is matched in linear time: in a heading or before an aligned
    # Java member it took cubic time, which stalled the indexing of one file for hours,
    # and in the return type of an arrow function or after a C prototype quadratic time.
    pad = " " * 1500
    started = time.monotonic()
    headings = index.find_symbols([f"## x{pad}y", f"## x{pad}y ##", f"#x{pad}y"], "Markdown")
    assert headings == [(1, "heading", f"x{pad}y"), (2, "heading", f"x{pad}y")]
    members = [f"    public {pad}int x;", f"    public {pad}int size() {{"]
    assert index.find_symbols(members, "Java") == [(2, "method", "size")]
    wide = " " * 40_000
    arrows = [f"const name = ():{wide}x", f"const name = (): number{wide}=> 1;"]
    assert index.find_symbols(arrows, "TypeScript") == [(2, "function", "name")]
    prototypes = [f"int parse(void){wide};", f"int parse(void){wide}{{", f"int size() const{wide}"]
    found = index.find_symbols(prototypes, "C++")
    assert found == [(2, "function", "parse"), (3, "function", "size")]
    assert time.monotonic() - started < 5
    assert index.language_of("a/Dockerfile") == "Dockerfile"
    assert index.language_of("x.PY") == "Python"
    assert index.language_of("weird.zzz") == ""


def test_chunks_hold_the_whole_file_and_oversized_files_keep_metadata() -> None:
    """Chunks are bounded by lines and characters; over-long lines become pieces."""
    lines = ["short"] * 100 + ["y" * 13_000] + ["tail"]
    spans = index.chunk_spans(lines)
    assert spans == [
        (0, 80, 0),
        (80, 100, 0),
        (100, 101, 1),
        (100, 101, 2),
        (100, 101, 3),
        (101, 102, 0),
    ]
    dense = ["z" * 500] * 30  # 30 lines but 15,000 characters: split by characters
    assert index.chunk_spans(dense) == [(0, 11, 0), (11, 22, 0), (22, 30, 0)]
    assert index.chunk_spans([]) == []
    blocks = index.file_blocks("big.txt", "sha", "\n".join(lines).encode(), ("abc", "2026-01-01"))
    keys = [block.key for block in blocks]
    assert keys == [  # the file block comes last: it marks the file as fully indexed
        "chunk:big.txt:1",
        "chunk:big.txt:81",
        "chunk:big.txt:101:p1",
        "chunk:big.txt:101:p2",
        "chunk:big.txt:101:p3",
        "chunk:big.txt:102",
        "file:big.txt",
    ]
    assert "".join(b.text.split("\n", 1)[1] for b in blocks[2:5]) == "y" * 13_000
    assert "last commit: abc (2026-01-01)" in blocks[-1].text
    # A chunk's title names the first five definitions of its lines, a piece of a long
    # line none.
    source = [f"def f{i}(): pass" for i in range(100)] + ["def long(): " + "y" * 7000]
    source += [f"def g{i}(): pass" for i in range(3)]
    defs = index.file_blocks("defs.py", "sha", "\n".join(source).encode(), None)
    assert [block.title for block in defs if block.kind == "chunk"] == [
        "defs.py lines 1-80 · f0, f1, f2, f3, f4",
        "defs.py lines 81-100 · f80, f81, f82, f83, f84",
        "defs.py line 101 part 1",
        "defs.py line 101 part 2",
        "defs.py lines 102-104 · g0, g1, g2",
    ]
    oversized = index.file_blocks(
        "huge.csv",
        "sha",
        b"a,b\n" * (index.MAX_CONTENT_BYTES // 4 + 1),
        None,
    )
    assert len(oversized) == 1 and "not indexed (too large: " in oversized[0].text


def test_agent_indexes_writes_a_page_and_finishes(repo: Path, tmp_path: Path) -> None:
    """With the SEA's configuration the model gets the knowledge tools and real tool results."""
    page = "# Overview\n\nA ledger of bank accounts (src/pkg/bank.py:11)."
    script = [
        tool_call_body("index_repo", {"repo": str(repo)}, prompt_tokens=500),
        tool_call_body(
            "write_knowledge_page",
            {
                "repo": str(repo),
                "name": "overview",
                "content": page,
                "title": "Overview",
                "summary": "What the ledger is.",
            },
            prompt_tokens=600,
        ),
        # A word of the page alone: for ``ledger``, which the lookup page repeats in every
        # example, the two notes were 0.8% of a BM25 score apart, in either order.
        tool_call_body(
            "knowledge_search",
            {"repo": str(repo), "query": "accounts", "kinds": "note"},
            prompt_tokens=700,
        ),
        finish_body("<h3>Memory built</h3>", prompt_tokens=800),
    ]
    run = sea_commands.evaluate_sea([GitExtractKnowledgeSea()], str(repo))
    assert run.prompt == str(repo)
    parsed, agentic = run_sea(run, script, tmp_path, max_steps=6)
    assert parsed["success"] is True and parsed["summary"] == "<h3>Memory built</h3>"
    assert len(agentic) == 4
    names = tool_names(agentic[0])
    expected = {"index_repo", "write_knowledge_page", "knowledge_search", "Bash", "Read", "finish"}
    assert expected <= names
    assert "memory_search" not in names and "go_to_url" not in names
    system = system_message(agentic[0])
    assert system.startswith(sea.SYSTEM_PROMPT[:200])
    results = tool_results(agentic[3])
    assert "mode: full" in results[0] and f"repository: {repo}" in results[0]
    assert results[1].startswith("Wrote ledger/overview.md")
    assert results[2].startswith("1. note:overview")
    assert MemoryDir(_memory_dir(repo)).read("overview").body.strip() == page


def test_report_lists_are_capped() -> None:
    """Long change lists are cut with a count of the rest."""
    report = index.IndexReport(
        repo="r",
        slug="s",
        memory_dir="m",
        store_path="p",
        mode="full",
        head="h" * 40,
        previous_head="",
        seconds=1.0,
        counts={"file": 3},
        files_total=3,
        files_indexed=3,
        files_removed=0,
        changed_paths=[f"f{i}" for i in range(5)],
        commits_indexed=0,
        commits_removed=0,
        new_commits=[],
        languages={"Python": 3},
        top_dirs=[(".", 3)],
        authors=["A (1 commits)"],
        tags=[],
    )
    text = index.format_report(report, list_limit=2)
    assert "changed files:\n  f0\n  f1\n  … 3 more" in text and "new commits" not in text
    assert "tags: (none)" in text


def test_store_delete_requires_a_filter(tmp_path: Path) -> None:
    """An unfiltered delete is refused; filtered deletes report their row counts."""
    store = KnowledgeStore(tmp_path / "k.sqlite3")
    stamp = index.now_iso()
    blocks = [Block("note", "note:a", "a", "alpha"), Block("note", "note:b", "b", "beta")]
    assert store.upsert(blocks, stamp) == 2
    with pytest.raises(ValueError):
        store.delete()
    assert store.delete(key="note:a") == 1 and store.delete(kind="note") == 1
    assert store.counts() == {} and store.keys("note") == []
    assert list(store.iter_blocks("note")) == []
    store.set_meta(head="x")
    assert store.get_meta("head") == "x" and store.get_meta("nope", "d") == "d"
    assert store.file_shas() == {} and store.delete_shas(["x"]) == 0


def _notes(store: KnowledgeStore, n: int, committed: list[int]) -> Iterator[Block]:
    """Yield *n* note blocks; on either side of each batch boundary, first record in
    *committed* how many notes *store* holds, read on a connection of its own."""
    for i in range(n):
        if i % WRITE_BATCH in (0, WRITE_BATCH - 1):
            committed.append(store.counts().get("note", 0))
        yield Block("note", f"note:n{i}", f"n{i}", f"word{i} common")


def test_store_batches_large_writes_and_dedupes_query_tokens(tmp_path: Path) -> None:
    """Writes commit every :data:`WRITE_BATCH` rows while the input streams in, then the
    remainder; repeated words collapse."""
    store = KnowledgeStore(tmp_path / "big.sqlite3")
    n = 2 * WRITE_BATCH + 1
    committed: list[int] = []
    assert store.upsert(_notes(store, n, committed), index.now_iso()) == n
    # A batch is committed right after its last row is read, and not before.
    assert committed == [0, 0, WRITE_BATCH, WRITE_BATCH, 2 * WRITE_BATCH]
    assert store.counts() == {"note": n} and len(list(store.iter_blocks("note"))) == n
    assert query_tokens("common common Common") == ["common"]
    assert len(store.search("common", k=100)) == 100


@posix_only("a colon in a file name")
def test_sha256_repo_odd_config_and_hostile_names(tmp_path: Path) -> None:
    """SHA-256 object names, diff.noprefix/log.showRoot config, mode-only renames of quoted
    names, a file literally named ``f:2``, non-UTF-8 names, control bytes in a tag message
    at a ref tip, a NEL byte inside a line, and clock skew between parent and child."""
    _forget("s256")
    repo = _init(tmp_path, "s256", "--object-format=sha256")
    git(repo, "config", "diff.noprefix", "true")  # would drop a/ b/ from patch headers
    git(repo, "config", "log.showRoot", "false")  # would hide the root commit's diff
    (repo / "f:2").write_text("COLONFACT\n")
    (repo / "f").write_text("".join(f"f line {i}\n" for i in range(900)))  # a 2-part patch
    (repo / "café.sh").write_text("echo QUOTEDFACT\n")
    (repo / "nel.txt").write_text("one\u0085still one\ntwo\n")
    (repo / "skew.txt").write_text("v1\n")
    (repo / "cr\r.txt").write_text("CRFACT\n")  # read as text, git's listing of the two
    (repo / "cr\n.txt").write_text("LFFACT\n")  # names was one name twice
    # APFS (macOS) refuses file names that are not valid UTF-8 with EILSEQ; the
    # non-UTF-8 name is exercised only where the filesystem can hold one.
    try:
        os.link(repo / "f:2", repo / b"raw\xff.txt".decode("utf-8", "surrogateescape"))
        has_raw_name = True
    except OSError as exc:
        if exc.errno != errno.EILSEQ:
            raise
        has_raw_name = False
    git(repo, "add", "-A")
    future = "2030-01-01T00:00:00+00:00"  # both dates: the committer date drives traversal
    skewed = {"GIT_AUTHOR_DATE": future, "GIT_COMMITTER_DATE": future}
    git(repo, "commit", "-q", "-m", "root in the future", env=skewed)
    root = git(repo, "rev-parse", "HEAD")
    assert len(root) == 64
    tag_message = tmp_path / "tag.txt"
    tag_message.write_bytes(b"tag subject \x1e\x1f\x1d\n\nTAGCTRLFACT body\n")
    git(repo, "tag", "-a", "v1", "-F", str(tag_message))
    (repo / "café.sh").chmod(0o755)  # mode-only change: no ---/+++ lines in the patch
    (repo / "skew.txt").write_text("v2 SKEWFACT\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "child in the past")
    child = git(repo, "rev-parse", "HEAD")

    sea.index_repo(str(repo))
    store = _store(repo)
    assert store.counts()["commit"] == 2
    # The root commit's diff is indexed although log.showRoot is off; the
    # a/ and b/ prefixes are forced although diff.noprefix is on.
    root_change = store.get(f"change:{root}:f:2")
    assert root_change is not None and "+COLONFACT" in root_change.text
    assert store.get(f"change:{root}:nel.txt") is not None
    # A file named f:2 cannot collide with part 2 of file f's patch: both exist.
    part_two = store.get(f"change:{root}#2:f")
    assert part_two is not None and "+f line 899" in part_two.text
    assert root_change.title.endswith("f:2 (+1 -0)") and "f line" not in root_change.text
    mode_only = store.get(f"change:{child}:café.sh")
    assert mode_only is not None and "old mode 100644" in mode_only.text
    # A NEL byte is not a line break.
    nel = store.get("file:nel.txt")
    assert nel is not None and "lines: 2" in nel.text
    # A carriage return in a file name is no newline: both files are indexed.
    assert _keys(store.search("CRFACT", kinds=["chunk"])) == ["chunk:cr\r.txt:1"]
    assert _keys(store.search("LFFACT", kinds=["chunk"])) == ["chunk:cr\n.txt:1"]
    raw = store.get("file:raw\\xff.txt")
    if has_raw_name:
        assert raw is not None and "content: not indexed" not in raw.text
    else:
        assert raw is None
    tag = store.get("tag:v1")
    assert tag is not None and tag.sha == root and "TAGCTRLFACT" in tag.text
    assert store.get("branch:main") is not None
    # The child commit is the file's last touch even though its date is older.
    skew = store.get("file:skew.txt")
    assert skew is not None and f"last commit: {child[:12]}" in skew.text
    assert _keys(store.search("SKEWFACT", kinds=["change"])) == [f"change:{child}:skew.txt"]


def test_store_is_replaced_when_another_repository_takes_the_slug(tmp_path: Path) -> None:
    """Two unrelated checkouts named alike share a slug; the newcomer replaces the blocks
    but keeps the agent's notes, and the cron job is deduplicated by its exact prompt."""
    _forget("twin")
    first = _make_repo(tmp_path / "a", "twin")
    sea.index_repo(str(first))
    sea.write_knowledge_page(str(first), "overview", "# Overview\n\nKeep me.", "Overview", "x")
    store = _store(first)
    assert store.counts()["commit"] == 3 and store.get("note:overview") is not None
    second = _init(tmp_path / "b", "twin")
    (second / "other.txt").write_text("OTHERFACT\n")
    git(second, "add", "-A")
    git(second, "commit", "-q", "-m", "unrelated history")
    report = _index(second, store)
    assert report.mode == "full" and report.commits_indexed == 1 and report.commits_removed == 0
    counts = store.counts()
    assert counts["commit"] == 1 and counts["file"] == 1
    assert counts["note"] == 2  # overview and the knowledge-lookup page survive
    assert store.get("note:overview") is not None
    assert store.get("file:README.md") is None and store.get("file:other.txt") is not None
    # Re-running on the same repository is incremental again.
    assert _index(second, store).mode == "incremental"
    # Both daily jobs carry the slug's name; the repository in the prompt tells them
    # apart, so scheduling one checkout never removes the other's job as outdated.
    name = sea.JOB_NAME_PREFIX + "twin"
    try:
        assert sea.schedule_daily_update(str(first)).startswith("created:")
        assert sea.schedule_daily_update(str(second)).startswith("created:")
        assert sea.schedule_daily_update(str(first)).startswith("Already scheduled: job ")
        prompts = [job["prompt"] for job in load_jobs() if job["name"] == name]
        assert len(prompts) == 2
        targets = (sea.canonical_spec(str(first)), sea.canonical_spec(str(second)))
        markers = (f"= {f'update {target}'!r}\n" for target in targets)
        assert all(any(marker in prompt for prompt in prompts) for marker in markers)
    finally:
        _remove_cron_jobs_named(name)


def test_blocks_are_written_children_first() -> None:
    """The file and commit blocks come last so an interrupted run cannot leave a file or
    commit that looks indexed while its chunks or changes are missing."""
    blocks = index.file_blocks("a.py", "blob", BANK_PY.encode(), ("s" * 40, "2026-01-01"))
    assert [b.kind for b in blocks[:-1]] and blocks[-1].kind == "file"
    assert all(b.kind != "file" for b in blocks[:-1])
    commit = index.Commit(
        "c" * 40,
        "",
        "A",
        "a@x",
        "2026-01-01T00:00:00+00:00",
        "2026-01-01T00:00:00+00:00",
        0,
        "",
        "subject",
    )
    commit.numstat.append(("1", "0", "a.py"))
    commit.patches["a.py"] = "diff --git a/a.py b/a.py\n+++ b/a.py\n+x\n"
    blocks = index.commit_blocks(commit)
    assert [b.kind for b in blocks] == ["change", "commit"]


def test_first_build_attributes_files_to_head_history_only(tmp_path: Path) -> None:
    """A newer commit on an unmerged branch must not become the last commit of a file
    whose checked-out content comes from HEAD; names that look like pathspecs stay literal."""
    _forget("diverge")
    repo = _init(tmp_path, "diverge")
    (repo / "rules.txt").write_text("MAINFACT\n")
    (repo / "x.txt").write_text("x\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "main rules")
    main_commit = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-qb", "side")
    (repo / "rules.txt").write_text("SIDEFACT\n")
    git(repo, "commit", "-qam", "side rules")
    git(repo, "checkout", "-q", "main")
    store = _store(repo)
    assert _index(repo, store).commits_indexed == 2
    rules = store.get("file:rules.txt")
    assert rules is not None and "MAINFACT" in rules.text
    assert f"last commit: {main_commit[:12]}" in rules.text
    # Staged names with glob or magic characters are looked up literally
    # (NTFS refuses the colon of pathspec magic, so only the glob there).
    odd_names = ["[x].txt"] if IS_WINDOWS else [":(bogus)name.txt", "[x].txt"]
    for name in odd_names:
        (repo / name).write_text("odd\n")
    git(repo, "--literal-pathspecs", "add", *odd_names)
    report = _index(repo, store)
    assert report.changed_paths == odd_names
    for path in report.changed_paths:
        block = store.get(f"file:{path}")
        assert block is not None and "last commit" not in block.text, path


def test_interrupted_run_is_repaired_and_shallowing_keeps_the_store(tmp_path: Path) -> None:
    """A file or commit whose marker block is missing (the previous run died before writing
    it) is indexed again; a shallow clone of an indexed history is the same repository."""
    _forget("again")
    origin = _make_repo(tmp_path, "again")
    store = _store(origin)
    _index(origin, store)
    head = git(origin, "rev-parse", "HEAD")
    symbols = store.counts()["symbol"]
    # Simulate the interruption: the children are there, the markers are not.
    assert store.delete(key="file:src/pkg/bank.py") == 1
    assert store.delete(key=f"commit:{head}") == 1
    assert store.get("symbol:src/pkg/bank.py:11:Ledger") is not None
    report = _index(origin, store)
    # bank.py for its missing marker; notes.txt because the re-indexed commit touched it.
    assert report.mode == "incremental"
    assert report.changed_paths == ["docs/notes.txt", "src/pkg/bank.py"]
    assert report.commits_indexed == 1 and report.new_commits[0].endswith(" notes on interest")
    assert store.get("file:src/pkg/bank.py") is not None and store.get(f"commit:{head}") is not None
    assert store.counts()["symbol"] == symbols  # re-indexed symbols replaced, not doubled

    shallow = tmp_path / "elsewhere" / "again"
    git(tmp_path, "clone", "-q", "--depth", "1", origin.as_uri(), str(shallow))
    report = _index(shallow, store)  # same slug, same store
    assert report.mode == "incremental" and report.files_removed == 0
    # HEAD is the root of the shallow history: indexed again, it has no parents and
    # every file as its change, as in a store built from the shallow clone alone.
    assert report.commits_removed == 3 and report.commits_indexed == 1
    assert report.files_indexed == 7  # every file is the root commit's now
    assert store.counts()["file"] == 7 and store.counts()["commit"] == 1
    fresh = KnowledgeStore(tmp_path / "fresh.sqlite3")
    _index(shallow, fresh)
    boundary = store.get(f"commit:{head}")
    assert boundary is not None and "parents: (root commit)" in boundary.text
    assert boundary == fresh.get(f"commit:{head}") and len(store.keys("change")) == 7
    assert list(store.iter_blocks("change")) == list(fresh.iter_blocks("change"))
    git(shallow, "fetch", "-q", "--unshallow")
    assert _index(shallow, store).commits_indexed == 3  # with its parents again
    deepened = store.get(f"commit:{head}")
    parent = git(shallow, "rev-parse", "HEAD~1")
    assert deepened is not None and f"parents: {parent}" in deepened.text


def test_giant_files_and_diffs_are_flagged_not_dropped(tmp_path: Path) -> None:
    """Content above the 64 MB limits is left out, and the blocks say so explicitly."""
    _forget("giant")
    repo = _init(tmp_path, "giant")
    line = b"0123456789abcdef" * 4 + b"\n"  # 65 bytes
    (repo / "dump.txt").write_bytes(line * (index.MAX_RECORD_BYTES // len(line) + 1000))
    (repo / "after.txt").write_text("AFTERFACT\n")  # sorts after dump.txt in the diff
    (repo / "before.txt").write_text("BEFOREFACT\n")
    (repo / "zz_nul.txt").write_bytes(b"a" * 9000 + b"\n\x00\nZFACT\n")  # NUL past the cap
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "dump")
    sha = git(repo, "rev-parse", "HEAD")
    store = _store(repo)
    _index(repo, store)
    dump = store.get("file:dump.txt")
    assert dump is not None and "content: not indexed (too large:" in dump.text
    assert f"limit {index.MAX_CONTENT_BYTES}" in dump.text
    commit = store.get(f"commit:{sha}")
    assert commit is not None and f"patch: truncated at {index.MAX_RECORD_BYTES}" in commit.text
    assert "dump.txt" in commit.text and "before.txt" in commit.text  # numstat is complete
    before = store.get(f"change:{sha}:before.txt")
    assert before is not None and "+BEFOREFACT" in before.text
    for path in ("dump.txt", "zz_nul.txt"):
        dropped = store.get(f"change:{sha}:{path}")
        assert dropped is not None and "ZFACT" not in dropped.text  # recorded, patch cut
    assert store.get(f"change:{sha}#2:dump.txt") is not None  # the kept 64 MB are searchable


# ----- runs that stall, fail midway or overlap ---------------------------------
#
# Branches no test runs, because no real repository produces them on demand: giving
# up the wait for the lock of a checkout that another process clones or fetches into
# (``GIT_TIMEOUT``, an hour; the waits for the notes lock, the pages lock and the index
# lock are cut short in ``test_runs_sharing_a_store_take_turns``, the one for the lock
# that opening a store takes in
# ``test_tools_answer_a_file_system_error_of_the_store_with_an_error``),
# a git process that cannot be created (a missing executable fails in the child),
# a git that has written everything and is still running a moment later, a finished
# clone that cannot be moved to its place, a page deleted between the listing and the
# reading of one mirror run, the first daily job of a source that the cron store refuses
# to create (a guest's limit, or what was stored between the two holds of its lock), and
# a page call refused for the reserve of its run (``PageModel.ask``): the pages are
# given what the run can spend above that reserve as their budget and ask nothing once
# it is spent, so only a call that another page worker's charge overtakes is refused.


def _closed_by_peer(conn: socket.socket) -> bool:
    """Whether the other end of *conn* hangs up within 30 seconds: its process is gone."""
    with conn:
        conn.settimeout(30)
        try:
            while conn.recv(4096):
                pass
        except TimeoutError:
            return False
        except ConnectionError:
            pass
    return True


def _drain(stream: Iterator[Any], ended_by: list[BaseException]) -> None:
    """Consume *stream* on a thread, keeping the exception that ended it."""
    try:
        list(stream)
    except BaseException as exc:  # noqa: BLE001 - the injected Stop is a KeyboardInterrupt
        ended_by.append(exc)


def test_a_stalled_git_stream_ends_at_its_deadline_or_a_stop(tmp_path: Path) -> None:
    """A git that stops answering is killed with its children at the deadline or a Stop.

    The repository is a partial clone whose remote accepts the connection and never
    replies: ``git cat-file`` and ``git log -p`` wait for the fetch of a missing blob,
    and the blocking read of their output never returned.
    """
    origin = _make_repo(tmp_path, "stalled-origin")
    git(origin, "config", "uploadpack.allowFilter", "true")
    clone = tmp_path / "stalled"
    git(tmp_path, "clone", "-q", "--filter=blob:none", "--no-checkout", origin.as_uri(), str(clone))
    head = git(origin, "rev-parse", "HEAD")
    blob = git(origin, "rev-parse", "HEAD:README.md")
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        silent.settimeout(30)
        git(clone, "remote", "set-url", "origin", f"git://127.0.0.1:{silent.getsockname()[1]}/x")
        stalled = [
            index.read_blobs(clone, [blob], timeout=1),
            index.iter_commits(clone, [head], timeout=1),
        ]
        for stream in stalled:
            with pytest.raises(index.KnowledgeError, match="was not done within 1 seconds"):
                list(stream)
            assert _closed_by_peer(silent.accept()[0])  # the fetch git had started is dead too
        # A Stop, an exception injected into the task thread, gets through between two polls.
        ended_by: list[BaseException] = []
        reader = threading.Thread(target=_drain, args=(index.read_blobs(clone, [blob]), ended_by))
        reader.start()
        fetch = silent.accept()[0]  # git waits for the remote now
        # Injected as the task's Stop is (``task_runner``): a reader that is still in the call
        # that started git raises it once it holds the child.  Set on the thread directly, it
        # was raised before the child's pid was kept anywhere, and git lived on with its fetch.
        inject_async_exception(reader.ident or 0, KeyboardInterrupt)
        reader.join(30)
        assert not reader.is_alive() and isinstance(ended_by[0], KeyboardInterrupt)
        assert _closed_by_peer(fetch)
        if not IS_WINDOWS:  # no ``pgrep`` there, and no kill of git alone
            # A git that had died was reaped by the question whether it still ran, and its
            # group was not killed after that: the fetch kept the pipe and lived on.
            stream = index.read_blobs(clone, [blob], timeout=3)
            reader = threading.Thread(target=_drain, args=(stream, ended_by))
            reader.start()
            fetch = silent.accept()[0]
            children = ["pgrep", "-P", str(os.getpid()), "-f", "cat-file --batch"]
            leader = subprocess.run(children, capture_output=True, text=True, check=True)
            os.kill(int(leader.stdout), signal.SIGKILL)
            reader.join(30)
            assert not reader.is_alive() and isinstance(ended_by[1], index.KnowledgeError)
            assert _closed_by_peer(fetch)


def _ended_by(call: Callable[[], Any], ended_by: list[BaseException]) -> None:
    """Make *call* on a thread, keeping the exception that ended it."""
    try:
        call()
    except BaseException as exc:  # noqa: BLE001 - the injected Stop is a KeyboardInterrupt
        ended_by.append(exc)


def _stop(worker: threading.Thread) -> None:
    """Inject a Stop into the task thread *worker* and give it 30 seconds to end."""
    inject_async_exception(worker.ident or 0, KeyboardInterrupt)
    worker.join(30)


def _helper_gone(pid_file: Path) -> bool:
    """Whether the process whose id *pid_file* holds has ended."""
    return not pid_alive(int(pid_file.read_text()))


def test_a_stop_ends_a_silent_git_command_and_what_it_started(tmp_path: Path) -> None:
    """A Stop gets through to a git command that writes nothing, and kills what it started.

    ``run_git`` waited for the command in one blocking read: a Stop reached the clone of
    a remote that never answers when git gave up, up to an hour later and with the lock
    of the checkout held, and a helper that kept git's output open was waited for too.
    """
    ended_by: list[BaseException] = []
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        silent.settimeout(30)
        clone = partial(index.sync_checkout, f"git://127.0.0.1:{silent.getsockname()[1]}/quiet")
        cloner = threading.Thread(target=_ended_by, args=(clone, ended_by))
        cloner.start()
        remote = silent.accept()[0]  # git waits for the remote now
        _stop(cloner)
        assert _closed_by_peer(remote) and isinstance(ended_by[0], KeyboardInterrupt)
    if not IS_WINDOWS:  # a shell alias with a background job
        repo = _init(tmp_path, "held")
        pid_file = tmp_path / "helper.pid"
        # git exits at once; the helper it leaves behind holds git's output for a minute.
        alias = f"alias.held=!sleep 60 & echo $! > {shlex.quote(str(pid_file))}.new"
        alias += f"; mv {shlex.quote(str(pid_file))}.new {shlex.quote(str(pid_file))}"
        held = partial(index.run_git, repo, "-c", alias, "held")
        holder = threading.Thread(target=_ended_by, args=(held, ended_by))
        holder.start()
        assert wait_for(pid_file.is_file)
        _stop(holder)
        assert isinstance(ended_by[1], KeyboardInterrupt)
        assert wait_for(partial(_helper_gone, pid_file))


def test_a_git_stream_cut_short_is_an_error_not_a_complete_object(tmp_path: Path) -> None:
    """A blob git stops writing halfway was stored as the whole file, and the last commit
    of a log that failed as a complete commit: no later run looked at either again."""
    _forget("cut")
    repo = _init(tmp_path, "cut")
    (repo / "keep.txt").write_text("k\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")
    store = _store(repo)
    _index(repo, store)
    lines = "".join(f"line {i} {i * 7919 % 1000}\n" for i in range(20000))
    (repo / "staged.txt").write_text(lines + "TAILFACT\n")
    git(repo, "add", "staged.txt")
    blob = git(repo, "rev-parse", ":staged.txt")
    damaged = repo / ".git" / "objects" / blob[:2] / blob[2:]
    whole = damaged.read_bytes()
    damaged.chmod(0o644)
    damaged.write_bytes(whole[: len(whole) // 2])  # git writes the blob's head, then fails
    with pytest.raises(index.KnowledgeError, match="git cat-file ended inside blob"):
        _index(repo, store)
    assert store.get("file:staged.txt") is None
    # A staged blob git has not is answered "missing", with status 0: the file was left
    # out of a run that then reported it as indexed.
    damaged.unlink()
    with pytest.raises(index.KnowledgeError, match=f"has no blob {blob}"):
        _index(repo, store)
    assert store.get("file:staged.txt") is None
    damaged.write_bytes(whole)
    assert _index(repo, store).changed_paths == ["staged.txt"]
    assert _keys(store.search("TAILFACT", kinds=["chunk"])) != []

    git(repo, "commit", "-q", "-m", "adds staged")
    added = git(repo, "rev-parse", "HEAD")
    (repo / "keep.txt").write_text("k2\n")
    git(repo, "commit", "-q", "-am", "touches keep")
    later = git(repo, "rev-parse", "HEAD")
    damaged.write_bytes(whole[: len(whole) // 2])  # git writes the commit's header, then fails
    seen = []
    with pytest.raises(index.KnowledgeError, match="git log failed"):
        for commit in index.iter_commits(repo, [later, added]):
            seen.append(commit.sha)
    assert seen == [later]
    damaged.write_bytes(whole)
    assert [commit.sha for commit in index.iter_commits(repo, [later, added])] == [later, added]


def test_what_an_interrupted_run_left_goes_with_its_file_or_commit(tmp_path: Path) -> None:
    """Chunks, symbols and changes are written before the block that marks their file or
    commit complete: left by a run that died in between, they stayed for good once the
    file was deleted or the commit dropped, as no later run knew of them."""
    _forget("orphans")
    repo = _make_repo(tmp_path, "orphans")
    store = _store(repo)
    _index(repo, store)
    head = git(repo, "rev-parse", "HEAD")
    # What such a run leaves: the children are there, the markers are not.
    assert store.delete(key="file:src/pkg/bank.py") == 1
    assert store.delete(key=f"commit:{head}") == 1
    git(repo, "reset", "-q", "--hard", "HEAD~1")  # the commit is dropped
    git(repo, "rm", "-q", "src/pkg/bank.py")  # and the file deleted
    git(repo, "commit", "-q", "-m", "drop the bank")
    _index(repo, store)
    children = store.keys("chunk") + store.keys("symbol") + store.keys("change")
    assert not [key for key in children if ":src/pkg/bank.py:" in key or f":{head}:" in key]
    assert store.search("withdraw", kinds=["symbol", "chunk"]) == []
    assert store.get("chunk:README.md:1") is not None  # the children of kept files stay


def _collect(call: Callable[[], Any], results: list[Any]) -> None:
    results.append(call())


def _result_once_unlocked(lock: Path, call: Callable[[], Any], watched: Callable[[], Any]) -> Any:
    """The result of *call*, started on a thread while this one holds the lock file *lock*
    as another process doing the same work would: it must come to wait for that lock,
    having changed nothing of what *watched* reports."""
    results: list[Any] = []
    worker = threading.Thread(target=_collect, args=(call, results))
    before = watched()
    with exclusive_file_lock(lock):
        worker.start()
        _wait_until_asking_for(worker, lock)
        assert watched() == before
    worker.join(120)
    assert not worker.is_alive()
    return results[0]


def test_runs_sharing_a_store_take_turns(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One index run, one change of the note mirror and one schedule change at a time, across
    processes: interleaved, two index runs left blocks of both checkouts in the store, a
    mirror put back the note of a page deleted meanwhile, and two schedule calls with
    different budgets created two daily jobs.  A run that waited its time for a lock gives
    up with an error that says so."""
    store = _store(repo)
    report = _result_once_unlocked(
        index.index_lock_path(store), partial(_index, repo, store), store.counts
    )
    assert report.head == git(repo, "rev-parse", "HEAD") == store.get_meta("head")
    # Two runs at once, of two checkouts: the store holds the files of the last one alone.
    linked = repo.parent / "linked"
    git(repo, "worktree", "add", "-q", "--detach", str(linked), "HEAD~1")
    outcomes: list[list[Any]] = [[], []]
    runs = [
        threading.Thread(  # daemon: a run that hangs fails the test, and the process can end
            target=_collect, args=(partial(_index, checkout, store), outcome),
            daemon=True,
        )
        for checkout, outcome in zip((repo, linked), outcomes)
    ]
    for run in runs:
        run.start()
    deadline = time.monotonic() + 120
    for run in runs:
        run.join(max(0.0, deadline - time.monotonic()))
    assert not [run for run in runs if run.is_alive()]
    reports = [outcome[0] for outcome in outcomes]
    assert reports[0].head != reports[1].head and store.get_meta("head") in (
        reports[0].head, reports[1].head
    )
    last = repo if store.get_meta("head") == reports[0].head else linked
    assert store.file_shas() == index.ls_files(last)
    chunked = {key.split(":")[1] for key in store.keys("chunk")}
    assert ("docs/notes.txt" in chunked) == (last == repo)
    lock, notes = sea.notes_lock_path(store.path), partial(store.keys, "note")
    write = partial(sea.write_knowledge_page, str(repo), "guide", "# Guide\n\nGUIDEFACT")
    assert _result_once_unlocked(lock, write, notes).startswith("Wrote")
    mirror = partial(sea.sync_note_blocks, _memory_dir(repo), store)
    assert _result_once_unlocked(lock, mirror, notes) == 1 and notes() == ["note:guide"]
    delete = partial(sea.delete_knowledge_page, str(repo), "guide")
    assert _result_once_unlocked(lock, delete, notes).startswith("Deleted") and notes() == []
    # The generated pages are written by one call at a time, never while a run indexes
    # (which takes the same lock first); a lookup does not wait for them.
    lock = sea.pages_lock_path(store.path)
    generate = partial(sea.generate_pages, str(repo), model="none")
    assert _result_once_unlocked(lock, generate, store.pages).startswith("pages written: ")
    stale = partial(sea.stale_pages, str(repo))
    assert _result_once_unlocked(lock, stale, store.pages).startswith("generated pages to write: 0")
    with exclusive_file_lock(lock):
        assert sea.knowledge_read_file(str(repo), "README.md").startswith("file: README.md\n")
    with monkeypatch.context() as patched:  # the waits, a minute and an hour, cut short
        patched.setattr(sea, "LOCK_TIMEOUT", 0.2)
        with exclusive_file_lock(lock):
            refused = sea.generate_pages(str(repo), model="none")
        assert refused.startswith("Error: ") and "or generating its pages" in refused
        with exclusive_file_lock(sea.notes_lock_path(store.path)):
            assert write().startswith("Error: ") and "note:guide" not in notes()
        assert not (_memory_dir(repo) / "guide.md").exists()  # refused before the page
        with (
            exclusive_file_lock(index.index_lock_path(store)),
            pytest.raises(index.KnowledgeError, match="another run is still indexing into"),
            index.index_lock(store, timeout=0.2),
        ):
            pass
    name = sea.JOB_NAME_PREFIX + "ledger"
    try:
        schedule = partial(sea.schedule_daily_update, str(repo))
        lock = kiss_home() / "knowledge" / "schedule.lock"
        created = _result_once_unlocked(lock, schedule, load_jobs)
        assert yaml.safe_load(created)["created"]["name"] == name
    finally:
        _remove_cron_jobs_named(name)


@posix_only("a page is made unreadable with chmod")
def test_a_mirror_that_cannot_read_a_page_keeps_the_previous_notes(repo: Path) -> None:
    """The notes are replaced in one transaction once every page was read: a mirror run
    used to delete them first, so one that failed left the store without any.  The tools
    answer the error: the index run on top of the mirror and the readers of the pages
    raised it."""
    spec = str(repo)
    assert sea.write_knowledge_page(spec, "guide", "# Guide\n\nGUIDEFACT").startswith("Wrote")
    store = _store(repo)
    page = _memory_dir(repo) / "guide.md"
    page.chmod(0)
    try:
        if os.access(page, os.R_OK):
            pytest.skip("this user (root) reads the page whatever its mode")
        with pytest.raises(PermissionError):
            sea.sync_note_blocks(_memory_dir(repo), store)
        denied = (
            f"Error: the knowledge store of {spec!r} or a page of its memory could not be "
            f"read or written: [Errno 13] Permission denied: '{page}'"
        )
        for tool in (
            partial(sea.index_repo, spec),
            partial(sea.list_knowledge_pages, spec),
            partial(sea.read_knowledge_page, spec, "guide"),
            partial(sea.search_knowledge_pages, spec, "guide"),
        ):
            assert tool() == denied, tool
    finally:
        page.chmod(0o644)
    assert store.keys("note") == ["note:guide"]


def test_first_opens_of_one_store_at_once_all_succeed(tmp_path: Path) -> None:
    """Openers creating one store raced for its switch to WAL, which the busy timeout does
    not cover: all but one could fail at once with "database is locked"."""
    for attempt in range(10):
        path = tmp_path / f"store{attempt}" / "knowledge.sqlite3"
        with ThreadPoolExecutor(max_workers=8) as pool:
            stores = list(pool.map(KnowledgeStore, [path] * 8))
        assert stores[0].upsert([Block("note", "note:x", "x", "x")], "t") == 1
        assert stores[7].keys("note") == ["note:x"]


def test_two_remotes_of_one_name_resolved_at_once_get_their_own_checkouts(tmp_path: Path) -> None:
    """Both saw no checkout yet and took the plain directory: the second fetched into the
    first one's clone and returned the wrong repository.  A clone is staged beside its
    place, so what a killed one left is cleared, not taken for a checkout."""
    _forget("twin")
    urls = []
    for side in ("left", "right"):
        origin = _init(tmp_path / side, "twin")
        (origin / "side.txt").write_text(f"{side}\n")
        git(origin, "add", "-A")
        git(origin, "commit", "-q", "-m", side)
        urls.append(origin.as_uri())
    leftover = kiss_home() / "knowledge" / "checkouts" / "twin~cloning"
    (leftover / "junk").mkdir(parents=True)
    # read-only, as git writes the objects of a clone: Windows deletes no such file as it is
    (leftover / "junk" / "pack").touch(0o444)
    with ThreadPoolExecutor(max_workers=4) as pool:
        checkouts = list(pool.map(index.sync_checkout, urls * 2))
    assert checkouts[:2] == checkouts[2:] and checkouts[0] != checkouts[1]
    for url, checkout, side in zip(urls, checkouts, ("left", "right")):
        assert git(checkout, "remote", "get-url", "origin") == url
        assert (checkout / "side.txt").read_text() == f"{side}\n"
    assert not leftover.exists()


def _origin(root: Path, name: str, side: str) -> str:
    """The URL of a new repository *name* under *root* whose ``side.txt`` says *side*."""
    origin = _init(root, name)
    (origin / "side.txt").write_text(f"{side}\n")
    git(origin, "add", "-A")
    git(origin, "commit", "-q", "-m", side)
    return origin.as_uri()


def test_a_checkout_is_not_deleted_or_reset_for_another_url(tmp_path: Path) -> None:
    """The clone of ``twin`` was staged at ``twin.cloning``, where the checkout of a
    repository of that name was deleted for it; and the directory named after the hash
    of a URL was fetched into and reset although another repository had been cloned there."""
    _forget("twin")
    _forget("twin.cloning")
    staged = index.sync_checkout(_origin(tmp_path / "staged", "twin.cloning", "staged"))
    (staged / "kept").write_text("untracked\n")
    first = index.sync_checkout(_origin(tmp_path / "first", "twin", "first"))
    assert (first.name, staged.name) == ("twin", "twin.cloning")
    assert (staged / "kept").exists() and (staged / "side.txt").read_text() == "staged\n"
    second = _origin(tmp_path / "second", "twin", "second")
    hashed = index.sync_checkout(second)  # ``twin`` is the first one's: ``twin-<hash>``
    assert (hashed / "side.txt").read_text() == "second\n"
    # The checkout of a URL is looked for under both names before one is cloned into: with
    # the plain name vacated, the second URL was cloned there too, beside its own checkout.
    first.rename(first.with_name("moved"))
    assert index.sync_checkout(second) == hashed and not first.exists()
    if not IS_WINDOWS:  # a file is closed with chmod
        # Nor when git cannot read what the checkout was cloned from: that read as "from
        # nothing", and the checkout as another repository's.
        unread = "(?s)git config .* failed in .*Permission denied"
        with _mode(hashed / ".git" / "config", 0):
            for look in (index.sync_checkout, index.checkout_of):
                with pytest.raises(index.KnowledgeError, match=unread):
                    look(second)
        assert index.checkout_of(second) == hashed and not first.exists()
    first.with_name("moved").rename(first)
    rmtree_force(hashed)  # the objects of a clone are read-only
    third = _origin(tmp_path / "third", hashed.name, "third")  # a repository of that very name
    assert index.sync_checkout(third) == hashed
    with pytest.raises(index.KnowledgeError, match="are checkouts of other repositories"):
        index.sync_checkout(second)
    assert git(hashed, "remote", "get-url", "origin") == third
    assert (hashed / "side.txt").read_text() == "third\n"


def test_a_url_git_rewrites_keeps_its_one_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``git remote get-url`` answers with ``url.<base>.insteadOf`` applied, not with the
    URL the checkout was cloned from: the checkout was taken for another repository's, so
    the second call cloned a second one and the third refused both."""
    _forget("alias")
    real = _origin(tmp_path / "real", "alias", "aliased")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{real.removesuffix('alias')}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "demo://")
    checkouts = [index.sync_checkout("demo://alias") for _ in range(3)]
    assert [checkout.name for checkout in checkouts] == ["alias"] * 3
    assert (checkouts[0] / "side.txt").read_text() == "aliased\n"


def test_a_run_writes_its_lookup_page_before_the_next_run_indexes(repo: Path) -> None:
    """A run holds the store until its lookup page and the note of it are written: having
    let go after the indexing, it wrote them after those of a later run, and they named
    the older HEAD and checkout from then on."""
    linked = repo.parent / "linked"
    git(repo, "worktree", "add", "-q", "--detach", str(linked), "HEAD~1")
    store, memory_dir = _store(repo), _memory_dir(repo)
    # The lock is beside the root as the memory resolved it.  macOS's temporary directory
    # is reached through a symlink (``/var``): ``<memory_dir>.lock`` is another name of
    # that file there, and no run is seen asking for a lock by that name.
    pages_lock = Path(f"{MemoryDir(memory_dir).root}.lock")
    older = threading.Thread(target=sea.index_repo, args=(str(linked),))
    newer = threading.Thread(target=sea.index_repo, args=(str(repo),))
    with exclusive_file_lock(pages_lock):  # no page is written meanwhile
        older.start()
        _wait_until_asking_for(older, pages_lock)  # it has indexed, and has its page to write
        newer.start()
        # The first lock of a run: the one that keeps ``generate_pages`` off a store
        # that is being indexed.
        _wait_until_asking_for(newer, sea.pages_lock_path(store.path))
    for run in (older, newer):
        run.join(120)
        assert not run.is_alive()
    head = git(repo, "rev-parse", "HEAD")
    page = MemoryDir(memory_dir).read(sea.LOOKUP_PAGE)
    assert store.get_meta("head") == head and f"Last indexed {head[:12]}" in page.body
    assert f"describes the git repository `{repo}`" in page.body
    note = store.get(f"note:{sea.LOOKUP_PAGE}")
    assert note is not None and note.text == page.raw


def test_lookups_wait_for_a_run_that_is_indexing(repo: Path) -> None:
    """Between two batches of a run a re-indexed file has no blocks, and the counts are
    not those of the HEAD the store names: a lookup read the store as it was then."""
    assert "mode: full" in sea.index_repo(str(repo))
    store = _store(repo)
    lookups = [
        partial(sea.knowledge_read, str(repo), "file:README.md"),
        partial(sea.knowledge_search, str(repo), "ledger"),
        partial(sea.knowledge_status, str(repo)),
    ]
    answers = [
        _result_once_unlocked(index.index_lock_path(store), lookup, store.counts)
        for lookup in lookups
    ]
    assert answers[0].startswith("file:README.md\n") and answers[1].startswith("1. ")
    assert f"last indexed HEAD: {git(repo, 'rev-parse', 'HEAD')} at " in answers[2]


def test_lookups_tell_of_a_run_that_did_not_finish(repo: Path) -> None:
    """A run deletes the blocks of a changed file before it reads the new content: one that
    failed there left the lookups answering from a store without the file, as from a whole
    index of the HEAD it names."""
    assert "mode: full" in sea.index_repo(str(repo))
    lookups = [
        partial(sea.knowledge_read, str(repo), "file:README.md"),
        partial(sea.knowledge_search, str(repo), "ledger"),
        partial(sea.knowledge_status, str(repo)),
    ]
    (repo / "README.md").write_text("# Bank Ledger\n\nNEWFACT\n")
    git(repo, "add", "README.md")
    blob = git(repo, "rev-parse", ":README.md")
    lost = repo / ".git" / "objects" / blob[:2] / blob[2:]
    content = lost.read_bytes()
    lost.chmod(0o644)  # git writes its objects read-only, and Windows deletes no such file
    lost.unlink()  # git has not the staged content: the run fails once the old blocks are gone
    assert sea.index_repo(str(repo)).startswith("Error: git cat-file has no blob")
    answers = [lookup() for lookup in lookups]
    assert answers[0].startswith("No block with key 'file:README.md'.")
    assert all("did not finish" in answer and "index_repo again" in answer for answer in answers)
    lost.write_bytes(content)
    assert "changed files:\n  README.md" in sea.index_repo(str(repo))
    answers = [lookup() for lookup in lookups]
    assert answers[0].startswith("file:README.md\n") and "NEWFACT" in answers[0]
    assert not [answer for answer in answers if "did not finish" in answer]


def _open_when_read(pipe: Path) -> int:
    """Open the named pipe *pipe* for writing once a process has opened it to read."""
    deadline = time.monotonic() + 60
    while True:
        try:
            return os.open(pipe, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as exc:  # ENXIO: nothing reads it yet
            assert exc.errno == errno.ENXIO and time.monotonic() < deadline, "nothing read it"
            time.sleep(0.01)


@posix_only("the reset is held by a git hook that reads a named pipe")
def test_a_run_waits_for_the_reset_of_its_url_checkout(tmp_path: Path) -> None:
    """``git reset --hard`` writes the index before it moves HEAD: a run that read the
    checkout of a URL in between, while another process brought it up to the remote,
    stored the files of the new commit under the old HEAD."""
    _forget("held")
    origin = _init(tmp_path, "held")
    (origin / "a.txt").write_text("OLDFACT\n")
    git(origin, "add", "-A")
    git(origin, "commit", "-q", "-m", "old")
    checkout = index.sync_checkout(origin.as_uri())
    store = _store(checkout)
    _index(checkout, store)
    (origin / "a.txt").write_text("NEWFACT\n")
    git(origin, "commit", "-q", "-am", "new")
    gate = tmp_path / "gate"
    os.mkfifo(gate)
    hook = checkout / ".git" / "hooks" / "reference-transaction"
    hook.write_text(  # waits at the pipe before the branch moves, the last step of the reset
        '#!/bin/sh\n[ "$1" = prepared ] && grep -q -e " refs/heads/main$" -e " HEAD$" && '
        f"cat {shlex.quote(str(gate))}\nexit 0\n"
    )
    hook.chmod(0o755)
    reports: list[Any] = []
    run = partial(_index, checkout, store)
    threads = [
        threading.Thread(target=index.sync_checkout, args=(origin.as_uri(),), daemon=True),
        threading.Thread(target=_collect, args=(run, reports), daemon=True),
    ]
    threads[0].start()
    held = _open_when_read(gate)  # the reset has written the index and has HEAD to move
    try:
        threads[1].start()
        _wait_until_asking_for(threads[1], checkout.with_name("held~lock"))
    finally:
        gate.unlink()  # a later call of the hook finds no pipe to wait at
        os.close(held)
    for thread in threads:
        thread.join(60)
        assert not thread.is_alive()
    head = git(origin, "rev-parse", "HEAD")
    block = store.get("file:a.txt")
    assert reports[0].head == head == store.get_meta("head")
    assert block is not None and "NEWFACT" in block.text
    # A sync of another URL of that name works in ``held-<hash>`` and holds the lock of this
    # checkout for its look at it only: a run of this one does not wait for the other's
    # clone or fetch.  (With the locks of both held to the end of the work, it would.)
    other = _origin(tmp_path / "other", "held", "first")
    hashed = index.sync_checkout(other)
    assert hashed.name.startswith("held-")
    (tmp_path / "other" / "held" / "side.txt").write_text("second\n")
    git(tmp_path / "other" / "held", "commit", "-q", "-am", "second")
    os.mkfifo(gate)
    shutil.copy2(hook, hashed / ".git" / "hooks" / hook.name)
    syncing = threading.Thread(target=index.sync_checkout, args=(other,), daemon=True)
    syncing.start()
    held = _open_when_read(gate)  # the reset in ``held-<hash>`` waits at the pipe
    try:
        with exclusive_file_lock(checkout.with_name("held~lock"), timeout=5):
            pass
    finally:
        gate.unlink()
        os.close(held)
    syncing.join(60)
    assert not syncing.is_alive() and (hashed / "side.txt").read_text() == "second\n"


def _wait_until_in(thread: threading.Thread, *functions: Callable[..., Any]) -> None:
    """Return once *thread* is in a call of one of *functions*."""
    codes = [function.__code__ for function in functions]
    deadline = time.monotonic() + 30
    while True:
        frame = sys._current_frames().get(thread.ident or 0)
        while frame is not None and frame.f_code not in codes:
            frame = frame.f_back
        if frame is not None:
            return
        assert time.monotonic() < deadline, "the thread never got there"
        time.sleep(0.01)


def test_an_unshallow_during_a_run_is_not_counted_into_its_summary(tmp_path: Path) -> None:
    """The summary counted HEAD's history anew at the end of a run: after a ``git fetch
    --unshallow`` once the run had read the repository it said "1 on all refs, 3 on HEAD"."""
    _forget("deepened")
    origin = _make_repo(tmp_path, "origin")
    shallow = tmp_path / "deepened"
    git(tmp_path, "clone", "-q", "--depth", "1", origin.as_uri(), str(shallow))
    store = _store(shallow)
    reports: list[Any] = []
    run = threading.Thread(
        target=_collect, args=(partial(_index, shallow, store), reports), daemon=True,
    )
    with contextlib.closing(sqlite3.connect(store.path)) as writer:
        writer.execute("BEGIN IMMEDIATE")  # the run waits at its first write to the store,
        run.start()  # which follows its reading of the repository
        _wait_until_in(run, KnowledgeStore.set_meta, KnowledgeStore.delete_orphans)
        git(shallow, "fetch", "-q", "--unshallow")
        writer.rollback()
    run.join(120)
    assert not run.is_alive() and reports[0].commits_indexed == 1
    summary = store.get("repo")
    assert summary is not None and "commits: 1 on all refs, 1 on HEAD" in summary.text
    # The next run indexes the history revealed, and the former boundary commit again.
    assert _index(shallow, store).commits_indexed == 3
    summary = store.get("repo")
    assert summary is not None and "commits: 3 on all refs, 3 on HEAD" in summary.text


def test_a_git_that_keeps_writing_ends_at_its_deadline_too(tmp_path: Path) -> None:
    """The clock was read only when no bytes waited in the pipe: a git with more to write
    than its reader had taken was read to the end, however long after the deadline.  And
    it was not read at the end of the stream: a git that had exited passed, however late
    its reader came back for the exit status."""
    repo = _init(tmp_path, "flood")
    for number in range(2):
        (repo / f"big{number}.bin").write_bytes(bytes([65 + number]) * (4 << 20))
    git(repo, "add", "-A")
    blobs = list(index.ls_files(repo).values())
    # The first git waits for its reader with the pipe full, the second has nothing left
    # to write.
    streams = [index.read_blobs(repo, wanted, timeout=2) for wanted in (blobs, blobs[:1])]
    for stream in streams:
        assert len(next(stream)[1]) == 4 << 20
    time.sleep(2)
    for stream in streams:
        with pytest.raises(index.KnowledgeError, match="git cat-file was not done within 2 s"):
            next(stream)


def _answer_worktree_head(
    pipe: Path, sha: str, moves: list[tuple[str, bytes]], repo: Path, done: threading.Event
) -> None:
    """Answer every read of *pipe*, the HEAD of a linked worktree of *repo*, with *sha*.

    git reads that HEAD in every command that walks all refs, and waits there until
    this thread opens the pipe.  Before each of the first ``len(moves)`` answers the
    next ``(HEAD, index)`` of *moves* is checked out, by its effect on the two files:
    the waiting command, the ``rev-list --all`` a run starts right after it has read
    HEAD, resumes with HEAD moved.
    """
    while not done.is_set():
        fd = os.open(pipe, os.O_WRONLY)  # returns once a git command opens the pipe to read it
        try:
            if moves:
                head, staged = moves.pop(0)
                (repo / ".git" / "index").write_bytes(staged)
                (repo / ".git" / "HEAD").write_text(head)
            with contextlib.suppress(BrokenPipeError):
                os.write(fd, f"{sha}\n".encode())
        finally:
            os.close(fd)
        time.sleep(0.02)  # the reader sees the end and closes: the next open is another read


@posix_only("a git command is held at a named pipe")
def test_a_checkout_during_a_run_is_read_again_not_indexed_as_a_mix(tmp_path: Path) -> None:
    """A checkout between the reading of HEAD and the listing of the staged files made a
    run report the old HEAD with the files of the new one.  The run reads HEAD again
    after the files and starts over when it moved, and gives up when it keeps moving."""
    _forget("flip")
    repo = _init(tmp_path, "flip")
    (repo / "a.py").write_text("MAINFACT = 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "main")
    main = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-qb", "other")
    (repo / "a.py").write_text("OTHERFACT = 2\n")
    git(repo, "commit", "-q", "-am", "other")
    changed = git(repo, "rev-parse", "HEAD")
    spin = []  # more commits of the same content, for a HEAD that keeps moving
    for number in range(20):
        git(repo, "commit", "-q", "--allow-empty", "-m", f"spin {number}")
        spin.append(git(repo, "rev-parse", "HEAD"))
    other_index = (repo / ".git" / "index").read_bytes()
    git(repo, "checkout", "-q", "main")
    main_index = (repo / ".git" / "index").read_bytes()
    git(repo, "worktree", "add", "-q", "--detach", str(tmp_path / "flip-linked"))
    pipe = repo / ".git" / "worktrees" / "flip-linked" / "HEAD"
    pipe.unlink()
    os.mkfifo(pipe)
    moves = [("ref: refs/heads/other\n", other_index)]
    done = threading.Event()
    feeder = threading.Thread(target=_answer_worktree_head, args=(pipe, main, moves, repo, done))
    feeder.start()
    try:
        store = _store(repo)
        report = _index(repo, store)
        if moves:
            pytest.skip("this git does not read the HEAD of a linked worktree from a named pipe")
        assert report.head == spin[-1] == store.get_meta("head")
        block = store.get("file:a.py")
        assert block is not None and "OTHERFACT" in block.text
        assert f"last commit: {changed[:12]}" in block.text
        moves.extend((f"{sha}\n", other_index) for sha in spin[:-1])
        with pytest.raises(index.KnowledgeError, match="keeps moving"):
            _index(repo, store)
        moves.clear()
        assert _index(repo, store).head == git(repo, "rev-parse", "HEAD")
        # A checkout once the run has HEAD and the files, when the second command that
        # walks all refs asks: the run went on to read the branch and the refs as they
        # were by then, and stored them beside the old HEAD.
        (repo / ".git" / "index").write_bytes(main_index)
        (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
        stay = ("ref: refs/heads/main\n", main_index)
        moves.extend([stay] * 8)
        git(repo, "log", "--all", "--no-walk", "--format=%H")
        asked = 8 - len(moves)  # the times one such command reads the linked worktree's HEAD
        moves[:] = [stay] * asked + [("ref: refs/heads/other\n", other_index)]
        report = _index(repo, store)
        summary = store.get("repo")
        assert not moves and report.head == spin[-1] == store.get_meta("head")
        assert summary is not None and f"branch: other\nHEAD: {spin[-1]}\n" in summary.text
    finally:
        done.set()
        reader = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)  # lets the feeder's open return
        feeder.join(30)
        os.close(reader)


def _refs_line(store: KnowledgeStore, sha: str) -> str:
    """The refs the commit block of *sha* names ("" when it has no ``refs:`` line)."""
    block = store.get(f"commit:{sha}")
    assert block is not None
    return block.text.split("\n")[4].removeprefix("message:").removeprefix("refs: ")


def test_a_branch_switch_updates_last_commits_and_the_refs_of_commits(tmp_path: Path) -> None:
    """A switch to a branch holding the same file content, last changed by another commit,
    left the file with the old branch's commit, as its blob had not changed; and a commit
    block kept the refs of the day it was indexed: every former HEAD its ``HEAD ->``."""
    _forget("switch")
    repo = _init(tmp_path, "switch")
    (repo / "a.py").write_text("FACT = 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")
    git(repo, "tag", "seen")
    git(repo, "checkout", "-qb", "feature")
    (repo / "a.py").write_text("FACT = 2\n")
    git(repo, "commit", "-q", "-am", "change")
    git(repo, "tag", "passing")
    (repo / "a.py").write_text("FACT = 1\n")
    git(repo, "commit", "-q", "-am", "revert")
    commits = git(repo, "rev-list", "HEAD").split()  # revert, change, base
    store = _store(repo)
    for branch in ("main", "feature", "main"):
        git(repo, "checkout", "-q", branch)
        if branch == "feature":
            git(repo, "tag", "-f", "seen")  # moved from base to the revert
            git(repo, "tag", "-d", "passing")  # the change commit has no ref any more
        report = _index(repo, store)
        touched = git(repo, "log", "-1", "--format=%H", "--", "a.py")
        block = store.get("file:a.py")
        assert block is not None and f"last commit: {touched[:12]}" in block.text, branch
        assert report.changed_paths == ["a.py"], branch  # the same blob, attributed again
        for sha in commits:
            assert _refs_line(store, sha) == git(repo, "log", "-1", "--format=%D", sha), branch
    refs = [_refs_line(store, sha) for sha in commits]
    assert "tag: seen" in refs[0] and refs[1:] == ["", "HEAD -> main"]
    # A ref that git is told not to show any more leaves the line of its commit too.
    git(repo, "tag", "only", commits[1])
    _index(repo, store)
    assert _refs_line(store, commits[1]) == "tag: only"
    git(repo, "config", "log.excludeDecoration", "refs/tags/*")
    _index(repo, store)
    assert [_refs_line(store, sha) for sha in commits] == ["feature", "", "HEAD -> main"]


def test_directories_sharing_a_readme_text_each_show_it(tmp_path: Path) -> None:
    """READMEs of the same content share one blob, which only the last directory got."""
    _forget("twins")
    repo = _init(tmp_path, "twins")
    for directory in ("a", "b"):
        (repo / directory).mkdir()
        (repo / directory / "README.md").write_text("# Shared\n\nSAMEFACT applies here.\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "twins")
    store = _store(repo)
    _index(repo, store)
    for directory in ("a", "b"):
        block = store.get(f"dir:{directory}")
        assert block is not None and "SAMEFACT applies here." in block.text, directory


def test_lookups_before_the_first_index_run_create_no_store(
    repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A search or read of an unindexed repository left an empty store behind, which
    ``knowledge_status`` reported as an index with a blank HEAD and date."""
    missing = f"Error: no knowledge store for {str(repo)!r}: "
    assert sea.knowledge_search(str(repo), "ledger").startswith(missing)
    assert sea.knowledge_read(str(repo), "repo").startswith(missing)
    assert sea.knowledge_read_file(str(repo), "README.md").startswith(missing)
    assert sea.delete_knowledge_page(str(repo), "nope").startswith("Error")
    # A write that is refused opens no store either (one that is written makes the store).
    assert sea.write_knowledge_page(str(repo), "No Page", "x").startswith("Error: Invalid page")
    assert not index.store_path(repo).exists()
    status = sea.knowledge_status(str(repo))
    assert status.startswith("No memory yet (") and status.endswith(
        ": run index_repo on the source first."
    )
    # A page written before the first index run has its note: the status says what is missing.
    assert sea.write_knowledge_page(str(repo), "early", "# Early\n\nEARLYFACT").startswith("Wrote")
    status = sea.knowledge_status(str(repo))
    assert "last indexed HEAD: (not indexed yet: run index_repo)" in status
    assert "blocks: 1 (note 1)" in status
    # Pages that came without a store (copied from another machine) are read by the
    # memory's name.
    MemoryDir(kiss_home() / "memories" / "copied").write("overview", "# Overview\n\nCOPIEDFACT")
    assert "COPIEDFACT" in sea.read_knowledge_page("copied", "overview")
    assert sea.knowledge_status("copied").startswith("No memory yet")
    # A home in which no memory was ever written has no directory of memories to list.
    monkeypatch.setenv("KISS_HOME", str(repo.parent / "home"))
    assert sea.knowledge_status(str(repo)).endswith(
        "its memory (none yet)): run index_repo on the source first."
    )


def test_tools_report_a_checkout_that_is_gone(tmp_path: Path) -> None:
    """A repository resolved earlier in the process, never indexed and removed since is an
    error: the page tools raised ``StopIteration`` for it.  (One that was indexed answers
    from its store: ``test_the_memory_answers_after_its_source_is_deleted``.)"""
    _forget("vanishing")
    repo = _init(tmp_path, "vanishing")
    assert not sea.list_knowledge_pages(str(repo)).startswith("Error")  # resolved from now on
    shutil.rmtree(repo)
    results = [
        sea.list_knowledge_pages(str(repo)),
        sea.read_knowledge_page(str(repo), "overview"),
        sea.search_knowledge_pages(str(repo), "q"),
        sea.write_knowledge_page(str(repo), "overview", "x"),
        sea.delete_knowledge_page(str(repo), "overview"),
        sea.index_repo(str(repo)),
        sea.schedule_daily_update(str(repo)),
    ]
    for result in results:
        assert result == f"Error: {str(repo)!r} is not a directory or a repository URL", result
    assert sea.knowledge_status(str(repo)).startswith("No memory yet")


@posix_only("the alias of a directory is a symbolic link")
def test_an_alias_pointed_at_another_source_names_that_source(tmp_path: Path) -> None:
    """A path is resolved on every use: the source an alias named first answered for it for
    the life of the process, so the alias went on being indexed and scheduled as that one
    after it was pointed at another."""
    _forget("first")
    _forget("second")
    first, second, alias = _make_repo(tmp_path, "first"), tmp_path / "second", tmp_path / "now"
    second.mkdir()
    (second / "notes.txt").write_text("a plain folder\n")
    alias.symlink_to(first)
    assert sea.index_repo(str(alias)).startswith(f"repository: {first}\nmemory slug: first\n")
    alias.unlink()
    alias.symlink_to(second)
    assert sea.index_repo(str(alias)).startswith(f"folder: {second}\nmemory slug: second\n")
    names = [sea.JOB_NAME_PREFIX + slug for slug in ("first", "second")]
    try:
        assert sea.schedule_daily_update(str(alias)).startswith("created:")
        [job] = [job for job in load_jobs() if job["name"] in names]
        assert job["name"] == names[1] and f"= {f'update {second}'!r}\n" in job["prompt"]
    finally:
        _remove_cron_jobs_named(*names)


def test_tools_answer_a_database_error_with_an_error(repo: Path, tmp_path: Path) -> None:
    """An error of the store's database escaped the tools as ``sqlite3.Error``: a column the
    code reads is missing, the file is no database.  Each tool that opens the store
    answers ``Error: ...`` with SQLite's message, and a page tool writes nothing.  While a
    store cannot be read, a directory that no other store names is not called never
    indexed (it may be that store's), and a page for it starts no memory."""
    spec = str(repo)
    sea.index_repo(spec)
    # Text that SQLite cannot hold (half of a surrogate pair) is an error of the argument:
    # the binding, or the path of the file system, raised ``UnicodeEncodeError`` out of the
    # tool.  A NUL in a directory to write to is no path (``ValueError``).
    for tool in (
        partial(sea.knowledge_search, spec, "ledger", path_prefix="\udcff"),
        partial(sea.knowledge_read, spec, "file:\udcff"),
        partial(sea.knowledge_read_file, spec, "\udcff.py"),
        partial(sea.knowledge_symbol, spec, "\udcff"),
        partial(sea.knowledge_sql, spec, "SELECT '\udcff'"),
        # Windows takes half a pair in a file name.
        *([] if IS_WINDOWS else [partial(sea.knowledge_export, spec, str(tmp_path / "out\ud800"))]),
        partial(sea.write_knowledge_page, spec, "overview", "x", title="\udcff"),
        partial(sea.delete_knowledge_page, spec, "\udcff"),
    ):
        assert tool().startswith("Error: an argument is not valid UTF-8 text: "), tool
    for no_path in (f"{tmp_path}\0out", *([] if IS_WINDOWS else ["~no-such-user-of-this-test"])):
        assert sea.knowledge_export(spec, no_path) == (
            f"Error: {no_path!r} is not the absolute path of a directory"
        )
    # A number that the layers below do not take (SQLite's cursor fetches no 2**32 rows, and
    # ``str`` prints no integer of 5,000 digits) is refused as a number, and text that
    # Python takes for no line range or no regular expression as that: each raised.
    for tool, name, least in (
        (partial(sea.knowledge_sql, spec, "SELECT 1"), "limit", 1),
        (partial(sea.knowledge_grep, spec, "ledger"), "context", 0),
        (partial(sea.knowledge_search, spec, "ledger"), "k", 1),
    ):
        for number in (2**31, 2**32 - 1, 10**5000, -(10**5000)):
            assert tool(**{name: number}) == (
                f"Error: {name} must be from {least} to {sea.MOST}."
            ), name
        assert tool(**{name: least - 1}) == (
            f"Error: {name} must be from {least} to {sea.MOST}, not {least - 1}."
        )
    assert sea.knowledge_sql(spec, "SELECT 1", sea.MOST) == "1\n1\n1 rows"
    for budget in (10**5000, -(10**5000), float("inf"), float("nan")):  # the prompt prints it
        assert sea.schedule_daily_update(spec, max_budget=budget) == (
            f"Error: max_budget must be greater than 0 and at most {sea.MOST}."
        )
    for lines in ("9" * 4301, "1-" + "9" * 4301):
        assert sea.knowledge_read_file(spec, "README.md", lines).startswith(
            "Error: lines must be 'A-B', 'A-' or 'A'"
        )
    for pattern in ("a{4294967296}", "a{" + "9" * 4301 + "}", "(" * 550 + "a" + ")" * 550):
        assert " is no regular expression: " in sea.knowledge_grep(spec, pattern)
    failed = f"Error: the knowledge store of {spec!r} failed: "
    _store_sql(repo, "ALTER TABLE files RENAME COLUMN language TO tongue")
    for tool in (
        partial(sea.knowledge_tree, spec),
        partial(sea.knowledge_read_file, spec, "README.md"),
        partial(sea.knowledge_coverage, spec),
        partial(sea.generate_pages, spec, model="none"),
        partial(sea.stale_pages, spec),
        partial(sea.check_memory, spec),
        partial(sea.index_repo, spec),
    ):
        assert tool().startswith(failed + "no such column: "), tool
    index.store_path(repo).write_bytes(b"this is no database\n" * 64)
    for tool in (
        partial(sea.index_repo, spec),
        partial(sea.knowledge_status, spec),
        partial(sea.knowledge_search, spec, "ledger"),
        partial(sea.knowledge_read, spec, "repo"),
        partial(sea.knowledge_grep, spec, "ledger"),
        partial(sea.generate_pages, spec, model="none"),
        partial(sea.stale_pages, spec),
        partial(sea.check_memory, spec),
        partial(sea.write_knowledge_page, spec, "overview", "x"),
        partial(sea.delete_knowledge_page, spec, sea.LOOKUP_PAGE),
    ):
        assert tool() == failed + "file is not a database", tool
    assert MemoryDir(_memory_dir(repo)).page_names() == [sea.LOOKUP_PAGE]
    # The pages are files beside the store, which is found and not opened to read them.
    for answer in (
        sea.list_knowledge_pages(spec),
        sea.read_knowledge_page(spec, sea.LOOKUP_PAGE),
        sea.search_knowledge_pages(spec, "look up knowledge"),
    ):
        assert "How to look up knowledge about ledger" in answer, answer
    other = tmp_path / "other"
    other.mkdir()
    untold = (
        f"Error: cannot tell which memory {str(other)!r} belongs to: the store of ledger cannot "
        "be read (file is not a database). Pass the name of the memory instead."
    )
    assert sea.knowledge_status(str(other)) == untold
    assert sea.write_knowledge_page(str(other), "early", "x") == untold
    assert not (kiss_home() / "memories" / "other").exists()
    # A store that is being created has no table yet: it names no directory and hides none.
    index.store_path(repo).write_bytes(b"")
    assert sea.knowledge_status(str(other)).startswith("No memory yet (no knowledge store for ")


def test_tools_answer_a_file_system_error_of_the_store_with_an_error(
    repo: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ``OSError`` of the store's files escaped the tools: while another process held the
    lock that the opening of a store takes for a minute (here the test holds it, and the
    minute is cut short), every tool raised ``TimeoutError``.  Each tool answers ``Error:
    ...`` with the source and the system's message, a page tool writes nothing, and the CLI
    exits 1; the schedule tool, which opens no store, answers the error of its own lock."""
    spec = str(repo)
    sea.index_repo(spec)
    lock = index.store_path(repo).with_name(index.store_path(repo).name + ".lock")
    monkeypatch.setattr(f"{KnowledgeStore.__module__}.INIT_LOCK_TIMEOUT", 0.2)
    failed = (
        f"Error: the knowledge store of {spec!r} or a page of its memory could not be read or "
        f"written: {lock} still locked by another process after 0.2s"
    )
    with exclusive_file_lock(lock):
        for tool in (
            partial(sea.knowledge_read_file, spec, "README.md"),
            partial(sea.knowledge_status, spec),
            partial(sea.write_knowledge_page, spec, "overview", "x"),
        ):
            assert tool() == failed, tool
        assert _main_output(capsys, "status", spec) == (1, failed + "\n")
        assert sea.LOOKUP_PAGE in sea.list_knowledge_pages(spec)  # the pages need no store
    assert MemoryDir(_memory_dir(repo)).page_names() == [sea.LOOKUP_PAGE]
    # The schedule tool opens no store: the lock file it takes is what fails here.
    lock = kiss_home() / "knowledge" / "schedule.lock"
    lock.unlink(missing_ok=True)
    lock.mkdir(parents=True)
    try:
        refused = sea.schedule_daily_update(spec)
    finally:
        lock.rmdir()
    assert refused.startswith(f"Error: the nightly job of {spec!r} could not be scheduled: ")
    assert repr(str(lock)) in refused
    assert not [job for job in load_jobs() if job["name"] == sea.JOB_NAME_PREFIX + "ledger"]


@contextlib.contextmanager
def _mode(directory: Path, mode: int) -> Iterator[None]:
    """Give *directory* the permission bits *mode* for the block."""
    before = stat.S_IMODE(directory.stat().st_mode)
    directory.chmod(mode)
    try:
        yield
    finally:
        directory.chmod(before)


def _store_at(memory: Path, statement: str) -> None:
    """Run *statement* in the store of the memory directory *memory*, made when it has none."""
    store = KnowledgeStore(memory / index.STORE_NAME)
    with contextlib.closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute(statement)


@posix_only("a memory directory is closed with chmod")
def test_a_store_that_cannot_be_read_is_an_error_and_never_absent(
    repo: Path, tmp_path: Path,
) -> None:
    """A memory directory that may not be written, listed or entered made its store absent:
    the status of an indexed folder by its path was ``No memory yet``, a page for a
    directory of it started a second memory, and the status raised ``PermissionError``
    where it listed the pages.  A path whose store cannot be told is an error that names
    the memories that cannot be read, and why; the root of a source whose store can be
    read, a directory of its work tree and the name of a memory answer as before."""
    _forget("shop")
    folder = _make_folder(tmp_path)
    for source in (repo, folder):
        assert not sea.index_repo(str(source)).startswith("Error")
    memories = kiss_home() / "memories"
    listed = sorted(os.listdir(memories))
    docs, src, never = folder / "docs", repo / "src", tmp_path / "never"
    never.mkdir()
    untold = (
        "Error: cannot tell which memory {!r} belongs to: the store of {} cannot be read ({}). "
        "Pass the name of the memory instead{}."
    )
    failed = "Error: the knowledge store of {!r} failed: {}"
    denied = (
        "Error: the knowledge store of {!r} or a page of its memory could not be read or "
        "written: [Errno 13] Permission denied: {!r}"
    )
    why = "attempt to write a readonly database"  # a store in WAL mode needs a file beside it
    with _mode(memories / "shop", 0o555):
        assert sea.knowledge_status("shop") == failed.format("shop", why)
        for path in (folder, docs, never):
            assert sea.knowledge_status(str(path)) == untold.format(str(path), "shop", why, "")
        refused = sea.write_knowledge_page(str(docs), "early", "x")
        assert refused == untold.format(str(docs), "shop", why, "")
        # An index run goes to the memory of the folder's name: the store that is there.
        assert sea.index_repo(str(folder)) == failed.format(str(folder), why)
        assert sea.knowledge_status(str(repo)).startswith(f"repository: {repo}\n")
        assert "A ledger tracks accounts." in sea.knowledge_read_file(str(src), "README.md")
    with _mode(memories / "ledger", 0o555):
        # The store above a directory of a folder may not be the nearest: a folder below the
        # root can be a source of its own.  A directory of a work tree is its repository's.
        above = " (shop was indexed from a directory above it)"
        assert sea.knowledge_status(str(docs)) == untold.format(str(docs), "ledger", why, above)
        assert sea.knowledge_status(str(folder)).startswith(f"folder: {folder}\n")
        assert sea.knowledge_status(str(src)) == failed.format(str(src), why)
    with _mode(memories / "shop", 0o300):  # the store is read; the pages cannot be listed
        for spec in ("shop", str(folder)):
            assert sea.knowledge_status(spec) == denied.format(spec, str(memories / "shop"))
    # A path that no store names and that cannot be looked at may name, through a link, a
    # directory that a store does name: that is not known to be never indexed either.
    inner = never / "inner"
    inner.mkdir()
    with _mode(never, 0):
        assert sea.knowledge_status(str(inner)) == denied.format(str(inner), str(inner))
    # Nor is such a path the path of its text: a link below a directory of the folder that
    # may not be searched passed for a directory of the folder, and a page for what it
    # names was written into the folder's memory, and one deleted there.
    private = folder / "private"
    private.mkdir()
    linked = str(private / "link")
    os.symlink(never, linked, target_is_directory=True)
    with _mode(private, 0o600):
        for answer in (
            sea.knowledge_status(linked), sea.write_knowledge_page(linked, "early", "x"),
            sea.delete_knowledge_page(linked, "early"), sea.index_repo(linked),
        ):
            assert answer == denied.format(linked, linked)
    assert not (memories / "shop" / "early.md").exists()
    shutil.rmtree(private)
    # A path below a file names nothing, and that is known: it is no path that cannot be
    # looked at, and the folder's store is the nearest above it, as for a missing one.
    for nothing in (folder / "todo.txt" / "below", folder / "gone" / "below"):
        assert sea.knowledge_status(str(nothing)).startswith(f"folder: {folder}\n")
    for memory, source in (("shop", folder), ("ledger", repo)):
        store = str(memories / memory / index.STORE_NAME)
        with _mode(memories / memory, 0):  # the store file cannot be looked at
            assert sea.knowledge_status(memory) == denied.format(memory, store)
            by_path = sea.knowledge_status(str(source))
            if memory == "ledger":  # a repository's store is the one of its name
                assert by_path == denied.format(str(source), store)
            else:
                hidden = f"[Errno 13] Permission denied: {store!r}"
                assert by_path == untold.format(str(source), memory, hidden, "")
    # An index run names its source with its first write: a first run that fails after it
    # leaves a store that its path finds, and that keeps no other path from being known as
    # never indexed.
    late = tmp_path / "late"
    late.mkdir()
    (late / "a.txt").write_text("a\n")
    _store_at(memories / "late", "ALTER TABLE files RENAME COLUMN language TO tongue")
    failed_run = f"Error: the knowledge store of {str(late)!r} failed: "
    assert sea.index_repo(str(late)).startswith(failed_run)
    assert not sea.knowledge_status(str(late)).startswith(("No memory", "Error: cannot tell"))
    assert sea.knowledge_status(str(never)).startswith("No memory yet (")
    shutil.rmtree(memories / "late")
    # A store that was indexed and does not say from where (its value was lost; the first
    # run of an earlier version did not end) may be the store of any path: the folder was
    # called never indexed, and a page for a directory of it started another memory.
    _store_at(memories / "shop", "DELETE FROM meta WHERE key = 'repo'")
    lost = (
        "Error: cannot tell which memory {!r} belongs to: the store of shop does not say "
        "what it was indexed from. Pass the name of the memory instead."
    )
    for path in (folder, docs, never):
        assert sea.knowledge_status(str(path)) == lost.format(str(path))
    assert sea.write_knowledge_page(str(docs), "early", "x") == lost.format(str(docs))
    assert not sea.knowledge_status("shop").startswith(("Error", "No memory"))
    assert sea.knowledge_status(str(repo)).startswith(f"repository: {repo}\n")
    assert not sea.index_repo(str(folder)).startswith("Error")  # the run names it again
    assert sea.knowledge_status(str(docs)).startswith(f"folder: {folder}\n")
    # A store that a newer version wrote is found, and refuses when it is opened: a page for
    # a directory of its folder is written neither there nor into a memory of its own.
    KnowledgeStore(memories / "shop" / index.STORE_NAME).set_meta(schema="999")
    refused = sea.write_knowledge_page(str(docs), "early", "x")
    assert " was written by a newer version of " in refused and refused.startswith("Error: ")
    assert sorted(os.listdir(memories)) == listed


def test_a_store_written_by_newer_code_is_refused_and_left_as_it_is(repo: Path) -> None:
    """A store whose ``schema`` is newer than the code's is an error of the lookups, of the
    status, of an index run, which does not rebuild what the newer code wrote, and of a
    page write and delete, which change nothing: the write replaced the page and then
    left its note block with the earlier text.  The pages are plain files of the memory,
    and are listed, read and searched as before."""
    spec = str(repo)
    sea.index_repo(spec)
    prior = sea.write_knowledge_page(spec, "demo", "# Demo\n\nPRIOR", sources="docs")
    assert prior.startswith("Wrote")
    store = _store(repo)
    store.set_meta(schema="999")
    for answer in (
        sea.knowledge_read_file(spec, "README.md"),
        sea.knowledge_search(spec, "ledger"),
        sea.knowledge_status(spec),
        sea.index_repo(spec),
    ):
        assert answer.startswith("Error: "), answer
    page = _memory_dir(repo) / "demo.md"
    before = page.read_bytes(), store.get("note:demo"), store.pages()
    refused = f"Error: the knowledge store {store.path} was written by a newer version of "
    for name in (spec, "ledger"):  # the source's path and the memory's name
        assert sea.write_knowledge_page(name, "demo", "# Demo\n\nLATER").startswith(refused)
        assert sea.delete_knowledge_page(name, "demo").startswith(refused)
        assert (page.read_bytes(), store.get("note:demo"), store.pages()) == before
        assert "ledger/demo" in sea.list_knowledge_pages(name)
        assert "PRIOR" in sea.read_knowledge_page(name, "demo")
        assert "ledger/demo" in sea.search_knowledge_pages(name, "demo")
    with contextlib.closing(sqlite3.connect(index.store_path(repo))) as conn:
        assert conn.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone() == ("999",)


def test_tools_refuse_a_number_out_of_range_before_any_work(repo: Path) -> None:
    """A count below 1 and a negative limit are errors of the tool, found before it opens
    anything: ``k=0`` returned one hit or none, a check of no sample succeeded and one
    of -1 samples raised ``ValueError``, a ``grep`` with ``limit=0`` showed nothing, and a
    negative budget or page limit of ``generate_pages`` was no limit at all."""
    spec = str(repo)  # not indexed yet: a tool that got as far as the store says so
    from_1, from_0 = f"from 1 to {sea.MOST}", f"from 0 to {sea.MOST}"
    for call, name, least in (
        (partial(sea.knowledge_search, spec, "ledger", k=0), "k", from_1),
        (partial(sea.search_knowledge_pages, spec, "ledger", k=-1), "k", from_1),
        (partial(sea.knowledge_grep, spec, "ledger", limit=0), "limit", from_1),
        (partial(sea.knowledge_grep, spec, "ledger", context=-1), "context", from_0),
        (partial(sea.knowledge_tree, spec, depth=0), "depth", from_1),
        (partial(sea.knowledge_history, spec, limit=0), "limit", from_1),
        (partial(sea.knowledge_sql, spec, "SELECT 1", limit=0), "limit", from_1),
        (partial(sea.check_memory, spec, samples=0), "samples", from_1),
        (partial(sea.check_memory, spec, samples=-1), "samples", from_1),
        (partial(sea.generate_pages, spec, model="none", limit=-1), "limit", from_0),
        (partial(sea.generate_pages, spec, model=JUDGE, max_budget=-1), "max_budget", from_0),
        (partial(sea.schedule_daily_update, spec, max_budget=0), "max_budget",
         f"greater than 0 and at most {sea.MOST}"),
    ):
        assert call().startswith(f"Error: {name} must be {least}, not "), call
    assert not [job for job in load_jobs() if job["name"] == sea.JOB_NAME_PREFIX + "ledger"]
    # The least each takes, and 0 where it means no limit.
    sea.index_repo(spec)
    assert sea.knowledge_search(spec, "ledger", k=1).startswith("1. ")
    assert sea.knowledge_grep(spec, "ledger", context=0, limit=1).endswith("(shown 1)")
    assert sea.knowledge_tree(spec, depth=1).startswith("./  ")
    assert sea.check_memory(spec, samples=1).startswith("checked 1 of ")
    written = sea.generate_pages(spec, model="none", max_budget=0, limit=0)
    assert written.startswith("pages written: ") and ", pending: 0\n" in written


SHOP_PY = '''"""Totals of the shop's sales."""
import csv

TAX_RATE = 0.2


def load(path):
    """Read the sales rows of the CSV file at *path*."""
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def total(rows, region=""):
    """Sum the amount of every row, or of the rows of one *region*."""
    return sum(
        float(row["amount"]) for row in rows
        if not region or row["region"] == region
    )


class Report:
    """A printable summary of the sales."""

    def __init__(self, rows):
        self.rows = rows

    def lines(self):
        return [f"{row['region']}: {row['amount']}" for row in self.rows]
'''


def _make_folder(root: Path, name: str = "shop") -> Path:
    """Create a plain folder (no repository) with code, a document, data and a short note."""
    folder = root / name
    (folder / "data").mkdir(parents=True)
    (folder / "docs").mkdir()
    for name, text in (
        ("shop.py", SHOP_PY),
        ("data/sales.csv", "region,amount\nnorth,10.5\nsouth,4\nnorth,2\n"),
        ("docs/guide.md", "# Shop guide\n\n## Totals\nRun `total(rows)`.\n"),
        ("todo.txt", "restock\n"),
    ):
        (folder / name).write_text(text, newline="\n")  # of the same size on Windows
    return folder


@pytest.fixture
def shop(tmp_path: Path) -> Path:
    """Where a plain folder was: indexed into the memory ``shop``, given its pages without a
    model (six: the root, two directories, the code file, the data file, the month), and
    deleted."""
    _forget("shop")
    folder = _make_folder(tmp_path)
    assert sea.index_repo(str(folder)).startswith(f"folder: {folder}\nmemory slug: shop\n")
    generated = sea.generate_pages(str(folder), model="none")
    assert generated.startswith(
        "pages written: 6, unchanged: 0, deleted: 0, failed: 0, pending: 0\n"
        "model: none (pages written by code)"
    ), generated
    # The pages are mirrored into the store and embedded by the call; the lookup page
    # was embedded by the index run that wrote it.
    assert generated.endswith(
        "a later call with a model rewrites them.\n"
        "pages mirrored as note blocks: 7; page search index: 6 added, 0 updated, 0 removed"
    ), generated
    shutil.rmtree(folder)
    return folder


def test_a_folder_memory_answers_after_the_folder_is_deleted(shop: Path, tmp_path: Path) -> None:
    """A folder that is no repository is a source, and its memory outlives it: every lookup
    and page tool answers by the memory's name, and by the path the folder had."""
    gone = f"Error: {str(shop)!r} is not a directory or a repository URL"
    assert sea.index_repo(str(shop)) == sea.schedule_daily_update(str(shop)) == gone
    status = sea.knowledge_status("shop")
    assert status.startswith(f"folder: {shop}\nmemory slug: shop\n")
    assert "\nlast snapshot: snap-" in status
    assert status.endswith("\ngenerated pages: 6\ncurated pages: knowledge-lookup")
    assert sea.knowledge_status(str(shop)) == status
    assert "     1\trestock" in sea.knowledge_read_file(str(shop / "docs"), "todo.txt")
    # The lookup page of a folder speaks of what a folder has: snapshots, the first without
    # patches, and no branches, tags or authors.
    said = " ".join(sea.read_knowledge_page("shop", sea.LOOKUP_PAGE).split())
    assert "one generated page per month of snapshots" in said
    assert "the first without patches" in said and "`change:<snapshot>:<path>`" in said
    for word in ("per-file patches", "commit messages", "<sha>", "tag:", "branch:", "author:"):
        assert word not in said, word
    copy = tmp_path / "copy"
    for answer, expected in (
        (sea.knowledge_read_file("shop", "shop.py", "13-13"),
         'lines 13-13 of 28:\n    13\tdef total(rows, region=""):'),
        (sea.knowledge_grep("shop", r"def \w+\(rows", "*.py"),
         'shop.py:13:def total(rows, region=""):\n1 matches in 1 files'),
        (sea.knowledge_tree("shop"), "todo.txt  Text, 1 lines, 8 bytes, page kb-root"),
        (sea.knowledge_outline("shop", "shop.py"), "def total(rows, region='')  lines 13-18"),
        (sea.knowledge_symbol("shop", "Report"), "shop.py:21-28  class Report"),
        (sea.knowledge_history("shop"), "4 added, 0 changed, 0 removed\n1 snapshots"),
        (sea.knowledge_sql("shop", "SELECT region, sum(amount) FROM t_1 GROUP BY 1"),
         "north\t12.5\nsouth\t4.0\n2 rows"),
        (sea.knowledge_export("shop", str(copy)), f"exported 4 files (744 bytes) to {copy}"),
        (sea.knowledge_coverage("shop"), "files without a page: 0"),
        (sea.stale_pages("shop"), "generated pages to write: 0"),
        (sea.check_memory("shop"), "path: 4 of 4 found in the first 5 results"),
        (sea.list_knowledge_pages("shop"), "shop/kb-root  —  ./ (root directory)"),
        (sea.search_knowledge_pages("shop", "how are the sales totalled", 3),
         "shop/kb-file-shop-py-"),
        (sea.read_knowledge_page("shop", "kb-root"), "- `todo.txt`: Text doc, 1 line"),
    ):
        assert expected in answer, answer
    assert (copy / "shop.py").read_text() == SHOP_PY
    assert (copy / "data" / "sales.csv").read_text().startswith("region,amount\nnorth,10.5\n")
    # A lookup that the store refuses is an error, not a traceback.
    assert sea.knowledge_read_file("shop", "nope.py").startswith("Error: ")
    assert sea.knowledge_sql("shop", "DELETE FROM files").startswith("Error: ")


def test_cli_reads_a_memory_by_its_name_and_writes_its_pages_with_a_model(
    shop: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each lookup and page command of the CLI, by the memory's name, from a directory that
    holds nothing of the source; ``generate-pages`` with a model rewrites what code wrote."""
    cli = partial(_main_output, capsys)
    monkeypatch.chdir(tmp_path)  # ``export`` writes below the shell's directory
    for command, expected in (
        ("read-file shop shop.py --lines 13-13", "    13\tdef total("),
        ("grep shop DEF -i --path *.py --context 1 --limit 2", "shop.py:7:def load(path):"),
        ("grep shop def --count", "shop.py:4"),
        ("grep shop --count -- '-?[0-9]+[.]5'", "data/sales.csv:1"),  # a pattern with a dash
        ("tree shop data --depth 1", "sales.csv"),
        ("outline shop shop.py", "class Report"),
        ("symbol shop total --path shop.py", "shop.py:13-18"),
        ("history shop shop.py --limit 1", "shop.py (+28 -0)\n1 snapshots touch shop.py"),
        ("sql shop 'SELECT count(*) FROM t_1' --limit 1", "\n3\n"),
        ("export shop out --path docs", "exported 1 files"),
        ("coverage shop", "data tables: 1 from 1 files"),
        ("stale-pages shop", "generated pages to write: 0"),
        ("check-memory shop --samples 2", "checked 2 of 4 files"),
        ("search-pages shop 'sales totals' --k 1", "shop/"),
        ("generate-pages shop --model none --max-budget 1 --limit 1",
         "pages written: 0, unchanged: 6"),
    ):
        code, out = cli(*shlex.split(command))
        assert code == 0 and expected in out, (command, out)
    assert (tmp_path / "out" / "docs" / "guide.md").read_text().startswith("# Shop guide\n")
    reply = text_body("SUMMARY: The scripted summary.\n\n## Purpose\nSCRIPTEDFACT")
    with judge_model([reply]) as requests:
        code, out = cli("generate-pages", "shop", "--model", JUDGE)
    assert code == 0 and out.startswith(
        f"pages written: 6, unchanged: 0, deleted: 0, failed: 0, pending: 0\nmodel: {JUDGE}; "
    ), out
    assert len(requests) == 6 and "rewrites them" not in out
    root = MemoryDir(kiss_home() / "memories" / "shop").read("kb-root")
    assert root.summary == "The scripted summary." and "SCRIPTEDFACT" in root.body
    code, out = cli("read-file", "shop", "nope.py")
    assert code == 1 and out.startswith("Error: ")
    # A relative path is a path, also ``..``, which is the name of no memory.
    below = shop / "sub"
    below.mkdir(parents=True)
    monkeypatch.chdir(below)
    code, out = cli("read-file", "..", "todo.txt")
    assert code == 0 and out.rstrip().endswith("     1\trestock"), out


def _run_as_task(
    task: str, script: list[bytes], work_dir: Path, **overrides: Any
) -> tuple[list[str], list[dict[str, Any]]]:
    """Run the SEA on *task* against *script* as a registered task, which is how its tools
    find the run they are charged to (``current_agent``).

    Returns:
        The results of the tool calls of the run, and every request its model received.
    """
    agent = ChatSorcarAgent("knowledge-pages-test")
    run = sea_commands.evaluate_sea([GitExtractKnowledgeSea()], task)
    with registered(agent, "knowledge-pages-test"):
        result, requests = run_sea(
            run, script, work_dir, agent=agent, every_request=True, **overrides
        )
    assert result["success"] is True
    return tool_results([r for r in requests if r.get("tools")][-1]), requests


def test_generate_pages_in_a_run_is_charged_to_it_and_repeats_no_call(
    repo: Path, tmp_path: Path
) -> None:
    """Inside an agent run every page is one call on the model, charged to the run; the pages
    are mirrored and embedded; a second call finds every page current and asks nothing."""
    assert "mode: full" in sea.index_repo(str(repo))
    store = _store(repo)
    wanted = len(pages.plan_pages(store))
    page = text_body("SUMMARY: A scripted page.\n\n## Purpose\nSCRIPTEDFACT", prompt_tokens=25_000)
    generate = {"repo": "ledger", "model": MODEL}
    script = [
        tool_call_body("generate_pages", generate, prompt_tokens=500),
        *[page] * wanted,
        tool_call_body("generate_pages", generate, prompt_tokens=600),
        finish_body("<p>done</p>", prompt_tokens=700),
    ]
    (first, second), requests = _run_as_task(f"update {repo}", script, tmp_path)
    assert wanted > 1 and len(prompts(requests)) == wanted  # the second call asked nothing
    assert first.startswith(
        f"pages written: {wanted}, unchanged: 0, deleted: 0, failed: 0, pending: 0\n"
        f"model: {MODEL}; cost $"
    ), first
    cost = re.search(r"cost \$(\d+\.\d+)", first)
    assert cost is not None and float(cost[1]) > 0  # what the run's own ledger was charged
    mirrored = f"pages mirrored as note blocks: {wanted + 1}; page search index: {wanted} added"
    assert mirrored in first and store.get("note:kb-root") is not None
    assert second.startswith(f"pages written: 0, unchanged: {wanted}, ")
    assert "cost $0.0000" in second and "page search index: 0 added, 0 updated, 0 removed" in second
    root = MemoryDir(_memory_dir(repo)).read("kb-root")
    assert root.summary == "A scripted page." and "SCRIPTEDFACT" in root.body
    assert {entry.model for entry in store.pages()} == {MODEL}


def test_generate_pages_keeps_the_reserve_of_its_run(repo: Path, tmp_path: Path) -> None:
    """The last tenth of a run's budget pays for its report: a reply that must be asked for
    again there is not, which leaves the page to code and says why, and a call made with
    nothing above the reserve writes no page.  A ``--judge`` of the task text that names
    no model stops the calls, as it stops the memory jobs whose model calls these are."""
    sea.index_repo(str(repo))
    one = {"repo": "ledger", "model": MODEL, "limit": 1}
    script = [
        tool_call_body("generate_pages", one, prompt_tokens=500),
        text_body("a reply without its first line", prompt_tokens=50_000),  # not asked again
        tool_call_body("generate_pages", one, prompt_tokens=600),
        finish_body("<p>done</p>", prompt_tokens=700),
    ]
    # The step that calls the tool and the page call leave less than a tenth of this budget.
    budget = (calculate_cost(MODEL, 500, 100) + calculate_cost(MODEL, 50_000, 100)) / 0.92
    (first, second), requests = _run_as_task(
        f"update {repo}", script, tmp_path, max_budget=budget
    )
    assert first.startswith("pages written: 0, unchanged: 0, deleted: 0, failed: 1, pending: ")
    assert re.search(r"\n  kb-[\w-]+: [^\n]*budget", first), first  # the failed page, and why
    assert second.startswith("Error: this run's budget is down to its reserve ($")
    assert len(prompts(requests)) == 1
    (refused, *_), _ = _run_as_task(
        f"update {repo} --judge no-such-model-x", [script[0], script[-1]], tmp_path
    )
    assert refused.startswith("Error: --judge names no known model: no-such-model-x")


def test_curated_pages_record_their_sources_and_go_stale(repo: Path) -> None:
    """A curated page is recorded with the content of the sources it declares: a change of
    one is reported by ``stale_pages`` until the page is written again; the name of a
    generated page is refused; a deleted page leaves no record."""
    sea.index_repo(str(repo))
    body = "# Bank API\n\n`open_account(owner)` creates an account (src/pkg/bank.py:6)."
    written = sea.write_knowledge_page(
        str(repo), "api-bank", body, sources="src/pkg, docs/guide.md, nowhere.py"
    )
    assert written.startswith("Wrote ledger/api-bank.md") and written.endswith(
        "\nWarning: these sources of api-bank name no file of the source and are not tracked: "
        "nowhere.py"
    ), written
    store = _store(repo)
    [entry] = store.pages("curated")
    assert (entry.name, entry.source) == ("api-bank", "src/pkg, docs/guide.md")
    assert "hand-written pages whose sources changed: 0" in sea.stale_pages(str(repo))
    for refused in (
        sea.write_knowledge_page(str(repo), "kb-root", "x"),
        sea.delete_knowledge_page(str(repo), "kb-root"),
    ):
        assert refused.startswith("Error: 'kb-root' is the name of a generated page (kb-*)")
    (repo / "src" / "pkg" / "bank.py").write_text(BANK_PY)
    (repo / "src" / "pkg" / "audit.py").write_text("LOG = []\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "drop withdraw, add audit")
    sea.index_repo(str(repo))
    stale = sea.stale_pages(str(repo))
    assert "hand-written pages whose sources changed: 1\n" in stale
    assert "api-bank: src/pkg/audit.py (added), src/pkg/bank.py (changed)" in stale
    # Written again, with the sources it declared kept, the page is current.
    assert sea.write_knowledge_page(str(repo), "api-bank", body + "\nRevised.").startswith("Wrote")
    assert "hand-written pages whose sources changed: 0" in sea.stale_pages(str(repo))
    assert sea.delete_knowledge_page(str(repo), "api-bank").startswith("Deleted")
    assert store.pages("curated") == []


FAULT = "CREATE TRIGGER fault BEFORE {event} ON {table} WHEN {row} BEGIN {refuse}; END".format
"""The SQL of a trigger that makes the store's database refuse one write: a real failure
between two steps of a tool, made with nothing but SQLite."""


def test_a_page_write_or_delete_cut_short_is_finished_later(repo: Path) -> None:
    """A page, its note block and its record are written one after the other, so a failure
    leaves some of them.  A write says that the page is written and ``index_repo`` adds
    what is missing; a delete removes whatever is left of a page, the page itself last,
    so calling it again finishes it; ``index_repo`` forgets the record of a page that is
    gone and records a page that has none, or whose record is of the sources that an
    earlier text of the page declared."""
    spec = str(repo)
    sea.index_repo(spec)
    store, page = _store(repo), _memory_dir(repo) / "demo.md"
    write = partial(sea.write_knowledge_page, spec, "demo", "# Demo\n\nDEMOFACT", sources="docs")
    delete = partial(sea.delete_knowledge_page, spec, "demo")
    refuse = "SELECT RAISE(ABORT, 'refused by the test')"
    for table, row in (("blocks", "key = 'note:demo'"), ("pages", "name = 'demo'")):
        _store_sql(repo, FAULT(event="INSERT", table=table, row=f"NEW.{row}", refuse=refuse))
        assert write() == (
            "Error: the page is written but its note block or its record of sources is not "
            "(refused by the test); run index_repo to repair it."
        )
        assert "DEMOFACT" in page.read_text() and store.page("demo") is None
        assert (store.get("note:demo") is None) == (table == "blocks")
        _store_sql(repo, "DROP TRIGGER fault")
        sea.index_repo(spec)
        assert store.get("note:demo") is not None
        [entry] = store.pages("curated")
        assert (entry.name, entry.source) == ("demo", "docs")
        # A rewrite with other sources that fails there keeps the record of the earlier ones
        # until ``index_repo`` records the page as it is, so its changes are seen again.
        _store_sql(repo, FAULT(event="INSERT", table=table, row=f"NEW.{row}", refuse=refuse))
        rewrite = sea.write_knowledge_page(spec, "demo", "# Demo\n\nDEMOFACT", sources="src/pkg")
        assert rewrite.startswith("Error: the page is written but")
        assert [entry.source for entry in store.pages("curated")] == ["docs"]
        _store_sql(repo, "DROP TRIGGER fault")
        sea.index_repo(spec)
        assert [entry.source for entry in store.pages("curated")] == ["src/pkg"]
        # The delete that fails leaves the page, and with it something to call again for.
        _store_sql(repo, FAULT(event="DELETE", table=table, row=f"OLD.{row}", refuse=refuse))
        assert delete() == f"Error: the knowledge store of {spec!r} failed: refused by the test"
        assert page.exists() and store.get("note:demo") is not None
        _store_sql(repo, "DROP TRIGGER fault")
        assert delete() == "Deleted ledger/demo."
        assert not page.exists() and store.get("note:demo") is None and store.pages() == []
        assert delete() == "Error: no memory page named 'ledger/demo'."
    # A page whose file went by other means: a delete removes its note and its record ...
    assert write().startswith("Wrote")
    page.unlink()
    assert delete() == "Deleted what was left of ledger/demo (the page itself was gone)."
    assert store.get("note:demo") is None and store.pages() == []
    assert delete() == "Error: no memory page named 'ledger/demo'."
    # ... and so does ``index_repo``, which also records a page that has no record.
    assert write().startswith("Wrote")
    assert store.delete_page("demo")
    sea.index_repo(spec)
    assert [entry.name for entry in store.pages()] == ["demo"]
    page.unlink()
    sea.index_repo(spec)
    assert store.get("note:demo") is None and store.pages() == []
    # The records of the generated pages are not ``index_repo``'s to correct.
    sea.generate_pages(spec, model="none")
    assert store.page("kb-root") is not None
    (_memory_dir(repo) / "kb-root.md").unlink()
    sea.index_repo(spec)
    assert store.page("kb-root") is not None


class _EmbeddingProvider:
    """What the local server of a test answers to ``/embeddings`` as OpenAI does: a vector
    for each input, or the 429 of its rate limit for the requests whose numbers, counted
    from 1 since :meth:`refuse` was last called, are in what it was given."""

    REFUSAL = (
        "Rate limit reached for text-embedding-3-small in organization org-test on tokens per "
        "min (TPM): Limit 1000000, Used 996000, Requested 12000. Please try again in 52ms."
    )

    def __init__(self) -> None:
        self.refuse(())

    def refuse(self, refused: Container[int]) -> None:
        """Refuse the requests to come whose numbers, from 1, are in *refused*."""
        self.refused = refused
        self.asked = 0

    def __call__(self, request: Request) -> Reply:
        self.asked += 1
        if self.asked in self.refused:
            error = {"message": self.REFUSAL, "type": "tokens", "code": "rate_limit_exceeded"}
            # The client waits what the provider asks for, then sends the request once more.
            return Reply(status=429, json_body={"error": error}, headers={"retry-after-ms": "1"})
        texts = request.body["input"]
        vectors = map(vector_index.hashed_embedding, [texts] if isinstance(texts, str) else texts)
        data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)]
        usage = {"prompt_tokens": len(data), "total_tokens": len(data)}
        body = {"object": "list", "model": request.body["model"], "data": data, "usage": usage}
        return Reply(json_body=body)


class _StopOnceWaitedFor(threading.Event):
    """The Stop of a task, pressed the moment the task waits for it: when it pauses."""

    def wait(self, timeout: float | None = None) -> bool:
        self.set()
        return super().wait(timeout)


def test_an_embedding_its_provider_refuses_is_continued_and_fails_no_page_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The embedding of the pages is a step that a later call continues, and its failure is
    not the failure of the call that wrote them.  On this repository (23,786 pages) the
    provider refused one request after 44 minutes, for its rate limit: ``generate_pages``
    raised, its report was lost, and a second call embedded the 4,565 pages left.  A
    failed embedding is now tried again while it adds pages, and for
    ``EMBEDDING_IDLE_ATTEMPTS`` attempts in a row that add none; then the call reports
    its pages and says in its last line how far the index is.  The provider is a local
    server that answers as OpenAI does, the client is the model's own, which sends a
    refused request twice, and each page is a request (``EMBED_BATCH_INPUTS``)."""
    _forget("shop")
    folder = _make_folder(tmp_path)
    provider = _EmbeddingProvider()
    with ScriptedOpenAIServer(provider) as server:
        rows = tuple(
            dataclasses.replace(row, base_url=server.base_url) if row.name == "openai" else row
            for row in model_info.OPENAI_COMPATIBLE_PROVIDERS
        )
        monkeypatch.setattr(model_info, "OPENAI_COMPATIBLE_PROVIDERS", rows)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-local")  # the embedder is the model's then
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, "OPENAI_API_KEY", "sk-local")
        monkeypatch.setattr(vector_index, "EMBED_BATCH_INPUTS", 1)
        monkeypatch.setattr(sea, "EMBEDDING_RETRY_PAUSE", 0.01)
        monkeypatch.setattr(sea, "EMBEDDING_IDLE_ATTEMPTS", 2)
        sea.index_repo(str(folder))  # embeds the lookup page it writes
        # One page is embedded and every later request refused: the attempt that added the
        # page and two that added none (seven requests), then the report of the pages.
        provider.refuse(range(2, 99))
        given_up = sea.generate_pages("shop", model="none")
        assert provider.asked == 7
        assert given_up.startswith(
            "pages written: 6, unchanged: 0, deleted: 0, failed: 0, pending: 0\n"
        ), given_up
        behind = (
            "Warning: the page search index is not up to date (pages in it: 2, page files: 7); "
            "a later generate_pages or page search continues the embedding, and the exact "
            "lookups and the block-store search do not depend on it. Last failure: KISS Error: "
            "Embedding generation failed for model text-embedding-3-small: Error code: 429 - "
            "Rate limit reached for text-embedding-3-small in organization org-test on tokens "
            "per min (TPM): Limit…"
        )
        assert given_up.endswith(
            "\npages mirrored as note blocks: 7; page search index: 1 added\n" + behind
        ), given_up
        # No lookup and no search of the block store asks the provider for anything ...
        provider.refuse(range(1, 99))
        assert "restock" in sea.knowledge_read_file("shop", "todo.txt")
        assert "todo.txt" in sea.knowledge_search("shop", "restock") and provider.asked == 0
        # ... and the check of the page search, whose whole work it is, fails with it.
        assert sea.check_memory("shop", samples=1) == (
            "Error: KISS Error: Embedding generation failed for model text-embedding-3-small: "
            f"Error code: 429 - {provider.REFUSAL}"
        )
        # A Stop of the task ends the pause after the first attempt: the answer is there.
        monkeypatch.setattr(sea, "EMBEDDING_RETRY_PAUSE", 600.0)
        provider.refuse(range(1, 99))
        outer, started = stop_signal.get_thread_stop_event(), time.monotonic()
        stop_signal.set_thread_stop_event(_StopOnceWaitedFor())
        try:
            stopped = sea.generate_pages("shop", model="none")
        finally:
            stop_signal.set_thread_stop_event(outer)
        assert provider.asked == 2 and time.monotonic() - started < 60
        assert stopped.endswith("page search index: 0 added\n" + behind), stopped
        # The next call continues the index: an attempt that adds nothing, one that adds a
        # page, one that adds nothing again (not the second in a row) and one that ends.
        monkeypatch.setattr(sea, "EMBEDDING_RETRY_PAUSE", 0.01)
        provider.refuse({1, 2, 4, 5, 6, 7})
        finished = sea.generate_pages("shop", model="none")
        assert provider.asked == 11
        assert finished.startswith(
            "pages written: 0, unchanged: 6, deleted: 0, failed: 0, pending: 0\n"
        ), finished
        assert finished.endswith(
            "\npages mirrored as note blocks: 7; page search index: 5 added, 0 updated, 0 removed"
        ), finished
        assert "shop/kb-" in sea.search_knowledge_pages("shop", "the total of a region")

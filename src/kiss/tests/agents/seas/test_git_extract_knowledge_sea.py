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
import errno
import io
import os
import re
import shlex
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import yaml

from kiss.agents.seas.git_extract_knowledge import git_extract_knowledge_sea as sea
from kiss.agents.seas.git_extract_knowledge import git_knowledge_index as index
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
from kiss.agents.sorcar.cron_agent import compute_next_run, cron_job, load_jobs, save_jobs
from kiss.agents.sorcar.sea_apply import apply_sea
from kiss.core.config import kiss_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.memoryfield.pages import MemoryDir
from kiss.core.processes import pid_alive
from kiss.core.tool_interrupt import inject_async_exception
from kiss.core.tool_verdict import ALLOW
from kiss.core.utils import rmtree_force
from kiss.tests.agents.seas.conftest import git, run_sea
from kiss.tests.agents.seas.sea_contract import (
    assert_worker_contract,
    system_message,
    tool_names,
    tool_results,
)
from kiss.tests.agents.seas.test_recommendations_sea import _wait_until_asking_for
from kiss.tests.agents.sorcar.local_model_server import (
    finish_body,
    tool_call_body,
)
from kiss.tests.conftest import IS_WINDOWS, posix_only, wait_for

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
    names = [tool.__name__ for tool in agent.tools([])]
    assert names == [
        "index_repo",
        "knowledge_status",
        "knowledge_search",
        "knowledge_read",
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
    assert "{python}" not in prompt and "{module}" not in prompt
    assert f"{shlex.quote(sys.executable)} -m {sea.MODULE} write-page" in prompt
    assert "ABSOLUTE path" in prompt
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
    command = f"{shlex.quote(sys.executable)} -m {sea.MODULE} search {shlex.quote(str(repo))}"
    assert command in lookup.body
    assert str(store.path) in lookup.body and head[:12] in lookup.body
    assert "at 04:00, local time of the machine" in lookup.body
    # The lookup page itself is mirrored as a note block.
    assert store.get(f"note:{sea.LOOKUP_PAGE}") is not None
    assert "curated pages mirrored as note blocks: 1" in report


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
    """Non-repositories, relative paths and commit-less repositories are reported, not raised."""
    assert sea.index_repo(str(tmp_path / "missing")).startswith("Error: ")
    assert "relative path" in sea.index_repo("relative/dir")
    assert "relative path" in sea.index_repo(".")
    plain = tmp_path / "plain"
    plain.mkdir()
    assert "not inside a git work tree" in sea.index_repo(str(plain))
    empty = tmp_path / "empty"
    git(tmp_path, "init", "-q", str(empty))
    assert "has no commits yet" in sea.index_repo(str(empty))
    assert sea.knowledge_status(str(plain)).startswith("Error: ")
    assert sea.knowledge_search(str(plain), "x").startswith("Error: ")
    assert sea.knowledge_read(str(plain), "repo").startswith("Error: ")
    assert sea.list_knowledge_pages(str(plain)).startswith("Error: ")
    assert sea.read_knowledge_page(str(plain), "overview").startswith("Error: ")
    assert sea.search_knowledge_pages(str(plain), "q").startswith("Error: ")
    assert sea.write_knowledge_page(str(plain), "overview", "x").startswith("Error: ")
    assert sea.delete_knowledge_page(str(plain), "overview").startswith("Error: ")
    assert sea.schedule_daily_update(str(plain)).startswith("Error: ")


def test_url_specs_are_cloned_under_kiss_home_and_kept_in_sync(tmp_path: Path) -> None:
    """A clone URL is cloned once, then fetched and reset to the remote's default branch."""
    _forget("ledger-remote")
    origin = _make_repo(tmp_path, "origin-ledger")
    bare = tmp_path / "ledger-remote.git"
    git(tmp_path, "clone", "-q", "--bare", str(origin), str(bare))
    url = bare.as_uri()
    assert index.is_url(url) and index.is_url("git@github.com:o/r.git")
    assert not index.is_url("/x/y")
    checkout = index.resolve_repo(url)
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
    assert index.resolve_repo(url) == checkout
    assert git(checkout, "rev-parse", "HEAD") == git(origin, "rev-parse", "HEAD")
    report = _index(checkout, _store(checkout))
    assert report.mode == "incremental" and report.changed_paths == ["docs/more.md"]

    # Another remote with the same repository name gets its own checkout.
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other = _make_repo(other_dir, "other-origin")
    (other / "ONLY_IN_OTHER").write_text("x\n")
    git(other, "add", "-A")
    git(other, "commit", "-q", "-m", "other")
    other_bare = other_dir / "ledger-remote.git"
    git(other_dir, "clone", "-q", "--bare", str(other), str(other_bare))
    second = index.resolve_repo(other_bare.as_uri())
    assert second != checkout and second.name.startswith("ledger-remote-")
    assert (second / "ONLY_IN_OTHER").exists() and not (checkout / "ONLY_IN_OTHER").exists()
    assert index.resolve_repo(other_bare.as_uri()) == second  # stable on the next call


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


def test_daily_schedule_is_four_in_the_morning_local_time() -> None:
    """The cron scheduler, fed the expression, fires at 04:00 local time, summer or winter.

    The scheduler evaluates cron expressions in the local time of the
    machine it runs on (``cron_agent.compute_next_run``), so the
    expression names the hour directly and follows daylight saving.
    """
    assert sea.daily_update_schedule() == f"0 {sea.DAILY_UPDATE_HOUR} * * *"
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
        assert job["schedule"] == sea.daily_update_schedule() == "0 4 * * *"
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
        # An outdated job for the same repository (another budget here; an
        # older schedule or prompt likewise) is brought up to date in place,
        # not duplicated: it keeps its id.
        updated = sea.schedule_daily_update(str(repo))
        assert updated.startswith(
            f"Updated outdated job {job_id}.\nAlready scheduled: job {job_id} ({name})"
        )
        jobs = [job for job in load_jobs() if job["name"] == name]
        assert [job["id"] for job in jobs] == [job_id]
        # A job in the format of an older version of this SEA (host-local
        # schedule, no model or budget in the directive) is recognised and
        # removed too, while the up-to-date job stays.
        old = yaml.safe_load(
            cron_job(
                "create",
                name=name,
                schedule="0 11 * * *",
                prompt=(
                    "Call the run_agent tool IMMEDIATELY, as your very first action, with "
                    f"these arguments and no others:\n  agent   = {str(_SEA_PATH)!r}\n"
                    f"  task    = {f'update {repo}'!r}\n  timeout = '14400'\nDo not explore."
                ),
            )
        )
        assert [job for job in load_jobs() if job["id"] == old["created"]["id"]]
        again = sea.schedule_daily_update(str(repo))
        assert again.startswith(
            f"Removed outdated job(s) {old['created']['id']}.\nAlready scheduled: job {job_id}"
        )
        assert [job["id"] for job in load_jobs() if job["name"] == name] == [job_id]
        assert f"max_budget = {str(sea.DAILY_UPDATE_BUDGET_USD)!r}" in jobs[0]["prompt"]
        # The unrelated job is untouched.
        assert [job for job in load_jobs() if job["name"] == "unrelated"]
        # A job an older version stored with a budget and a timeout of its
        # own (no run reads them any more) is up to date when its prompt,
        # schedule and model are: it is kept, not replaced.
        stored_jobs = load_jobs()
        for stored in stored_jobs:
            if stored["id"] == job_id:
                stored.update(max_budget=27.0, timeout=300.0)
        save_jobs(stored_jobs)
        kept = sea.schedule_daily_update(str(repo))
        assert kept.startswith(f"Already scheduled: job {job_id} ({name})")
        assert [job["id"] for job in load_jobs() if job["name"] == name] == [job_id]
        # A paused job is reported as paused, not as scheduled to run.
        cron_job("pause", job_id=job_id)
        paused = sea.schedule_daily_update(str(repo))
        assert paused.startswith(f"Paused: job {job_id} ({name})") and "'resume'" in paused
        assert [job["id"] for job in load_jobs() if job["name"] == name] == [job_id]
        # Outdated (an older schedule here), it is updated and stays paused: the job
        # that replaced it used to be a new one, which ran.
        stored_jobs = load_jobs()
        for stored in stored_jobs:
            if stored["id"] == job_id:
                stored.update(schedule="0 11 * * *", next_run_at=1.0)
        save_jobs(stored_jobs)
        before = time.time()
        paused = sea.schedule_daily_update(str(repo))
        assert paused.startswith(f"Updated outdated job {job_id}.\nPaused: job {job_id} ({name})")
        [job] = [job for job in load_jobs() if job["name"] == name]
        assert (job["id"], job["enabled"], job["schedule"]) == (job_id, False, "0 4 * * *")
        next_runs = [compute_next_run("0 4 * * *", now) for now in (before, time.time())]
        assert job["next_run_at"] in next_runs
    finally:
        _remove_cron_jobs_named(name, "unrelated")


def test_a_schedule_change_keeps_a_job_edited_meanwhile_and_never_leaves_none(repo: Path) -> None:
    """The repository's jobs are compared and changed in one hold of the cron store lock, an
    outdated one in place: it was removed by the id it had when the jobs were read, though
    the Schedule panel had made it another job since, and before its replacement was
    stored, which a create the store refused then left out for good.

    The one branch no test reaches is the refusal of the update itself: the schedule is
    this SEA's own, so only a guest of a multi-user machine can be refused the job.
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
        assert updated.startswith(f"Updated outdated job {job_id}.\nAlready scheduled: ")
        assert [job["prompt"] for job in load_jobs() if job["name"] == name] == [wanted["prompt"]]
        # A job under another name that does the wanted work is the one in place: the
        # outdated job goes instead of becoming a second copy that runs the work too.
        wanted = sea.daily_update_job(str(repo), 4.5)
        twin = yaml.safe_load(cron_job(
            "create", name="same work", schedule=wanted["schedule"], prompt=wanted["prompt"]
        ))["created"]["id"]
        assert schedule(max_budget=4.5).startswith(
            f"Job {twin} (same work) does this work.\nRemoved outdated job(s) {job_id}.\n"
            f"Already scheduled: job {twin} "
        )
        doing = [job["id"] for job in load_jobs() if job["prompt"] == wanted["prompt"]]
        assert doing == [twin]
        # A store that cannot be read is an error: nothing of it is compared or saved.
        legacy.write_text("{}")
        assert schedule().startswith("Error: the cron job store cannot be read: ")
    finally:
        legacy.unlink(missing_ok=True)
        _remove_cron_jobs_named(name, "mine now", "same work")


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


def test_lookup_page_commands_run_for_paths_with_spaces(tmp_path: Path) -> None:
    """The quoted shell commands on the lookup page work as written."""
    _forget("space-repo")
    repo = _make_repo(tmp_path, "space repo")
    sea.index_repo(str(repo))
    page = MemoryDir(_memory_dir(repo)).read(sea.LOOKUP_PAGE).body
    command = next(line.strip() for line in page.splitlines() if " status " in line)
    out = _run_cli(tmp_path, shlex.split(command))
    assert out.returncode == 0 and f"repository: {repo}" in out.stdout, out.stderr


def test_cli_in_process_covers_every_subcommand(
    repo: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``main`` maps each sub-command to its tool, prints its text and exits 1 on an error."""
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
    try:
        code, out = cli("schedule", str(repo))
        assert code == 0 and out.startswith("created:")
        scheduled = [job for job in load_jobs() if job["name"] == sea.JOB_NAME_PREFIX + "ledger"]
        assert len(scheduled) == 1
    finally:
        _remove_cron_jobs_named(sea.JOB_NAME_PREFIX + "ledger")
    with pytest.raises(SystemExit):
        sea.main([])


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
        tool_call_body(
            "knowledge_search",
            {"repo": str(repo), "query": "ledger", "kinds": "note"},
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
# up the wait for another process's lock (``GIT_TIMEOUT`` is an hour, ``LOCK_TIMEOUT``
# and the store's ``INIT_LOCK_TIMEOUT`` a minute, and the constants are not patched),
# a git process that cannot be created (a missing executable fails in the child),
# a git that has written everything and is still running a moment later, a finished
# clone that cannot be moved to its place, a page deleted between the listing and the
# reading of one mirror run, and an outdated daily job that was listed and then cannot
# be removed.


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
        clone = partial(index.resolve_repo, f"git://127.0.0.1:{silent.getsockname()[1]}/quiet")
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


def test_runs_sharing_a_store_take_turns(repo: Path) -> None:
    """One index run, one change of the note mirror and one schedule change at a time, across
    processes: interleaved, two index runs left blocks of both checkouts in the store, a
    mirror put back the note of a page deleted meanwhile, and two schedule calls with
    different budgets created two daily jobs."""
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
    used to delete them first, so one that failed left the store without any."""
    assert sea.write_knowledge_page(str(repo), "guide", "# Guide\n\nGUIDEFACT").startswith("Wrote")
    store = _store(repo)
    page = _memory_dir(repo) / "guide.md"
    page.chmod(0)
    try:
        if os.access(page, os.R_OK):
            pytest.skip("this user (root) reads the page whatever its mode")
        with pytest.raises(PermissionError):
            sea.sync_note_blocks(_memory_dir(repo), store)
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
        checkouts = list(pool.map(index.resolve_repo, urls * 2))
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
    staged = index.resolve_repo(_origin(tmp_path / "staged", "twin.cloning", "staged"))
    (staged / "kept").write_text("untracked\n")
    first = index.resolve_repo(_origin(tmp_path / "first", "twin", "first"))
    assert (first.name, staged.name) == ("twin", "twin.cloning")
    assert (staged / "kept").exists() and (staged / "side.txt").read_text() == "staged\n"
    second = _origin(tmp_path / "second", "twin", "second")
    hashed = index.resolve_repo(second)  # ``twin`` is the first one's: ``twin-<hash>``
    assert (hashed / "side.txt").read_text() == "second\n"
    rmtree_force(hashed)  # the objects of a clone are read-only
    third = _origin(tmp_path / "third", hashed.name, "third")  # a repository of that very name
    assert index.resolve_repo(third) == hashed
    with pytest.raises(index.KnowledgeError, match="are checkouts of other repositories"):
        index.resolve_repo(second)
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
    checkouts = [index.resolve_repo("demo://alias") for _ in range(3)]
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
        _wait_until_asking_for(newer, index.index_lock_path(store))
    for run in (older, newer):
        run.join(120)
        assert not run.is_alive()
    head = git(repo, "rev-parse", "HEAD")
    page = MemoryDir(memory_dir).read(sea.LOOKUP_PAGE)
    assert store.get_meta("head") == head and f"Last indexed {head[:12]}" in page.body
    assert f"The memory of the repository `{repo}`" in page.body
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
    checkout = index.resolve_repo(origin.as_uri())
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
        threading.Thread(target=index.resolve_repo, args=(origin.as_uri(),), daemon=True),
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


def test_lookups_before_the_first_index_run_create_no_store(repo: Path) -> None:
    """A search or read of an unindexed repository left an empty store behind, which
    ``knowledge_status`` reported as an index with a blank HEAD and date."""
    assert sea.knowledge_search(str(repo), "ledger") == "No blocks match 'ledger'."
    assert sea.knowledge_read(str(repo), "repo") == "No block with key 'repo'."
    assert sea.delete_knowledge_page(str(repo), "nope").startswith("Error")
    assert not index.store_path(repo).exists()
    assert sea.knowledge_status(str(repo)).startswith("No memory yet")
    # A page written before the first index run has its note: the status says what is missing.
    assert sea.write_knowledge_page(str(repo), "early", "# Early\n\nEARLYFACT").startswith("Wrote")
    status = sea.knowledge_status(str(repo))
    assert "last indexed HEAD: (not indexed yet: run index_repo)" in status
    assert "blocks: 1 (note 1)" in status


def test_tools_report_a_checkout_that_is_gone(tmp_path: Path) -> None:
    """A repository resolved earlier in the process and removed since is an error: the
    page tools raised ``StopIteration`` for it."""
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
        sea.knowledge_status(str(repo)),
        sea.schedule_daily_update(str(repo)),
    ]
    for result in results:
        assert result == f"Error: {repo} is not a git work tree", result

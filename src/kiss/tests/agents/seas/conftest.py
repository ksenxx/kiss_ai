# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Fixtures and helpers shared by the SEA tests."""

from __future__ import annotations

import os
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import yaml

from kiss.agents.seas.autorouter.autorouter_sea import Candidates, tiers_by_cost
from kiss.agents.seas.base.base_sea import BaseSea
from kiss.agents.seas.recommendations.recommendations_sea import recommendations_file
from kiss.agents.seas.write_paper.write_paper_sea import _find_tex_binary
from kiss.agents.sorcar import machines
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.persistence import (
    _add_task,
    _append_chat_event,
    _flush_chat_events,
    _get_db,
    _rw_lock,
    _save_task_result,
)
from kiss.agents.sorcar.sea_commands import SeaRun, evaluate_sea
from kiss.core.config import kiss_home
from kiss.core.models.model_info import (
    delete_custom_model,
    get_available_models,
    save_custom_model,
)
from kiss.core.processes import run_process_group
from kiss.core.user_config import save_config
from kiss.server import agent_state
from kiss.tests.agents.sorcar.conftest import isolated_sea_registry
from kiss.tests.agents.sorcar.local_model_server import (
    MODEL,
    ScriptedHandler,
    finish_body,
    serve,
    tool_call_body,
)

HERMETIC_GIT = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
"""Environment that hides the developer's global and system git config.

Without it a ``~/.gitconfig`` with ``commit.gpgsign = true`` makes every
test commit spawn gpg (and a pinentry that waits for a human), and a
Git for Windows system ``core.autocrlf`` changes which files git
reports as modified.
"""
HERMETIC_GIT_WITH_IDENTITY = {
    **HERMETIC_GIT,
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@t",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@t",
}
"""`HERMETIC_GIT` plus a fixed identity, for commits made by the SEA under test.

The SEA (or a daemon it runs in) spawns ``git commit`` with the process
environment, not through :func:`git`; on a machine without a global
``user.name`` (a fresh CI VM) that fails with "Committer identity
unknown" unless the identity is exported.
"""


def _overrides_git(key: str) -> bool:
    """Whether the environment variable *key* is one a launching shell exports to steer git.

    Each outranks what a disposable repository is given: an identity, config
    (``GIT_CONFIG_COUNT`` entries override the repository's own), the hooks
    ``GIT_TEMPLATE_DIR`` puts into every ``git init``, the repository itself (``GIT_DIR``).
    :func:`git` inherits none of them and :func:`hermetic_git_env` unsets them.
    ``GIT_CEILING_DIRECTORIES`` is not one: the test session sets it, to keep git's search
    for a repository inside the temporary roots.
    """
    return key.startswith("GIT_") and key != "GIT_CEILING_DIRECTORIES"


def runnable_candidates(models: Candidates, tier: str) -> list[str]:
    """Return the models of *models* in cost *tier* whose provider credential is configured."""
    available = set(get_available_models())
    return [model for model, _ in tiers_by_cost(models)[tier] if model in available]


def gate(report: str, name: str) -> str:
    """Return the header line of gate *name* in a paper SEA's *report*."""
    return next(line for line in report.splitlines() if line.startswith(f"{name}: "))


def git(
    repo: Path,
    *args: str,
    env: dict[str, str] | None = None,
    check: bool = True,
    timeout: float = 60,
) -> str:
    """Run ``git *args`` in *repo* under :data:`HERMETIC_GIT` and return its stripped stdout.

    The command leads its own process group (:func:`run_process_group`),
    so a *timeout* kills git together with the editor or hook it is
    waiting on and their children, not git alone.

    Args:
        repo: The working tree (or, for ``init``, any directory).
        *args: The git arguments.
        env: Extra environment variables for this call (``GIT_COMMITTER_DATE`` ...).
        check: Raise :exc:`subprocess.CalledProcessError` on a non-zero exit (default).
        timeout: Seconds after which the call fails with :exc:`subprocess.TimeoutExpired`.
    """
    # What the launching shell exported for git would override the
    # repository's own identity, config and hooks; only *env* may set it.
    inherited = {key: value for key, value in os.environ.items() if not _overrides_git(key)}
    result = run_process_group(
        ["git", "-C", str(repo), *args],
        timeout,
        env={**inherited, **HERMETIC_GIT, **(env or {})},
    )
    if check:
        result.check_returncode()
    return result.stdout.strip()


def init_repo(repo: Path) -> None:
    """Create an empty git repository at *repo*, on branch ``main``, ready to commit in.

    The repository gets its own identity and ``commit.gpgsign = false``
    for the commits the SEA under test makes in it with the process
    environment; the test's own calls go through :func:`git`.
    """
    repo.mkdir(parents=True, exist_ok=True)
    git(repo, "init", "-q", "-b", "main")
    set_test_identity(repo)
    git(repo, "config", "commit.gpgsign", "false")


def set_test_identity(repo: Path) -> None:
    """Give *repo* its own ``user.name`` / ``user.email`` for the commits made in it.

    :func:`git` drops any identity the launching shell exported, so a
    repository the test commits in needs one of its own.
    """
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test User")


def seed_repo(repo: Path) -> None:
    """Create a git repository at *repo* (:func:`init_repo`) with one committed ``seed.txt``."""
    init_repo(repo)
    commit(repo, "seed", {"seed.txt": "seed\n"})


def remote_and_clones(root: Path, *names: str) -> list[Path]:
    """Create a bare ``origin.git`` under *root* with one commit on ``main``; return one
    clone ``root/<name>`` per name, in order."""
    origin = root / "origin.git"
    git(root, "init", "-q", "--bare", "-b", "main", str(origin))
    seed = root / "seed"
    git(root, "clone", "-q", str(origin), str(seed))
    set_test_identity(seed)
    git(seed, "checkout", "-q", "-b", "main")
    commit(seed, "README.md: hello", {"README.md": "hello\n"})
    git(seed, "push", "-q", "origin", "main")
    clones = []
    for name in names:
        clone = root / name
        git(root, "clone", "-q", str(origin), str(clone))
        set_test_identity(clone)
        clones.append(clone)
    return clones


def hermetic_git_env(env: pytest.MonkeyPatch) -> None:
    """Unset what the launching shell exported for git (:func:`_overrides_git`) and export
    :data:`HERMETIC_GIT_WITH_IDENTITY` through *env* for the SEA (or daemon) under test, which
    spawns git with the process environment; *env*'s undo restores both."""
    for key in [key for key in os.environ if _overrides_git(key)]:
        env.delenv(key)
    for key, value in HERMETIC_GIT_WITH_IDENTITY.items():
        env.setenv(key, value)


@pytest.fixture
def reset_registry() -> Iterator[None]:
    """Reset the SEA registry before and after the test so a rescan is honest.

    Also removes any ``SEAS.md`` the test wrote into ``$KISS_HOME`` so
    it cannot shadow bundled commands for later tests.  A test that
    points ``KISS_HOME`` elsewhere requests this after ``monkeypatch``
    so the registry is empty again before the real home comes back.
    """
    with isolated_sea_registry():
        yield


@pytest.fixture
def empty_machines() -> Iterator[None]:
    """Run the test with no registered machine; restore the registry afterwards.

    The machine registry lives in the session-wide ``KISS_HOME``: a test
    that lists or registers machines must not see (or leave behind) the
    ones another test registered.
    """
    previous = machines.load_machines()
    machines.save_machines([])
    yield
    machines.save_machines(previous)


@pytest.fixture
def no_connected_apps() -> Iterator[Path]:
    """Run the test with no third-party app signed in; yield the Brave Search config path.

    The one credential a test can leave behind in the session-wide
    ``KISS_HOME`` is the Brave Search key file: it is removed before the
    test (a test that wants an app connected writes it) and whatever was
    there before is restored afterwards.
    """
    brave = kiss_home() / "third_party_agents" / "brave_search" / "config.json"
    saved = brave.read_text(encoding="utf-8") if brave.exists() else None
    brave.unlink(missing_ok=True)
    yield brave
    if saved is None:
        brave.unlink(missing_ok=True)
    else:
        brave.parent.mkdir(parents=True, exist_ok=True)
        brave.write_text(saved, encoding="utf-8")


@pytest.fixture
def recommendations_path() -> Iterator[Path]:
    """Start and end the test without the stored recommendations file; yield its path.

    The file lives in the session-wide ``KISS_HOME``: a test that wrote
    it and failed before its own clean-up would otherwise leak it into
    the next test reading "the stored recommendations".
    """
    path = recommendations_file()
    path.unlink(missing_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    yield path
    path.unlink(missing_ok=True)


@pytest.fixture
def tex_bin() -> str:
    """Return the directory of the ``pdflatex`` the paper and patent builds find; skip without one.

    The lookup is the builds' own (``PATH``, then TeX Live under
    ``/usr/local/texlive``), so a TeX Live that is not on ``PATH`` still
    runs the test.
    """
    pdflatex = _find_tex_binary("pdflatex", "")
    if not pdflatex or not Path(pdflatex).is_file():
        pytest.skip("pdflatex is not installed")
    return str(Path(pdflatex).parent)


def run_sea(
    run: SeaRun,
    script: list[bytes],
    work_dir: Path,
    *,
    agent: ChatSorcarAgent | None = None,
    max_steps: int = 8,
    every_request: bool = False,
    **overrides: Any,
) -> tuple[Any, list[dict[str, Any]]]:
    """Run *run* (an :func:`evaluate_sea` result) against the scripted local model.

    The agent is configured the way the daemon configures a SEA run: the
    resolved settings (``tool_profile``, ``max_budget``, ``use_web_tools``,
    ``use_memory``) and the five hooks of *run*.  *overrides* are passed to
    :meth:`ChatSorcarAgent.run` last (``tool_profile="bash"``,
    ``is_parallel=False`` ...); *agent* replaces the default one for a
    caller that registers it first.

    Returns:
        The parsed YAML result and the agentic requests (those offering
        tools); with *every_request*, the calls a tool made on the run's
        model as well, in the order the model received them.
    """
    settings = run.settings
    kwargs: dict[str, Any] = {
        "prompt_template": run.prompt,
        "model_name": MODEL,
        "work_dir": str(work_dir),
        "max_steps": max_steps,
        "max_budget": settings.get("max_budget", 1.0),
        "system_prompt_hook": run.system_prompt_hook,
        "tools_hook": run.tools_hook,
        "tool_call_hook": run.tool_call_hook,
        "llm_call_hook": run.llm_call_hook,
        "llm_response_hook": run.llm_response_hook,
        "tool_profile": settings.get("tool_profile", ""),
        "web_tools": settings.get("use_web_tools", False),
        "use_memory": settings.get("use_memory", False),
        "verbose": False,
        **overrides,
    }
    if agent is None:
        agent = ChatSorcarAgent("sea-test")
    with serve(script) as (url, requests):
        result = agent.run(model_config={"base_url": url, "api_key": "local"}, **kwargs)
    return yaml.safe_load(result), [r for r in requests if every_request or r.get("tools")]


@contextmanager
def registered(
    agent: ChatSorcarAgent, task_id: str, **fields: Any
) -> Iterator[agent_state.AgentState]:
    """Register *agent* as the calling thread's running task *task_id* for the block.

    The daemon registers a run under its task thread before starting it
    (``commands.py``); that registration is how a SEA's tools find their
    task through ``current_agent`` (its text, work dir, question callback,
    persisted id).  *fields* fill other :class:`AgentState` fields
    (``tab_id=``, ``is_task_active=``).  The state is unregistered when
    the block ends, however it ends.
    """
    state = agent_state.AgentState(
        task_id, agent=agent, task_thread=threading.current_thread(), **fields
    )
    agent_state.register(state)
    try:
        yield state
    finally:
        agent_state.unregister(task_id, state)


def commit(repo: Path, message: str, files: dict[str, str] | None = None, when: int = 0) -> str:
    """Write *files* (path -> text) into *repo*, commit everything with *message* and return
    the commit sha; *when* (a unix time) sets the committer date.  An empty commit is allowed."""
    for name, text in (files or {}).items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8")
    git(repo, "add", "-A")
    env = {"GIT_COMMITTER_DATE": f"@{when} +0000"} if when else None
    git(repo, "commit", "-q", "--allow-empty", "-m", message, env=env)
    return git(repo, "rev-parse", "HEAD")


def fake_checkout(root: Path, seas: dict[str, str]) -> Path:
    """Lay out a KISS checkout's ``src/kiss/agents/seas`` under *root* and return that folder.

    *seas* maps a SEA name to the source of its ``<name>/<name>_sea.py``;
    rsi7d's editors and miners find the folder through the cwd, so the
    caller also chdirs to *root*.
    """
    folder = root / "src" / "kiss" / "agents" / "seas"
    for name, source in seas.items():
        (folder / name).mkdir(parents=True)
        (folder / name / f"{name}_sea.py").write_text(source, encoding="utf-8")
    return folder


def add_extra(path: Path) -> None:
    """Append a harmless ``extra()`` helper to the module at *path*: a change the gate accepts.

    Args:
        path: The Python file to edit in place.
    """
    path.write_text(path.read_text() + "\n\ndef extra() -> int:\n    return 1\n")


def persist_task(
    prompt: str,
    events: Sequence[dict[str, Any]] = (),
    result: str | None = None,
    *,
    success: bool | None = None,
    timestamp: float | None = None,
    machine: str = "",
    **columns: object,
) -> str:
    """Persist a finished task row with *events* and *result* and return its id.

    The row looks like one the daemon wrote for a one-minute, five-step
    run of ``model-a`` in ``/work/dir`` that cost $0.5; *columns*
    override or extend those payload fields (``sea=``,
    ``parent_task_id=``, ``startTs=`` ...).  *events* are appended and
    flushed through the writer thread.  A *result* of ``None`` leaves
    the row unfinished (no outcome recorded); any other text, the empty
    string included, is saved as the task's result with the outcome
    *success*, as the daemon does for a run that finished with nothing
    to say.  *timestamp* (epoch seconds) backdates the row's
    ``timestamp`` column, which the insert stamps with the current time;
    *machine* makes it a row a history sync copied in from that machine.
    """
    now_ms = int(time.time() * 1000)
    payload: dict[str, object] = {
        "model": "model-a",
        "work_dir": "/work/dir",
        "startTs": now_ms - 60_000,
        "endTs": now_ms,
        "cost": 0.5,
        "steps": 5,
        "tokens": 10_000,
        **columns,
    }
    task_id, _chat = _add_task(prompt, extra=payload)
    for event in events:
        _append_chat_event(event, task_id=task_id)
    _flush_chat_events(task_id)
    if result is not None:
        _save_task_result(result, task_id=task_id, success=success)
    if timestamp is not None or machine:
        db = _get_db()
        with _rw_lock.write_lock():
            db.execute(
                "UPDATE task_history SET timestamp = COALESCE(?, timestamp), machine = ? "
                "WHERE id = ?",
                (timestamp, machine, task_id),
            )
            db.commit()
    return task_id


@pytest.fixture
def empty_history() -> None:
    """Start the test with no rows in the session's shared task history.

    The whole pytest process shares one ``KISS_HOME`` (see the top-level
    ``conftest.py``), so a test that lists "every recent run" would also
    see the rows earlier tests persisted, in whatever order they ran.
    Earlier agent runs also leave ``events`` rows that reference their
    ``task_history`` rows (the foreign key is enforced), so the writer
    thread is drained and the events go first, under the write lock the
    writer also takes.
    """
    _flush_chat_events()
    db = _get_db()
    with _rw_lock.write_lock():
        db.execute("DELETE FROM events")
        db.execute("DELETE FROM task_history")
        db.commit()


@pytest.fixture
def own_temp_dir(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Give the test a temp directory of its own, so the agents' one in it starts empty.

    The session's temp directory is shared by its tests, and on Windows,
    where a pytest process gets no root of its own (the top-level
    ``conftest.py``), by every process of a parallel run: a test that
    emptied ``<kiss-tmp>/rsi7d`` there deleted the files a test of
    another process was working on.  The directory is made beside the
    test's ``tmp_path``, not in it: a fake checkout there must not find
    the agents' files in its ``git status``.

    Returns:
        The directory ``tempfile`` and the test's child processes use.
    """
    temp = tmp_path_factory.mktemp("t")
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    monkeypatch.setenv("TMPDIR", str(temp))
    return temp


JUDGE = "memory-job-judge"
"""The model the memory jobs' checks run on in tests: an endpoint model of :func:`judge_model`."""


@pytest.fixture
def memory_root(tmp_path: Path) -> Iterator[Path]:
    """Point the user's memory at a directory of the test's own; yield it.

    The memory jobs work on every page of the configured memory, and the
    session-wide ``KISS_HOME`` holds the pages other tests wrote.
    """
    save_config({"memory_dir": str(tmp_path / "memories")})
    try:
        yield tmp_path / "memories"
    finally:
        save_config({"memory_dir": ""})


@contextmanager
def judge_model(
    script: list[bytes], handler_base: type[ScriptedHandler] = ScriptedHandler
) -> Iterator[list[dict[str, Any]]]:
    """Serve *script* as the model :data:`JUDGE` for the block; yield the requests it receives."""
    with serve(script, handler_base) as (url, requests):
        assert save_custom_model(JUDGE, endpoint=url, api_key="local") is None
        try:
            yield requests
        finally:
            assert delete_custom_model(JUDGE) is None


def run_memory_job(
    sea: BaseSea, task: str, replies: list[bytes], work_dir: Path, **overrides: Any
) -> tuple[str, list[dict[str, Any]]]:
    """Run the memory job *sea* on *task* as a registered task whose model is scripted.

    The scripted model calls the job's one tool, answers the calls that
    tool makes on the task's model with *replies*, in order, and finishes.

    Returns:
        The report of the job's tool and every request the task's model
        received, in order (:func:`prompts` picks the tool's own calls).
    """
    script = [
        tool_call_body(sea.tools([])[-1].__name__, {}, prompt_tokens=500),
        *replies,
        finish_body("<p>done</p>", prompt_tokens=700),
    ]
    agent = ChatSorcarAgent("memory-job-test")
    with registered(agent, "memory-job-test"):
        result, requests = run_sea(
            evaluate_sea([sea], task), script, work_dir, agent=agent, every_request=True,
            **overrides,
        )
    assert result["success"] is True
    last = next(r for r in reversed(requests) if r.get("tools"))
    report = next(str(m["content"]) for m in last["messages"] if m["role"] == "tool")
    # Without the status footer the agent appends to a tool result.
    return report.split("\n\nSteps:", 1)[0], requests


def prompts(requests: list[dict[str, Any]]) -> list[str]:
    """Return the prompt of each of *requests* that offers no tools: a memory job's own calls."""
    return [str(r["messages"][0]["content"]) for r in requests if not r.get("tools")]

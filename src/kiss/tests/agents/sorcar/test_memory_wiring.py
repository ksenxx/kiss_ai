# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the SorcarAgent persistent-memory wiring.

The ``use_memory`` config flag (on by default, overridable by the
``KISS_USE_MEMORY`` environment variable) gives every SorcarAgent run the
seven ``memory_*`` tools and the ``MEMORY_PROTOCOL`` system-prompt block,
with pages under ``$KISS_HOME/memories``.  Offline tests cover the settings
resolution; live tests run a real agent on ``claude-haiku-4-5`` and
inspect the actual system prompt the run installed on the live model
(``model_config["system_instruction"]``, where KISSAgent.run puts it).
"""

import functools
import json
import os
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas.git_extract_knowledge import git_knowledge_index as knowledge_index
from kiss.agents.seas.git_extract_knowledge.git_knowledge_store import KnowledgeStore
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.sorcar_agent import (
    SorcarAgent,
    _memory_root_for_run,
    _memory_settings,
    _repo_memory_domains,
)
from kiss.core import config as config_module
from kiss.core.memoryfield.index import hashed_embedding
from kiss.core.memoryfield.pages import MemoryDir
from kiss.core.memoryfield.tools import MEMORY_PROTOCOL, MemoryTools
from kiss.tests.agents.seas.conftest import git
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve, tool_call_body

live_api = pytest.mark.live_api
requires_keys = pytest.mark.skipif(
    not (os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("OPENAI_API_KEY")),
    reason="ANTHROPIC_API_KEY and OPENAI_API_KEY needed for live memory wiring tests",
)


def _home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point $KISS_HOME at an isolated per-test directory."""
    home = tmp_path / "kiss-home"
    home.mkdir()
    monkeypatch.setenv("KISS_HOME", str(home))
    monkeypatch.delenv("KISS_USE_MEMORY", raising=False)
    return home


def _write_config(home: Path, cfg: dict[str, Any]) -> None:
    (home / "config.json").write_text(json.dumps(cfg), encoding="utf-8")


class TestMemorySettings:
    def test_default_is_on_with_kiss_home_memories(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        home = _home(monkeypatch, tmp_path)
        enabled, root = _memory_settings()
        assert enabled is True
        assert root == home / "memories"

    def test_config_flag_disables(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        home = _home(monkeypatch, tmp_path)
        _write_config(home, {"use_memory": False})
        enabled, root = _memory_settings()
        assert enabled is False
        assert root == home / "memories"

    def test_config_memory_dir_overrides_root(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        home = _home(monkeypatch, tmp_path)
        _write_config(
            home, {"use_memory": True, "memory_dir": str(tmp_path / "elsewhere")}
        )
        enabled, root = _memory_settings()
        assert enabled is True
        assert root == tmp_path / "elsewhere"

    def test_memory_dir_expands_tilde(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        home = _home(monkeypatch, tmp_path)
        _write_config(home, {"memory_dir": "~/my-memories"})
        _, root = _memory_settings()
        assert root == Path.home() / "my-memories"

    def test_env_var_enables_over_config(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        home = _home(monkeypatch, tmp_path)
        _write_config(home, {"use_memory": False})
        monkeypatch.setenv("KISS_USE_MEMORY", "1")
        assert _memory_settings()[0] is True

    @pytest.mark.parametrize("value", ["0", "false", "No", "OFF"])
    def test_env_var_disables_over_config(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str
    ) -> None:
        home = _home(monkeypatch, tmp_path)
        _write_config(home, {"use_memory": True})
        monkeypatch.setenv("KISS_USE_MEMORY", value)
        assert _memory_settings()[0] is False

    def test_blank_env_var_falls_back_to_config(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        home = _home(monkeypatch, tmp_path)
        _write_config(home, {"use_memory": True})
        monkeypatch.setenv("KISS_USE_MEMORY", "  ")
        assert _memory_settings()[0] is True


class TestMemoryRootForRun:
    """The per-run gates that precede the user's use_memory setting."""

    def _enable(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
        home = _home(monkeypatch, tmp_path)
        _write_config(home, {"use_memory": True})
        return home

    def test_enabled_api_model_gets_memory_root(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        home = self._enable(monkeypatch, tmp_path)
        root = _memory_root_for_run(True, None)
        assert root == home / "memories"

    def test_config_off_yields_none(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        home = _home(monkeypatch, tmp_path)
        _write_config(home, {"use_memory": False})
        assert _memory_root_for_run(True, None) is None

    def test_default_on_yields_memory_root(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        home = _home(monkeypatch, tmp_path)
        root = _memory_root_for_run(True, None)
        assert root == home / "memories"

    def test_append_basic_tools_false_gates(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._enable(monkeypatch, tmp_path)
        assert _memory_root_for_run(False, None) is None

    def test_docker_image_gates(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._enable(monkeypatch, tmp_path)
        assert _memory_root_for_run(True, "python:3.12") is None

    def test_caller_system_instruction_gates(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A caller-supplied system_instruction replaces the composed prompt
        (KISSAgent.run only setdefault-s it), so MEMORY_PROTOCOL would never
        reach the model and the tools must not be registered without it."""
        self._enable(monkeypatch, tmp_path)
        root = _memory_root_for_run(True, None, caller_system_instruction=True
        )
        assert root is None


class TestUseMemoryOverride:
    """The per-run ``use_memory`` override (``SorcarAgent.run``'s new
    parameter, ``kiss.server.sorcar.run``'s ``useMemory`` wire field).

    A boolean override is the caller's per-run choice: it wins over
    both the stored ``use_memory`` setting and the ``KISS_USE_MEMORY``
    environment variable, but never bypasses the hard safety gates.
    ``None`` keeps the ``_memory_settings`` resolution.
    """

    def test_true_overrides_config_off(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        home = _home(monkeypatch, tmp_path)
        _write_config(home, {"use_memory": False})
        root = _memory_root_for_run(True, None, use_memory_override=True
        )
        assert root == home / "memories"

    def test_false_overrides_default_on(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _home(monkeypatch, tmp_path)
        root = _memory_root_for_run(True, None, use_memory_override=False
        )
        assert root is None

    def test_true_overrides_env_disable(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        home = _home(monkeypatch, tmp_path)
        monkeypatch.setenv("KISS_USE_MEMORY", "0")
        root = _memory_root_for_run(True, None, use_memory_override=True
        )
        assert root == home / "memories"

    def test_false_overrides_env_enable(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        home = _home(monkeypatch, tmp_path)
        _write_config(home, {"use_memory": False})
        monkeypatch.setenv("KISS_USE_MEMORY", "1")
        root = _memory_root_for_run(True, None, use_memory_override=False
        )
        assert root is None

    def test_none_falls_back_to_config(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        home = _home(monkeypatch, tmp_path)
        _write_config(home, {"use_memory": False})
        assert (
            _memory_root_for_run(True, None, use_memory_override=None
            )
            is None
        )
        _write_config(home, {"use_memory": True})
        assert (
            _memory_root_for_run(True, None, use_memory_override=None
            )
            == home / "memories"
        )

    def test_true_never_bypasses_hard_gates(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """An explicit True stays gated: stripped basic tools, a profile
        without memory tools, Docker, and a caller system_instruction all
        keep the run memory-free."""
        _home(monkeypatch, tmp_path)
        gated = [
            _memory_root_for_run(False, None, use_memory_override=True
            ),
            _memory_root_for_run(True, None, use_memory_override=True, profile_has_memory=False),
            _memory_root_for_run(True, "python:3.12", use_memory_override=True,
            ),
            _memory_root_for_run(
                True, None,
                caller_system_instruction=True, use_memory_override=True,
            ),
        ]
        assert gated == [None, None, None, None]


def _git_repo(path: Path) -> None:
    """Turn *path* into a git repository with one commit (worktrees need a HEAD)."""
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "-q")
    (path / "README.md").write_text("hello\n")
    git(path, "add", "README.md")
    git(path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")


def _index_folder(folder: Path) -> None:
    """Index the plain folder *folder* as ``/git_extract_knowledge`` does."""
    source = knowledge_index.resolve_source(str(folder))
    assert source.kind == "folder"
    store = KnowledgeStore(source.memory_dir / knowledge_index.STORE_NAME)
    with knowledge_index.index_lock(store):
        knowledge_index.index_source(source, store)


def _record_memory(
    agent: SorcarAgent, seen: list[tuple[Any, str]], messages: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """``llm_call_hook``: record the memory tools and the system prompt of *agent*'s live run.

    The run's end clears its memory tools; its executor's model carries the
    system prompt as ``model_config["system_instruction"]``.
    """
    executor = agent._current_executor
    assert executor is not None
    config = executor.model.model_config
    seen.append((agent._memory_tools, str(config.get("system_instruction", ""))))
    return messages


def _memory_of_run(url: str, **run_kwargs: Any) -> tuple[Any, str]:
    """Run a SorcarAgent against the scripted model at *url*.

    Returns:
        The run's ``MemoryTools`` and the system prompt of its model.
    """
    agent = SorcarAgent("repo-memory")
    seen: list[tuple[Any, str]] = []
    agent.run(
        model_name=MODEL, prompt_template="x", web_tools=False, is_parallel=False,
        verbose=False, model_config={"base_url": url, "api_key": "local"},
        llm_call_hook=functools.partial(_record_memory, agent, seen), **run_kwargs,
    )
    return seen[0]


class TestRepoMemoryDomains:
    """``_repo_memory_domains`` names the repository memory after the main checkout."""

    def test_main_checkout_sub_directory_and_worktree_share_one_memory(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "My_Project.v2"
        _git_repo(repo)
        (repo / "src").mkdir()
        worktree = tmp_path / "wt"
        git(repo, "worktree", "add", "-q", str(worktree), "-b", "feature")
        expected = {"my-project-v2": f"memory of the repository {repo.resolve()}"}
        assert _repo_memory_domains(str(repo)) == expected
        assert _repo_memory_domains(str(repo / "src")) == expected
        assert _repo_memory_domains(str(worktree)) == expected
        # A work dir the run has yet to create inside the repo counts as inside it.
        assert _repo_memory_domains(str(repo / "new" / "deeper")) == expected

    def test_no_repository_means_no_domain_memory(self, tmp_path: Path) -> None:
        plain = tmp_path / "plain"
        plain.mkdir()
        assert _repo_memory_domains(str(plain)) == {}
        assert _repo_memory_domains(str(tmp_path / "missing" / "too")) == {}
        bare = tmp_path / "bare.git"
        git(tmp_path, "init", "-q", "--bare", str(bare))
        assert _repo_memory_domains(str(bare)) == {}

    def test_a_plain_folder_attaches_the_memory_of_the_nearest_indexed_folder(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Outside a repository, the folder ``/git_extract_knowledge`` indexed that is the
        work dir or the nearest above it names the memory; a repository inside such a
        folder keeps its own."""
        home = _home(monkeypatch, tmp_path)
        outer = tmp_path / "Field Notes"
        inner = outer / "2026" / "trip"
        inner.mkdir(parents=True)
        (inner / "day1.md").write_text("# Day 1\n")
        assert _repo_memory_domains(str(inner)) == {}

        _index_folder(outer)
        expected = {"field-notes": f"memory of the folder {outer.resolve()}"}
        assert _repo_memory_domains(str(outer)) == expected
        assert _repo_memory_domains(str(inner / "not" / "yet")) == expected
        assert _repo_memory_domains(str(tmp_path)) == {}

        _index_folder(inner)
        assert _repo_memory_domains(str(inner)) == {
            "trip": f"memory of the folder {inner.resolve()}"
        }
        assert _repo_memory_domains(str(outer / "2026")) == expected

        repo = outer / "code"
        _git_repo(repo)
        assert _repo_memory_domains(str(repo)) == {
            "code": f"memory of the repository {repo.resolve()}"
        }

        # An entry that names no folder memory attaches none: the root of the file
        # system, a name that no memory can have.
        (home / "knowledge" / "folders.json").write_text(
            json.dumps({"/": "everything", str(inner.resolve()): "Not A Name"})
        )
        assert _repo_memory_domains(str(inner)) == {}

    def test_submodules_and_separate_git_dirs_are_named_after_their_checkout(
        self, tmp_path: Path
    ) -> None:
        """When the common dir is not ``<checkout>/.git``, ``--show-toplevel`` decides."""
        upstream = tmp_path / "upstream"
        _git_repo(upstream)
        superproject = tmp_path / "superproject"
        _git_repo(superproject)
        for sub in ("sub-one", "sub-two"):
            git(
                superproject, "-c", "protocol.file.allow=always", "submodule", "add", "-q",
                str(upstream), sub, env={"GIT_ALLOW_PROTOCOL": "file"},
            )
        assert _repo_memory_domains(str(superproject / "sub-one")) == {
            "sub-one": f"memory of the repository {(superproject / 'sub-one').resolve()}"
        }
        assert _repo_memory_domains(str(superproject / "sub-two")) == {
            "sub-two": f"memory of the repository {(superproject / 'sub-two').resolve()}"
        }
        checkout = tmp_path / "project-one"
        (tmp_path / "meta").mkdir()
        git(
            tmp_path, "init", "-q", "--separate-git-dir", str(tmp_path / "meta" / "one.git"),
            str(checkout),
        )
        assert _repo_memory_domains(str(checkout)) == {
            "project-one": f"memory of the repository {checkout.resolve()}"
        }

    def test_a_repository_named_general_gets_a_non_reserved_memory_name(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "General"
        _git_repo(repo)
        domains = _repo_memory_domains(str(repo))
        assert domains == {"general-repo": f"memory of the repository {repo.resolve()}"}
        MemoryTools(tmp_path / "memory", embed=hashed_embedding, domains=domains)

    def test_run_attaches_the_repository_memory_of_the_work_dir(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A run whose work_dir is a repo gets `MemoryTools` with that repo's domain
        and a system prompt that names it; a run outside any repo gets neither."""
        home = _home(monkeypatch, tmp_path)
        _write_config(home, {"use_memory": True, "classify_tasks": False})
        repo = tmp_path / "kissy"
        _git_repo(repo)
        plain = tmp_path / "plain"
        plain.mkdir()
        with serve([finish_body("<p>done</p>")]) as (url, _):
            tools, system = _memory_of_run(url, work_dir=str(repo))
            assert tools is not None
            assert tools.memory.root == home / "memories"
            assert tools.domains == {"kissy": f"memory of the repository {repo.resolve()}"}
            assert tools.indexes["kissy"].memory.root == home / "memories" / "kissy"
            assert MEMORY_PROTOCOL in system
            assert f"- `kissy/`: memory of the repository {repo.resolve()}" in system

            tools, system = _memory_of_run(url, work_dir=str(plain))
            assert tools.domains == {}
            assert MEMORY_PROTOCOL in system
            assert "Domain memories:" not in system

            # A work dir the run will create inside the repo, and the default
            # work dir (the current directory, where the run executes) when it
            # is the repo, both attach it.  artifact_dir/kiss_workdir is not the
            # run's directory and must not decide the domain: it points outside
            # the repo.
            tools, _ = _memory_of_run(url, work_dir=str(repo / "not" / "yet"))
            assert list(tools.domains) == ["kissy"]
            monkeypatch.setattr(config_module, "_artifact_dir", str(plain / "artifacts"))
            monkeypatch.chdir(repo)
            tools, _ = _memory_of_run(url)
            assert list(tools.domains) == ["kissy"]


def test_a_page_written_during_a_task_names_the_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The scripted model writes a page; the page carries the id of the task's history row."""
    home = _home(monkeypatch, tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    work = tmp_path / "work"
    work.mkdir()
    write = tool_call_body(
        "memory_write",
        {
            "name": "pool-fix",
            "content": "Sessions are returned to the pool on timeout now.",
            "sources": "src/pool.py",
        },
        prompt_tokens=500,
    )
    agent = ChatSorcarAgent("provenance")
    with serve([write, finish_body("<p>done</p>")]) as (url, _):
        agent.run(
            prompt_template="Record how the pool exhaustion was fixed",
            model_name=MODEL,
            work_dir=str(work),
            model_config={"base_url": url, "api_key": "local"},
            use_memory=True,
            verbose=False,
        )
    frontmatter = MemoryDir(home / "memories").read("pool-fix").frontmatter
    assert agent.last_task_id and frontmatter["task"] == agent.last_task_id
    assert frontmatter["writer"] == "agent" and frontmatter["sources"] == "src/pool.py"
    assert "2026" <= frontmatter["verified"] <= frontmatter["updated"]


def _run_capturing_system_prompt(
    agent: SorcarAgent,
    prompt: str,
    work_dir: Path,
    append_basic_tools: bool = True,
) -> tuple[str, str]:
    """Run *agent* on *prompt* with claude-haiku-4-5, returning (result, system prompt).

    The composed system prompt is captured from the run's live executor
    session through the documented ``llm_call_hook`` extension point: the
    hook fires on the executor while it is current, and
    ``RelentlessAgent`` exposes that executor as ``_current_executor``,
    whose model carries the system prompt out-of-band in
    ``model_config["system_instruction"]``.
    """
    seen_prompts: list[str] = []

    def hook(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        executor = getattr(agent, "_current_executor", None)
        model = getattr(executor, "model", None)
        config = getattr(model, "model_config", None) or {}
        seen_prompts.append(str(config.get("system_instruction", "")))
        return messages

    result = agent.run(
        model_name="claude-haiku-4-5",
        prompt_template=prompt,
        work_dir=str(work_dir),
        web_tools=False,
        is_parallel=False,
        max_steps=10,
        verbose=False,
        append_basic_tools=append_basic_tools,
        llm_call_hook=hook,
    )
    return result, "\n".join(seen_prompts)


@live_api
@requires_keys
class TestMemoryWiringLive:
    def test_memory_on_stores_page_and_recalls_in_new_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        home = _home(monkeypatch, tmp_path)
        _write_config(home, {"use_memory": True, "classify_tasks": False})
        work = tmp_path / "work"
        work.mkdir()

        writer = SorcarAgent("memory-writer")
        _, system = _run_capturing_system_prompt(
            writer,
            "Store this durable fact in your persistent memory (one page, name it "
            "yourself), then finish: the internal artifact registry for project "
            "Heron is at registry.heron.internal:7481. Do not do anything else.",
            work,
        )
        assert MEMORY_PROTOCOL in system
        pages = list((home / "memories").glob("*.md"))
        assert pages, "agent wrote no memory page"
        assert any("7481" in p.read_text(encoding="utf-8") for p in pages)

        reader = SorcarAgent("memory-reader")
        result, _ = _run_capturing_system_prompt(
            reader,
            "Answer from your persistent memory: on which host and port is the "
            "project Heron artifact registry? Search memory first, then finish "
            "with the answer in the summary.",
            work,
        )
        assert "7481" in result

    def test_memory_off_when_disabled(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        home = _home(monkeypatch, tmp_path)
        _write_config(home, {"use_memory": False, "classify_tasks": False})
        work = tmp_path / "work"
        work.mkdir()
        agent = SorcarAgent("memory-off")
        result, system = _run_capturing_system_prompt(
            agent,
            "If a tool named memory_search is available to you, finish with the "
            "summary HAVE-MEMORY; otherwise finish with the summary NO-MEMORY. "
            "Do not call any other tool.",
            work,
        )
        assert MEMORY_PROTOCOL not in system
        assert "NO-MEMORY" in result
        assert not (home / "memories").exists()

    def test_caller_system_instruction_disables_memory(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A run whose model_config carries its own system_instruction gets
        neither MEMORY_PROTOCOL (which that instruction suppresses) nor the
        memory_* tools, even though memory is on by default."""
        home = _home(monkeypatch, tmp_path)
        _write_config(home, {"classify_tasks": False})
        work = tmp_path / "work"
        work.mkdir()
        agent = SorcarAgent("memory-caller-prompt")
        result = agent.run(
            model_name="claude-haiku-4-5",
            prompt_template=(
                "If a tool named memory_search is available to you, finish with "
                "the summary HAVE-MEMORY; otherwise finish with the summary "
                "NO-MEMORY. Do not call any other tool."
            ),
            model_config={
                "system_instruction": "Follow the user's instructions exactly."
            },
            work_dir=str(work),
            web_tools=False,
            is_parallel=False,
            max_steps=10,
            verbose=False,
        )
        assert "NO-MEMORY" in result
        assert not (home / "memories").exists()

    def test_append_basic_tools_false_disables_memory(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        home = _home(monkeypatch, tmp_path)
        _write_config(home, {"use_memory": True, "classify_tasks": False})
        work = tmp_path / "work"
        work.mkdir()
        agent = SorcarAgent("memory-stripped")
        _, system = _run_capturing_system_prompt(
            agent,
            "Call finish immediately with success=True and summary 'done'.",
            work,
            append_basic_tools=False,
        )
        assert MEMORY_PROTOCOL not in system
        assert not (home / "memories").exists()

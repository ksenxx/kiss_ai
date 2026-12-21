# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The prompt-cache levers of ``KISS_CACHE_LEVERS``, as the provider bills them.

Real ``ChatSorcarAgent`` tasks run against the scripted local Messages
server, and the requests they send are priced by the stand-in for the
provider's prompt cache (:class:`PromptCache`): a task reads from the
cache what an earlier task left at one of its breakpoints and writes the
rest.  No test doubles.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.core import config as config_module
from kiss.core.config import DEFAULT_CONFIG, Config
from kiss.tests.core import local_anthropic_server as anthropic_server
from kiss.tests.core.local_anthropic_provider import PromptCache, prompt_tokens

LEVERS = {
    "order": "cache_prompt_order",
    "prefix": "cache_prefix_breakpoint",
    "pings": "cache_gateway_pings",
    "ttl": "cache_long_prefix",
    "stub": "cache_bulk_stubbing",
    "summary": "cache_small_model_summaries",
    "payback": "cache_capped_payback_floor",
}
AGENTS_MD = "Standing instruction from the user's AGENTS.md: answer in haiku."
CACHED = {"type": "ephemeral"}


@pytest.mark.parametrize(
    ("value", "on"),
    [
        (None, {"order", "prefix", "pings", "payback"}),
        ("", {"order", "prefix", "pings", "payback"}),
        ("all", set(LEVERS)),
        ("1", set(LEVERS)),
        ("none", set()),
        ("0", set()),
        (" TTL , stub ", {"ttl", "stub"}),
    ],
)
def test_one_variable_lists_the_levers_that_are_on(
    monkeypatch: pytest.MonkeyPatch, value: str | None, on: set[str]
) -> None:
    """Unset, each lever has its default; ``all`` and ``none`` are the arms of an A/B."""
    if value is None:
        monkeypatch.delenv("KISS_CACHE_LEVERS", raising=False)
    else:
        monkeypatch.setenv("KISS_CACHE_LEVERS", value)
    config = Config()
    assert {name for name, field in LEVERS.items() if getattr(config, field)} == on


@pytest.fixture
def agents_md() -> Iterator[Path]:
    """The user's ``AGENTS.md`` under the test ``KISS_HOME``, present for the test only."""
    path = config_module.agents_md_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(AGENTS_MD + "\n", encoding="utf-8")
    yield path
    path.unlink(missing_ok=True)


def _task_request(
    monkeypatch: pytest.MonkeyPatch, work_dir: Path, editor_file: str
) -> dict[str, Any]:
    """Run a one-call task in *work_dir* with *editor_file* open; return the request it sent."""
    work_dir.mkdir()
    script = [
        anthropic_server.tool_use_message(
            "finish", {"success": True, "summary_in_html": "<p>ok</p>"}, 20_000, "toolu_1"
        )
    ]
    with anthropic_server.serve(script) as (url, requests):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
        ChatSorcarAgent(f"cache-levers-{work_dir.name}").run(
            prompt_template="Say ok.",
            model_name=anthropic_server.MODEL,
            work_dir=str(work_dir),
            max_steps=3,
            max_budget=1.0,
            web_tools=False,
            use_memory=False,
            current_editor_file=editor_file,
            verbose=False,
        )
    (request,) = [r for r in requests if r.get("tools")]
    return request


def _second_task_usage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    """Run two tasks that differ in work dir and open file; price the second after the first.

    Returns:
        The two requests and the usage the provider bills for the second.
    """
    first = _task_request(monkeypatch, tmp_path / "one", "/src/one.py")
    second = _task_request(monkeypatch, tmp_path / "two", "/src/a  b/two.py")
    cache = PromptCache()
    cache.usage(first)
    return first, second, cache.usage(second)


def test_order_lever_keeps_what_tasks_share_in_front_of_what_they_do_not(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, agents_md: Path
) -> None:
    """The second task reads the framework's prompt and ``AGENTS.md`` and writes its own tail."""
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_prompt_order", True)
    first, second, usage = _second_task_usage(monkeypatch, tmp_path)
    framework, user, tail = second["system"]
    assert first["system"][:2] == [framework, user], "what the two tasks share is the same bytes"
    assert framework["cache_control"] == user["cache_control"] == CACHED
    assert AGENTS_MD not in framework["text"], "another user's tasks read the framework block"
    assert user["text"].index(AGENTS_MD) < user["text"].index("# MOST IMPORTANT INSTRUCTIONS")
    assert "cache_control" not in tail
    lines = ("- Work dir:", "# Task Settings", "\n- File open in the editor: /src/a  b/two.py\n")
    work_dir, settings, editor = (tail["text"].index(line) for line in lines)
    assert work_dir < settings < editor
    assert "/src/" not in framework["text"] + user["text"]
    shared = {"tools": second["tools"], "system": [framework, user], "messages": []}
    assert usage["cache_read_input_tokens"] == prompt_tokens(shared)
    per_task = prompt_tokens(second) - prompt_tokens(shared)
    assert usage["cache_creation_input_tokens"] == per_task < 0.1 * prompt_tokens(shared)


def test_without_the_order_lever_every_task_writes_the_whole_prompt_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, agents_md: Path
) -> None:
    """The prompt as it was built before the lever: the open file is in the block tasks share."""
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_prompt_order", False)
    _first, second, usage = _second_task_usage(monkeypatch, tmp_path)
    shared, tail = second["system"]
    assert shared["cache_control"] == CACHED
    assert "- The path of the file open in the editor is /src/a  b/two.py" in shared["text"]
    assert tail["text"].rstrip().endswith(AGENTS_MD), "after Task Settings, in no cache block"
    assert "File open in the editor" not in tail["text"]
    assert usage["cache_read_input_tokens"] == 0
    assert usage["cache_creation_input_tokens"] == prompt_tokens(second)

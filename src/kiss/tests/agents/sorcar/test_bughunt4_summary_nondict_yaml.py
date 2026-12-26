# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""ChatSorcarAgent.run must persist a readable result for every YAML shape.

Bughunt 4: when the agent result string fails to parse as YAML, ``run()``
falls back to persisting ``result[:500]``.  But when the result parsed
successfully as a *non-dict* YAML document (a plain string, a list, a
number), the summary stayed ``""`` and an empty result was persisted to
task history, inconsistent with the parse-failure fallback.

Bughunt 5: ``run`` extracts ``result_yaml.get("summary", "")`` and passes
it to ``_save_task_result`` in its ``finally`` block.  LLMs routinely
emit a YAML *list* (or nested dict) under ``summary``; before the fix the
value reached sqlite parameter binding, which raised
``sqlite3.ProgrammingError`` from the ``finally`` block, replacing the
task's return value with an exception and skipping ``_save_task_extra``.

Normal results run through the real agent against a local scripted model.
Malformed legacy results exercise the actual parser and SQLite persistence
boundary: the current finish tool cannot produce those old result shapes.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from kiss.agents.sorcar import persistence as th
from kiss.agents.sorcar.chat_sorcar_agent import (
    ChatSorcarAgent,
    _parse_result,
    _result_summary_text,
)
from kiss.tests.agents.sorcar.conftest import TempDbTestBase
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve
from kiss.tests.persistence_helpers import redirect_db, restore_db


@pytest.fixture(autouse=True)
def history(tmp_path: Path) -> Iterator[None]:
    """Exercise the shared teardown with an already-live owner in the previous home."""
    saved = redirect_db(tmp_path / "previous")
    try:
        token = th._process_owner_token()
        previous = (th._DB_PATH, th._KISS_DIR, th._owner_state)
        case = TempDbTestBase()
        case.setup_method()
        try:
            yield
        finally:
            writer = th._event_writer_thread
            owner = th._owner_state
            case.teardown_method()
            assert (th._DB_PATH, th._KISS_DIR, th._owner_state) == previous
            assert th._owner_is_alive(token)
            assert th._process_owner_token() == token
            assert writer is not None and not writer.is_alive()
            assert th._event_writer_thread is None
            assert owner is not None and owner[2].closed
            assert not (Path(owner[0]) / f"{owner[1]}.lock").exists()
            assert not Path(case.tmpdir).exists()
    finally:
        restore_db(saved)


def _persist_legacy_result(agent_result: str) -> str:
    """Parse and save an old result through the same boundaries as ChatSorcarAgent.run."""
    task, _ = th._add_task("my task", "bughunt-summary")
    th._append_chat_event({"type": "text", "text": agent_result}, task_id=task)
    summary = _result_summary_text(agent_result, _parse_result(agent_result))
    th._save_task_result(result=summary, task_id=task)
    context = th._load_chat_context("bughunt-summary")
    assert context, "task was not persisted at all"
    return str(context[-1].get("result") or "")


def test_plain_string_result_persists_text() -> None:
    """A plain-string result (valid non-dict YAML) must be persisted."""
    result = _persist_legacy_result(
        "all done as a plain string",
    )
    assert result == "all done as a plain string"


def test_yaml_list_result_persists_text() -> None:
    """A YAML-list result (valid non-dict YAML) must be persisted."""
    result = _persist_legacy_result("- alpha\n- beta\n")
    assert result == "- alpha\n- beta\n"


def test_dict_result_still_uses_summary_key(tmp_path: Path) -> None:
    """Regression guard: dict results keep persisting the summary value."""
    with serve([finish_body("<p>the summary</p>")]) as (url, requests):
        agent = ChatSorcarAgent("bughunt-summary")
        result = agent.run(
            prompt_template="my task", model_name=MODEL,
            model_config={"base_url": url, "api_key": "test-key"},
            work_dir=str(tmp_path), tools=[], append_basic_tools=False,
            use_memory=False, web_tools=False, verbose=False, max_steps=2,
        )
    assert len(requests) == 1
    assert yaml.safe_load(result)["summary"] == "<p>the summary</p>"
    context = th._load_chat_context(agent.chat_id)
    assert context and context[-1]["result"] == "<p>the summary</p>"


def test_list_summary_does_not_crash_and_persists_text() -> None:
    """``summary:`` holding a YAML list must persist as text, not raise."""
    persisted = _persist_legacy_result(
        "success: true\nsummary:\n  - item one\n  - item two\n",
    )
    assert "item one" in persisted and "item two" in persisted


def test_dict_summary_does_not_crash_and_persists_text() -> None:
    """``summary:`` holding a nested mapping must persist as text."""
    persisted = _persist_legacy_result(
        "success: true\nsummary:\n  outcome: fixed\n  files: 3\n",
    )
    assert "outcome" in persisted and "fixed" in persisted


def test_none_summary_persists_empty_string() -> None:
    """``summary:`` with no value (None) must persist '' without crashing."""
    persisted = _persist_legacy_result(
        "success: true\nsummary:\n",
    )
    assert persisted == ""

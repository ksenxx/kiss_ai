# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for remaining uncovered branches in sorcar/ and server/ modules.

No mocks, patches, fakes, or test doubles. All tests use real objects.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from kiss.agents.sorcar import persistence as th
from kiss.agents.sorcar import web_use_tool as wut
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.agents.sorcar.useful_tools import (
    _stop_monitor,
    _truncate_output,
)
from kiss.agents.sorcar.web_use_tool import WebUseTool
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.models.model import Attachment
from kiss.tests.agents.sorcar.conftest import TempDbTestBase
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve


class TestPersistenceBranches(TempDbTestBase):
    """Cover remaining branches in persistence.py."""

    def test_chat_context_text_cache_hits_and_invalidates(self) -> None:
        """_load_chat_context_text caches and is invalidated by writes."""
        th._invalidate_chat_context_cache()
        task_id, chat_id = th._add_task("alpha_one")
        th._save_task_result("result_one_text", task_id=task_id)
        first = th._load_chat_context_text(chat_id)
        assert "alpha_one" in first
        assert "result_one_text" in first

        db = th._get_db()
        db.execute(
            "UPDATE task_history SET result = ? WHERE id = ?",
            ("SECRET_NEW_RESULT", task_id),
        )
        db.commit()
        cached = th._load_chat_context_text(chat_id)
        assert cached == first
        assert "SECRET_NEW_RESULT" not in cached

        th._invalidate_chat_context_cache(chat_id)
        refreshed = th._load_chat_context_text(chat_id)
        assert "SECRET_NEW_RESULT" in refreshed
        assert "result_one_text" not in refreshed

        th._save_task_result("AUTO_INVALIDATED", task_id=task_id)
        after_save = th._load_chat_context_text(chat_id)
        assert "AUTO_INVALIDATED" in after_save

        th._add_task("brand_new_task_added", chat_id=chat_id)
        after_add = th._load_chat_context_text(chat_id)
        assert "brand_new_task_added" in after_add
        assert "AUTO_INVALIDATED" in after_add

    def test_chat_context_text_cache_clear_all(self) -> None:
        """_invalidate_chat_context_cache() with no arg clears every entry."""
        th._invalidate_chat_context_cache()
        _, chat_a = th._add_task("aa_one")
        _, chat_b = th._add_task("bb_one")
        text_a = th._load_chat_context_text(chat_a)
        text_b = th._load_chat_context_text(chat_b)
        assert "aa_one" in text_a
        assert "bb_one" in text_b
        db = th._get_db()
        db.execute(
            "UPDATE task_history SET task = 'mut_aa' WHERE chat_id = ?",
            (chat_a,),
        )
        db.execute(
            "UPDATE task_history SET task = 'mut_bb' WHERE chat_id = ?",
            (chat_b,),
        )
        db.commit()
        assert "mut_aa" not in th._load_chat_context_text(chat_a)
        assert "mut_bb" not in th._load_chat_context_text(chat_b)
        th._invalidate_chat_context_cache()
        assert "mut_aa" in th._load_chat_context_text(chat_a)
        assert "mut_bb" in th._load_chat_context_text(chat_b)

    def test_chat_context_text_cache_empty_chat_id(self) -> None:
        """_load_chat_context_text returns '' for empty chat_id."""
        assert th._load_chat_context_text("") == ""

    def test_load_chat_events_bad_json(self) -> None:
        """_load_chat_events_by_task_id handles corrupt event_json gracefully."""
        db = th._get_db()
        task_id, _ = th._add_task("corrupt-event-test", chat_id="corrupt_test")
        import time as _time
        now = _time.time()
        db.execute(
            "INSERT INTO events (task_id, seq, event_json, timestamp) VALUES (?, ?, ?, ?)",
            (task_id, 0, "NOT VALID JSON {{{", now),
        )
        db.execute(
            "INSERT INTO events (task_id, seq, event_json, timestamp) VALUES (?, ?, ?, ?)",
            (task_id, 1, json.dumps({"type": "ok"}), now),
        )
        db.commit()
        result = th._load_chat_events_by_task_id(task_id)
        assert result is not None
        events = result["events"]
        assert isinstance(events, list)
        assert len(events) == 1
        assert events[0]["type"] == "ok"


class TestUsefulToolsBranches:
    """Cover remaining branches in useful_tools.py."""

    def test_truncate_output_zero_tail(self) -> None:
        """_truncate_output when max_chars exactly equals worst_msg length, tail=0 (line 33)."""
        output = "A" * 200
        worst_msg = f"\n\n... [truncated {len(output)} chars] ...\n\n"
        max_chars = len(worst_msg)
        result = _truncate_output(output, max_chars)
        assert "truncated" in result
        assert not result.endswith("A")

    def test_stop_monitor_exits_when_done(self) -> None:
        """_stop_monitor exits cleanly when done is set (line 207 exit branch)."""
        stop = threading.Event()
        done = threading.Event()
        process = subprocess.Popen(
            [sys.executable, "-c", "pass"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )
        try:
            process.wait(timeout=30)
        finally:
            process.kill()
            process.wait()
        done.set()
        t = threading.Thread(target=_stop_monitor, args=([stop], process, done), daemon=True)
        t.start()
        t.join(timeout=5)
        assert not t.is_alive()
        assert not stop.is_set()


class TestSorcarAgentBranches:
    """Cover remaining branches in sorcar_agent.py."""

    def test_get_tools_stream_no_printer(self) -> None:
        """_stream callback handles None printer (line 39->exit)."""
        agent = SorcarAgent("test")
        agent.printer = None
        tools = agent._get_tools()
        assert len(tools) > 0
        bash_tool = tools[0]
        result = bash_tool(command="echo test_no_printer", description="test", timeout_seconds=5)
        assert "test_no_printer" in result
        if agent.web_use_tool:
            agent.web_use_tool.close()


class TestChatSorcarAgentBranches(TempDbTestBase):
    """Cover remaining branches in chat_sorcar_agent.py."""

    def test_build_chat_prompt_entry_without_result(self) -> None:
        """build_chat_prompt skips result when entry has no result (line 84->82)."""
        from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
        agent = ChatSorcarAgent("test")
        task_id, chat_id = th._add_task("task with no result", chat_id="test_no_result")
        agent._chat_id = chat_id
        th._save_task_result("", task_id)
        prompt = agent.build_chat_prompt("new task")
        assert "### Task 1" in prompt
        assert "### Result 1" not in prompt
        assert "new task" in prompt


class TestWebUseToolBranches:
    """Cover basic branches in web_use_tool.py that don't need a real browser."""

    def test_check_for_new_tab_no_context(self) -> None:
        """_check_for_new_tab returns immediately when no context."""
        tool = WebUseTool(headless=True)
        tool._context = None
        tool._check_for_new_tab()


class TestWebUseToolTruncation:
    """Cover _get_ax_tree truncation branch (line 157)."""

    def test_ax_tree_truncated(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Large accessibility tree gets truncated."""
        monkeypatch.setattr(wut, "_AX_TREE_MAX_CHARS", 100)
        buttons = "\n".join(f'<button>Button{i}</button>' for i in range(200))
        html_file = tmp_path / "big.html"
        html_file.write_text(f"<html><body>{buttons}</body></html>")
        tool = WebUseTool(headless=True)
        try:
            tool.go_to_url(html_file.resolve().as_uri())
            result = tool._get_ax_tree()
            assert "[truncated]" in result
        finally:
            tool.close()


class TestWebUseToolNewTab:
    """Cover _check_for_new_tab and click->new tab branches (lines 175-177, 266-267)."""

    def test_click_opens_new_tab(self, tmp_path: Path) -> None:
        """Clicking a target=_blank link opens a new tab."""
        html_file = tmp_path / "newtab.html"
        html_file.write_text(
            '<html><body><a href="about:blank" target="_blank">Open New</a></body></html>'
        )
        tool = WebUseTool(headless=True)
        try:
            assert '- [1] link "Open New":' in tool.go_to_url(html_file.resolve().as_uri())
            assert "URL: about:blank" in tool.click(1)
            tabs = tool.go_to_url("tab:list")
            assert tabs.startswith("Open tabs (2):"), tabs
            assert tabs.splitlines()[2].endswith("about:blank (active)"), tabs
        finally:
            tool.close()


class TestWebUseToolEmptyNameLocator:
    """An element without a name is acted on by its id like any other."""

    def test_resolve_locator_empty_name(self, tmp_path: Path) -> None:
        """A button with no name is numbered and clicked."""
        html_file = tmp_path / "emptyname.html"
        html_file.write_text(
            "<html><body><button onclick=\"document.title='pressed'\"></button></body></html>"
        )
        tool = WebUseTool(headless=True)
        try:
            assert tool.go_to_url(html_file.resolve().as_uri()).endswith("\n\n- [1] button")
            assert tool.click(1).startswith("Page: pressed\n")
        finally:
            tool.close()


class TestSorcarAgentAttachmentNoParts:
    """Cover the 'if parts' False branch (line 190->199)."""

    def test_run_with_unknown_attachment_type(self, tmp_path: Path) -> None:
        """A text attachment is saved and named, without the inline-content instruction."""
        with serve([finish_body("<p>ok</p>", prompt_tokens=500)]) as (url, requests):
            result = SorcarAgent("test").run(
                prompt_template="test task",
                model_name=MODEL,
                max_steps=2,
                max_budget=1.0,
                model_config={"base_url": url, "api_key": "local"},
                work_dir=str(tmp_path),
                use_memory=False,
                verbose=False,
                attachments=[Attachment(data=b"data", mime_type="text/plain")],
            )
        assert "success: true" in result
        prompt = json.dumps(requests[0]["messages"])
        assert "The attached files are saved at: " in prompt
        assert "User attached" not in prompt

    @pytest.mark.parametrize(
        ("mime_types", "summary"),
        [
            (["image/png"], "1 image(s)"),
            (["application/pdf"], "1 PDF(s)"),
            (["image/png", "image/jpeg"], "2 image(s)"),
            (["image/png", "application/pdf"], "1 image(s), 1 PDF(s)"),
        ],
    )
    def test_run_names_attachment_counts_in_prompt(
        self, tmp_path: Path, mime_types: list[str], summary: str,
    ) -> None:
        """Images and PDFs are counted per kind in the prompt the model receives."""
        attachments = [Attachment(data=b"x", mime_type=m) for m in mime_types]
        with serve([finish_body("<p>ok</p>", prompt_tokens=500)]) as (url, requests):
            SorcarAgent("test").run(
                prompt_template="test task",
                model_name=MODEL,
                max_steps=2,
                max_budget=1.0,
                model_config={"base_url": url, "api_key": "local"},
                work_dir=str(tmp_path),
                use_memory=False,
                verbose=False,
                attachments=attachments,
            )
        prompt = json.dumps(requests[0]["messages"])
        assert f"User attached {summary}. " in prompt
        assert "The attached files are saved at: " in prompt

    @pytest.mark.parametrize(
        ("order", "editor_line"),
        [
            (False, "The path of the file open in the editor is /src/open.py"),
            (True, "- File open in the editor: /src/open.py"),
        ],
        ids=["no-order-lever", "order-lever"],
    )
    def test_image_attachment_keeps_the_editor_context(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        order: bool,
        editor_line: str,
    ) -> None:
        """An attached image leaves the open editor file in the system prompt.

        The editor path goes where the cache-order lever puts it, in the
        system prompt only; the user message carries the attachment count
        and where the files are saved.
        """
        monkeypatch.setattr(DEFAULT_CONFIG, "cache_prompt_order", order)
        with serve([finish_body("<p>ok</p>", prompt_tokens=500)]) as (url, requests):
            SorcarAgent("test").run(
                prompt_template="test task",
                model_name=MODEL,
                max_steps=2,
                max_budget=1.0,
                model_config={"base_url": url, "api_key": "local"},
                work_dir=str(tmp_path),
                use_memory=False,
                verbose=False,
                attachments=[Attachment(data=b"x", mime_type="image/png")],
                current_editor_file="/src/open.py",
            )
        messages = requests[0]["messages"]
        system = json.dumps([m for m in messages if m["role"] == "system"])
        user = json.dumps([m for m in messages if m["role"] == "user"])
        assert editor_line in system and "/src/open.py" not in user
        assert "User attached 1 image(s). " in user
        assert "The attached files are saved at: " in user


class TestWebUseToolResolveLocatorDuplicateOccurrences:
    """Of two elements of one role and name, an id selects its own."""

    def test_hidden_twin_gets_no_id_and_the_visible_one_is_clicked(
        self, tmp_path: Path,
    ) -> None:
        """A button without a box has no id that could redirect to its visible twin."""
        html_file = tmp_path / "hidden.html"
        html_file.write_text(
            "<html><body>"
            '<button style="position:absolute;width:0;height:0;padding:0;'
            'border:0;overflow:hidden;clip:rect(0,0,0,0)">Submit</button>'
            "<button onclick=\"document.title='visible twin'\">Submit</button>"
            "</body></html>"
        )
        tool = WebUseTool(headless=True)
        try:
            tree = tool.go_to_url(html_file.resolve().as_uri())
            assert tree.endswith('\n\n- button "Submit"\n- [1] button "Submit"'), tree
            assert tool._resolve_locator(1).is_visible()
            assert tool.click(1).startswith("Page: visible twin\n")
            assert "not found" in tool.click(2)
        finally:
            tool.close()

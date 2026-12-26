# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for 100% branch coverage of sorcar/ modules.

No mocks, patches, fakes, or test doubles. All tests use real objects.
"""

from __future__ import annotations

from pathlib import Path

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent


class TestResumeChatNoMatch:
    """Cover resume_chat branches."""

    def test_resume_chat_by_id_empty(self) -> None:
        """resume_chat_by_id("") should be a no-op."""
        agent = ChatSorcarAgent("test")
        original_chat_id = agent.chat_id
        agent.resume_chat_by_id("")
        assert agent.chat_id == original_chat_id


class TestValidTabSwitch:
    """Cover successful tab switch in go_to_url (lines 235-236)."""

    def test_valid_tab_switch(self, tmp_path: Path) -> None:
        """``tab:N`` makes tab N the tool's page and renders that page."""
        from kiss.agents.sorcar.web_use_tool import WebUseTool

        profile = str(tmp_path / "browser_profile")
        tool = WebUseTool(user_data_dir=profile, headless=True)
        try:
            first = tool.go_to_url("data:text/html,<title>one</title><h1>Tab One Marker</h1>")
            assert "Tab One Marker" in first, first
            page1 = tool._page
            page2 = tool._context.new_page()
            page2.goto("data:text/html,<title>two</title><h1>Tab Two Marker</h1>")
            tabs = tool._context.pages
            second = tool.go_to_url(f"tab:{tabs.index(page2)}")
            assert "Tab Two Marker" in second, second
            assert tool._page is page2
            back = tool.go_to_url(f"tab:{tabs.index(page1)}")
            assert "Tab One Marker" in back, back
            assert tool._page is page1
        finally:
            tool.close()

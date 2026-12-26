# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for 100% branch coverage of sorcar/ modules.

No mocks, patches, fakes, or test doubles. All tests use real objects
and real function calls.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from kiss.agents.sorcar import persistence as th
from kiss.agents.sorcar.useful_tools import (
    UsefulTools,
)
from kiss.agents.sorcar.web_use_tool import (
    WebUseTool,
)


@pytest.fixture(scope="module")
def http_server():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    form_html = b"""<!DOCTYPE html>
<html><head><title>Test</title></head>
<body>
  <h1>Test</h1>
  <a href="/second">Link</a>
  <form action="/second">
    <input type="text" id="name" name="name" placeholder="Name">
    <button>Submit</button>
  </form>
  <div style="width:5000px;height:5000px"></div>
</body></html>"""

    second_html = b"""<!DOCTYPE html>
<html><head><title>Second</title></head>
<body><h1>Second Page</h1><a href="/">Back</a></body></html>"""

    empty_html = b"""<!DOCTYPE html>
<html><head><title>Empty</title></head><body></body></html>"""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            pages = {
                "/": form_html,
                "/second": second_html,
                "/empty": empty_html,
            }
            content = pages.get(urlsplit(self.path).path, form_html)
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format: str, /, *args: object) -> None:  # type: ignore[override]
            return

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join(timeout=10)


@pytest.fixture(scope="module")
def browser_tool():
    tool = WebUseTool(user_data_dir=None, headless=True)
    yield tool
    tool.close()


class TestUsefulToolsBranches:
    def test_read_truncates_large_file(self, tmp_path):
        ut = UsefulTools()
        path = tmp_path / "big.txt"
        path.write_text("".join(f"line {i}\n" for i in range(3000)))
        result = ut.Read(str(path), max_lines=100)
        assert "[truncated:" in result

    def test_read_error(self):
        ut = UsefulTools()
        result = ut.Read("/nonexistent_file_xyz")
        assert "Error:" in result

    def test_edit_file_not_found(self):
        ut = UsefulTools()
        result = ut.Edit("/nonexistent_file_xyz", "old", "new")
        assert "Error:" in result

    def test_edit_same_string(self, tmp_path):
        ut = UsefulTools()
        path = tmp_path / "f.txt"
        path.write_text("content")
        ut.Read(str(path))
        result = ut.Edit(str(path), "content", "content")
        assert "must be different" in result

    def test_edit_string_not_found(self, tmp_path):
        ut = UsefulTools()
        path = tmp_path / "f.txt"
        path.write_text("content")
        ut.Read(str(path))
        result = ut.Edit(str(path), "xyz", "abc")
        assert "not found" in result

    def test_edit_multiple_occurrences_no_replace_all(self, tmp_path):
        ut = UsefulTools()
        path = tmp_path / "f.txt"
        path.write_text("aaaa")
        ut.Read(str(path))
        result = ut.Edit(str(path), "a", "b")
        assert "appears 4 times" in result

    def test_edit_replace_all(self, tmp_path):
        ut = UsefulTools()
        path = tmp_path / "f.txt"
        path.write_text("aXaXa")
        ut.Read(str(path))
        result = ut.Edit(str(path), "X", "Y", replace_all=True)
        assert "2 occurrence(s)" in result
        assert path.read_text() == "aYaYa"

    def test_bash_timeout_nonstreaming(self):
        ut = UsefulTools()
        result = ut.Bash("echo started; sleep 20", "timeout test", timeout_seconds=1)
        assert result.startswith(
            "Error: Command execution timeout after 1s. Output before the timeout:\n"
        ), result
        assert "started" in result


class TestTaskHistoryBranches:
    """Cover specific uncovered branches in persistence."""

    def test_load_chat_context_empty_id(self):
        assert th._load_chat_context("") == []


class TestWebUseToolIntegration:
    def test_tab_list(self, http_server, browser_tool):
        browser_tool.go_to_url(http_server + "/")
        result = browser_tool.go_to_url("tab:list")
        assert "Open tabs" in result

    def test_tab_switch_invalid(self, browser_tool):
        result = browser_tool.go_to_url("tab:999")
        assert "Error" in result

    def test_click_invalid_element(self, http_server, browser_tool):
        browser_tool.go_to_url(http_server + "/")
        result = browser_tool.click(999)
        assert "Error" in result

    def test_hover_element(self, http_server, browser_tool):
        browser_tool.go_to_url(http_server + "/")
        result = browser_tool.click(1, action="hover")
        assert result.startswith("Page: Test"), result
        hovered = browser_tool.evaluate_script(
            "() => document.querySelector('a:hover') !== null")
        assert hovered == "true", hovered

    def test_type_text(self, http_server, browser_tool):
        browser_tool.go_to_url(http_server + "/")
        result = browser_tool.type_text(2, "test input")
        assert 'textbox "Name": test input' in result, result
        assert browser_tool.evaluate_script(
            "() => document.getElementById('name').value"
        ) == "test input"

    def test_type_text_with_enter(self, http_server, browser_tool):
        browser_tool.go_to_url(http_server + "/")
        result = browser_tool.type_text(2, "test", press_enter=True)
        assert result.startswith("Page: Second"), result
        assert browser_tool.evaluate_script("() => location.search") == "?name=test"

    def test_press_key(self, http_server, browser_tool):
        browser_tool.go_to_url(http_server + "/")
        result = browser_tool.press_key("Tab")
        assert result.startswith("Page: Test"), result
        assert browser_tool.evaluate_script("() => document.activeElement.tagName") == "A"

    def test_screenshot(self, http_server, browser_tool):
        browser_tool.go_to_url(http_server + "/")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "shot.png")
            result = browser_tool.screenshot(path)
            assert "Screenshot saved" in result
            assert os.path.exists(path)

    def test_get_page_content_tree(self, http_server, browser_tool):
        browser_tool.go_to_url(http_server + "/")
        result = browser_tool.get_page_content(text_only=False)
        assert "[" in result

    def test_get_page_content_text(self, http_server, browser_tool):
        browser_tool.go_to_url(http_server + "/")
        result = browser_tool.get_page_content(text_only=True)
        assert "Test" in result


class TestWebUseToolPersistentContext:
    """Test WebUseTool with user_data_dir (persistent context).

    Note: Can't test launch_persistent_context in-process when a
    module-scoped browser_tool exists (asyncio loop conflict).
    The user_data_dir branch (lines 138-142) requires a separate process.
    """

    def test_persistent_context_in_subprocess(self, http_server):
        """Test launch with persistent user data dir in a subprocess.

        Subprocess is needed because module-scoped browser_tool creates
        an asyncio loop that conflicts with a second sync_playwright.
        Coverage is collected via subprocess coverage combine.
        """
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "test_persistent.py"
            script.write_text(f"""
import sys, os
sys.path.insert(0, os.path.abspath("src"))
from kiss.agents.sorcar.web_use_tool import WebUseTool
udd = os.path.join({d!r}, "user_data")
tool = WebUseTool(user_data_dir=udd, headless=True)
try:
    result = tool.go_to_url("{http_server}/")
    assert tool._page is not None
    assert tool._context is not None
    assert tool._browser is None
    assert "Test" in result, f"Expected 'Test' in result: {{result[:200]}}"
finally:
    tool.close()
print("PASS")
""")
            # This interpreter, not ``uv run python``: uv refuses a tree whose
            # ``.venv`` is not a directory (an agent worktree shares the main
            # checkout's environment), and would sync the environment first.
            result = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                timeout=180,
                cwd=os.getcwd(),
            )
            assert result.returncode == 0 and "PASS" in result.stdout, (
                f"stdout={result.stdout}\nstderr={result.stderr}"
            )


class TestWebUseToolResolveLocatorBranches:
    """Test _resolve_locator branches for multiple/no elements."""

    def test_an_id_of_a_tree_that_is_gone_is_refused(self, http_server, browser_tool):
        """An id of the previous page's tree is refused, not numbered against the new page."""
        browser_tool.go_to_url(http_server + "/")
        browser_tool.go_to_url(http_server + "/empty")
        result = browser_tool.click(1)
        assert result.startswith("Error clicking element 1: Element with ID 1 not found."), result
        assert browser_tool.evaluate_script("() => location.pathname") == "/empty"

    def test_press_key_error(self, browser_tool):
        """Press invalid key combination."""
        browser_tool.go_to_url("about:blank")
        result = browser_tool.press_key("InvalidKeyXYZ_12345")
        assert "Error" in result

    def test_scroll_left_right(self, http_server, browser_tool):
        browser_tool.go_to_url(http_server + "/")
        start = float(browser_tool.evaluate_script("() => scrollX"))
        result = browser_tool.scroll("right", amount=1)
        assert result.startswith("Page: Test"), result
        moved = float(browser_tool.evaluate_script("() => scrollX"))
        assert moved > start
        result = browser_tool.scroll("left", amount=1)
        assert result.startswith("Page: Test"), result
        assert float(browser_tool.evaluate_script("() => scrollX")) < moved

    def test_scroll_step_count_is_capped(self, http_server, browser_tool):
        """One call cannot hold the task thread for hours: the steps are capped."""
        browser_tool.go_to_url(http_server + "/")
        started = time.monotonic()
        result = browser_tool.scroll("down", amount=10**6)
        assert time.monotonic() - started < 60
        assert result.startswith("Page:"), result
        assert float(browser_tool.evaluate_script("() => scrollY")) > 0

    def test_screenshot_error(self, browser_tool, tmp_path):
        """Screenshot to a path under a file, where a directory would be: no OS has such a path."""
        browser_tool.go_to_url("about:blank")
        (tmp_path / "file").write_text("")
        result = browser_tool.screenshot(str(tmp_path / "file" / "cant" / "write" / "here.png"))
        assert result.startswith("Error taking screenshot:"), result

    def test_type_text_error_invalid_element(self, http_server, browser_tool):
        """type_text error on non-existent element."""
        browser_tool.go_to_url(http_server + "/empty")
        result = browser_tool.type_text(999, "text")
        assert "Error" in result

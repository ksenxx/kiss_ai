# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for remaining uncovered branches in sorcar/ and server/.

Targets:
  persistence.py: lines 125→129, 380→385, 403→404
  file_index.py: ``FileView.search`` frequent (usage count > 0) branch
  server.py: lines 239→237, 241→237, 466→467, 670→671, 622 (remove pragma)

No mocks, patches, fakes, or test doubles.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from kiss.agents.sorcar import persistence as th
from kiss.server.file_index import FileIndex
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import (
    make_capturing_server,
    redirect_persistence,
    restore_persistence,
)


class TestRankFileSuggestionsWithUsage:
    """Cover the ``usage`` count > 0 branch and the frequent loop of ``FileView.search``."""

    def test_frequent_files_with_query(self, tmp_path: Path) -> None:
        """Frequent files are filtered by query and sorted by end distance."""
        for rel in ("src/main.py", "src/main_test.py", "lib/main.py", "src/other.py"):
            p = tmp_path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("")
        usage = {"src/main.py": 3, "lib/main.py": 1, "src/other.py": 2}
        result = FileIndex.scan(str(tmp_path)).view("").search("main", usage)
        frequent = [r["text"] for r in result if r["type"] == "frequent"]
        assert frequent == ["lib/main.py", "src/main.py"], (
            "equal match position: the more recently used entry ranks first"
        )
        assert [r["text"] for r in result if r["type"] == "file"] == ["src/main_test.py"]


class TestGetHistoryBranches:
    """Cover _get_history branches for both empty and populated DB."""

    @pytest.fixture(autouse=True)
    def _private_history(self, tmp_path: Path) -> Iterator[None]:
        saved = redirect_persistence(tmp_path)
        try:
            yield
        finally:
            restore_persistence(saved)

    def test_get_history_with_entries(self) -> None:
        """_get_history with populated DB enters the loop (line 466→467)."""
        server, events = make_capturing_server()
        th._add_task("short task")
        th._add_task("a" * 60)
        server._get_history(None, offset=0, generation=0)
        hist = [e for e in events if e.get("type") == "history"]
        assert len(hist) == 1
        sessions = hist[0]["sessions"]
        assert len(sessions) == 2
        long_session = [s for s in sessions if len(s["title"]) > 50][0]
        assert long_session["title"] == "a" * 60

    def test_get_history_with_query(self) -> None:
        """_get_history with search query filters entries."""
        server, events = make_capturing_server()
        th._add_task("fix the bug")
        th._add_task("add feature")
        server._get_history("bug", offset=0, generation=0)
        hist = [e for e in events if e.get("type") == "history"]
        assert len(hist) == 1
        sessions = hist[0]["sessions"]
        assert len(sessions) == 1
        assert sessions[0]["title"] == "fix the bug"


class TestActiveFileMatchesEqualLength:
    """Equal-length identifier candidates keep a stable order.

    ``_active_file_identifier_matches`` sorts longest-first with an
    alphabetical tie-breaker, so two equal-length candidates must both
    be returned, alphabetically ordered.
    """

    def test_equal_length_candidates(self) -> None:
        """Two equal-length candidates: both returned, alphabetical."""
        server = AgentServer()
        content = "method_ab method_cd"
        matches = server._active_file_identifier_matches(
            "x method_", snapshot_content=content
        )
        assert matches == ["method_ab", "method_cd"]

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the History sidebar's date-range auto-fill.

The redesigned History filter bar pre-fills its From/To date inputs
with the FIRST and LAST task dates stored in ``~/.kiss/history.db``.
The backend side of that feature is:

1. ``persistence._history_date_range()`` — returns the ``(min, max)``
   ``task_history.timestamp`` pair over the same row set the sidebar
   lists (i.e. excluding sub-agent rows), or ``(None, None)`` when
   the table has no listable rows.

2. ``AgentServer._get_history`` — stamps that pair onto every
   ``history`` event as ``dateRange: {"min": ..., "max": ...}`` so
   the chat page can fill the inputs.

These tests drive the real persistence layer against a temp sqlite
DB and the real ``AgentServer`` broadcast path — no mocks of
project code (only the printer broadcast is captured in-memory,
exactly like ``test_subagent_history_click.py``).
"""

from __future__ import annotations

import json
import shutil
import tempfile

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.server.server import AgentServer
from kiss.tests.agents.sorcar.test_history_date_range import (  # noqa: F401
    _redirect,
    _restore,
    _set_timestamp,
)
from kiss.tests.server.conftest import make_recording_server
from kiss.tests.server.test_history_scroll_to_task import archive_chat


def _make_server() -> tuple[AgentServer, list[dict]]:
    """Create a AgentServer whose broadcasts go into an in-memory list."""
    server, events, _ = make_recording_server(persist=False)
    return server, events


class TestHistoryDateRange:
    """``_history_date_range`` and the ``history`` event's dateRange."""

    def setup_method(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved = _redirect(self.tmpdir)

    def teardown_method(self) -> None:
        th._close_thread_db()
        _restore(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_history_event_carries_date_range(self) -> None:
        id1, _ = th._add_task("first task", chat_id="c1")
        id2, _ = th._add_task("last task", chat_id="c2")
        _set_timestamp(id1, 1_234.5)
        _set_timestamp(id2, 6_789.5)

        server, events = _make_server()
        server._get_history(query=None, offset=0, generation=0)

        hist = [e for e in events if e.get("type") == "history"]
        assert len(hist) == 1
        assert hist[0]["dateRange"] == {"min": 1_234.5, "max": 6_789.5}

    def test_history_event_date_range_on_empty_db(self) -> None:
        server, events = _make_server()
        server._get_history(query=None, offset=0, generation=0)

        hist = [e for e in events if e.get("type") == "history"]
        assert len(hist) == 1
        assert hist[0]["dateRange"] == {"min": None, "max": None}

    def test_search_history_event_also_carries_date_range(self) -> None:
        """The range reflects the WHOLE db even for filtered queries,
        so the auto-fill never narrows below the true first/last."""
        id1, _ = th._add_task("alpha task", chat_id="c1")
        id2, _ = th._add_task("beta task", chat_id="c2")
        _set_timestamp(id1, 100.0)
        _set_timestamp(id2, 200.0)

        server, events = _make_server()
        server._get_history(query="beta", offset=0, generation=0)

        hist = [e for e in events if e.get("type") == "history"]
        assert len(hist) == 1
        assert [s["title"] for s in hist[0]["sessions"]] == ["beta task"]
        assert hist[0]["dateRange"] == {"min": 100.0, "max": 200.0}

    def test_the_date_range_of_a_search_covers_its_archived_matches(self) -> None:
        """The page hides every row dated outside the range it is sent: no match may be.

        A search lists the matches that lie in the archive of the history too
        (``history_archive``), and they are older than every task of the live database.
        """
        archive_chat("needle of last month")
        th._add_task("needle of today")
        server, events = _make_server()

        server._get_history(query="needle", offset=0, generation=0)

        (hist,) = [e for e in events if e.get("type") == "history"]
        # The instant the page's date filter compares (``historyTimestamp`` in main.js).
        done = [s["endTs"] / 1000 or s["timestamp"] for s in hist["sessions"]]
        assert len(done) == 2
        assert hist["dateRange"]["min"] <= min(done)
        assert hist["dateRange"]["max"] >= max(done)

    @pytest.mark.parametrize("column", ["timestamp", "end_ts"])
    @pytest.mark.parametrize("junk", ["9e999", "-9e999", "'abc'", "x'00ff'"])
    def test_junk_times_stay_out_of_the_date_range(self, column: str, junk: str) -> None:
        """An infinity, text or a BLOB in a time column (a foreign tool's write) dates no task.

        The task is still listed, after the dated ones or by its launch time when only
        its completion time is junk, and the event stays JSON ``JSON.parse`` accepts.
        """
        for name, launched in (("first", 100.0), ("corrupt", 150.0), ("last", 200.0)):
            task_id, _ = th._add_task(name, chat_id=name)
            _set_timestamp(task_id, launched)
        db = th._get_db()
        db.execute(f"UPDATE task_history SET {column} = {junk} WHERE task = 'corrupt'")
        db.commit()

        server, events = _make_server()
        server._get_history(query=None, offset=0, generation=0)

        (hist,) = [e for e in events if e.get("type") == "history"]
        json.dumps(hist, allow_nan=False)
        assert hist["dateRange"] == {"min": 100.0, "max": 200.0}
        listed = (
            ["last", "first", "corrupt"] if column == "timestamp" else ["last", "corrupt", "first"]
        )
        assert [s["title"] for s in hist["sessions"]] == listed

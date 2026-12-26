# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the History sidebar's chat panel headers.

The History sidebar groups a chat's tasks in one collapsible panel
whose header shows the chat's FIRST task — which may be older than any
row the current page carries, so the server's ``_get_history`` stamps
every session with ``chat_first_task``, looked up by
``persistence._chat_first_tasks`` over the same row set the sidebar
lists (sub-agent rows excluded).

A search of the prompts goes on into the archive of the history
(``kiss.agents.sorcar.history_archive``): its matches follow the live
ones, marked ``archived``, each with the header of its chat, which is
read from the archive.
"""

from __future__ import annotations

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.persistence import _chat_first_tasks
from kiss.tests.server.conftest import make_capturing_server
from kiss.tests.server.test_history_scroll_to_task import archive_chat


def _history_sessions(events: list[dict]) -> list[dict]:
    hist = [e for e in events if e.get("type") == "history"]
    assert len(hist) == 1, f"expected one history event, got {len(hist)}"
    sessions = hist[0]["sessions"]
    assert isinstance(sessions, list)
    return sessions  # type: ignore[no-any-return]


@pytest.mark.usefixtures("history_db")
class TestChatFirstTask:
    """``_get_history`` stamps every session with its chat's first task."""

    def test_every_row_of_a_chat_names_its_first_task(self) -> None:
        """Each session carries the FIRST task text of ITS chat."""
        _, chat_a = th._add_task("first task of A")
        th._add_task("second task of A", chat_id=chat_a)
        _, chat_b = th._add_task("only task of B")
        server, events = make_capturing_server()

        server._get_history(query=None)

        sessions = _history_sessions(events)
        assert len(sessions) == 3
        by_chat = {s["id"]: s for s in sessions}
        for s in sessions:
            if s["id"] == chat_a:
                assert s["chat_first_task"] == "first task of A"
            else:
                assert s["id"] == chat_b
                assert s["chat_first_task"] == "only task of B"
        # Both rows of chat A carry the same header text.
        assert by_chat[chat_a]["chat_first_task"] == "first task of A"

    def test_search_results_carry_the_header_too(self) -> None:
        """A filtered page still names each chat's overall first task —
        even when the first task itself does not match the query."""
        _, chat_a = th._add_task("first task of A")
        th._add_task("needle in A", chat_id=chat_a)
        server, events = make_capturing_server()

        server._get_history(query="needle")

        sessions = _history_sessions(events)
        assert [s["title"] for s in sessions] == ["needle in A"]
        assert sessions[0]["chat_first_task"] == "first task of A"

    def test_search_matches_the_displayed_chat_name(self) -> None:
        """The prompt has an underscore; only the generated name has a space there."""
        first, chat = th._add_task("/travel_plan Kyoto")
        th._save_task_extra({"endTs": 1_000}, task_id=first)
        second, _ = th._add_task("Check rail fares", chat_id=chat)
        _, other = th._add_task("A different trip")
        th._set_chat_summary(other, "Tickets 50%Xoff")
        server, events = make_capturing_server()

        server._handle_command({"type": "getHistory", "query": "TRAVEL PLAN"})
        found = _history_sessions(events)
        assert [s["task_id"] for s in found] == [second, first]
        assert found[0]["chat_summary"] == "travel plan Kyoto"

        # A rename replaces the old title. SQL wildcards in the new one are literal.
        th._set_chat_summary(chat, "Tickets 50%_off")
        events.clear()
        server._handle_command({"type": "getHistory", "query": "travel plan"})
        assert _history_sessions(events) == []
        events.clear()
        server._handle_command({"type": "getHistory", "query": "50%_OFF"})
        assert [s["task_id"] for s in _history_sessions(events)] == [second, first]

    def test_a_search_goes_on_into_the_archive(self) -> None:
        """The archived matches follow the live ones, each once, under its chat's header."""
        archive_chat("first task of N", "needle in N", summary="Summary of N")
        archive_chat("needle in O", days=60)
        archive_chat("nothing to find")
        for prompt in ("needle live 1", "plain live", "needle live 2"):
            th._add_task(prompt)
        server, events = make_capturing_server()

        server._get_history(query="needle")

        found = _history_sessions(events)
        assert [(s["title"], s.get("archived", False)) for s in found] == [
            ("needle live 2", False), ("needle live 1", False),
            ("needle in N", True), ("needle in O", True),
        ]
        assert (found[2]["chat_first_task"], found[2]["chat_summary"]) == (
            "first task of N", "Summary of N",
        )
        assert found[3]["chat_first_task"] == "needle in O"
        # The page's scroll asks by offset and limit: no match is skipped or sent twice,
        # wherever the boundary between the live and the archived ones falls in a page.
        for limit in (1, 2, 3):
            paged = []
            for offset in range(0, len(found) + limit, limit):
                events.clear()
                server._get_history(query="needle", offset=offset, limit=limit)
                paged += _history_sessions(events)
            assert [s["task_id"] for s in paged] == [s["task_id"] for s in found]
        # A name-only hit pages over *both* prompts in that archived chat.
        events.clear()
        server._get_history(query="Summary of N", limit=1, offset=1)
        assert [s["title"] for s in _history_sessions(events)] == ["first task of N"]
        # Without a search the archive is not listed, and no search moved a chat out of it.
        events.clear()
        server._get_history(query=None)
        assert [s["title"] for s in _history_sessions(events)] == [
            "needle live 2", "plain live", "needle live 1",
        ]

    def test_subagent_rows_never_name_the_chat(self) -> None:
        """The header ignores sub-agent rows, exactly like the list."""
        _, chat = th._add_task(
            "subagent scaffolding",
            extra={"subagent": {"parent_task_id": "deadbeef" * 4}},
        )
        th._add_task("real first task", chat_id=chat)
        server, events = make_capturing_server()

        server._get_history(query=None)

        sessions = _history_sessions(events)
        assert [s["title"] for s in sessions] == ["real first task"]
        assert sessions[0]["chat_first_task"] == "real first task"

    def test_first_task_text_is_bounded(self) -> None:
        """The header text is truncated to 1000 characters: it is
        stamped on EVERY row of its chat, so an unbounded prompt would
        multiply itself across the whole page's JSON (the client clamps
        the header to 3 lines anyway)."""
        huge = "x" * 5000
        _, chat = th._add_task(huge)
        th._add_task("second task", chat_id=chat)
        server, events = make_capturing_server()

        server._get_history(query=None)

        sessions = _history_sessions(events)
        assert len(sessions) == 2
        for s in sessions:
            assert s["chat_first_task"] == "x" * 1000
        assert _chat_first_tasks([chat]) == {chat: "x" * 1000}

    def test_tied_timestamps_pick_the_first_inserted_row(self) -> None:
        """Coarse clocks (and imported databases) produce equal
        timestamps; insertion order (rowid) breaks the tie, matching
        the project's chronological order everywhere else."""
        _, chat = th._add_task("really first")
        th._add_task("second, same clock tick", chat_id=chat)
        with th._rw_lock.write_lock():
            db = th._get_db()
            db.execute("UPDATE task_history SET timestamp = 1700000000.0")
            db.commit()
        assert _chat_first_tasks([chat]) == {chat: "really first"}

    def test_chat_first_tasks_helper_edge_cases(self) -> None:
        """Empty input and empty ids are skipped; unknown chats are
        absent from the mapping."""
        assert _chat_first_tasks([]) == {}
        assert _chat_first_tasks(["", ""]) == {}
        _, chat = th._add_task("solo")
        mapping = _chat_first_tasks([chat, "", "no-such-chat"])
        assert mapping == {chat: "solo"}

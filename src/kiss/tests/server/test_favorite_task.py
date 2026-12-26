# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here


"""Server-only tests extracted from ``kiss.tests.webapp.test_favorite_task``.

Moved here because their full dependency closure touches only
kiss.core, kiss.agents.sorcar and kiss.server (task: relocate
core+sorcar+server-only test methods to tests/server).
"""


from __future__ import annotations

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.tests.server.conftest import make_capturing_server

from .test_history_chat_first_task import _history_sessions


def _favorite_flags() -> list[bool]:
    """Return the ``is_favorite`` flag of each row of a fresh history page."""
    server, events = make_capturing_server()
    server._get_history(query=None)
    return [s["is_favorite"] for s in _history_sessions(events)]


@pytest.mark.usefixtures("history_db")
class TestHistoryIncludesFavoriteFlag:
    """``_get_history`` must populate ``is_favorite`` on every row."""

    def test_default_is_false_for_plain_task(self) -> None:
        th._add_task("plain")
        assert _favorite_flags() == [False]

    def test_favorite_true_after_set(self) -> None:
        task_id, _ = th._add_task("starme")
        th._set_task_favorite(task_id, True)
        assert _favorite_flags() == [True]

    def test_favorite_false_after_unset(self) -> None:
        task_id, _ = th._add_task("toggle")
        th._set_task_favorite(task_id, True)
        th._set_task_favorite(task_id, False)
        assert _favorite_flags() == [False]


@pytest.mark.usefixtures("history_db")
class TestSetFavoriteCommandDispatch:
    """Sending a ``setFavorite`` command must persist the flag."""

    def test_set_favorite_command_without_task_id_noop(self) -> None:
        """Missing taskId is silently dropped (no exception)."""
        server, events = make_capturing_server()
        server._handle_command({"type": "setFavorite", "isFavorite": True})
        assert [e for e in events if e.get("type") == "error"] == []

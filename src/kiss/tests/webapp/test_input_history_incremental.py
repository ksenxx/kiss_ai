# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from other test modules are
#   used by param name)
"""The page fetches the composer history once and refreshes it by delta.

The ArrowUp history (``histCache`` in ``media/main.js``) used to be
fetched whole at every ``ready`` and every ``tasks_updated``: the 500
newest distinct texts, hundreds of kilobytes on a slow network, in
front of the CHATS page and the transcript the user is waiting for on
the same socket.  Now the page remembers the newest use the daemon
reported and asks for the texts used since (``getInputHistory``
``since``); a reconnect's ``ready`` names it too
(``inputHistorySince``), so only the first reply of a page is the
whole list.

Real daemon (``RemoteAccessServer``) with a real history database,
real Chromium (Playwright); the frames both ways are recorded.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from kiss.agents.sorcar import persistence
from kiss.tests.agents.sorcar.test_steer_inputs import _set_task_timestamp
from kiss.tests.server.test_content_tab_file_links import _ServerHarness
from kiss.tests.webapp.test_content_tab_file_links import _open_page as _open_recorded
from kiss.tests.webapp.test_history_filter_menu import (  # noqa: F401  (fixtures used by name)
    browser,
    harness,
)
from kiss.tests.webapp.test_lazy_chat_loading_e2e import _drop_pages


def _open_page(browser, harness):
    """Open the webapp; returns its context, the page and every frame sent and received."""
    received: list[dict] = []
    context, page, sent = _open_recorded(browser, harness, received=received)
    return context, page, sent, received


def _seed(harness: _ServerHarness, text: str, ts: float) -> str:
    task_id, _chat = persistence._add_task(text, "chat-hist", {"work_dir": str(harness.work_dir)})
    _set_task_timestamp(task_id, ts)
    return task_id


def _wait_all(
    page, frames: list[dict], pick: Callable[[dict], bool], what: str, count: int = 1,
    start: int = 0,
) -> list[dict]:
    """Return every frame recorded from index *start* on that *pick* accepts, once
    there are at least *count* of them, polling for up to 30 s."""
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        picked = [frame for frame in frames[start:] if pick(frame)]
        if len(picked) >= count:
            return picked
        page.wait_for_timeout(100)
    raise AssertionError(f"no {count} {what} within 30 s; got {[f.get('type') for f in frames]}")


def _wait(
    page, frames: list[dict], pick: Callable[[dict], bool], what: str, start: int = 0,
) -> dict:
    """Return the first frame recorded from index *start* on that *pick* accepts,
    polling for up to 30 s."""
    return _wait_all(page, frames, pick, what, start=start)[0]


def _is_input_history(frame: dict) -> bool:
    return frame.get("type") == "inputHistory"


def _is_whole_list(frame: dict) -> bool:
    return _is_input_history(frame) and "since" not in frame


class TestIncrementalInputHistory:
    """Browser E2E: one whole list per page, deltas after that."""

    def test_whole_list_once_then_deltas(self, browser, harness) -> None:
        now = time.time()
        _seed(harness, "older prompt", now - 200)
        _seed(harness, "newer prompt", now - 100)
        context, page, sent, received = _open_page(browser, harness)
        try:
            # The ready's fan-out: the whole list, newest first, with
            # the time of its newest use; the page had nothing yet.
            whole = _wait(page, received, _is_input_history, "inputHistory")
            assert whole["tasks"] == ["newer prompt", "older prompt"]
            assert whole["newest"] == now - 100
            assert "since" not in whole
            readies = [f for f in sent if f.get("type") == "ready"]
            assert readies and readies[0]["inputHistorySince"] == 0

            # The ready's tasks_updated nudge: the page asks for what
            # came since and gets an empty delta.
            empty = _wait(
                page, received,
                lambda f: _is_input_history(f) and "since" in f,
                "delta inputHistory",
            )
            assert empty["tasks"] == []
            assert empty["since"] == now - 100
            asked = [f for f in sent if f.get("type") == "getInputHistory"]
            assert asked and asked[-1]["since"] == now - 100

            # A task starts: the delta is that one text.
            _seed(harness, "latest prompt", now)
            harness.server._printer.broadcast({"type": "tasks_updated"})
            delta = _wait(
                page, received,
                lambda f: _is_input_history(f) and "since" in f and bool(f.get("tasks")),
                "non-empty delta",
            )
            assert delta["tasks"] == ["latest prompt"]
            assert delta["since"] == now - 100
            assert delta["newest"] == now

            # ArrowUp walks the merged list, newest first.
            page.click("#task-input")
            seen = []
            for _ in range(3):
                page.keyboard.press("ArrowUp")
                seen.append(page.input_value("#task-input"))
            assert seen == ["latest prompt", "newer prompt", "older prompt"]

            # The daemon drops the socket and the page connects again:
            # its ready names the newest text on hand, so the ready's
            # fan-out and its tasks_updated nudge each answer with an
            # empty delta, never the whole list again.  A later nudge is
            # answered after anything the reconnect still had to send, so
            # its delta closes the reconnect's replies.
            sent_from, received_from = len(sent), len(received)
            harness.run(_drop_pages(harness))
            ready = _wait(
                page, sent, lambda f: f.get("type") == "ready", "second ready", sent_from,
            )
            assert ready["inputHistorySince"] == now
            _wait_all(
                page, received, _is_input_history, "reconnect deltas", 2, received_from,
            )
            harness.server._printer.broadcast({"type": "tasks_updated"})
            replies = _wait_all(
                page, received, _is_input_history, "reconnect deltas and the nudge's", 3,
                received_from,
            )
            assert [(r["tasks"], r.get("since")) for r in replies] == [([], now)] * 3
            asked = [f for f in sent[sent_from:] if f.get("type") == "getInputHistory"]
            assert asked and all(f["since"] == now for f in asked), asked
            assert len([f for f in received if _is_whole_list(f)]) == 1
        finally:
            context.close()

    def test_a_deleted_prompt_leaves_the_list(self, browser, harness) -> None:
        """Deleting a task takes its prompt out of ArrowUp on every page."""
        now = time.time()
        _seed(harness, "kept prompt", now - 60)
        doomed = _seed(harness, "doomed prompt", now - 50)
        context, page, sent, received = _open_page(browser, harness)
        try:
            whole = _wait(page, received, _is_input_history, "inputHistory")
            assert "doomed prompt" in whole["tasks"] and "kept prompt" in whole["tasks"]
            _wait(
                page, received, lambda f: _is_input_history(f) and "since" in f,
                "the ready's delta",
            )
            received.clear()

            # The delete nudges every page; this one asks for a delta
            # (its cursor) and gets the whole list instead, without
            # the prompt, which replaces the list on hand.
            harness.server._agent_server._handle_command({"type": "deleteTask", "taskId": doomed})
            replaced = _wait(page, received, _is_input_history, "inputHistory after delete")
            assert "since" not in replaced
            assert "doomed prompt" not in replaced["tasks"]
            assert "kept prompt" in replaced["tasks"]
            asked = [f for f in sent if f.get("type") == "getInputHistory"]
            assert asked[-1]["since"] == whole["newest"]

            page.click("#task-input")
            seen = []
            for _ in range(len(replaced["tasks"])):
                page.keyboard.press("ArrowUp")
                seen.append(page.input_value("#task-input"))
            assert seen == replaced["tasks"]

            # The cursor moved past the deletion: the next refresh is
            # a delta again.
            received.clear()
            harness.server._printer.broadcast({"type": "tasks_updated"})
            delta = _wait(page, received, _is_input_history, "delta after the replace")
            assert delta["tasks"] == []
            assert delta["since"] == replaced["newest"]
            assert delta["since"] >= now
        finally:
            context.close()

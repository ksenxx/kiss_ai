# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Adjacent-task navigation on the chat page MUST skip sub-agent rows.

Sub-agent rows are an internal implementation detail of the parent's
``run_parallel`` tool call; they should never appear in the main chat
thread when the user "adjacent-scrolls" between tasks (Cursor-style).
``_load_chat_context`` already filters sub-agent rows out of the LLM
context, but ``_get_adjacent_task_by_chat_id`` (used by the frontend's
overscroll-driven ``getAdjacentTask`` message) did not, so scrolling
between two parent tasks A → C would surface the sub-agent row B in
between.

The navigation also steps over the tasks its asker may not see: a chat
of which single tasks are shared is walked task by task.
"""

import json
import shutil
import tempfile
import time

import kiss.agents.sorcar.persistence as th
from kiss.server import access


def _redirect(tmpdir: str):
    """Redirect the DB to a temp dir and reset the singleton connection."""
    from pathlib import Path

    old = (th._DB_PATH, th._KISS_DIR)
    kiss_dir = Path(tmpdir) / ".kiss"
    kiss_dir.mkdir(parents=True, exist_ok=True)
    th._KISS_DIR = kiss_dir
    th._DB_PATH = kiss_dir / "history.db"
    return old


def _restore(saved):
    (th._DB_PATH, th._KISS_DIR) = saved


class TestAdjacentSkipsSubagent:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.saved = _redirect(self.tmpdir)

    def teardown_method(self):
        th._close_thread_db()
        _restore(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _mark_subagent(self, task_id: str, parent_task_id: str) -> None:
        """Persist the subagent marker on a task_history row, mirroring
        what a daemon-dispatched sub-agent's :meth:`ChatSorcarAgent.run` writes."""
        th._save_task_extra(
            {"subagent": {"parent_task_id": parent_task_id}},
            task_id=task_id,
        )

    def test_prev_skips_subagent_row_in_between(self):
        """prev from C must reach A, skipping the sub-agent row B."""
        chat_id = "scroll-chat"
        a_id, _ = th._add_task("parent A", chat_id=chat_id)
        th._append_chat_event({"ev": "a"}, task_id=a_id)
        time.sleep(0.01)
        b_id, _ = th._add_task("subagent B", chat_id=chat_id)
        th._append_chat_event({"ev": "b"}, task_id=b_id)
        self._mark_subagent(b_id, parent_task_id=a_id)
        time.sleep(0.01)
        c_id, _ = th._add_task("parent C", chat_id=chat_id)
        th._append_chat_event({"ev": "c"}, task_id=c_id)

        prev = th._get_adjacent_task_by_chat_id(chat_id, c_id, "prev")
        assert prev is not None, "expected a previous task before C"
        assert prev["task_id"] == a_id, (
            f"adjacent scroll surfaced sub-agent row "
            f"{prev['task_id']} (task={prev['task']!r}); expected parent A"
        )
        assert prev["task"] == "parent A"

    def test_next_skips_subagent_row_in_between(self):
        """next from A must reach C, skipping the sub-agent row B."""
        chat_id = "scroll-chat-2"
        a_id, _ = th._add_task("parent A", chat_id=chat_id)
        th._append_chat_event({"ev": "a"}, task_id=a_id)
        time.sleep(0.01)
        b_id, _ = th._add_task("subagent B", chat_id=chat_id)
        th._append_chat_event({"ev": "b"}, task_id=b_id)
        self._mark_subagent(b_id, parent_task_id=a_id)
        time.sleep(0.01)
        c_id, _ = th._add_task("parent C", chat_id=chat_id)
        th._append_chat_event({"ev": "c"}, task_id=c_id)

        nxt = th._get_adjacent_task_by_chat_id(chat_id, a_id, "next")
        assert nxt is not None, "expected a next task after A"
        assert nxt["task_id"] == c_id, (
            f"adjacent scroll surfaced sub-agent row "
            f"{nxt['task_id']} (task={nxt['task']!r}); expected parent C"
        )
        assert nxt["task"] == "parent C"

    def test_no_adjacent_when_only_subagent_neighbours(self):
        """If the only earlier/later rows are sub-agents, return None
        rather than leaking them into the chat thread."""
        chat_id = "sub-only"
        a_id, _ = th._add_task("parent A", chat_id=chat_id)
        th._append_chat_event({"ev": "a"}, task_id=a_id)
        time.sleep(0.01)
        sub1_id, _ = th._add_task("sub 1", chat_id=chat_id)
        self._mark_subagent(sub1_id, parent_task_id=a_id)
        time.sleep(0.01)
        sub2_id, _ = th._add_task("sub 2", chat_id=chat_id)
        self._mark_subagent(sub2_id, parent_task_id=a_id)

        assert th._get_adjacent_task_by_chat_id(chat_id, a_id, "next") is None
        prev = th._get_adjacent_task_by_chat_id(chat_id, sub2_id, "prev")
        assert prev is not None
        assert prev["task_id"] == a_id

    def test_prev_and_next_skip_the_tasks_the_asker_may_not_see(self):
        """With ``visible`` the neighbour is the nearest task of the chat the filter keeps."""
        owner = access.Viewer("owner@example.org", True)
        ann = access.Viewer("ann@example.org", False)
        first, chat_id = th._add_task("first", extra={"user": owner.user})
        second, _ = th._add_task("second", chat_id=chat_id, extra={"user": owner.user})
        third, _ = th._add_task("third", chat_id=chat_id, extra={"user": owner.user})
        for task_id in (first, third):
            assert access.set_share(owner, "task", task_id, ann.user, "read", [ann.user]) == ""
        anns = access.visible_tasks_sql(ann)

        nxt = th._get_adjacent_task_by_chat_id(chat_id, first, "next", visible=anns)
        prev = th._get_adjacent_task_by_chat_id(chat_id, third, "prev", False, visible=anns)
        assert nxt is not None and prev is not None
        assert (nxt["task_id"], prev["task_id"]) == (third, first)
        assert th._get_adjacent_task_by_chat_id(chat_id, third, "next", visible=anns) is None
        # The chat's owner, like a caller that passes no filter, reaches the task in between.
        for visible in (access.visible_tasks_sql(owner), th._EVERY_ROW):
            between = th._get_adjacent_task_by_chat_id(chat_id, first, "next", visible=visible)
            assert between is not None and between["task_id"] == second

    def test_extra_is_subagent_marker(self):
        """Sanity check: the marker we write matches the production
        format the history readers recognise."""
        chat_id = "marker-check"
        a_id, _ = th._add_task("parent", chat_id=chat_id)
        sub_id, _ = th._add_task("sub", chat_id=chat_id)
        self._mark_subagent(sub_id, parent_task_id=a_id)
        db = th._get_db()
        row = db.execute(
            "SELECT parent_task_id FROM task_history WHERE id = ?", (sub_id,)
        ).fetchone()
        assert row["parent_task_id"] == a_id
        synth = th._row_to_extra_json(
            db.execute(
                th._HISTORY_SELECT + "WHERE id = ?", (sub_id,)
            ).fetchone()
        )
        parsed = json.loads(synth)
        assert "subagent" in parsed
        assert parsed["subagent"]["parent_task_id"] == a_id

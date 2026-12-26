# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 8: BLOB values in TEXT columns must not crash history readers.

``_row_to_extra_json`` copies the ``model`` / ``work_dir`` /
``version`` / ``parent_task_id`` column values into the synthesized
``extra`` JSON payload verbatim.  SQLite's dynamic typing lets a
hand-edited / 3rd-party-source DB store a BLOB in those TEXT columns;
``json.dumps(bytes)`` raises ``TypeError`` — not caught by the
local ``(KeyError, IndexError)`` handler — which propagated out of ``_load_history`` /
``_load_history`` / ``_load_chat_events_by_task_id`` and blanked
the whole history sidebar over one corrupt row (the exact threat
model of the earlier bughunt2 TEXT-in-REAL coercion fixes).

Runs against a real SQLite database redirected to a temp dir.
No mocks, patches, fakes, or test doubles.
"""

from __future__ import annotations

import json

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.persistence import (
    _add_task,
    _finalize_task_metadata,
    _load_chat_events_by_task_id,
    _load_history,
)
from kiss.tests.agents.sorcar.conftest import TempDbTestBase


def _corrupt_column(task_id: str, column: str, value: object) -> None:
    """Directly store *value* (e.g. a BLOB) into *column* of the row."""
    db = th._get_db()
    db.execute(
        f"UPDATE task_history SET {column} = ? WHERE id = ?",
        (value, task_id),
    )
    db.commit()


class TestBlobInTextColumns(TempDbTestBase):
    """History readers must survive BLOBs in TEXT columns."""

    def test_load_history_survives_blob_model(self) -> None:
        """A BLOB ``model`` must not blank the whole history list."""
        tid, _ = _add_task("healthy task")
        bad_tid, _ = _add_task("corrupt task")
        _corrupt_column(bad_tid, "model", b"\x00\x01\xff")

        entries = _load_history()

        assert {e["id"] for e in entries} == {tid, bad_tid}
        for e in entries:
            extra = e["extra"]
            assert isinstance(extra, str)
            if extra:
                parsed = json.loads(extra)
                assert isinstance(parsed.get("model", ""), str)

    def test_search_history_survives_blob_work_dir(self) -> None:
        """A BLOB ``work_dir`` must not abort substring search."""
        tid, _ = _add_task("findme alpha")
        _corrupt_column(tid, "work_dir", b"\xde\xad\xbe\xef")

        entries = _load_history(query="findme")

        assert [e["id"] for e in entries] == [tid]
        extra = entries[0]["extra"]
        assert isinstance(extra, str)
        if extra:
            json.loads(extra)

    def test_load_by_task_id_survives_blob_parent_task_id(self) -> None:
        """A BLOB ``parent_task_id`` must not break task-id replay load."""
        tid, _ = _add_task("task with corrupt parent id")
        _corrupt_column(tid, "parent_task_id", b"\x99\x88")

        session = _load_chat_events_by_task_id(tid)

        assert session is not None
        assert session["task"] == "task with corrupt parent id"
        extra = session["extra"]
        assert isinstance(extra, str)
        if extra:
            json.loads(extra)

    def test_load_history_survives_blob_version(self) -> None:
        """A BLOB ``version`` must not blank the whole history list."""
        tid, _ = _add_task("task with corrupt version")
        _corrupt_column(tid, "version", b"\x01")

        entries = _load_history()

        assert [e["id"] for e in entries] == [tid]
        extra = entries[0]["extra"]
        assert isinstance(extra, str)
        if extra:
            json.loads(extra)

    def test_finalize_reads_a_failure_prefix_from_a_blob_result(self) -> None:
        """A BLOB ``result`` is decoded before the ``failed`` tag is decided."""
        tid, _ = _add_task("analyze task")
        _corrupt_column(tid, "result", b"Task failed: interrupted")
        db = th._get_db()

        with db:
            _finalize_task_metadata(db, tid)

        tags = db.execute("SELECT tags FROM task_history WHERE id = ?", (tid,)).fetchone()[0]
        assert "failed" in tags.split(","), tags

    def test_task_list_and_chat_header_decode_blob_texts(self) -> None:
        """The recommendations task list and a chat's header show a BLOB text, not its repr."""
        tid, chat = _add_task("placeholder")
        for column in ("task", "work_dir", "model", "sea", "result"):
            _corrupt_column(tid, column, f"blob {column}".encode())

        [row] = th.user_tasks_since(0.0)

        assert [row[key] for key in ("task", "workDir", "model", "sea", "result")] == [
            "blob task", "blob work_dir", "blob model", "blob sea", "blob result",
        ]
        assert th._chat_first_tasks([chat]) == {chat: "blob task"}

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: E501, N812
"""End-to-end reproducing tests for Phase-5 ROUND 5 and ROUND 6 review bugs.

Each test reproduces a CRITICAL or HIGH finding from
``tmp/review_*_r5.md`` and ``tmp/review_*_r6.md`` against the
post-fix code.  Tests assert the FIXED behavior; running them
against the pre-fix source fails.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kiss.agents.sorcar import persistence
from kiss.tests.persistence_helpers import legacy_db


def test_save_task_extra_raises_on_is_favorite_payload(temp_db: Path) -> None:  # noqa: ARG001
    """Caller must not be allowed to flip ``is_favorite`` via
    ``_save_task_extra`` — that flag is owned by
    ``_set_task_favorite``.  Silently dropping the key would leave
    the caller convinced the flag was set when it wasn't.
    """
    tid, _ = persistence._add_task("alpha")
    with pytest.raises(ValueError, match="_set_task_favorite"):
        persistence._save_task_extra(
            {"is_favorite": True, "tokens": 5}, task_id=tid,
        )
    # Refused before any write (nothing of the payload landed) and
    # whatever the id: the check is on the payload, not on the row.
    row = persistence._get_db().execute(
        "SELECT tokens FROM task_history WHERE id = ?", (tid,),
    ).fetchone()
    assert row["tokens"] == 0
    with pytest.raises(ValueError, match="_set_task_favorite"):
        persistence._save_task_extra({"is_favorite": True}, task_id="no-such-row")


def test_bx_handles_falsy_string_literals_during_migration(temp_db: Path) -> None:
    """Legacy JSON-extra payloads sometimes encode boolean flags as
    string literals.  ``bool("false") == True`` in vanilla Python
    would silently flip every ``is_parallel`` flag during migration.
    Verify the fixed coercion handles all common false-y string forms.
    """
    with legacy_db(temp_db) as conn:
        for label, flags in [
            ("falsy_string_false", {"is_parallel": "false"}),
            ("falsy_string_no", {"is_parallel": "no"}),
            ("falsy_string_zero", {"is_parallel": "0"}),
            ("falsy_string_empty", {"is_parallel": ""}),
            ("truthy_string_true", {"is_parallel": "true"}),
            ("truthy_string_one", {"is_parallel": "1"}),
        ]:
            conn.execute(
                "INSERT INTO task_history "
                "(timestamp, task, has_events, result, chat_id, extra) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (1.0, label, 0, "", "x" * 32, json.dumps(flags)),
            )

    rows = persistence._get_db().execute("SELECT task, is_parallel FROM task_history")
    assert {r["task"]: r["is_parallel"] for r in rows} == {
        "falsy_string_false": 0,
        "falsy_string_no": 0,
        "falsy_string_zero": 0,
        "falsy_string_empty": 0,
        "truthy_string_true": 1,
        "truthy_string_one": 1,
    }

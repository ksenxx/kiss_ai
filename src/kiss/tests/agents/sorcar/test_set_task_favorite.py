# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for the ``is_favorite`` flag on ``task_history.extra``.

Covers :func:`kiss.agents.sorcar.persistence._set_task_favorite`:

* defaulting (a new row's ``extra`` carries ``is_favorite: false``),
* setting the flag to ``True`` merges into existing ``extra`` JSON,
* setting the flag to ``False`` overwrites a previously-True value,
* unrelated extra keys (tokens, cost, steps, model, subagent) are
  preserved across favourite toggles,
* a non-existent task_id returns ``False`` and writes nothing.

The task's pin (``is_pinned``,
:func:`kiss.agents.sorcar.persistence._set_task_pinned`) is written by
the same code and covered by one scenario at the end.
"""

from __future__ import annotations

import json

import kiss.agents.sorcar.persistence as th
from kiss.tests.agents.sorcar.conftest import TempDbTestBase


def _read_extra(task_id: str) -> dict:
    """Return the synthesized ``extra`` JSON object for *task_id*."""
    db = th._get_db()
    row = db.execute(
        "SELECT * FROM task_history WHERE id = ?", (task_id,),
    ).fetchone()
    assert row is not None
    raw = th._row_to_extra_json(row)
    if not raw:
        return {}
    parsed: dict = json.loads(raw)
    return parsed


class TestSetTaskFavorite(TempDbTestBase):
    def test_default_is_false_when_no_extra(self) -> None:
        """Tasks created without ``extra`` carry ``is_favorite: false``."""
        task_id, _ = th._add_task("plain task")
        extra = _read_extra(task_id)
        assert extra["is_favorite"] is False

    def test_set_favorite_true_on_empty_extra(self) -> None:
        """Setting True populates ``is_favorite`` in a fresh JSON object."""
        task_id, _ = th._add_task("starme")
        assert th._set_task_favorite(task_id, True) is True
        extra = _read_extra(task_id)
        assert extra.get("is_favorite") is True

    def test_set_favorite_false_overwrites_true(self) -> None:
        """Setting False after True flips the persisted flag back."""
        task_id, _ = th._add_task("toggle")
        th._set_task_favorite(task_id, True)
        th._set_task_favorite(task_id, False)
        extra = _read_extra(task_id)
        assert extra["is_favorite"] is False

    def test_set_favorite_preserves_other_keys(self) -> None:
        """Other extra keys must survive a favourite toggle."""
        task_id, _ = th._add_task("with metrics")
        th._save_task_extra(
            {
                "tokens": 1234,
                "cost": 0.05,
                "steps": 7,
                "model": "gpt-4o",
                "subagent": {
                    "parent_task_id": "99999999999999999999999999999999"
                },
            },
            task_id=task_id,
        )
        assert th._set_task_favorite(task_id, True) is True
        extra = _read_extra(task_id)
        assert extra["is_favorite"] is True
        assert extra["tokens"] == 1234
        assert extra["cost"] == 0.05
        assert extra["steps"] == 7
        assert extra["model"] == "gpt-4o"
        assert extra["subagent"] == {
            "parent_task_id": "99999999999999999999999999999999"
        }

    def test_set_favorite_unknown_task_returns_false(self) -> None:
        """A non-existent task_id returns False and writes nothing."""
        assert th._set_task_favorite("987654", True) is False

    def test_set_favorite_recovers_from_corrupt_column_value(self) -> None:
        """Corrupt ``is_favorite`` column value is replaced cleanly.

        The legacy schema stored is_favorite inside a JSON ``extra``
        column where malformed JSON had to be tolerated.  The new
        schema stores it in a dedicated ``is_favorite INTEGER`` column,
        so the corruption surface shrinks to non-0/1 integer values
        (or NULL).  This test asserts ``_set_task_favorite`` overwrites
        such values with exactly 1 (``extra``'s ``bool()`` reads 42 as
        True too, so only the raw column tells a repair from no write).
        """
        task_id, _ = th._add_task("garbage")
        db = th._get_db()
        db.execute(
            "UPDATE task_history SET is_favorite = ? WHERE id = ?",
            (42, task_id),
        )
        db.commit()
        assert th._set_task_favorite(task_id, True) is True
        row = db.execute(
            "SELECT is_favorite FROM task_history WHERE id = ?", (task_id,)
        ).fetchone()
        assert row[0] == 1
        assert _read_extra(task_id)["is_favorite"] is True

    def test_pin_is_a_flag_of_its_own_that_a_finished_task_keeps(self) -> None:
        """``_set_task_pinned`` writes ``is_pinned`` alone; the task's saved metrics leave it."""
        task_id, _ = th._add_task("pin me")
        assert th._load_history()[0]["is_pinned"] == 0
        assert th._set_task_pinned(task_id, True) is True
        th._save_task_extra({"tokens": 5, "endTs": 2_000}, task_id=task_id)
        entry = th._load_history()[0]
        assert (entry["is_pinned"], entry["is_favorite"], entry["tokens"]) == (1, 0, 5)
        assert th._set_task_pinned(task_id, False) is True
        assert th._load_history()[0]["is_pinned"] == 0
        assert th._set_task_pinned("987654", True) is False

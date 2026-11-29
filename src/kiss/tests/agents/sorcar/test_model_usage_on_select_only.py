# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: model usage counts update ONLY on model picker selection.

Reproduces the bug where running a task (via _run_task_inner / _reset) would
increment model usage counts, even though the user never explicitly selected
a model via the picker.

After the fix, only _cmd_select_model (the model picker handler) counts and
dates a pick.  A pick is its chat's alone: it writes no default model
(``default_model``, the retired ``last_model``) to ``config.json``.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from collections.abc import Generator
from contextlib import closing
from pathlib import Path

import pytest

from kiss.agents.sorcar.persistence import (
    _load_default_model,
    _load_model_last_used,
    _load_model_usage,
    _record_model_usage,
)
from kiss.core.user_config import load_config, save_config
from kiss.tests.persistence_helpers import close_db


@pytest.fixture(autouse=True)
def _isolate_db(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Point persistence at a temp dir so tests don't touch real data."""
    import kiss.agents.sorcar.persistence as pm
    import kiss.core.user_config as vc

    close_db()
    tmpdir = tempfile.mkdtemp()
    monkeypatch.setattr(pm, "_KISS_DIR", type(pm._KISS_DIR)(tmpdir))
    monkeypatch.setattr(pm, "_DB_PATH", type(pm._DB_PATH)(os.path.join(tmpdir, "history.db")))
    cfg_path = os.path.join(tmpdir, "config.json")
    monkeypatch.setitem(vars(vc), "CONFIG_DIR", Path(tmpdir))
    monkeypatch.setitem(vars(vc), "CONFIG_PATH", Path(cfg_path))
    yield
    close_db()






class TestModelPickerUpdatesUsage:
    """_cmd_select_model must call _record_model_usage, which counts and dates the pick."""


    def test_select_model_behavioral(self) -> None:
        """Selecting a model via the picker increments its usage count and changes no default."""
        save_config({"default_model": "the-default"})
        assert _load_model_usage() == {}

        _record_model_usage("gpt-4o")

        usage = _load_model_usage()
        assert usage.get("gpt-4o") == 1

        _record_model_usage("gpt-4o")
        assert _load_model_usage().get("gpt-4o") == 2

        _record_model_usage("claude-sonnet")
        usage = _load_model_usage()
        assert usage.get("gpt-4o") == 2
        assert usage.get("claude-sonnet") == 1
        config = load_config()
        assert (config["default_model"], config["last_model"]) == ("the-default", "")
        assert _load_default_model() == "the-default"

    def test_a_pick_is_dated_and_the_latest_pick_has_the_newest_date(self) -> None:
        """The picker lists the models picked last first: every pick dates its row."""
        assert _load_model_last_used() == {}
        _record_model_usage("gpt-4o")
        first = _load_model_last_used()["gpt-4o"]
        _record_model_usage("claude-sonnet")
        _record_model_usage("gpt-4o")
        dates = _load_model_last_used()
        assert 0 < first < dates["claude-sonnet"] < dates["gpt-4o"]

    def test_a_database_from_before_pick_dates_dates_the_last_pick_only(self) -> None:
        """An older ``model_usage`` table gets the date column once and keeps its counts.

        Which of its models were picked recently is not known, except
        for the one picked last (``last_model``).
        """
        import kiss.agents.sorcar.persistence as pm

        save_config({"last_model": "claude-sonnet"})
        with closing(sqlite3.connect(pm._DB_PATH)) as db, db:
            db.execute(
                "CREATE TABLE model_usage (id INTEGER PRIMARY KEY AUTOINCREMENT,"
                " model TEXT NOT NULL UNIQUE, count INTEGER DEFAULT 0, is_last INTEGER DEFAULT 0)"
            )
            db.executemany(
                "INSERT INTO model_usage (model, count) VALUES (?, ?)",
                [("gpt-4o", 9), ("claude-sonnet", 2)],
            )
        dates = _load_model_last_used()
        assert list(dates) == ["claude-sonnet"] and dates["claude-sonnet"] > 0
        assert _load_model_usage() == {"gpt-4o": 9, "claude-sonnet": 2}
        close_db()
        assert _load_model_last_used() == dates, "a later open dates nothing again"

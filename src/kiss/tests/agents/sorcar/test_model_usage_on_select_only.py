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
import sys
import tempfile
import time
from collections.abc import Generator
from contextlib import closing
from pathlib import Path
from types import FrameType

import pytest

import kiss.agents.sorcar.persistence as pm
from kiss.agents.sorcar.persistence import (
    _load_default_model,
    _load_model_usage,
)
from kiss.core import config as config_module
from kiss.core.user_config import load_config, save_config
from kiss.server.server import AgentServer
from kiss.tests.persistence_helpers import close_db
from kiss.tests.server.parallel_agent_harness import CapturePrinter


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


class _FirstPickAfterTheUsageRead:
    """Profile hook: another connection commits a first pick of *model* as the usage read ends."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.committed = False

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if event != "return" or frame.f_code is not _load_model_usage.__code__:
            return
        sys.setprofile(None)
        with closing(sqlite3.connect(pm._DB_PATH, timeout=10)) as db, db:
            db.execute(
                "INSERT INTO model_usage (model, count, last_used) VALUES (?, 1, ?)",
                (self.model, time.time()),
            )
        self.committed = True


def _listed(server: AgentServer, printer: CapturePrinter) -> dict[str, tuple[int, float]]:
    """Ask *server* for its models; return the ``(uses, last)`` its reply lists each with."""
    server._get_models()
    reply = printer.events_of_type("models")[-1]
    return {row["name"]: (row["uses"], row["last"]) for row in reply["models"]}


_TAB = "usage-tab"


def _picker() -> AgentServer:
    """A server with the open tab :data:`_TAB` whose model picker the tests use."""
    server = AgentServer(printer=CapturePrinter())
    server.tab_registry.open_tab(_TAB, "usage")
    return server


def _pick(server: AgentServer, model: str) -> float:
    """Pick *model* in :data:`_TAB`'s model picker; return the date of the pick."""
    server._cmd_select_model({"tabId": _TAB, "model": model})
    assert server.tab_registry.picks(_TAB)[1] == model
    return _load_model_usage()[model][1]


class TestModelPickerUpdatesUsage:
    """_cmd_select_model must call _record_model_usage, which counts and dates the pick."""

    def test_select_model_behavioral(self) -> None:
        """Selecting a model via the picker increments its usage count and changes no default."""
        save_config({"default_model": "the-default"})
        assert _load_model_usage() == {}
        server = _picker()

        _pick(server, "gpt-4o")
        assert _load_model_usage()["gpt-4o"][0] == 1

        _pick(server, "gpt-4o")
        assert _load_model_usage()["gpt-4o"][0] == 2

        _pick(server, "claude-sonnet")
        usage = _load_model_usage()
        assert usage["gpt-4o"][0] == 2
        assert usage["claude-sonnet"][0] == 1
        config = load_config()
        assert (config["default_model"], config["last_model"]) == ("the-default", "")
        assert _load_default_model() == "the-default"

    def test_a_pick_is_dated_and_the_latest_pick_has_the_newest_date(self) -> None:
        """The picker lists the models picked last first: every pick dates its row.

        The earlier picks are then redated into 1970, so the last pick's
        date is the newest whatever the wall clock does between picks
        (equal samples, backward corrections).
        """
        server = _picker()
        assert _pick(server, "gpt-4o") > 0 and _pick(server, "claude-sonnet") > 0
        with closing(sqlite3.connect(pm._DB_PATH, timeout=10)) as db, db:
            db.executemany(
                "UPDATE model_usage SET last_used = ? WHERE model = ?",
                [(1.0, "gpt-4o"), (2.0, "claude-sonnet")],
            )
        assert _load_model_usage() == {"gpt-4o": (1, 1.0), "claude-sonnet": (1, 2.0)}
        _pick(server, "gpt-4o")
        usage = _load_model_usage()
        assert usage["claude-sonnet"] == (1, 2.0) and usage["gpt-4o"][0] == 2
        assert usage["gpt-4o"][1] > 2.0, "the pick refreshed its row's date"

    def test_a_pick_committed_during_a_listing_is_counted_and_dated_or_absent(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A model's count and date are one row's: no first pick is listed dated but uncounted.

        The picker's listing read the counts and the dates in two
        statements, and a first pick committed between them was listed
        with a date and no use.  Here one is committed as the listing's
        read of the usage ends: that listing has neither, the next one
        both.
        """
        monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")  # models to list
        monkeypatch.setattr(config_module, "DEFAULT_CONFIG", config_module.Config())
        printer = CapturePrinter()
        server = AgentServer(printer=printer)
        model = next(iter(_listed(server, printer)))
        pick = _FirstPickAfterTheUsageRead(model)
        previous = sys.getprofile()  # the hook of a profiling test runner: put back below
        sys.setprofile(pick)
        try:
            during = _listed(server, printer)[model]
        finally:
            sys.setprofile(previous)
        assert pick.committed and during == (0, 0)
        uses, last = _listed(server, printer)[model]
        assert uses == 1 and last > 0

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
        usage = _load_model_usage()
        assert usage["gpt-4o"] == (9, 0)
        assert usage["claude-sonnet"][0] == 2 and usage["claude-sonnet"][1] > 0
        close_db()
        assert _load_model_usage() == usage, "a later open dates nothing again"

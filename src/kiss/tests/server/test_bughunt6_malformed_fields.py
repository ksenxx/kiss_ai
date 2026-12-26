# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 6: malformed non-string command fields (group E).

The websocket/UDS receive loops wrap the WHOLE ``async for`` in one
``try``, so any exception escaping
:meth:`AgentServer._handle_command` kills the ENTIRE client
connection (one browser tab).  Iteration 3 fixed
this class for an unhashable ``type`` and four unguarded ``int()``
fields, but every handler that uses ``tabId``/``workDir`` as a dict
key — or forwards other fields to SQLite — still raised on non-string
values:

* ``run``/``userAnswer``/``appendUserMessage``/``selectModel``/
  ``complete``/``closeTab``/``newChat``/``stop``/``getAdjacentTask``/
  ``getFiles`` with a list ``tabId``/``workDir``:
  ``TypeError: unhashable type`` out of a registry/dict lookup.
* ``selectModel`` with a list ``model``: corrupted
  ``tab.selected_model`` / ``self._default_model`` to a list FIRST,
  then raised ``sqlite3.ProgrammingError`` from
  ``_record_model_usage``.
* ``setWorkDir`` with a list ``workDir``: silently corrupted the
  daemon-global ``self.work_dir`` (and ``printer.work_dir``) to a
  list — crashing every later task that falls back to it.
* ``recordFileUsage`` with a non-string ``path``:
  ``sqlite3.ProgrammingError``.
* ``saveConfig`` with a non-dict ``config``/``apiKeys``:
  ``AttributeError``.
* ``getHistory`` with a non-string ``query`` (``AttributeError``) or
  a non-int ``offset`` (``sqlite3.IntegrityError``).
* ``complete`` with a dict ``query``: the request was queued and
  killed the SINGLETON ``_complete_worker_loop`` thread
  (``AttributeError`` in ``_prefix_match_task``); the worker is never
  restarted, so ghost-text autocomplete died for the daemon's whole
  lifetime, for every window.
* ``getFiles`` with a dict ``prefix``: crashed the background scan
  thread (uncaught ``TypeError`` while ranking), so the file picker
  never received its reply.  The scan now runs on the
  ``FileIndexRegistry`` worker and the reply is delivered from there;
  the test waits for that populated reply.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

from kiss.server import agent_state
from kiss.server.file_index import FileIndexRegistry
from kiss.server.server import AgentServer
from kiss.tests.conftest import wait_for
from kiss.tests.persistence_helpers import close_db
from kiss.tests.server.conftest import clear_agent_states


@pytest.fixture(autouse=True)
def _isolate_db(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Generator[None]:
    """Point persistence/config at a temp dir (pattern from
    test_model_usage_on_select_only.py) — ``selectModel``/``saveConfig``
    payloads in these tests must not persist ``last_model``/config
    values into the process-shared KISS_HOME and pollute later tests."""
    import kiss.agents.sorcar.persistence as pm
    import kiss.core.user_config as vc

    close_db()
    tmpdir = str(tmp_path)
    monkeypatch.setattr(pm, "_KISS_DIR", type(pm._KISS_DIR)(tmpdir))
    monkeypatch.setattr(
        pm, "_DB_PATH", type(pm._DB_PATH)(os.path.join(tmpdir, "history.db")),
    )
    cfg_path = os.path.join(tmpdir, "config.json")
    monkeypatch.setitem(vars(vc), "CONFIG_DIR", Path(tmpdir))
    monkeypatch.setitem(vars(vc), "CONFIG_PATH", Path(cfg_path))
    yield
    close_db()


class TestMalformedFields(unittest.TestCase):
    """Malformed payloads must never raise out of ``_handle_command``."""

    def setUp(self) -> None:
        self.addCleanup(clear_agent_states)
        self.server = AgentServer()
        # Stopped before the fixture above restores the database paths.
        self.addCleanup(self.server._stop_complete_worker)
        self.addCleanup(self.server._file_index.stop)
        self.events: list[dict[str, Any]] = []
        self.server.printer.broadcast = self.events.append  # type: ignore[assignment]

    def test_nonstring_tab_id_does_not_raise(self) -> None:
        payloads = [
            {"type": "run", "tabId": [1], "task": "x"},
            {"type": "userAnswer", "tabId": [1], "answer": "y"},
            {"type": "appendUserMessage", "tabId": [1], "prompt": "p"},
            {"type": "selectModel", "tabId": [1], "model": "m"},
            {"type": "complete", "tabId": [1], "query": "qq"},
            {"type": "closeTab", "tabId": [1]},
            {"type": "newChat", "tabId": [1]},
            {"type": "stop", "tabId": [1]},
            {"type": "getAdjacentTask", "tabId": [1]},
            {"type": "worktreeAction", "action": "discard", "tabId": [1]},
            {"type": "resumeSession", "chatId": "c", "tabId": [1]},
        ]
        for p in payloads:
            self.server._handle_command(dict(p))
        for key, state in agent_state.agent_states.items():
            assert isinstance(key, str), f"non-string registry key {key!r}"
            assert isinstance(state.tab_id, str), (
                f"non-string state tab_id {state.tab_id!r}"
            )

    def test_nonstring_model_does_not_corrupt_default(self) -> None:
        before = self.server._default_model
        self.server._handle_command({"type": "openTab", "tabId": "t1"})
        self.server._handle_command(
            {"type": "selectModel", "tabId": "t1", "model": [1]},
        )
        assert self.server._default_model == before, (
            f"_default_model corrupted to {self.server._default_model!r}"
        )
        tab_model = self.server.tab_registry.picks("t1")[1]
        assert tab_model == "", f"selected model corrupted to {tab_model!r}"

    def test_nonstring_work_dir_does_not_corrupt_state(self) -> None:
        before = self.server.work_dir
        self.server._handle_command({"type": "setWorkDir", "workDir": [1]})
        assert self.server.work_dir == before, (
            f"work_dir corrupted to {self.server.work_dir!r}"
        )
        self.server._handle_command(
            {"type": "getFiles", "prefix": "x", "workDir": [1], "connId": "win-A"},
        )
        # ``_handle_command`` blanks the list ``workDir`` (the daemon's
        # directory stands in), so the picker still gets its reply — at
        # least the ``loading`` placeholder — instead of the command
        # dying in ``picker_for``.
        files_events = [e for e in self.events if e.get("type") == "files"]
        assert files_events and files_events[0].get("connId") == "win-A", self.events

    def test_record_file_usage_nonstring_path_does_not_raise(self) -> None:
        self.server._handle_command(
            {"type": "recordFileUsage", "path": ["x"]},
        )
        self.server._handle_command(
            {"type": "recordFileUsage", "path": {"x": 1}},
        )

    def test_save_config_nondict_does_not_raise(self) -> None:
        self.server._handle_command({"type": "saveConfig", "config": ["x"]})
        self.server._handle_command({"type": "saveConfig", "config": "x"})
        self.server._handle_command(
            {"type": "saveConfig", "config": {}, "apiKeys": ["x"]},
        )

    def test_get_history_malformed_fields_do_not_raise(self) -> None:
        self.server._handle_command({"type": "getHistory", "query": [1]})
        self.server._handle_command(
            {"type": "getHistory", "query": "x", "offset": "abc"},
        )
        histories = [e for e in self.events if e.get("type") == "history"]
        assert histories, "getHistory must still reply with a history event"

    def test_malformed_complete_query_does_not_kill_worker(self) -> None:
        # The worker drains its queue in order and never collapses the
        # requests of different connections, so the valid one is
        # answered after the malformed one, by the same worker.
        self.server._handle_command(
            {"type": "complete", "query": {"a": 1, "b": 2}, "tabId": "", "connId": "win-A"},
        )
        self.server._handle_command(
            {"type": "complete", "query": "abcd", "tabId": "", "connId": "win-B"},
        )
        assert wait_for(
            lambda: any(
                e.get("type") == "ghost" and e.get("query") == "abcd" for e in self.events
            ),
            timeout=10,
        ), "autocomplete worker died after a malformed query: no ghost reply for the follow-up"

    def test_malformed_get_files_prefix_no_thread_crash(self) -> None:
        """A dict ``prefix`` is coerced to ``""`` and the picker still gets
        its reply: the ``loading`` placeholder at once (the root is not
        indexed yet) and the populated list from the registry's worker
        thread, which must not crash on the malformed field.

        A private registry rooted at a temp dir keeps the build off the
        real home directory and lets the test wait for the populated
        reply instead of guessing how long a scan takes.
        """
        tmpdir = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="kiss-bughunt6-")))
        work_dir = tmpdir / "work"
        work_dir.mkdir()
        (work_dir / "a.py").write_text("")
        self.server.work_dir = str(work_dir)
        self.server._file_index.stop()
        self.server._file_index = FileIndexRegistry(
            home=str(tmpdir / "home"), cache_dir=tmpdir / "cache",
        )
        self.addCleanup(self.server._file_index.stop)
        self.server._handle_command({"type": "getFiles", "prefix": {"a": 1}})
        # A crash of the registry's worker leaves the reply unsent.
        wait_for(
            lambda: any(e.get("type") == "files" and not e.get("loading") for e in self.events),
            timeout=10,
        )
        populated = [e for e in self.events if e.get("type") == "files" and not e.get("loading")]
        files_events = [e for e in self.events if e.get("type") == "files"]
        assert files_events and files_events[0].get("loading"), files_events
        assert populated, f"the picker never received its reply: {self.events}"
        assert populated[0]["prefix"] == ""
        assert [f["text"] for f in populated[0]["files"]] == ["./a.py"]


if __name__ == "__main__":
    unittest.main()
